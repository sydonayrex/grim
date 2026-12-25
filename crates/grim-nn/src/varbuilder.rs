//! `WeightSource` - depth-first cursor over a `TensorProvider`.
//! Mirrors Candle's `VarBuilder` exactly: every model constructor walks a config-defined layer hierarchy and pulls tensors.

use std::sync::Arc;

use grim_tensor::dtype::{
    BlockDtype, DType, Device, FloatPackScheme, KQuantScheme, QuantProvenance, Storage,
};
use grim_tensor::error::{Error, Result};
use grim_tensor::shape::Shape;
use grim_tensor::tensor::Tensor;
use grim_tensor::{CoreTensorOps, MemoryOps, RawTensor};

use grim_backend_cpu::{CpuDevice, cpu_tensor};
use grim_quant::{
    dequant_fp4, dequant_fp4_block16, dequant_fp8, dequant_fp8_block16, dequant_gsq_rco_3p5,
    dequant_iq1_m, dequant_iq1s, dequant_iq2s, dequant_iq2xs, dequant_iq2xxs, dequant_iq3s,
    dequant_iq3xxs, dequant_iq4nl, dequant_iq4xs, dequant_mxfp4, dequant_mxfp8, dequant_nf4,
    dequant_nutcracker, dequant_nvfp4, dequant_q2_0, dequant_q2k, dequant_q3k, dequant_q4k,
    dequant_q5k, dequant_q6k, dequant_q80,
};

#[cfg(feature = "cuda-mem")]
use grim_backend_cuda::CudaDevice;
#[cfg(feature = "metal-mem")]
use grim_backend_metal::MetalDevice;
#[cfg(feature = "rocm-mem")]
use grim_backend_rocm::RocmDevice;
#[cfg(feature = "rocm-mem")]
#[allow(unused_imports)]
use grim_backend_rocm::RocmStorage;
#[cfg(feature = "vulkan-mem")]
use grim_backend_vulkan::VulkanDevice;

use crate::TensorParallelConfig;

/// A handle that walks a `TensorProvider` by hierarchical prefix.
/// Models call `ws.pp("model").pp("layers").pp("0").get(...)` to materialize tensors; the call-site shape determines what storage type comes back.
pub struct WeightSource<'a> {
    tensors: &'a dyn grim_tensor::TensorProvider,
    prefix: Vec<String>,
    default_dtype: DType,
    default_provenance: QuantProvenance,
    device: Device,
    /// Tensor-parallel config for sharded weight loading. Defaults to
    /// single-device (rank 0, world_size 1).
    tp_config: TensorParallelConfig,
    /// Parallel-prefetch cache: tensors fetched + per-tensor CPU passes (e.g.
    /// MXFP4 reframing) done ahead of the layer loop by `prefetch_all`.
    prefetch_cache: std::sync::Arc<
        parking_lot::Mutex<
            std::collections::HashMap<String, std::sync::Arc<grim_tensor::provider::RawTensor>>,
        >,
    >,
    /// Host-f32 dequant cache, populated by [`prefetch_all`] in the parallel worker for formats that the `materialize` path dequantizes to host f32 (native F32/BF16/F16 and GroupInt; quantized-resident GPU formats like KQuant/FloatPack on ROCm/CUDA stay packed and are excluded).
    /// Keyed by full (prefixed) name, matching `prefetch_cache`.
    dequant_cache: std::sync::Arc<
        parking_lot::Mutex<std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>>,
    >,
}

impl<'a> WeightSource<'a> {
    pub fn new(
        tensors: &'a dyn grim_tensor::TensorProvider,
        default_dtype: DType,
        default_provenance: QuantProvenance,
        device: Device,
    ) -> Self {
        Self {
            tensors,
            prefix: Vec::new(),
            default_dtype,
            default_provenance,
            device,
            tp_config: TensorParallelConfig::default(),
            prefetch_cache: std::sync::Arc::new(parking_lot::Mutex::new(
                std::collections::HashMap::new(),
            )),
            dequant_cache: std::sync::Arc::new(parking_lot::Mutex::new(
                std::collections::HashMap::new(),
            )),
        }
    }

    /// Root-level builder from a `TensorProvider`.
    pub fn root(tensors: &'a dyn grim_tensor::TensorProvider, device: Device) -> Self {
        Self::new(tensors, DType::F32, QuantProvenance::GrimNative, device)
    }

    /// Attach a `TensorParallelConfig` for sharded weight loading.
    pub fn with_tp_config(&self, tp: TensorParallelConfig) -> WeightSource<'a> {
        WeightSource {
            tensors: self.tensors,
            prefix: self.prefix.clone(),
            default_dtype: self.default_dtype.clone(),
            default_provenance: self.default_provenance.clone(),
            device: self.device.clone(),
            tp_config: tp,
            prefetch_cache: self.prefetch_cache.clone(),
            dequant_cache: self.dequant_cache.clone(),
        }
    }

    /// Return a new `WeightSource` targeting a different `device`.
    pub fn with_device(&self, device: Device) -> WeightSource<'a> {
        WeightSource {
            tensors: self.tensors,
            prefix: self.prefix.clone(),
            default_dtype: self.default_dtype.clone(),
            default_provenance: self.default_provenance.clone(),
            device,
            tp_config: self.tp_config,
            prefetch_cache: self.prefetch_cache.clone(),
            dequant_cache: self.dequant_cache.clone(),
        }
    }

    /// Parallel-prefetch every small/non-offloaded tensor the underlying provider can name.
    /// Reads + per-tensor CPU passes (MXFP4 reframing, etc.) run concurrently across a rayon worker pool,
    /// bounded by a per-tensor and total host RAM budget so offloaded PLE/engram tables and
    /// file-backed MoE expert banks are never eagerly materialized into host RAM.
    pub fn prefetch_all(&self) {
        const MAX_PREFETCH_TENSOR_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB per tensor
        const MAX_PREFETCH_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB total cap

        let names = self.tensors.tensor_names();
        if names.is_empty() {
            return;
        }
        let has_file_backing = self.tensors.source_path().is_some();
        let cache = self.prefetch_cache.clone();
        // De-dupe against already-cached entries without holding the lock
        // across the (potentially slow) fetch.
        let pending: Vec<String> = {
            let guard = cache.lock();
            names
                .into_iter()
                .filter(|n| {
                    if guard.contains_key(n) {
                        return false;
                    }
                    // Never eagerly prefetch oversized PLE/engram tables.
                    if n.contains("per_layer_token_embd")
                        || n.contains("ple_ngram_embd")
                        || n.contains("ngram_embeddings")
                    {
                        return false;
                    }
                    // File-backed MoE expert banks stay SSD/mmap-backed via ExpertOffloadBanks.
                    if has_file_backing
                        && (n.ends_with("ffn_gate_exps.weight")
                            || n.ends_with("ffn_up_exps.weight")
                            || n.ends_with("ffn_down_exps.weight"))
                    {
                        return false;
                    }
                    true
                })
                .collect()
        };
        if pending.is_empty() {
            return;
        }
        use rayon::prelude::*;
        let dq_cache = self.dequant_cache.clone();
        let prefetched_bytes = std::sync::atomic::AtomicU64::new(0);
        pending.par_iter().for_each(|name| {
            // Check metadata size before reading bytes into host RAM.
            if let Ok(meta) = self.tensors.meta(name) {
                let elems: u64 = meta.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
                let est_bytes = meta.dtype.expected_bytes(elems as usize) as u64;
                if est_bytes > MAX_PREFETCH_TENSOR_BYTES {
                    return;
                }
                let prev = prefetched_bytes.fetch_add(est_bytes, std::sync::atomic::Ordering::Relaxed);
                if prev.saturating_add(est_bytes) > MAX_PREFETCH_TOTAL_BYTES {
                    return;
                }
            }
            match self.tensors.get_packed(name) {
                Ok(raw) => {
                    let raw_arc = std::sync::Arc::new(raw);
                    cache.lock().insert(name.clone(), std::sync::Arc::clone(&raw_arc));
                    // Move the CPU dequant into the worker so it overlaps the remaining disk I/O and device uploads (task: dequant in prefetch worker).
                    // Only formats that `materialize` always dequantizes to host f32 (native F32/BF16/F16, GroupInt, ResidualPacked) are pre-dequantized.
                    let storage = &raw_arc.dtype.storage;
                    let host_f32_route = matches!(
                        storage,
                        Storage::Native | Storage::GroupInt(_) | Storage::ResidualPacked(_)
                    );
                    if host_f32_route {
                        let dtype = raw_arc.dtype.clone();
                        if let Ok(f32s) = dequant_to_f32(&raw_arc, &dtype) {
                            dq_cache
                                .lock()
                                .insert(name.clone(), std::sync::Arc::new(f32s));
                        }
                    }
                }
                Err(_) => { /* leave for on-demand fetch */ }
            }
        });
    }

    /// Clear prefetch and dequantization caches to release host RAM after loading completes.
    pub fn clear_prefetch_caches(&self) {
        self.prefetch_cache.lock().clear();
        self.dequant_cache.lock().clear();
    }

    /// Look up a host-dequantized f32 buffer produced by the prefetch worker.
    /// Returns `None` when the tensor was not pre-dequantized (either not prefetched, or a packed-resident format.
    fn prefetched_f32(&self, name: &str) -> Option<std::sync::Arc<Vec<f32>>> {
        self.dequant_cache.lock().get(name).cloned()
    }

    /// Fetch a raw tensor, consuming from the prefetch cache if present.
    /// On a miss, reads directly from the underlying provider without inserting
    /// into `prefetch_cache` so large on-demand tensors (e.g., MoE expert banks)
    /// are never hoarded in host RAM across all layers.
    fn cached_raw(&self, name: &str) -> Result<grim_tensor::provider::RawTensor> {
        if let Some(arc) = self.prefetch_cache.lock().remove(name) {
            return Ok(std::sync::Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone()));
        }
        self.tensors.get_packed(name)
    }

    /// Read-only access to the current TP config.
    pub fn tp_config(&self) -> TensorParallelConfig {
        self.tp_config
    }

    /// Fetch the rank-th shard of a tensor (delegates to the underlying
    /// provider's `get_packed_sharded`, which may do zero-copy byte-range reads for GGUF block-quant formats).
    pub fn get_sharded(&self, shape: impl Into<Shape>, leaf: &str, dim: usize) -> Result<Tensor> {
        let shape = shape.into();
        let name = self.full_name(leaf);
        if self.tp_config.world_size == 1 {
            if let Some(t) = self.materialize_mmap(leaf, shape.clone())? {
                return Ok(t);
            }
        }
        let raw = self.cached_raw_sharded(&name, dim)?;
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };
        materialize(raw, shape, dtype, provenance, &self.device)
    }

    /// Fetch the rank-th shard without enforcing an expected shape (used by
    /// callers that need to inspect the loaded shape first).
    pub fn get_unconstrained_sharded(&self, leaf: &str, dim: usize) -> Result<Tensor> {
        let name = self.full_name(leaf);
        let raw = self.cached_raw_sharded(&name, dim)?;
        let shape = Shape::new(raw.shape.clone());
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };
        materialize(raw, shape, dtype, provenance, &self.device)
    }

    /// Fetch a 2D tensor once and split it asymmetrically along `dim` (`0` = rows,
    /// `1` = cols) into `[0..split0]` on `dev0` and `[split0..total]` on `dev1`.
    /// Supports both native (F32/F16/BF16) and block-packed K-quants/Q8_0 when
    /// `split0` and `total - split0` are multiples of the quant block size.
    pub fn get_asymmetric_pair(
        &self,
        leaf: &str,
        dim: usize,
        split0: usize,
        dev0: &Device,
        dev1: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let name = self.full_name(leaf);
        let raw = self.tensors.get_packed(&name)?;
        if raw.shape.len() != 2 || dim > 1 {
            return Err(Error::Backend(format!(
                "get_asymmetric_pair({name}): expected 2D tensor and dim in 0..=1, got shape={:?} dim={dim}",
                raw.shape
            )));
        }
        let rows = raw.shape[0];
        let cols = raw.shape[1];
        let total = raw.shape[dim];
        if split0 == 0 || split0 >= total {
            return Err(Error::Backend(format!(
                "get_asymmetric_pair({name}): invalid split0={split0} for total={total}"
            )));
        }
        let split1 = total - split0;
        let row_bytes = raw.bytes.len() / rows;
        if row_bytes * rows != raw.bytes.len() {
            return Err(Error::Backend(format!(
                "get_asymmetric_pair({name}): byte len {} not divisible by rows={rows}",
                raw.bytes.len()
            )));
        }
        let (bytes0, bytes1, shape0, shape1) = if dim == 0 {
            let cut = split0 * row_bytes;
            (
                raw.bytes[..cut].to_vec(),
                raw.bytes[cut..].to_vec(),
                vec![split0, cols],
                vec![split1, cols],
            )
        } else {
            let b0_per_row = (row_bytes * split0) / cols;
            let b1_per_row = row_bytes - b0_per_row;
            if b0_per_row * cols != row_bytes * split0 {
                return Err(Error::Backend(format!(
                    "get_asymmetric_pair({name}): split0={split0} not aligned to block bytes (row_bytes={row_bytes}, cols={cols})"
                )));
            }
            let mut b0 = Vec::with_capacity(rows * b0_per_row);
            let mut b1 = Vec::with_capacity(rows * b1_per_row);
            for r in 0..rows {
                let row = &raw.bytes[r * row_bytes..(r + 1) * row_bytes];
                b0.extend_from_slice(&row[..b0_per_row]);
                b1.extend_from_slice(&row[b0_per_row..]);
            }
            (b0, b1, vec![rows, split0], vec![rows, split1])
        };
        let dtype = raw.dtype.clone();
        let prov = raw.provenance.clone();
        let raw0 = grim_tensor::provider::RawTensor {
            bytes: bytes0,
            shape: shape0.clone(),
            dtype: dtype.clone(),
            provenance: prov.clone(),
        };
        let raw1 = grim_tensor::provider::RawTensor {
            bytes: bytes1,
            shape: shape1.clone(),
            dtype: dtype.clone(),
            provenance: prov.clone(),
        };
        let t0 = materialize(raw0, Shape::new(shape0), dtype.clone(), prov.clone(), dev0)?;
        let t1 = materialize(raw1, Shape::new(shape1), dtype, prov, dev1)?;
        Ok((t0, t1))
    }

    /// Resolve a rank shard for a tensor, consulting the parallel-prefetch cache first.
    /// `prefetch_all` fetches the *full* tensor (zero-copy out of the mmap) and caches the packed bytes.
    fn cached_raw_sharded(
        &self,
        name: &str,
        dim: usize,
    ) -> Result<grim_tensor::provider::RawTensor> {
        let full = self
            .prefetch_cache
            .lock()
            .get(name)
            .map(|arc| (**arc).clone());
        if let Some(full_raw) = full {
            if full_raw.dtype.storage == grim_tensor::dtype::Storage::Native {
                return grim_tensor::provider::shard_raw_tensor(
                    full_raw,
                    dim,
                    self.tp_config.rank,
                    self.tp_config.world_size,
                );
            }
            // Quantized (block-packed) full tensor: the client-side byte layout
            // cannot be sliced safely; fall through to the provider override.
        }
        self.tensors
            .get_packed_sharded(name, dim, self.tp_config.rank, self.tp_config.world_size)
    }

    /// Push a path segment and return a new `WeightSource` whose prefix is
    /// `self.prefix + [name]`. Mirrors `candle::VarBuilder::pp`.
    pub fn pp(&self, name: &str) -> WeightSource<'a> {
        // An empty name means "no scope". Pushing it would add a component that
        // `full_name` joins with a '.', turning a root lookup into "..leaf",
        // which no provider can satisfy -- and a GGUF checkpoint keeps every
        // tensor at the root, so the root must be expressible.
        if name.is_empty() {
            return self.clone_prefix();
        }
        let mut next = self.clone_prefix();
        next.prefix.push(name.to_owned());
        next
    }

    /// Alias for `pp` to scope sub-modules.
    pub fn scoped(&self, name: &str) -> WeightSource<'a> {
        self.pp(name)
    }

    /// Returns whether a tensor with the given leaf name exists in this weight source.
    pub fn has_tensor(&self, leaf: &str) -> bool {
        let name = self.full_name(leaf);
        self.tensors.meta(&name).is_ok()
    }

    /// Shape metadata of a leaf under the current prefix, without reading its
    /// payload.
    ///
    /// Needed when the stored shape is not derivable from the config -- the
    /// Qwen3.8 PLE table is padded to 320_001_536 rows while the head ranges
    /// only need 320_001_446, so a config-derived shape can never match.
    pub fn meta(&self, leaf: &str) -> Option<grim_tensor::TensorMeta> {
        self.tensors.meta(&self.full_name(leaf)).ok()
    }

    /// Total packed bytes of every tensor under the current prefix.
    ///
    /// Used by multi-GPU loaders to size a layer group before choosing which
    /// device owns it: layer placement has to fit the destination's free VRAM,
    /// and counting bytes from the checkpoint metadata is cheaper (and safer)
    /// than loading the layer and discovering it did not fit.
    /// VRAM the prefix will occupy AFTER load, i.e. charging GSQ-RCO weights
    /// their resident W4A4OstQuant blob instead of the packed 2.25 bpw bytes,
    /// when convert-on-load will fire for them (`convert_gsq_rco`).
    ///
    /// The capacity-aware placement planner must budget THIS, not
    /// [`Self::prefix_bytes`]: convert-on-load swaps the resident bytes for the
    /// blob, so a packed-size budget under-reserves by ~1.8x on a GSQ-RCO
    /// checkpoint and the loader spills to managed memory mid-load.
    pub fn prefix_bytes_resident(&self, convert_gsq_rco: bool) -> u64 {
        let prefix = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}.", self.prefix.join("."))
        };
        self.tensors
            .tensor_names()
            .iter()
            .filter(|n| n.starts_with(&prefix))
            .filter_map(|n| self.tensors.meta(n).ok())
            .map(|m| {
                let elems: usize = m.shape.iter().product();
                let converts = convert_gsq_rco
                    && m.shape.len() == 2
                    && matches!(
                        m.dtype.storage,
                        grim_tensor::Storage::KQuant(KQuantScheme::GsqRco3p5)
                    )
                    && m.shape[1] % 128 == 0;
                if converts {
                    grim_quant::citycrow::resident_blob_bytes(elems)
                } else {
                    m.dtype.expected_bytes(elems) as u64
                }
            })
            .sum()
    }

    /// Calculate lane bytes budgeted for u4-lane decoding (e.g. WhiteCrow GEMV).
    /// For 2D linear weights in eligible K-quants (Q4K, Q5K, Q6K, Q3K, IQ3S, Q2K, IQ4NL, GsqRco3p5),
    /// the u4-lane format allocates `n*(k/2) + n*(k/128)*2 + n*(k/128) + 1MB` slack.
    pub fn prefix_bytes_u4_lanes(&self) -> u64 {
        let prefix = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}.", self.prefix.join("."))
        };
        self.tensors
            .tensor_names()
            .iter()
            .filter(|n| n.starts_with(&prefix))
            .filter_map(|n| self.tensors.meta(n).ok())
            .map(|m| {
                if m.shape.len() == 2 && m.shape[1] > 0 {
                    let (n, k) = (m.shape[0], m.shape[1]);
                    let is_eligible = match m.dtype.storage {
                        grim_tensor::Storage::KQuant(s) => matches!(
                            s,
                            grim_tensor::KQuantScheme::Q4K
                                | grim_tensor::KQuantScheme::Q5K
                                | grim_tensor::KQuantScheme::Q6K
                                | grim_tensor::KQuantScheme::Q3K
                                | grim_tensor::KQuantScheme::IQ3S
                                | grim_tensor::KQuantScheme::Q2K
                                | grim_tensor::KQuantScheme::IQ4NL
                                | grim_tensor::KQuantScheme::GsqRco3p5
                        ),
                        _ => false,
                    };
                    if is_eligible {
                        let lane_bytes =
                            n * (k / 2) + n * (k / 128) * 2 + n * (k / 128) + 1024 * 1024;
                        lane_bytes as u64
                    } else {
                        0
                    }
                } else {
                    0
                }
            })
            .sum()
    }

    pub fn prefix_bytes(&self) -> u64 {
        let prefix = if self.prefix.is_empty() {
            String::new()
        } else {
            format!("{}.", self.prefix.join("."))
        };
        self.tensors
            .tensor_names()
            .iter()
            .filter(|n| n.starts_with(&prefix))
            .filter_map(|n| self.tensors.meta(n).ok())
            .map(|m| {
                let elems: usize = m.shape.iter().product();
                m.dtype.expected_bytes(elems) as u64
            })
            .sum()
    }

    fn clone_prefix(&self) -> WeightSource<'a> {
        WeightSource {
            tensors: self.tensors,
            prefix: self.prefix.clone(),
            default_dtype: self.default_dtype.clone(),
            default_provenance: self.default_provenance.clone(),
            device: self.device.clone(),
            tp_config: self.tp_config,
            prefetch_cache: self.prefetch_cache.clone(),
            dequant_cache: self.dequant_cache.clone(),
        }
    }

    /// Access the underlying tensor provider.
    pub fn provider(&self) -> &'a dyn grim_tensor::TensorProvider {
        self.tensors
    }

    /// Returns the target device for this WeightSource (CPU or GPU).
    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// Fetch the raw packed bytes for a tensor BEFORE materialization.
    /// Used by loaders that slice a 3D expert bank into per-expert tensors so each expert.
    pub fn get_raw_packed(&self, leaf: &str) -> Result<grim_tensor::provider::RawTensor> {
        let name = self.full_name(leaf);
        self.cached_raw(&name)
    }

    /// Zero-copy load: upload a tensor straight from the provider's mmap,
    //  skipping the `read_region` owned-Vec copy (a full extra copy of the
    //  checkpoint in anonymous host DRAM at model scale). Returns `Ok(None)`
    //  when disabled (GRIM_ZERO_COPY_LOAD), unsupported by the provider, the
    //  format needs a reframe, or the device is not ROCm — the caller then
    //  falls back to the packed path.
    pub fn materialize_mmap(&self, leaf: &str, shape: Shape) -> Result<Option<Tensor>> {
        static ZC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ZC.get_or_init(|| {
            matches!(
                std::env::var("GRIM_ZERO_COPY_LOAD").as_deref(),
                Ok("1" | "true" | "on")
            )
        });
        if !enabled {
            return Ok(None);
        }
        let name = self.full_name(leaf);
        let Some(bytes) = self.tensors.mmap_slice(&name) else {
            return Ok(None);
        };
        let meta = self.tensors.meta(&name)?;
        #[cfg(feature = "rocm-mem")]
        if let Device::Rocm(ord) = self.device {
            let dev = grim_backend_rocm::RocmDevice::shared(ord);
            let storage = dev.upload_bytes_from_slice(bytes, &shape, meta.dtype.clone())?;
            return Ok(Some(Tensor::new(
                std::sync::Arc::from(storage),
                shape,
                meta.dtype,
                meta.provenance,
                self.device.clone(),
            )));
        }
        Ok(None)
    }

    /// Materialize an already-fetched `RawTensor` on this WeightSource's device (quantized formats stay packed/resident on GPU; native formats become f32 tensors).
    /// Crate-internal helper shared by module loaders.
    pub(crate) fn materialize_raw(
        &self,
        raw: grim_tensor::provider::RawTensor,
        shape: Shape,
    ) -> Result<Tensor> {
        self.materialize_raw_on_device(raw, shape, &self.device)
    }

    /// Materialize an already-fetched `RawTensor` onto an explicit target `device`
    /// (e.g. `Device::Rocm(0)` for hot experts, `Device::Rocm(1)` for inactive experts).
    pub fn materialize_raw_on_device(
        &self,
        raw: grim_tensor::provider::RawTensor,
        shape: Shape,
        device: &Device,
    ) -> Result<Tensor> {
        let dtype = raw.dtype.clone();
        let provenance = raw.provenance.clone();
        materialize(raw, shape, dtype, provenance, device)
    }

    /// Materialize a `RawTensor` addressed by a name that is already fully
    /// qualified, rather than resolved through this source's prefix.
    ///
    /// `full_name` always renders `prefix + "." + leaf`, so it cannot address a
    /// tensor whose own name contains dots (e.g. a GGUF `v.patch_embd.weight.1`)
    /// without appending a spurious separator. Loaders whose names come from the
    /// file's own tensor table use this to materialise verbatim.
    pub fn materialize_named(
        &self,
        raw: grim_tensor::provider::RawTensor,
        name: &str,
        shape: impl Into<Shape>,
    ) -> Result<Tensor> {
        self.materialize_raw(raw, shape.into())
            .map_err(|e| match e {
                grim_tensor::error::Error::Backend(msg) => {
                    grim_tensor::error::Error::Backend(format!("{name}: {msg}"))
                }
                other => other,
            })
    }

    /// Concrete provider type for load-path diagnostics (arm tracing).
    pub fn provider_type_name(&self) -> &'static str {
        std::any::type_name_of_val(self.tensors)
    }

    pub fn full_name(&self, leaf: &str) -> String {
        let mut s = self.prefix.join(".");
        if !s.is_empty() {
            s.push('.');
        }
        s.push_str(leaf);
        s
    }

    /// Materialize a tensor of the given `shape` and `leaf` name under the current prefix.
    /// Resolves dtype + provenance per-tensor: first from the checkpoint's per-tensor metadata, then falls back to.
    pub fn get(&self, shape: impl Into<Shape>, leaf: &str) -> Result<Tensor> {
        let shape = shape.into();
        let name = self.full_name(leaf);
        // Zero-copy mmap upload (world_size 1 only; sharded paths need the
        // provider's shard view). Falls through to the packed path when
        // disabled/unsupported.
        if self.tp_config.world_size == 1 {
            if let Some(t) = self.materialize_mmap(leaf, shape.clone())? {
                return Ok(t);
            }
        }
        let raw = self.cached_raw(&name)?;

        if raw.shape != shape.dims() {
            eprintln!(
                "[get-trace] ShapeMismatch at name={} expected={:?} got={:?}",
                name,
                shape.dims(),
                raw.shape
            );
            return Err(Error::ShapeMismatch {
                expected: shape.dims().to_vec(),
                got: raw.shape.clone(),
            });
        }
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };

        materialize(raw, shape, dtype, provenance, &self.device)
    }

    /// Materialize a tensor without enforcing an expected shape up-front.
    /// This contract enables callers to perform dynamic shape inspection and layout normalization (for instance, [`Embedding::load`].
    pub fn get_unconstrained(&self, leaf: &str) -> Result<Tensor> {
        let name = self.full_name(leaf);
        let raw = self.cached_raw(&name)?;
        let shape = Shape::new(raw.shape.clone());
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };

        materialize(raw, shape, dtype, provenance, &self.device)
    }

    /// Materialize a tensor as an F32 tensor on the target device, dequantizing on the host exactly once.
    /// This is the single-transfer alternative to loading a quantized weight with [`get`] (which keeps packed.
    pub fn get_f32(&self, shape: impl Into<Shape>, leaf: &str) -> Result<Tensor> {
        let shape = shape.into();
        let name = self.full_name(leaf);
        let raw = self.cached_raw(&name)?;
        if raw.shape != shape.dims() {
            return Err(Error::ShapeMismatch {
                expected: shape.dims().to_vec(),
                got: raw.shape.clone(),
            });
        }
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };
        // Dequantize to a host f32 buffer. Reuse the prefetch worker's result when
        // available (dequant already overlapped with disk I/O + other uploads); otherwise dequant here.
        let f32s: Vec<f32> = if let Some(cached) = self.prefetched_f32(&name) {
            (*cached).clone()
        } else {
            dequant_to_f32(&raw, &dtype)?
        };
        if self.device.is_cpu() {
            return Ok(cpu_tensor(f32s, shape));
        }
        // ROCm: use the stream-ordered (async, non-blocking) upload path so the per-tensor H2D copy queues on the stream pool and overlaps with the dequant + upload of the next tensor, instead of blocking the layer loop.
        // The pinned host buffer is retained and freed at the next device synchronize (model load.
        #[cfg(feature = "rocm-mem")]
        if let Device::Rocm(ordinal) = self.device {
            let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
            let storage = dev.upload_from_host_stream_ordered(&f32s, &shape, DType::F32)?;
            return Ok(Tensor::new(
                std::sync::Arc::from(storage),
                shape,
                DType::F32,
                provenance,
                self.device.clone(),
            ));
        }
        let dev = crate::modules::pick_device_for_storage_device(&self.device);
        let storage = dev.from_cpu(&f32s, &shape, DType::F32)?;
        Ok(Tensor::new(
            std::sync::Arc::from(storage),
            shape,
            DType::F32,
            provenance,
            self.device.clone(),
        ))
    }

    pub fn get_unconstrained_f32(&self, leaf: &str) -> Result<Tensor> {
        let name = self.full_name(leaf);
        let raw = self.cached_raw(&name)?;
        let shape = Shape::new(raw.shape.clone());
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };
        let f32s: Vec<f32> = if let Some(cached) = self.prefetched_f32(&name) {
            (*cached).clone()
        } else {
            dequant_to_f32(&raw, &dtype)?
        };
        if self.device.is_cpu() {
            return Ok(cpu_tensor(f32s, shape));
        }
        #[cfg(feature = "rocm-mem")]
        if let Device::Rocm(ordinal) = self.device {
            let dev = grim_backend_rocm::RocmDevice::shared(ordinal);
            let storage = dev.upload_from_host_stream_ordered(&f32s, &shape, DType::F32)?;
            return Ok(Tensor::new(
                std::sync::Arc::from(storage),
                shape,
                DType::F32,
                provenance,
                self.device.clone(),
            ));
        }
        let dev = crate::modules::pick_device_for_storage_device(&self.device);
        let storage = dev.from_cpu(&f32s, &shape, DType::F32)?;
        Ok(Tensor::new(
            std::sync::Arc::from(storage),
            shape,
            DType::F32,
            provenance,
            self.device.clone(),
        ))
    }

    /// Materialize a tensor for training. Quantized storage types (Q4_K, Q5_K, Q6_K, Q8_0, ...) are dequantized to
    /// native F32 in CPU memory so the optimization pass has full-precision weights to take gradients against.
    pub fn get_for_training(&self, shape: impl Into<Shape>, leaf: &str) -> Result<Tensor> {
        let shape = shape.into();
        let name = self.full_name(leaf);
        let raw = self.tensors.get_packed(&name)?;

        if raw.shape != shape.dims() {
            return Err(Error::ShapeMismatch {
                expected: shape.dims().to_vec(),
                got: raw.shape.clone(),
            });
        }
        let (dtype, provenance) = match self.tensors.meta(&name) {
            Ok(m) => (m.dtype, m.provenance),
            Err(_) => (self.default_dtype.clone(), self.default_provenance.clone()),
        };

        materialize(raw, shape, dtype, provenance, &self.device)
    }
}

// Materialization helpers — each arm is a self-contained branch so cfg(...)
// attributes on `use` statements don't create non-exhaustive match arms.

#[cfg(feature = "cuda-mem")]
fn materialize_cuda(
    f32s: Vec<f32>,
    shape: Shape,
    _dtype: DType,
    provenance: QuantProvenance,
    device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    let dev = CudaDevice::new(ordinal)?;
    // Storage is F32 bytes regardless of the GGUF-stored quantization tag: `f32s` was already dequantized in `materialize` above.
    // Pass F32 to `from_cpu` so the CUDA storage carries DType::F32, which downstream embedding/matmul kernels require.
    let storage = CoreTensorOps::from_cpu(&dev, &f32s, &shape, DType::F32)?;
    Ok(Tensor::new(
        Arc::from(storage),
        shape,
        DType::F32,
        provenance,
        device.clone(),
    ))
}

#[cfg(not(feature = "cuda-mem"))]
fn materialize_cuda(
    _f32s: Vec<f32>,
    _shape: Shape,
    _dtype: DType,
    _provenance: QuantProvenance,
    _device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    Err(Error::Unimplemented(format!(
        "CUDA materialization: enable 'cuda-mem' feature on grim-nn (ordinal={})",
        ordinal
    )))
}

#[cfg(feature = "rocm-mem")]
fn rocm_managed_weight_mode(ordinal: usize, bytes: usize) -> bool {
    match std::env::var("GRIM_ROCM_MANAGED_WEIGHTS").ok().as_deref() {
        Some("1") | Some("true") | Some("always") => true,
        Some("auto") => {
            let (free, total) = grim_backend_rocm::vram_info(ordinal);
            let budget = std::env::var("GRIM_ROCM_VRAM_BUDGET_BYTES")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or_else(|| total.saturating_mul(9) / 10);
            free < bytes as u64 || total.saturating_sub(free) > budget
        }
        _ => false,
    }
}

#[cfg(feature = "rocm-mem")]
fn materialize_rocm(
    f32s: Vec<f32>,
    shape: Shape,
    _dtype: DType,
    provenance: QuantProvenance,
    device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    let dev = RocmDevice::shared(ordinal);
    // Storage is F32 bytes (already dequantized in `materialize`).
    // Mirror CUDA: stamp the storage as DType::F32 so ROCm kernels that check input dtype (embedding,.
    let managed = rocm_managed_weight_mode(ordinal, f32s.len() * std::mem::size_of::<f32>());
    let storage = if managed {
        dev.from_cpu_managed(&f32s, &shape, DType::F32)?
    } else {
        CoreTensorOps::from_cpu(dev.as_ref(), &f32s, &shape, DType::F32)?
    };
    Ok(Tensor::new(
        Arc::from(storage),
        shape,
        DType::F32,
        provenance,
        device.clone(),
    ))
}

#[cfg(not(feature = "rocm-mem"))]
fn materialize_rocm(
    _f32s: Vec<f32>,
    _shape: Shape,
    _dtype: DType,
    _provenance: QuantProvenance,
    _device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    Err(Error::Unimplemented(format!(
        "ROCm materialization: enable 'rocm-mem' feature on grim-nn (ordinal={})",
        ordinal
    )))
}

#[cfg(feature = "metal-mem")]
fn materialize_metal(
    f32s: Vec<f32>,
    shape: Shape,
    _dtype: DType,
    provenance: QuantProvenance,
    device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    let dev = MetalDevice::try_new(ordinal)?;
    let storage = CoreTensorOps::from_cpu(&dev, &f32s, &shape, DType::F32)?;
    Ok(Tensor::new(
        Arc::from(storage),
        shape,
        DType::F32,
        provenance,
        device.clone(),
    ))
}

#[cfg(not(feature = "metal-mem"))]
fn materialize_metal(
    _f32s: Vec<f32>,
    _shape: Shape,
    _dtype: DType,
    _provenance: QuantProvenance,
    _device: &Device,
    ordinal: usize,
) -> Result<Tensor> {
    Err(Error::Unimplemented(format!(
        "Metal materialization: enable 'metal-mem' feature on grim-nn (ordinal={})",
        ordinal
    )))
}

#[cfg(feature = "vulkan-mem")]
fn materialize_vulkan(
    f32s: Vec<f32>,
    shape: Shape,
    _dtype: DType,
    provenance: QuantProvenance,
    device: &Device,
) -> Result<Tensor> {
    let dev = VulkanDevice::new();
    let storage = CoreTensorOps::from_cpu(&dev, &f32s, &shape, DType::F32)?;
    Ok(Tensor::new(
        Arc::from(storage),
        shape,
        DType::F32,
        provenance,
        device.clone(),
    ))
}

#[cfg(not(feature = "vulkan-mem"))]
fn materialize_vulkan(
    _f32s: Vec<f32>,
    _shape: Shape,
    _dtype: DType,
    _provenance: QuantProvenance,
    _device: &Device,
) -> Result<Tensor> {
    Err(Error::Unimplemented(
        "Vulkan materialization: enable 'vulkan-mem' feature on grim-nn".into(),
    ))
}

/// Whether a packed weight of this storage can be multiplied in place.
///
/// The answer is DERIVED from the `QuantFormat` mapping rather than a
/// hand-written list: every `KQuantScheme` has a canonical format AND a
/// matching device dispatch (`dtype.rs`'s round-trip test enforces the
/// pairing), while the legacy block formats (`Q4_0`/`Q4_1`, 18/20 B per 32
/// weights) have neither — `quantized_matmul` would miss its match arm and land
/// in the generic `self.matmul` on packed bytes, which is why
/// `TryFrom<&Storage> for QuantFormat` refuses them.
///
/// A storage with no mapping therefore has no packed path on ANY backend, so
/// keeping it packed only defers the failure to the first forward
/// (`Linear::forward: quantized storage Block(Q4_1) has no QuantFormat
/// mapping`) after a load that could have served it. Materialize it as f32
/// instead — the same policy `Embedding::load` applies through
/// `embedding_has_packed_gather`.
fn has_packed_matmul(storage: &Storage) -> bool {
    // W4A16 is resident-eligible by design (the MoE expert banks must stay
    // packed so quantized_matmul -> marlin reads real codes; dequantizing at
    // load turned the bank into f32 and broke every downstream consumer).
    // Prism PQ2_0 (GGUF tag 142) is served by the packed ROCm GEMV
    // `grim_dot4_pq2_0_q80_gemv` and must stay packed on-device; it has no
    // QuantFormat variant (it rides the GGUF dtype mapping directly), so
    // special-case it here to keep it out of the host-dequant fallthrough.
    matches!(
        storage,
        Storage::W4A16(_)
            | Storage::Block(grim_tensor::dtype::BlockDtype::Pq2_0)
            | Storage::KQuant(KQuantScheme::Q2_0)
            | Storage::FloatPack(FloatPackScheme::NvFp4)
            | Storage::FloatPack(FloatPackScheme::NutFp4)
    ) || grim_tensor::QuantFormat::try_from(storage).is_ok()
}

fn materialize(
    raw: RawTensor,
    shape: Shape,
    dtype: DType,
    provenance: QuantProvenance,
    device: &Device,
) -> Result<Tensor> {
    // ROCm-only fast path for GPTQ/EfficientQAT `GroupInt` weights.
    // Keeps the packed four-segment blob resident on-device so the engine's `Linear::forward` -> `quantized_matmul` reads it.
    #[cfg(feature = "rocm-mem")]
    if let Device::Rocm(ordinal) = device {
        if let Storage::GroupInt(cfg) = &dtype.storage {
            if matches!(cfg.bits, 2 | 4 | 8) {
                let dev = grim_backend_rocm::RocmDevice::shared(*ordinal);
                let mut storage = dev.from_cpu_bytes(&raw.bytes, &shape, dtype.clone())?;
                storage.set_provenance(provenance.clone());
                return Ok(Tensor::new(
                    std::sync::Arc::from(storage),
                    shape,
                    dtype,
                    provenance,
                    device.clone(),
                ));
            }
        }
    }

    if dtype.is_quantized()
        && !matches!(dtype.storage, Storage::ResidualPacked(_))
        && !matches!(dtype.storage, Storage::GroupInt(_))
        && has_packed_matmul(&dtype.storage)
    {
        #[cfg(feature = "rocm-mem")]
        if let Device::Rocm(ordinal) = device {
            // Priority 2 diagnostic (opt-in): set GRIM_ROCM_FASTPATH_TRACE to confirm which path each quantized tensor takes on ROCm.
            // Left in as a debug aid - silent otherwise so it never spams large MoE.
            if std::env::var_os("GRIM_ROCM_FASTPATH_TRACE").is_some() {
                eprintln!(
                    "[grim][fastpath] ROCm on-device packed residency for {:?} ({} elems) on ordinal {ordinal}",
                    dtype.storage,
                    raw.shape.iter().product::<usize>()
                );
            }
            let dev = RocmDevice::shared(*ordinal);
            let mut storage = dev.from_cpu_bytes(&raw.bytes, &shape, dtype.clone())?;
            storage.set_provenance(provenance.clone());
            return Ok(Tensor::new(
                Arc::from(storage),
                shape,
                dtype,
                provenance,
                device.clone(),
            ));
        }

        // CUDA: keep KQuant / FloatPack / Block storage resident on-device (raw packed bytes) instead of dequantizing to F32 at load time.
        // This mirrors ROCm's Q8_0 residency and enables the CUDA fused `quantized_matmul_backward_dx` path in `grim-autograd::matmul_backward`.
        #[cfg(feature = "cuda-mem")]
        if let Device::Cuda(ordinal) = device {
            let dev = CudaDevice::new(*ordinal)?;
            let storage = dev.from_cpu_bytes(&raw.bytes, &shape, dtype.clone())?;
            return Ok(Tensor::new(
                Arc::from(storage),
                shape,
                dtype,
                provenance,
                device.clone(),
            ));
        }

        #[cfg(not(any(feature = "rocm-mem", feature = "cuda-mem")))]
        {
            let _ = (&raw, &shape, &dtype);
        }

        // CPU: keep quantized (KQuant / FloatPack / Block) bytes resident in system memory rather than decompressing to F32 at load time.
        // The CPU `quantized_matmul` path dequantizes on-the-fly, so a 12B MXFP4 model stays ~6GB in RAM.
        if let Device::Cpu = device {
            let dev = CpuDevice::new();
            let storage = dev.from_cpu_bytes(&raw.bytes, &shape, dtype.clone())?;
            return Ok(Tensor::new(
                Arc::from(storage),
                shape,
                dtype,
                provenance,
                device.clone(),
            ));
        }
    }

    if device.is_cpu() {
        let f32s = dequant_to_f32(&raw, &dtype)?;
        return Ok(cpu_tensor(f32s, shape));
    }

    let f32s = {
        // Priority 2 diagnostic (opt-in): this is the host-side scalar dequant fallthrough.
        // If GRIM_ROCM_FASTPATH_TRACE is set and this fires for an MXFP4/FloatPack tensor, the ROCm fast path.
        if std::env::var_os("GRIM_ROCM_FASTPATH_TRACE").is_some() {
            eprintln!(
                "[grim][fastpath] host dequant fallthrough for {:?} ({} elems)",
                dtype.storage,
                raw.shape.iter().product::<usize>()
            );
        }
        dequant_to_f32(&raw, &dtype)?
    };
    match device {
        Device::Cpu => Err(Error::Backend(
            "Device::Cpu reached after is_cpu early-return — unreachable".into(),
        )),
        Device::Cuda(ordinal) => materialize_cuda(f32s, shape, dtype, provenance, device, *ordinal),
        Device::Rocm(ordinal) => materialize_rocm(f32s, shape, dtype, provenance, device, *ordinal),
        Device::Vulkan => materialize_vulkan(f32s, shape, dtype, provenance, device),
        Device::Metal(ordinal) => {
            materialize_metal(f32s, shape, dtype, provenance, device, *ordinal)
        }
    }
}

/// Materialize any supported storage format to a flat `Vec<f32>` of `raw.shape` length.
/// This is the single dequant dispatch shared by the inference `get()` path (and mirrors the.
fn dequant_to_f32(raw: &RawTensor, dtype: &DType) -> Result<Vec<f32>> {
    let n = raw.shape.iter().product::<usize>();
    match &dtype.storage {
        Storage::Native => match dtype.arith {
            grim_tensor::ArithType::F32 => bytes_to_f32(&raw.bytes, n),
            grim_tensor::ArithType::BF16 => {
                Ok(raw.bytes.chunks_exact(2).map(bf16_to_f32).collect())
            }
            grim_tensor::ArithType::F16 => {
                Ok(raw.bytes.chunks_exact(2).map(f16_to_f32_le).collect())
            }
            other => Err(Error::Unimplemented(format!(
                "WeightSource native materialization for arith {other:?} not supported"
            ))),
        },
        Storage::KQuant(scheme) => match scheme {
            KQuantScheme::Q2K => dequant_q2k(&raw.bytes, n),
            KQuantScheme::Q3K => dequant_q3k(&raw.bytes, n),
            KQuantScheme::Q4K => dequant_q4k(&raw.bytes, n),
            KQuantScheme::Q5K => dequant_q5k(&raw.bytes, n),
            KQuantScheme::Q6K => dequant_q6k(&raw.bytes, n),
            KQuantScheme::Q80 => dequant_q80(&raw.bytes, n),
            KQuantScheme::IQ4NL => dequant_iq4nl(&raw.bytes, n),
            KQuantScheme::IQ4XS => dequant_iq4xs(&raw.bytes, n),
            KQuantScheme::IQ3XXS => dequant_iq3xxs(&raw.bytes, n),
            KQuantScheme::IQ3S => dequant_iq3s(&raw.bytes, n),
            KQuantScheme::IQ2XXS => dequant_iq2xxs(&raw.bytes, n),
            KQuantScheme::IQ2XS => dequant_iq2xs(&raw.bytes, n),
            KQuantScheme::IQ2S => dequant_iq2s(&raw.bytes, n),
            KQuantScheme::IQ1S => dequant_iq1s(&raw.bytes, n),
            KQuantScheme::IQ1M => dequant_iq1_m(&raw.bytes, n),
            KQuantScheme::Q2_0 => dequant_q2_0(&raw.bytes, n),
            KQuantScheme::GsqRco3p5 => dequant_gsq_rco_3p5(&raw.bytes, n),
        },
        Storage::FloatPack(fp) => match fp {
            FloatPackScheme::Fp4 => dequant_fp4(&raw.bytes, n),
            FloatPackScheme::Nf4 => dequant_nf4(&raw.bytes, n),
            FloatPackScheme::Fp8 => dequant_fp8(&raw.bytes, n),
            // Blocked WhiteRaven layout: unblock with (n, k) geometry first
            // (dequant_fp8 would misread codes as a scale header). This is the
            // arm that makes blocked-WhiteRaven *loadable*.
            FloatPackScheme::Fp8Blocked16 => {
                if raw.shape.len() < 2 {
                    return Err(Error::Unimplemented(format!(
                        "Fp8Blocked16 materialization needs [n, k] shape, got {:?}",
                        raw.shape
                    )));
                }
                let (nn, kk) = (raw.shape[0], raw.shape[1]);
                grim_quant::dequant_fp8_blocked16(&raw.bytes, nn, kk)
            }
            // This is the arm that makes TreePie *loadable*: a checkpoint can
            // declare the scheme and the weights decode, rather than the format
            // existing only as a kernel plus a direct-call test.
            FloatPackScheme::TreePie => {
                Ok(grim_quant::tree_pie::dequant_tree_pie_bytes(&raw.bytes, n))
            }
            FloatPackScheme::MxFp4 => dequant_mxfp4(&raw.bytes, n),
            FloatPackScheme::MxFp8 => dequant_mxfp8(&raw.bytes, n),
            FloatPackScheme::NvFp4 => dequant_nvfp4(&raw.bytes, n),
            FloatPackScheme::NutFp4 => dequant_nutcracker(&raw.bytes, n),
        },
        Storage::Block(block_type) => match block_type {
            BlockDtype::Fp4 => dequant_fp4(&raw.bytes, n),
            BlockDtype::Nf4 => dequant_nf4(&raw.bytes, n),
            BlockDtype::Fp8 => dequant_fp8(&raw.bytes, n),
            BlockDtype::Fp4Block16 => dequant_fp4_block16(&raw.bytes, n),
            BlockDtype::Fp8Block16 => dequant_fp8_block16(&raw.bytes, n),
            BlockDtype::Fp8Block128 => grim_quant::dequant_fp8_block128(&raw.bytes),
            // Legacy GGUF Q4_0 (18 B blocks, w = (q - 8) * scale).
            BlockDtype::Q4_0 => grim_quant::dequant_q4_0(&raw.bytes, n),
            BlockDtype::Q4_1 => grim_quant::dequant_q4_1(&raw.bytes, n),
            // GreyRaven-HW tiled: hardware order + sidx words decode to the
            // coupled-pruned dense model. Row/col counts from the tensor shape.
            BlockDtype::Fp8Sparse24Hw => {
                if raw.shape.len() < 2 {
                    return Err(Error::Unimplemented(format!(
                        "Fp8Sparse24Hw materialization needs [n, k] shape, got {:?}",
                        raw.shape
                    )));
                }
                let (nn, kk) = (raw.shape[0], raw.shape[1]);
                grim_quant::grey_raven::dequant_grey_raven_hw(&raw.bytes, nn, kk)
                    .map_err(|e| Error::Unimplemented(e.to_string()))
            }
            // ForestRaven: per-row absmax INT8 in the framed blob. Row count
            // from the tensor shape -- a flat element count cannot recover it.
            BlockDtype::Int8PerChannel => {
                let (nn, kk) = match raw.shape.as_slice() {
                    [] => (1, 1),
                    [k] => (1, *k),
                    [rest @ .., k] => (rest.iter().product(), *k),
                };
                grim_quant::dequant_forest(&raw.bytes, nn, kk)
                    .map_err(|e| Error::Unimplemented(e.to_string()))
            }
            // GreyRaven 2:4: decode compacted survivors plus packed metadata
            // back to the pruned dense model. The file loads as F32 weights;
            // the production SWMMAC kernel is still the probe, so GPU dispatch
            // refuses while host decode serves.
            BlockDtype::Fp8Sparse24 => grim_quant::grey_raven::dequant_grey_raven(&raw.bytes, n)
                .map_err(|e| Error::Unimplemented(e.to_string())),
            // Prism PQ2_0: flat 128-weight blocks decode with the flat count.
            BlockDtype::Pq2_0 => grim_quant::dequant_pq2_0(&raw.bytes, n)
                .map_err(|e| Error::Unimplemented(e.to_string())),
        },
        Storage::ResidualPacked(_) => Err(Error::Unimplemented(
            "dequant_to_f32: ResidualPacked not yet supported".into(),
        )),
        Storage::GroupInt(cfg) => {
            // Unpack the four parallel arrays from raw.bytes
            let mut cursor = 0;
            let read_segment = |bytes: &[u8], cursor: &mut usize| -> Result<Vec<u8>> {
                let header_end = cursor
                    .checked_add(8)
                    .ok_or_else(|| Error::Backend("GPTQ packed header offset overflow".into()))?;
                if header_end > bytes.len() {
                    return Err(Error::Backend("Truncated GPTQ packed header".into()));
                }
                let len =
                    u64::from_le_bytes(bytes[*cursor..header_end].try_into().unwrap()) as usize;
                *cursor = header_end;
                let seg_end = cursor
                    .checked_add(len)
                    .ok_or_else(|| Error::Backend("GPTQ packed segment length overflow".into()))?;
                if seg_end > bytes.len() {
                    return Err(Error::Backend(format!(
                        "Truncated GPTQ packed segment (expected {len} bytes)"
                    )));
                }
                let segment = bytes[*cursor..*cursor + len].to_vec();
                *cursor += len;
                Ok(segment)
            };

            let qweight = read_segment(&raw.bytes, &mut cursor)?;
            let qzeros = read_segment(&raw.bytes, &mut cursor)?;
            let scales = read_segment(&raw.bytes, &mut cursor)?;
            let g_idx = read_segment(&raw.bytes, &mut cursor)?;

            let g_idx_opt = if g_idx.is_empty() {
                None
            } else {
                Some(&g_idx[..])
            };

            grim_quant::dequant_gptq_group_int(
                &qweight,
                &qzeros,
                &scales,
                g_idx_opt,
                &raw.shape,
                cfg.bits as u32,
                cfg.group_size,
            )
        }
        Storage::W4A4OstQuant(cfg) => {
            let mut cursor = 0;
            let read_segment = |bytes: &[u8], cursor: &mut usize| -> Result<Vec<u8>> {
                let header_end = cursor
                    .checked_add(8)
                    .ok_or_else(|| Error::Backend("OSTQuant packed header offset overflow".into()))?;
                if header_end > bytes.len() {
                    return Err(Error::Backend("Truncated OSTQuant packed header".into()));
                }
                let len =
                    u64::from_le_bytes(bytes[*cursor..header_end].try_into().unwrap()) as usize;
                *cursor = header_end;
                let seg_end = cursor
                    .checked_add(len)
                    .ok_or_else(|| Error::Backend("OSTQuant packed segment length overflow".into()))?;
                if seg_end > bytes.len() {
                    return Err(Error::Backend(format!(
                        "Truncated OSTQuant packed segment (expected {len} bytes)"
                    )));
                }
                let segment = bytes[*cursor..*cursor + len].to_vec();
                *cursor += len;
                Ok(segment)
            };

            let qweight = read_segment(&raw.bytes, &mut cursor)?;
            let scales = read_segment(&raw.bytes, &mut cursor)?;
            let zeros = read_segment(&raw.bytes, &mut cursor)?;

            grim_quant::dequant_ostquant_w4a4(&qweight, &scales, &zeros, &raw.shape, cfg.group_size)
        }
        Storage::W4A16(cfg) => {
            // Layout contract (matches the marlin W4A16 GEMM + the MoE gate
            // fixture w4a16_quantize_rowmajor): [u32 codes LE][f32 scales LE]
            // where codes = n*k/2 bytes (2 nibbles/byte, LOW nibble = even
            // element), scale per (row, group) f32, w = (code - 8) * scale.
            // Shape must be [rows, k] so the row/group indexing is derivable.
            let dims = &raw.shape;
            if dims.len() != 2 {
                return Err(Error::Backend(format!(
                    "dequant_to_f32: W4A16 needs [rows, k] shape, got {dims:?}"
                )));
            }
            let (rows, k) = (dims[0], dims[1]);
            let gs = cfg.group_size.max(1);
            let words_per_row = k / 8;
            let groups_per_row = k.div_ceil(gs);
            let codes_len = rows * words_per_row * 4;
            let scales_len = rows * groups_per_row * 4;
            if raw.bytes.len() < codes_len + scales_len {
                return Err(Error::Backend(format!(
                    "dequant_to_f32: W4A16 blob {} B smaller than codes+scales \
                     ({codes_len} + {scales_len})",
                    raw.bytes.len()
                )));
            }
            let mut out = vec![0.0f32; rows * k];
            for row in 0..rows {
                for g in 0..groups_per_row {
                    let sc_off = codes_len + (row * groups_per_row + g) * 4;
                    let scale = f32::from_le_bytes(
                        raw.bytes[sc_off..sc_off + 4].try_into().unwrap(),
                    );
                    let lo = g * gs;
                    let hi = (lo + gs).min(k);
                    for c in lo..hi {
                        let word =
                            u32::from_le_bytes(raw.bytes[row * words_per_row * 4 + (c / 8) * 4
                                ..row * words_per_row * 4 + (c / 8) * 4 + 4]
                                .try_into()
                                .unwrap());
                        let nib = (word >> ((c % 8) * 4)) & 0x0F;
                        out[row * k + c] = ((nib as i32) - 8) as f32 * scale;
                    }
                }
            }
            Ok(out)
        }
        Storage::CompressedTensorsW8A8Int8 | Storage::CompressedTensorsW8A8Fp8 => {
            // These W8A8 formats are resident-capable on ROCm/CUDA and reach the
            // fused dequant GEMM; host dequant isn't wired for them on the CPU fallback.
            Err(Error::Unimplemented(format!(
                "dequant_to_f32: storage {:?} requires resident GPU dequant path",
                dtype.storage
            )))
        }
        _ => Err(Error::Unimplemented(format!(
            "dequant_to_f32: storage {:?} has no host dequant path",
            dtype.storage
        ))),
    }
}

fn bytes_to_f32(bytes: &[u8], n: usize) -> Result<Vec<f32>> {
    if bytes.len() != n * std::mem::size_of::<f32>() {
        return Err(Error::Backend(format!(
            "byte buffer length {} does not match f32 count {n}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        out.push(v);
    }
    Ok(out)
}

/// Convert a little-endian BF16 (brain float 16) byte pair to F32.
pub(crate) fn bf16_to_f32(bytes: &[u8]) -> f32 {
    let bits = u32::from(bytes[0]) | (u32::from(bytes[1]) << 8);
    f32::from_bits(bits << 16)
}

/// Convert a little-endian F16 (IEEE half) byte pair to F32.
pub(crate) fn f16_to_f32_le(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    if exp == 0 {
        // Subnormal or zero. An f16 subnormal encodes `mant * 2^-24`,
        // but `f32::from_bits((sign<<31)|(mant<<13))` instead yields `mant * 2^-136` (≈2^112 too small).
        let value = (mant as f32) * 2f32.powi(-24);
        if sign != 0 { -value } else { value }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyProvider {
        raw: RawTensor,
        dtype: DType,
    }

    impl grim_tensor::TensorProvider for DummyProvider {
        fn get(&self, _name: &str) -> Result<RawTensor> {
            Ok(self.raw.clone())
        }
        fn get_packed(&self, _name: &str) -> Result<RawTensor> {
            Ok(self.raw.clone())
        }
        fn meta(&self, _name: &str) -> Result<grim_tensor::TensorMeta> {
            Ok(grim_tensor::TensorMeta {
                dtype: self.dtype.clone(),
                provenance: QuantProvenance::GrimNative,
                shape: self.raw.shape.clone(),
                fusion_mask: 0,
            })
        }
        fn tensor_names(&self) -> Vec<String> {
            vec!["weight".to_string()]
        }
    }

    #[test]
    fn test_quantized_weight_cpu_dequantizes() {
        let q8_dtype = DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        };
        let dummy = DummyProvider {
            raw: RawTensor {
                bytes: vec![0u8; 64],
                shape: vec![2, 16],
                dtype: q8_dtype.clone(),
                provenance: QuantProvenance::GrimNative,
            },
            dtype: q8_dtype,
        };
        let ws = WeightSource::root(&dummy, Device::Cpu);
        let tensor = ws.get(Shape::new(vec![2, 16]), "weight").unwrap();
        assert_eq!(tensor.device(), &Device::Cpu);
    }

    #[test]
    fn test_weight_source_pp_path_concatenation() {
        let dummy = DummyProvider {
            raw: RawTensor {
                bytes: vec![0u8; 16],
                shape: vec![4],
                dtype: DType::F32,
                provenance: QuantProvenance::GrimNative,
            },
            dtype: DType::F32,
        };
        let ws = WeightSource::root(&dummy, Device::Cpu);
        let scoped = ws.pp("model").pp("layers.0");
        assert_eq!(scoped.full_name("weight"), "model.layers.0.weight");
    }

    #[test]
    fn prefetch_all_populates_cache_and_get_hits_it() {
        let q8 = DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        };
        let sentinel = vec![0xABu8; 64];
        let dummy = DummyProvider {
            raw: RawTensor {
                bytes: sentinel.clone(),
                shape: vec![2, 16],
                dtype: q8.clone(),
                provenance: QuantProvenance::GrimNative,
            },
            dtype: q8,
        };
        let ws = WeightSource::root(&dummy, Device::Cpu);
        // Before prefetch the cache is empty; get_raw_packed should still work
        // (on-demand path) and populate the cache.
        let before = ws.get_raw_packed("weight").unwrap();
        assert_eq!(before.bytes, sentinel);

        // Explicit parallel prefetch must also populate the cache.
        ws.prefetch_all();

        // A scoped (prefixed) source shares the cache Arc; its get must hit
        // the same cached entry keyed by full name.
        let scoped = ws.pp("model").pp("layers.0");
        let after = scoped.get_raw_packed("weight").unwrap();
        assert_eq!(after.bytes, sentinel);
    }

    // ===== audit probe: does prefetch actually populate + hit through a
    // RemappingTensorProvider with an hf->gguf name map (the Mellum2 path)? =====
    use std::collections::HashMap as HMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingNamedProvider {
        map: HMap<String, RawTensor>,
        fetches: AtomicUsize,
    }

    impl grim_tensor::TensorProvider for CountingNamedProvider {
        fn get(&self, name: &str) -> Result<RawTensor> {
            self.fetches.fetch_add(1, Ordering::SeqCst);
            Ok(self.map.get(name).expect("tensor present").clone())
        }
        fn get_packed(&self, name: &str) -> Result<RawTensor> {
            self.fetches.fetch_add(1, Ordering::SeqCst);
            Ok(self.map.get(name).expect("tensor present").clone())
        }
        fn meta(&self, _name: &str) -> Result<grim_tensor::TensorMeta> {
            Ok(grim_tensor::TensorMeta {
                dtype: DType::F32,
                provenance: QuantProvenance::GrimNative,
                shape: vec![2, 16],
                fusion_mask: 0,
            })
        }
        fn tensor_names(&self) -> Vec<String> {
            self.map.keys().cloned().collect()
        }
    }

    #[test]
    fn audit_prefetch_hits_through_hf_to_gguf_remap() {
        // PRODUCTION scenario for Lfm2/Mellum2: the checkpoint is GGUF-named (blk.*) and the loader requests GGUF
        // names; `remap_hf_to_gguf` only has HF keys, so it is the identity on GGUF names.
        let mut map = HMap::new();
        let gguf_name = "blk.0.attn_norm.weight".to_string();
        map.insert(
            gguf_name.clone(),
            RawTensor {
                bytes: vec![0x7u8; 64],
                shape: vec![2, 16],
                dtype: DType::F32,
                provenance: QuantProvenance::GrimNative,
            },
        );
        let inner = CountingNamedProvider {
            map,
            fetches: AtomicUsize::new(0),
        };

        // Real engine remap: hf->gguf. Identity on GGUF names (no HF key matches).
        let remapped =
            grim_format::tprov::RemappingTensorProvider::new(&inner, |n: &str| -> String {
                if n == "model.layers.0.attn_norm.weight" {
                    "blk.0.attn_norm.weight".to_string()
                } else {
                    n.to_string()
                }
            });

        let ws = WeightSource::root(&remapped, Device::Cpu);
        ws.prefetch_all();

        // Loader requests the GGUF (blk.*) name.
        let scoped = ws.pp("blk").pp("0");
        let got = scoped.get_raw_packed("attn_norm.weight").unwrap();
        assert_eq!(got.bytes, vec![0x7u8; 64], "prefetch fetched wrong tensor");

        // The cache must have served the get WITHOUT a second provider fetch:
        // 1 tensor fetched exactly once during prefetch, 0 extra on get.
        let total = inner.fetches.load(Ordering::SeqCst);
        assert_eq!(
            total, 1,
            "cache did NOT absorb the get() fetch (fetches={total}); prefetch is ineffective",
        );
    }

    // ===== audit probe 2: does prefetch_all actually parallelize per-tensor
    // CPU work (the MXFP4 reframe dominates the read phase)? =====
    struct BusyNamedProvider {
        names: Vec<String>,
        work_us: u64,
    }
    impl grim_tensor::TensorProvider for BusyNamedProvider {
        fn get(&self, _n: &str) -> Result<RawTensor> {
            spin(self.work_us);
            Ok(raw(vec![0u8; 64], vec![2, 16], DType::F32))
        }
        fn get_packed(&self, _n: &str) -> Result<RawTensor> {
            spin(self.work_us);
            Ok(raw(vec![0u8; 64], vec![2, 16], DType::F32))
        }
        fn meta(&self, _n: &str) -> Result<grim_tensor::TensorMeta> {
            Ok(grim_tensor::TensorMeta {
                dtype: DType::F32,
                provenance: QuantProvenance::GrimNative,
                shape: vec![2, 16],
                fusion_mask: 0,
            })
        }
        fn tensor_names(&self) -> Vec<String> {
            self.names.clone()
        }
    }
    fn spin(us: u64) {
        let end = std::time::Instant::now() + std::time::Duration::from_micros(us);
        let mut x: u64 = 0;
        while std::time::Instant::now() < end {
            x = x.wrapping_add(x ^ 0x9E3779B97F4A7C15);
        }
        std::hint::black_box(x);
    }

    #[test]
    fn audit_prefetch_parallelism_speedup() {
        let n_tensors = 256u64;
        let per_tensor_us = 400u64; // simulate an MXFP4 reframe cost
        let names: Vec<String> = (0..n_tensors).map(|i| format!("blk.{i}.weight")).collect();
        let busy = BusyNamedProvider {
            names,
            work_us: per_tensor_us,
        };
        let ws = WeightSource::root(&busy, Device::Cpu);

        // Serial baseline: fetch every tensor one-by-one on the main thread.
        let t0 = std::time::Instant::now();
        for i in 0..n_tensors {
            let _ = ws.get_raw_packed(&format!("blk.{i}.weight")).unwrap();
        }
        let serial = t0.elapsed();

        // Prefetch: parallel fan-out.
        let t1 = std::time::Instant::now();
        ws.prefetch_all();
        // Then read from cache (mirrors the layer loop hitting the cache).
        for i in 0..n_tensors {
            let _ = ws.get_raw_packed(&format!("blk.{i}.weight")).unwrap();
        }
        let parallel = t1.elapsed();

        eprintln!(
            "[audit] serial={:.1?} prefetch+cache={:.1?} (n={n_tensors}, {per_tensor_us}us/tensor)",
            serial, parallel
        );
        // Prefetch + cache-read must be meaningfully faster than fully serial.
        assert!(
            parallel < serial,
            "prefetch did not beat serial read ({parallel:?} >= {serial:?})"
        );
    }

    // ===== golden dequant_to_f32 tests (see header below) =====

    fn close(got: f32, want: f32, ctx: &str) {
        let abs = (got - want).abs();
        let denom = want.abs().max(1e-7);
        assert!(got.is_finite(), "{ctx}: non-finite {got:?} (want {want:?})");
        assert!(
            abs == 0.0 || (abs / denom) < 1e-5,
            "{ctx}: got {got:?} want {want:?} (abs={abs})"
        );
    }

    fn raw(bytes: Vec<u8>, shape: Vec<usize>, dtype: DType) -> RawTensor {
        RawTensor {
            bytes,
            shape,
            dtype,
            provenance: QuantProvenance::GrimNative,
        }
    }

    #[test]
    fn dequant_to_f32_q80_routes_and_applies_f16_scale() {
        let dtype = DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        };
        let mut bytes = vec![0u8; 34];
        bytes[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        let codes: [i8; 32] = [
            1, -1, 127, -128, 64, -64, 0, 5, 10, -10, 50, -50, 25, -25, 100, -100, 3, -3, 7, 7, 9,
            9, 12, -12, 33, -33, 11, -11, 2, 4, 8, 16,
        ];
        for (i, &c) in codes.iter().enumerate() {
            bytes[2 + i] = c as u8;
        }
        let r = raw(bytes, vec![32], dtype.clone());
        let out = dequant_to_f32(&r, &dtype).unwrap();
        assert_eq!(out.len(), 32);
        for (i, &c) in codes.iter().enumerate() {
            close(out[i], (c as f32) * 2.0, &format!("q80[{i}]"));
        }
    }

    #[test]
    fn dequant_to_f32_bf16_native_shifts_left_16() {
        let dtype = DType {
            arith: grim_tensor::ArithType::BF16,
            storage: Storage::Native,
        };
        let bytes: Vec<u8> = vec![0x80, 0x3F, 0x00, 0xC0, 0x49, 0x40];
        let r = raw(bytes, vec![3], dtype.clone());
        let out = dequant_to_f32(&r, &dtype).unwrap();
        assert_eq!(out.len(), 3);
        close(out[0], 1.0, "bf16 1.0");
        close(out[1], -2.0, "bf16 -2.0");
        close(out[2], 3.140625, "bf16 ~pi");
    }

    #[test]
    fn dequant_to_f32_f16_native_normalized_and_subnormal() {
        let dtype = DType {
            arith: grim_tensor::ArithType::F16,
            storage: Storage::Native,
        };
        let bytes: Vec<u8> = vec![0x00, 0x3C, 0x00, 0x40, 0x48, 0x42, 0x00, 0x02, 0x00, 0xC0];
        let r = raw(bytes, vec![5], dtype.clone());
        let out = dequant_to_f32(&r, &dtype).unwrap();
        assert_eq!(out.len(), 5);
        close(out[0], 1.0, "f16 1.0");
        close(out[1], 2.0, "f16 2.0");
        close(out[2], 3.140625, "f16 ~pi");
        close(out[3], (512.0f32) * 2f32.powi(-24), "f16 subnormal 0x0200");
        close(out[4], -2.0, "f16 -2.0");
    }

    #[test]
    fn bytes_to_f32_rejects_wrong_length() {
        let dtype = DType::F32;
        let r = raw(vec![0u8, 1, 2], vec![1], dtype.clone());
        assert!(
            dequant_to_f32(&r, &dtype).is_err(),
            "non-f32-multiple must error"
        );
        let r2 = raw(vec![0u8, 0, 0x40, 0x40], vec![1], dtype.clone());
        let out = dequant_to_f32(&r2, &dtype).unwrap();
        assert_eq!(out.len(), 1);
        close(out[0], 3.0, "f32 native 3.0");
    }

    #[test]
    fn dequant_to_f32_group_int_unpacks_length_prefixed_segments() {
        use grim_tensor::dtype::{GpuIntConfig, GroupQuantScheme};
        let dtype = DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::GroupInt(GpuIntConfig {
                bits: 4,
                group_size: 8,
                scheme: GroupQuantScheme::Asymmetric,
                desc_act: false,
            }),
        };
        let mut qw: u32 = 0;
        for i in 0..8u32 {
            qw |= (i & 0xF) << (i * 4);
        }
        let qweight = qw.to_le_bytes().to_vec();
        let mut qz: u32 = 0;
        for col in 0..8u32 {
            qz |= 7u32 << (col * 4);
        }
        let qzeros = qz.to_le_bytes().to_vec();
        let scales = 0.5f32.to_le_bytes().to_vec();
        let g_idx: Vec<u8> = Vec::new();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(qweight.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&qweight);
        bytes.extend_from_slice(&(qzeros.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&qzeros);
        bytes.extend_from_slice(&(scales.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&scales);
        bytes.extend_from_slice(&(g_idx.len() as u64).to_le_bytes());
        let r = raw(bytes, vec![8, 1], dtype.clone());
        let out = dequant_to_f32(&r, &dtype).expect("group-int dequant");
        assert_eq!(out.len(), 8);
        for (i, &v) in out.iter().enumerate() {
            close(v, (i as f32 - 8.0) * 0.5, &format!("groupint[{i}]"));
        }
    }

    #[test]
    fn prefetch_all_skips_offloaded_and_oversized_tensors() {
        use grim_tensor::provider::{TensorMeta, TensorProvider};

        struct GuardedProvider;
        impl TensorProvider for GuardedProvider {
            fn get(&self, name: &str) -> Result<RawTensor> {
                self.get_packed(name)
            }
            fn get_packed(&self, name: &str) -> Result<RawTensor> {
                if name.contains("per_layer_token_embd") || name.contains("ffn_gate_exps") {
                    panic!("prefetch_all must not eagerly fetch offloaded/oversized tensor '{name}'");
                }
                Ok(raw(vec![0u8; 16], vec![4], DType::F32))
            }
            fn meta(&self, name: &str) -> Result<TensorMeta> {
                let shape = if name.contains("per_layer_token_embd") {
                    vec![320_000_000, 160]
                } else if name.contains("ffn_gate_exps") {
                    vec![512, 1024, 2048]
                } else {
                    vec![4]
                };
                Ok(TensorMeta {
                    shape,
                    dtype: DType::F32,
                    provenance: QuantProvenance::default(),
                    fusion_mask: 0,
                })
            }
            fn tensor_names(&self) -> Vec<String> {
                vec![
                    "per_layer_token_embd.weight".to_string(),
                    "blk.0.ffn_gate_exps.weight".to_string(),
                    "blk.0.attn_norm.weight".to_string(),
                ]
            }
            fn source_path(&self) -> Option<&str> {
                Some("/models/qwen4-00001-of-00002.gguf")
            }
        }

        let provider = GuardedProvider;
        let ws = WeightSource::new(&provider, DType::F32, QuantProvenance::default(), Device::Cpu);
        ws.prefetch_all();
        assert!(
            ws.prefetch_cache.lock().contains_key("blk.0.attn_norm.weight"),
            "small normal tensors should still be prefetched"
        );
        // Consuming a prefetched tensor via cached_raw releases it from prefetch_cache.
        let _ = ws.cached_raw("blk.0.attn_norm.weight").unwrap();
        assert!(
            !ws.prefetch_cache.lock().contains_key("blk.0.attn_norm.weight"),
            "cached_raw must consume (pop) prefetched entries to free host RAM"
        );
        // On-demand misses must NOT be hoarded in prefetch_cache.
        let _ = ws.cached_raw("blk.1.attn_norm.weight").unwrap();
        assert!(
            !ws.prefetch_cache.lock().contains_key("blk.1.attn_norm.weight"),
            "cached_raw misses must not insert into prefetch_cache"
        );
    }
}
