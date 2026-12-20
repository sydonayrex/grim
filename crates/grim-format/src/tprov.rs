//! `TensorProvider` implementations for GGUF, native `.grim`, and safetensors files.
//! Each implements `TensorProvider` so `WeightSource` can walk checkpoints without caring whether they came from GGUF,.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::io::{Read, Seek};

use grim_tensor::dtype::{ArithType, DType, KQuantScheme, QuantProvenance, Storage};
use grim_tensor::error::{Error, Result};
use grim_tensor::provider::{RawTensor, TensorMeta, TensorProvider, shard_raw_tensor};

use crate::format::{
    EmbeddedAttachment, GrimFile, GrimTensorEntry, attachment_bytes_from_buf,
    parse_attachment_index, read_normals, read_outliers, read_outliers_with_encoding,
};

use crate::gguf::{
    GgufDType, GgufFile, GgufTensorInfo, GrimFusionOp, GrimMetadata, GrimQuantOverride,
    GrimTrainQuantMode, read_gguf,
};
use crate::safetensors::{SafetensorInfo, read_safetensors_header};

/// GGUF-backed `TensorProvider`. Holds the parsed file index and wraps a
/// `BufReader<File>` for lazy tensor reads.
pub struct GgufProvider {
    file: GgufFile,
    /// Memory-mapped file. Tensor bytes are sliced directly from this (zero copy) instead of being `read_exact`'d
    /// through a per-tensor mutex, which both removes the serialization bottleneck and lets the OS prefetch.
    mmap: memmap2::Mmap,
    /// Byte offset of the aligned tensor-data section within the file.
    data_start: u64,
    /// Path the provider was opened from; lets loaders re-open independent
    /// handles for lazy byte-range expert fetches.
    path: String,
    tensors: HashMap<String, GgufTensorInfo>,
    grim: GrimMetadata,
    overrides: HashMap<String, GrimQuantOverride>,
    /// Detected external-toolkit producer (TorchAO/Quark/ModelOpt/FBGEMM).
    /// When `Some`, tensors whose GGUF dtype maps to a toolkit format are routed through the.
    toolkit_producer: Option<crate::convert::ToolkitProducer>,
}

impl GgufProvider {
    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| Error::Backend(format!("cannot open GGUF file '{path}': {e}")))?;
        let reader = BufReader::new(file);
        let gguf = read_gguf(reader)?;
        let mut tensors = HashMap::new();
        for t in &gguf.tensors {
            tensors.insert(t.name.clone(), t.clone());
        }

        // Parse `.grim` ROCm extension metadata.
        let grim = GrimMetadata::from_gguf_metadata(&gguf.metadata);
        let overrides: HashMap<String, GrimQuantOverride> = grim
            .quant_overrides
            .iter()
            .map(|o| (o.tensor_name.clone(), o.clone()))
            .collect();

        // Detect external-toolkit producer from GGUF metadata.
        // This is the GGUF-container counterpart to the safetensors `__metadata__` path in SafetensorsProvider.
        let toolkit_producer = crate::convert::detect_toolkit_producer_from_gguf(&gguf.metadata);
        if let Some(producer) = toolkit_producer {
            println!(
                "[GgufProvider] Detected external toolkit producer: {:?}",
                producer
            );
        }

        // §5.3 companion draft bundle config loading
        let companion_path = format!("{}.json", path);
        if std::path::Path::new(&companion_path).exists() {
            if let Ok(content) = std::fs::read_to_string(&companion_path) {
                println!(
                    "[GgufProvider] Loaded draft companion file: {} (content: {})",
                    companion_path, content
                );
            }
        }

        // Companion-JSON `quant_overrides`: declare a tensor's TRUE dtype when the
        // GGUF header's tag contradicts its payload. Names may contain `*` so a
        // whole family (every layer's expert stack) is declared once.
        let mut overrides = overrides;
        if std::path::Path::new(&companion_path).exists() {
            let text = std::fs::read_to_string(&companion_path).map_err(|e| {
                Error::Backend(format!("cannot read companion {companion_path}: {e}"))
            })?;
            let parsed: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
                Error::Backend(format!("companion {companion_path} is not valid JSON: {e}"))
            })?;
            let list = parsed
                .get("quant_overrides")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    Error::Backend(format!(
                        "companion {companion_path} has no `quant_overrides` array"
                    ))
                })?;
            for entry in list {
                let pattern = entry
                    .get("tensor_name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        Error::Backend("quant_overrides entry needs `tensor_name`".into())
                    })?;
                let dtype_name = entry
                    .get("override_dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        Error::Backend("quant_overrides entry needs `override_dtype`".into())
                    })?;
                let dtype = gguftag_from_name(dtype_name)?;
                let effective_bpw = entry
                    .get("effective_bpw")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as u32;
                for t in &gguf.tensors {
                    if glob_match(pattern, &t.name) {
                        overrides.insert(
                            t.name.clone(),
                            GrimQuantOverride {
                                tensor_name: t.name.clone(),
                                effective_bpw,
                                override_dtype: dtype,
                                importance_score: 0.0,
                                layout_hint: None,
                            },
                        );
                    }
                }
            }
        }

        // Refuse to open a file whose header tags contradict the payloads.
        //
        // A mis-tagged tensor is not a cosmetic problem: `effective_dtype` feeds
        // every downstream reader, so an F64 tag over 4-bit codes yields a
        // 29-billion-element F32 view of packed nibbles and the model emits
        // garbage. Payload geometry is ground truth -- a span SMALLER than the
        // declared dtype requires cannot be explained by GGUF start alignment.
        let file_len = std::fs::metadata(path)
            .map_err(|e| Error::Backend(format!("cannot stat GGUF file '{path}': {e}")))?
            .len();
        let data_len = file_len.saturating_sub(gguf.data_start);
        // An override is the explicit, user-attested resolution, so those tensors
        // are exempt: their declared dtype is known-bad and already replaced.
        let unresolved: Vec<GgufTensorInfo> = gguf
            .tensors
            .iter()
            .filter(|t| !overrides.contains_key(&t.name))
            .cloned()
            .collect();
        let contradictions = crate::gguf::dtype_contradictions(&unresolved, data_len);
        if !contradictions.is_empty() {
            let mut msg = format!(
                "GGUF dtype/payload mismatch in '{path}': {} tensor(s) declare a dtype larger than their stored bytes. \
                 Refusing to open rather than silently reinterpreting packed weights. \
                 Declare the true dtype in a companion '{path}.json' under \"quant_overrides\".",
                contradictions.len()
            );
            for c in contradictions.iter().take(8) {
                msg.push_str(&format!(
                    "\n  - {}: declared {:?} needs {} B, has {} B; true dtype is one of {:?}",
                    c.name, c.declared, c.expected, c.actual, c.candidates
                ));
            }
            if contradictions.len() > 8 {
                msg.push_str(&format!("\n  ... and {} more", contradictions.len() - 8));
            }
            return Err(Error::Backend(msg));
        }

        // Map the whole file read-only and slice tensors directly out of it.
        let mmap = {
            let f = File::open(path)
                .map_err(|e| Error::Backend(format!("cannot reopen GGUF file '{path}': {e}")))?;
            unsafe {
                memmap2::Mmap::map(&f)
                    .map_err(|e| Error::Backend(format!("cannot mmap GGUF file '{path}': {e}")))?
            }
        };
        let data_start = gguf.data_start;
        Ok(Self {
            file: gguf,
            mmap,
            data_start,
            path: path.to_string(),
            tensors,
            grim,
            overrides,
            toolkit_producer,
        })
    }

    pub fn metadata(&self, key: &str) -> Option<&crate::gguf::GgufValue> {
        self.file.metadata.get(key)
    }

    /// Full metadata map — for scanners that must enumerate keys (the imatrix
    /// reader walks `.in_sum2` metadata entries when the file stores them as
    /// KVs rather than tensor entries).
    pub fn metadata_map(&self) -> &HashMap<String, crate::gguf::GgufValue> {
        &self.file.metadata
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata("general.architecture")?.as_str()
    }

    /// Returns the parsed `.grim` metadata for this file (empty if plain GGUF).
    pub fn grim_metadata(&self) -> &GrimMetadata {
        &self.grim
    }

    /// Construct a `GgufTokenizer` using this provider's parsed metadata keys.
    pub fn tokenizer(&self) -> Result<crate::tokenizer::GgufTokenizer> {
        crate::tokenizer::GgufTokenizer::from_metadata(&self.file.metadata)
    }

    /// Resolve the architecture string. Mirrors `architecture()` but returns an owned
    /// copy for callers that need to keep the value past the provider's lifetime.
    pub fn architecture_owned(&self) -> Option<String> {
        self.architecture().map(|s| s.to_string())
    }

    /// Access the tensor index (name → info mapping).
    pub fn tensors(&self) -> &HashMap<String, GgufTensorInfo> {
        &self.tensors
    }

    /// Training quantization mode declared by `.grim` metadata, if any.
    pub fn train_quant_mode(&self) -> Option<GrimTrainQuantMode> {
        self.grim.train_quant_mode
    }

    /// Target GPU GCN architecture (e.g. "gfx1100") declared by `.grim` metadata, if any.
    pub fn target_gcn(&self) -> Option<&str> {
        self.grim.target_gcn.as_deref()
    }

    /// Target execution wavefront/warp size (32 or 64) declared by `.grim` metadata.
    pub fn wavefront_size(&self) -> u32 {
        self.grim.wavefront_size
    }

    /// Target GPU LDS (local data share) memory size in bytes, if any.
    pub fn lds_size(&self) -> Option<u32> {
        self.grim.lds_size
    }

    /// ROCm fusion operations declared by `.grim` metadata, if any.
    pub fn rocm_fusion_ops(&self) -> &[GrimFusionOp] {
        &self.grim.rocm_fusion_ops
    }

    /// `true` if RMSNorm+MatMul fusion is requested either via train or ROCm metadata.
    pub fn has_rmsnorm_matmul_fusion(&self) -> bool {
        self.grim
            .train_fusion_ops
            .contains(&GrimFusionOp::RmsNormMatMul)
            || self
                .grim
                .rocm_fusion_ops
                .contains(&GrimFusionOp::RmsNormMatMul)
    }

    /// `true` if QKV+Attention fusion is requested either via train or ROCm metadata.
    pub fn has_qkv_attention_fusion(&self) -> bool {
        self.grim
            .train_fusion_ops
            .contains(&GrimFusionOp::QkvAttention)
            || self
                .grim
                .rocm_fusion_ops
                .contains(&GrimFusionOp::QkvAttention)
    }
}

/// Maps a `GgufDType` to a grim `DType` using the canonical mapping.
/// Delegates to [`crate::gguf::map_gguf_dtype_to_storage`] so there is a single source of truth for GGUF→DType conversion.
fn dtype_from_gguf(gguf_dtype: GgufDType) -> DType {
    crate::gguf::map_gguf_dtype_to_storage(gguf_dtype)
}

/// Parses a companion-JSON dtype name (e.g. `IQ4_NL`, `Q4_K`) into a GGUF dtype.
/// Matches the same `Debug` spelling the refusal errors already print, so a user
/// can copy a candidate straight out of the error into the companion file.
fn gguftag_from_name(name: &str) -> Result<GgufDType> {
    crate::gguf::ALL_GGUF_DTYPES
        .iter()
        .copied()
        .find(|d| format!("{d:?}").eq_ignore_ascii_case(name))
        .ok_or_else(|| {
            Error::Backend(format!(
                "companion `override_dtype` '{name}' is not a known GGUF dtype"
            ))
        })
}

/// Byte length a tensor's payload must have under its EFFECTIVE dtype. Used when
/// an override corrects a mis-tagged tensor, so the slice matches the dtype the
/// rest of the stack will decode with.
fn effective_size_bytes(
    info: &GgufTensorInfo,
    overrides: &HashMap<String, GrimQuantOverride>,
) -> usize {
    match overrides.get(&info.name) {
        Some(ov) => crate::gguf::expected_tensor_bytes(ov.override_dtype, &info.dims)
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(info.size_bytes as usize),
        None => info.size_bytes as usize,
    }
}

/// Single-`*` glob used by companion `quant_overrides` tensor_name patterns.
/// Declaring one expert-stack family is `blk.0.ffn_gate_exps.weight`; declaring
/// every layer is `blk.*.ffn_gate_exps.weight`.
fn glob_match(pattern: &str, name: &str) -> bool {
    match pattern.split_once('*') {
        Some((prefix, suffix)) => {
            name.len() >= prefix.len() + suffix.len()
                && name.starts_with(prefix)
                && name.ends_with(suffix)
        }
        None => pattern == name,
    }
}

/// Resolves the effective dtype for a tensor, applying any `.grim` per-tensor
/// override if present. Falls back to the GGUF dtype from the tensor info.
fn effective_dtype(info: &GgufTensorInfo, overrides: &HashMap<String, GrimQuantOverride>) -> DType {
    if let Some(ov) = overrides.get(&info.name) {
        return dtype_from_gguf(ov.override_dtype);
    }
    dtype_from_gguf(info.dtype)
}

impl TensorProvider for GgufProvider {
    fn get(&self, name: &str) -> Result<RawTensor> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in GGUF file")))?;
        let bytes = self.slice_tensor(info)?;
        let dtype = effective_dtype(info, &self.overrides);
        let n = info.shape().iter().product::<usize>();

        // External-toolkit tensor routing: when a toolkit producer was detected from GGUF metadata and this tensor's dtype maps to a toolkit-specific format (e.g.
        // NVFP4), route through the layout adapter so the correct `Storage` variant and `QuantProvenance` are selected.
        if let Some(producer) = self.toolkit_producer {
            if let Some(qfmt) = crate::convert::classify_toolkit_tensor(producer, name) {
                let storage =
                    crate::convert::toolkit_to_storage(producer, qfmt).ok_or_else(|| {
                        Error::Backend(format!("no Storage mapping for toolkit format {qfmt:?}"))
                    })?;
                let reframe_bytes = crate::convert::reframe_toolkit_bytes(qfmt, &bytes, n)?;
                let provenance = crate::convert::toolkit_to_provenance(producer, qfmt);
                return Ok(RawTensor {
                    bytes: reframe_bytes,
                    shape: info.shape(),
                    dtype: DType {
                        arith: grim_tensor::dtype::ArithType::F32,
                        storage,
                    },
                    provenance,
                });
            }
        }

        let bytes = self.reframe_bytes(bytes, n, &dtype)?;
        Ok(RawTensor {
            bytes,
            shape: info.shape(),
            dtype,
            provenance: QuantProvenance::GrimNative,
        })
    }

    fn source_path(&self) -> Option<&str> {
        Some(&self.path)
    }

    /// Zero-copy mmap slice for a tensor's stored payload. The bytes are the
    /// kernel's native layout for every format except MxFp4 (which
    /// `reframe_bytes` rewrites), so the loader can upload straight from the
    /// mmap and skip the `read_region` owned-Vec copy.
    fn mmap_slice(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        let dtype = effective_dtype(info, &self.overrides);
        if matches!(
            dtype.storage,
            grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::MxFp4)
        ) {
            return None;
        }
        let start = self.data_start.checked_add(info.offset)? as usize;
        let len = effective_size_bytes(info, &self.overrides);
        let end = start.checked_add(len)?;
        self.mmap.get(start..end)
    }

    fn get_range(&self, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in GGUF file")))?;
        let abs = self
            .data_start
            .checked_add(info.offset)
            .and_then(|o| o.checked_add(start))
            .ok_or_else(|| Error::Backend(format!("GGUF tensor '{name}' offset overflow")))?;
        // Cap the read at the effective payload width of the whole tensor:
        // per-expert strides are computed against it.
        let total = effective_size_bytes(info, &self.overrides);
        if start
            .checked_add(len)
            .map(|e| e as usize > total as usize)
            .unwrap_or(true)
        {
            return Err(Error::Backend(format!(
                "get_range {start}.. on '{name}' exceeds effective tensor size {total}"
            )));
        }
        self.read_region(abs, len as usize)
    }

    fn provider_kind(&self) -> &'static str {
        "GgufProvider(sibling GGUF)"
    }

    fn meta(&self, name: &str) -> Result<TensorMeta> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in GGUF file")))?;
        let dtype = effective_dtype(info, &self.overrides);
        Ok(TensorMeta {
            dtype,
            provenance: QuantProvenance::GrimNative,
            shape: info.shape(),
            fusion_mask: 0,
        })
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Zero-copy byte-range read for column-parallel (dim==0) sharding of GGUF block-quantised tensors.
    /// Computes the file offset of the rank's block range instead of materialising the full tensor,.
    fn get_packed_sharded(
        &self,
        name: &str,
        dim: usize,
        rank: usize,
        world_size: usize,
    ) -> Result<RawTensor> {
        if world_size == 1 && rank == 0 {
            return self.get_packed(name);
        }
        if dim != 0 && dim != 1 {
            let raw = self.get_packed(name)?;
            return shard_raw_tensor(raw, dim, rank, world_size);
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in GGUF file")))?;
        let dtype = effective_dtype(info, &self.overrides);

        // Native dtypes are handled by `shard_raw_tensor`.
        if matches!(dtype.storage, Storage::Native) {
            let raw = self.get_packed(name)?;
            return shard_raw_tensor(raw, dim, rank, world_size);
        }

        let gguf_dtype = info.dtype;
        let shape = info.shape();
        let out_dim = shape[0];
        let in_dim = if shape.len() > 1 { shape[1] } else { 1 };
        let block_size = gguf_dtype.block_size() as usize;
        let type_size = gguf_dtype.type_size_per_block() as usize;

        if dim == 0 {
            // Shard geometry must divide evenly — truncating produces wrong data.
            // [P1-26 fix: error on non-divisible shard geometry.]
            if out_dim % world_size != 0 {
                return Err(Error::Backend(format!(
                    "sharded tensor '{name}': out_dim {} not divisible by world_size {}",
                    out_dim, world_size
                )));
            }
            let shard_rows = out_dim / world_size;
            let start_row = rank * shard_rows;

            let bytes_per_row = if shape.len() > 1 {
                (in_dim / block_size) * type_size
            } else {
                (shard_rows / block_size) * type_size
            };

            let byte_offset = self.data_start + info.offset + (start_row * bytes_per_row) as u64;
            let byte_len = if shape.len() > 1 {
                shard_rows * bytes_per_row
            } else {
                bytes_per_row
            };

            let buf = self.read_region(byte_offset, byte_len)?;

            let out_shape = if shape.len() > 1 {
                vec![shard_rows, shape[1]]
            } else {
                vec![shard_rows]
            };
            let n = out_shape.iter().product::<usize>();
            let buf = self.reframe_bytes(buf, n, &dtype)?;

            Ok(RawTensor {
                bytes: buf,
                shape: out_shape,
                dtype,
                provenance: QuantProvenance::GrimNative,
            })
        } else {
            // dim == 1 (row-parallel: slice across columns) Shard geometry must divide evenly.
            // [P1-26 fix: error on non-divisible shard geometry.]
            if in_dim % world_size != 0 {
                return Err(Error::Backend(format!(
                    "sharded tensor '{name}': in_dim {} not divisible by world_size {}",
                    in_dim, world_size
                )));
            }
            // Block-quant defense: the byte-range slicer moves whole
            // (scale,codes) blocks, so a shard whose column count is not a
            // multiple of the block size would silently shift/drop the
            // straddling block on every row. shard_boundary_valid encodes
            // exactly this contract — enforce it instead of truncating.
            let shard_cols = in_dim / world_size;
            if !grim_tensor::provider::shard_boundary_valid(in_dim, world_size, block_size) {
                return Err(Error::Backend(format!(
                    "sharded tensor '{name}': shard columns {} not a multiple of                      block size {} (in_dim {}, world_size {}); block-quantized                      rows cannot be split at this boundary",
                    shard_cols, block_size, in_dim, world_size
                )));
            }
            let blocks_per_rank_row = (shard_cols / block_size).max(1);
            let rank_row_bytes = blocks_per_rank_row * type_size;
            let start_block = (rank * shard_cols) / block_size;
            let row_start_byte_offset = start_block * type_size;
            let full_bytes_per_row = (in_dim / block_size) * type_size;

            let mut buf = vec![0u8; out_dim * rank_row_bytes];
            for r in 0..out_dim {
                let row_offset = self.data_start
                    + info.offset
                    + (r * full_bytes_per_row) as u64
                    + row_start_byte_offset as u64;
                let slice = self.read_region(row_offset, rank_row_bytes)?;
                buf[r * rank_row_bytes..(r + 1) * rank_row_bytes].copy_from_slice(&slice);
            }
            let n = out_dim * shard_cols;
            let buf = self.reframe_bytes(buf, n, &dtype)?;

            Ok(RawTensor {
                bytes: buf,
                shape: vec![out_dim, shard_cols],
                dtype,
                provenance: QuantProvenance::GrimNative,
            })
        }
    }
}

impl GgufProvider {
    /// Slice a full tensor's packed bytes out of the mmap (zero copy into a fresh `Vec`).
    /// `GgufTensorInfo.offset` is relative to the tensor-data section start, which begins at `self.data_start`.
    fn slice_tensor(&self, info: &GgufTensorInfo) -> Result<Vec<u8>> {
        // ForestRaven's framed blob (row-scaled INT8) has no fixed block
        // geometry, so the length derivation below cannot size it. Refuse at
        // this single choke point -- every byte-reading entry (`get`,
        // `get_packed`, sharded variants, `get_range` callers via
        // `effective_size_bytes`) funnels through here or through the size it
        // computes -- rather than handing back a truncated prefix of the blob
        // as if it were whole. `GrimProvider` serves the same tag through its
        // quant_override, where the entry carries an explicit payload size.
        // GreyRaven-HW tiled refuses for the same structural reason from the
        // other direction: its 512/260 geometry sizes conforming shapes
        // exactly, but a non-conforming shape (n%16 or k%32 nonzero with a
        // divisible product) would load an untilable blob -- and no writer
        // emits 673 GGUF anyway (the oxidizer refuses), so GGUF-direct has no
        // legitimate input. Both formats live in .grim.
        let dtype = effective_dtype(info, &self.overrides);
        if matches!(
            dtype.storage,
            grim_tensor::dtype::Storage::Block(
                grim_tensor::dtype::BlockDtype::Int8PerChannel
            )
        ) {
            return Err(Error::Backend(format!(
                "tensor '{}' is ForestRaven (grim-native tag 672): its row-scaled \
                 framing has no GGUF block geometry, so GGUF-direct reads cannot size it. \
                 Convert with `grim convert --format forestraven` and load the .grim file.",
                info.name
            )));
        }
        if matches!(
            dtype.storage,
            grim_tensor::dtype::Storage::Block(
                grim_tensor::dtype::BlockDtype::Fp8Sparse24Hw
            )
        ) {
            return Err(Error::Backend(format!(
                "tensor '{}' is GreyRaven-HW (grim-native tag 673): load it from \
                 a .grim file (`grim convert --format greyraven`), whose entries \
                 carry explicit payload sizes. GGUF-direct cannot validate the \
                 tile tiling.",
                info.name
            )));
        }
        let start = self.data_start.checked_add(info.offset).ok_or_else(|| {
            Error::Backend(format!("GGUF tensor '{}' offset overflow", info.name))
        })?;
        // A companion override changes the element width, so the length must be
        // recomputed from the effective dtype -- the header's `size_bytes`
        // describes the declared (wrong) dtype and would over-read the payload.
        let len = effective_size_bytes(info, &self.overrides);
        self.read_region(start, len)
    }

    /// Reframe GGUF-native MXFP4 (llama.cpp 17-byte blocks: E8M0 scale first, then nibble-packed codes) into the length-prefixed `[codes][exps]` layout every downstream dequant path expects.
    /// Shared by [`get`] and [`get_packed_sharded`] so that sharded (TP) MXFP4 tensors - which slice straight.
    fn reframe_bytes(&self, bytes: Vec<u8>, num_values: usize, dtype: &DType) -> Result<Vec<u8>> {
        if matches!(
            dtype.storage,
            grim_tensor::dtype::Storage::FloatPack(grim_tensor::dtype::FloatPackScheme::MxFp4)
        ) {
            grim_quant::reframe_mxfp4_gguf(&bytes, num_values)
        } else {
            Ok(bytes)
        }
    }

    /// Read a byte range straight out of the memory map.
    fn read_region(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let start = offset as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Backend("GGUF read range overflow".into()))?;
        if end > self.mmap.len() {
            return Err(Error::Backend(format!(
                "GGUF read range {start}..{end} exceeds mmap length {}",
                self.mmap.len()
            )));
        }
        let slice = &self.mmap[start..end];
        let out = slice.to_vec();
        crate::mmap_drop::drop_clean_mmap_pages(slice.as_ptr(), slice.len());
        Ok(out)
    }
}

/// Safetensors-backed `TensorProvider`.
pub struct SafetensorsProvider {
    info: std::collections::HashMap<String, SafetensorInfo>,
    tensors: std::collections::HashMap<String, SafetensorInfo>,
    /// Memory-mapped file. Tensor bytes are sliced directly (zero copy),
    /// replacing the per-tensor `Mutex<BufReader>` that serialized all reads.
    mmap: memmap2::Mmap,
    data_region_start: u64,
    gptq: Option<crate::gptq::GptqProvider>,
    /// AWQ checkpoints also use `.qweight` naming but a different layout;
    /// `quantize_config.json` decides which provider decodes the file.
    awq: Option<crate::awq::AwqProvider>,
    /// OSTQuant W4A4 checkpoints with `ostquant_int4_packed` in `config.json`.
    ostquant: Option<crate::ostquant::OstQuantProvider>,
    /// Detected external-toolkit producer (TorchAO/Quark/ModelOpt/FBGEMM).
    /// When `Some`, non-GPTQ/AWQ tensors are routed through the toolkit layout adapter so the correct `Storage`.
    toolkit_producer: Option<crate::convert::ToolkitProducer>,
}

impl SafetensorsProvider {
    /// Lightweight applicability check for the block-FP8 arm (no dequant):
    /// F8_E4M3 dtype tag + a `weight_scale_inv` sibling in the header.
    #[allow(dead_code)]
    fn is_fp8_block(&self, name: &str, info: &SafetensorInfo) -> bool {
        if info.dtype_tag.as_str() != "F8_E4M3" {
            return false;
        }
        let base = match name.strip_suffix(".weight") {
            Some(b) => b,
            None => return false,
        };
        self.info.contains_key(&format!("{base}.weight_scale_inv"))
    }

    /// A bare `F8_E4M3` *weight* plane (the `...weight` naming convention of
    /// block-FP8 exports) with no `weight_scale_inv` sibling has no defined
    /// unscaled interpretation: handing raw E4M3 codes out as
    /// `FloatPack(Fp8)` lets a loader dequant them as if they carried unit
    /// scale. Auxiliary FP8 planes (per-block scales, expert planes that pair
    /// with their own scale tensors) keep the existing float-pack mapping.
    ///
    /// NOTE: a sharded checkpoint can place `weight_scale_inv` in a different
    /// shard than its weight; one provider sees one header, so such a pair is
    /// reported as bare even though the checkpoint carries the sibling. That
    /// is the loud side of the trade - the message names the tensor, and a
    /// silent unscaled read is worse than a loader error it can route around.
    fn bare_fp8_weight(name: &str, info: &SafetensorInfo) -> Option<Error> {
        (info.dtype_tag.as_str() == "F8_E4M3" && name.ends_with(".weight")).then(|| {
            Error::Backend(format!(
                "safetensors tensor '{name}' is F8_E4M3 without a weight_scale_inv sibling; \
                 refusing an unscaled FP8 read"
            ))
        })
    }

    /// DeepSeek-style block-FP8 arm (Xing4.0 / DeepSeek-V3 family native FP8 exports):
    /// weight tensors are raw F8_E4M3 codes with a separate `weight_scale_inv` F32
    /// sibling of shape `[out/BR, in/BC]`. When the sibling exists, dequant to F32
    /// inline — `w[i][j] = fp8(code[i][j]) * scale_inv[i/BR][j/BC]` — with block
    /// sizes derived from the scale shape, not hardcoded. Without the sibling the
    /// caller still fails loudly (unsupported dtype) — never a silent unscaled dequant.
    fn fp8_block_fold(&self, name: &str, info: &SafetensorInfo) -> Option<Result<RawTensor>> {
        if !self.is_fp8_block(name, info) {
            return None;
        }
        let base = name.strip_suffix(".weight")?;
        let sibling_name = format!("{base}.weight_scale_inv");
        let scale_info = self.info.get(&sibling_name)?;
        if info.dims.len() != 2 || scale_info.dims.len() != 2 {
            return Some(Err(Error::Backend(format!(
                "fp8 block dequant for '{name}': expected 2D weight + 2D weight_scale_inv, got {:?} + {:?}",
                info.dims, scale_info.dims
            ))));
        }
        let (out, in_dim) = (info.dims[0], info.dims[1]);
        // `weight_scale_inv` dims are the scale GRID (`[out/block_rows, in/block_cols]`),
        // not the block extent. Derive the block size, then validate the tiling.
        let (grid_rows, grid_cols) = (scale_info.dims[0], scale_info.dims[1]);
        if grid_rows == 0 || grid_cols == 0 || out % grid_rows != 0 || in_dim % grid_cols != 0 {
            return Some(Err(Error::Backend(format!(
                "fp8 block dequant for '{name}': weight [{out},{in_dim}] not tileable by scale grid [{grid_rows},{grid_cols}]"
            ))));
        }
        // The scale grid is uniform in both axes; record the derived tile so a
        // later misread of grid_rows/grid_cols shows up as a shape mismatch here
        // rather than as transposed weights inside the GEMM.
        let block_rows = out / grid_rows;
        let block_cols = in_dim / grid_cols;
        debug_assert_eq!(block_rows * grid_rows, out);
        debug_assert_eq!(block_cols * grid_cols, in_dim);
        let codes_start = match self.data_region_start.checked_add(info.data_start) {
            Some(s) => s,
            None => {
                return Some(Err(Error::Backend(format!(
                    "fp8 block dequant for '{name}': offset overflow"
                ))));
            }
        };
        let codes_len = (info.data_end - info.data_start) as usize;
        let scale_start = match self.data_region_start.checked_add(scale_info.data_start) {
            Some(s) => s,
            None => {
                return Some(Err(Error::Backend(format!(
                    "fp8 block dequant for '{name}': scale offset overflow"
                ))));
            }
        };
        let scale_len = (scale_info.data_end - scale_info.data_start) as usize;
        let codes = match self.read_region(codes_start, codes_len) {
            Ok(c) => c,
            Err(e) => return Some(Err(e)),
        };
        let scales = match self.read_region(scale_start, scale_len) {
            Ok(s) => s,
            Err(e) => return Some(Err(e)),
        };
        if codes.len() < out * in_dim || scales.len() < grid_rows * grid_cols * 4 {
            return Some(Err(Error::Backend(format!(
                "fp8 block dequant for '{name}': short region (codes {}, scales {})",
                codes.len(),
                scales.len()
            ))));
        }
        let grid: Vec<f32> = scales[..grid_rows * grid_cols * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // Pack rather than dequantize. Folding to F32 here cost 4 bytes/param: a
        // 20 GiB FP8 checkpoint became 80 GiB resident before the first token, and
        // the scales were re-applied on every load. The packed blob keeps the
        // codes and the 128x128 scale grid together and stays FP8-resident.
        let blob = match grim_quant::pack_fp8_block128(
            &codes[..out * in_dim],
            &grid,
            out,
            in_dim,
            grid_rows,
            grid_cols,
        ) {
            Ok(b) => b,
            Err(e) => {
                return Some(Err(Error::Backend(format!(
                    "fp8 block pack for '{name}': {e}"
                ))));
            }
        };
        Some(Ok(RawTensor {
            bytes: blob,
            shape: vec![out, in_dim],
            dtype: DType {
                arith: ArithType::F32,
                storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Block128),
            },
            provenance: QuantProvenance::GrimNative,
        }))
    }

    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| Error::Backend(format!("cannot open safetensors file '{path}': {e}")))?;
        let reader = BufReader::new(file);
        let (info, metadata, data_region_start) = read_safetensors_header(reader)?;

        // Detect external-toolkit producer from safetensors `__metadata__`.
        let toolkit_producer = metadata
            .as_ref()
            .and_then(crate::convert::detect_toolkit_producer);

        if let Some(producer) = toolkit_producer {
            println!(
                "[SafetensorsProvider] Detected external toolkit producer: {:?}",
                producer
            );
        }

        // §5.3 companion draft bundle config loading
        let companion_path = format!("{}.json", path);
        if std::path::Path::new(&companion_path).exists() {
            if let Ok(content) = std::fs::read_to_string(&companion_path) {
                println!(
                    "[SafetensorsProvider] Loaded draft companion file: {} (content: {})",
                    companion_path, content
                );
            }
        }

        let has_qweight = info.keys().any(|k| k.ends_with(".qweight"));
        // Priority: OSTQuant -> AWQ -> GPTQ
        let ostquant = if has_qweight {
            crate::ostquant::OstQuantProvider::open(path).ok()
        } else {
            None
        };
        let awq = if has_qweight && ostquant.is_none() {
            crate::awq::AwqProvider::open(path).ok()
        } else {
            None
        };
        let gptq = if has_qweight && ostquant.is_none() && awq.is_none() {
            Some(crate::gptq::GptqProvider::open(path)?)
        } else {
            None
        };

        let mut tensors = info.clone();
        if let Some(ref q) = ostquant
            .as_ref()
            .map(|_| ())
            .or_else(|| awq.as_ref().map(|_| ()))
            .or_else(|| gptq.as_ref().map(|_| ()))
        {
            let _ = q;
            tensors.retain(|k, _| {
                !k.ends_with(".qweight")
                    && !k.ends_with(".qzeros")
                    && !k.ends_with(".scales")
                    && !k.ends_with(".zeros")
                    && !k.ends_with(".g_idx")
            });
        }
        if let Some(ref o) = ostquant {
            for (base_name, ost_info) in &o.tensors {
                let qweight_name = format!(
                    "{}.qweight",
                    base_name.strip_suffix(".weight").unwrap_or(base_name)
                );
                if let Some(qw_info) = info.get(&qweight_name) {
                    tensors.insert(
                        base_name.clone(),
                        SafetensorInfo {
                            name: base_name.clone(),
                            dims: ost_info.shape.clone(),
                            dtype_tag: qw_info.dtype_tag.clone(),
                            data_start: qw_info.data_start,
                            data_end: qw_info.data_end,
                        },
                    );
                }
            }
        }
        if let Some(ref g) = gptq {
            for (base_name, gptq_info) in &g.tensors {
                let qweight_name = format!("{}.qweight", base_name);
                if let Some(qw_info) = info.get(&qweight_name) {
                    tensors.insert(
                        base_name.clone(),
                        SafetensorInfo {
                            name: base_name.clone(),
                            dims: gptq_info.shape.clone(),
                            dtype_tag: qw_info.dtype_tag.clone(),
                            data_start: qw_info.data_start,
                            data_end: qw_info.data_end,
                        },
                    );
                }
            }
        }
        if let Some(ref a) = awq {
            for (base_name, awq_info) in &a.tensors {
                let qweight_name = format!("{}.qweight", base_name);
                if let Some(qw_info) = info.get(&qweight_name) {
                    tensors.insert(
                        base_name.clone(),
                        SafetensorInfo {
                            name: base_name.clone(),
                            dims: awq_info.shape.clone(),
                            dtype_tag: qw_info.dtype_tag.clone(),
                            data_start: qw_info.data_start,
                            data_end: qw_info.data_end,
                        },
                    );
                }
            }
        }

        let file = File::open(path)
            .map_err(|e| Error::Backend(format!("cannot reopen safetensors file '{path}': {e}")))?;
        let mmap = unsafe {
            memmap2::Mmap::map(&file).map_err(|e| {
                Error::Backend(format!("cannot mmap safetensors file '{path}': {e}"))
            })?
        };
        Ok(Self {
            info,
            tensors,
            mmap,
            data_region_start,
            gptq,
            awq,
            ostquant,
            toolkit_producer,
        })
    }

    /// Access the logical tensor index (filtered for quantized GPTQ models).
    pub fn tensors(&self) -> &std::collections::HashMap<String, SafetensorInfo> {
        &self.tensors
    }

    /// Read a byte range straight out of the memory map.
    fn read_region(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let start = offset as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::Backend("safetensors read range overflow".into()))?;
        if end > self.mmap.len() {
            return Err(Error::Backend(format!(
                "safetensors read range {start}..{end} exceeds mmap length {}",
                self.mmap.len()
            )));
        }
        let slice = &self.mmap[start..end];
        let out = slice.to_vec();
        crate::mmap_drop::drop_clean_mmap_pages(slice.as_ptr(), slice.len());
        Ok(out)
    }
}

impl TensorProvider for SafetensorsProvider {
    fn get(&self, name: &str) -> Result<RawTensor> {
        if let Some(ref o) = self.ostquant {
            if o.tensors.contains_key(name) {
                return o.get(name);
            }
        }
        if let Some(ref a) = self.awq {
            if a.tensors.contains_key(name) {
                return a.get(name);
            }
        }
        if let Some(ref gptq) = self.gptq {
            if gptq.tensors.contains_key(name) {
                return gptq.get(name);
            }
        }

        // External-toolkit tensor routing: when a toolkit producer was detected, classify the tensor
        // and map it onto the correct `Storage` variant via the layout adapter.
        if let Some(producer) = self.toolkit_producer {
            if let Some(qfmt) = crate::convert::classify_toolkit_tensor(producer, name) {
                let info = self.info.get(name).ok_or_else(|| {
                    Error::Backend(format!("tensor '{name}' not found in safetensors file"))
                })?;
                let start = self
                    .data_region_start
                    .checked_add(info.data_start)
                    .ok_or_else(|| Error::Backend("safetensors tensor offset overflow".into()))?;
                let len = (info.data_end - info.data_start) as usize;
                let raw_bytes = self.read_region(start, len)?;
                let elem_count: usize = info.shape().iter().product();

                let storage =
                    crate::convert::toolkit_to_storage(producer, qfmt).ok_or_else(|| {
                        Error::Backend(format!("no Storage mapping for toolkit format {qfmt:?}"))
                    })?;
                let reframe_bytes =
                    crate::convert::reframe_toolkit_bytes(qfmt, &raw_bytes, elem_count)?;
                let provenance = crate::convert::toolkit_to_provenance(producer, qfmt);

                return Ok(RawTensor {
                    bytes: reframe_bytes,
                    shape: info.shape(),
                    dtype: DType {
                        arith: grim_tensor::dtype::ArithType::F32,
                        storage,
                    },
                    provenance,
                });
            }
        }

        let info = self.info.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found in safetensors file"))
        })?;

        // DeepSeek-style block-FP8 arm: raw F8_E4M3 codes + separate
        // `weight_scale_inv` sibling dequant to F32 inline (see `fp8_block_fold`).
        if let Some(folded) = self.fp8_block_fold(name, &info) {
            return folded;
        }
        if let Some(e) = Self::bare_fp8_weight(name, &info) {
            return Err(e);
        }

        // Zero-copy slice of the mmap. `data_offsets` in the safetensors
        // header are relative to the data section, so add the section base.
        let start = self
            .data_region_start
            .checked_add(info.data_start)
            .ok_or_else(|| Error::Backend("safetensors tensor offset overflow".into()))?;
        let len = (info.data_end - info.data_start) as usize;
        let bytes = self.read_region(start, len)?;
        Ok(RawTensor {
            bytes,
            shape: info.shape(),
            dtype: info.grim_dtype()?,
            provenance: QuantProvenance::GrimNative,
        })
    }

    fn get_packed(&self, name: &str) -> Result<RawTensor> {
        if let Some(ref o) = self.ostquant {
            if o.tensors.contains_key(name) {
                return o.get_packed(name);
            }
        }
        if let Some(ref a) = self.awq {
            if a.tensors.contains_key(name) {
                return a.get_packed(name);
            }
        }
        if let Some(ref gptq) = self.gptq {
            if gptq.tensors.contains_key(name) {
                return gptq.get_packed(name);
            }
        }
        self.get(name)
    }

    fn meta(&self, name: &str) -> Result<TensorMeta> {
        if let Some(ref o) = self.ostquant {
            if o.tensors.contains_key(name) {
                return o.meta(name);
            }
        }
        if let Some(ref a) = self.awq {
            if a.tensors.contains_key(name) {
                return a.meta(name);
            }
        }
        if let Some(ref gptq) = self.gptq {
            if gptq.tensors.contains_key(name) {
                return gptq.meta(name);
            }
        }
        let info = self.info.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found in safetensors file"))
        })?;
        // A folded block-FP8 weight is served as a packed 128x128 FP8 blob, so
        // `meta` must declare the SAME dtype `get` returns. `WeightSource` reads
        // the dtype from `meta` and the bytes from `get`, so a disagreement here
        // makes the loader reinterpret packed codes as F32.
        if self.is_fp8_block(name, &info) {
            return Ok(TensorMeta {
                dtype: DType {
                    arith: ArithType::F32,
                    storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Block128),
                },
                provenance: QuantProvenance::GrimNative,
                shape: info.shape(),
                fusion_mask: 0,
            });
        }
        if let Some(e) = Self::bare_fp8_weight(name, &info) {
            return Err(e);
        }
        Ok(TensorMeta {
            dtype: info.grim_dtype()?,
            provenance: QuantProvenance::GrimNative,
            shape: info.shape(),
            fusion_mask: 0,
        })
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }
}

/// Native `.grim`-backed `TensorProvider`. Opens a file with the `GRIM\x01` magic header, parses the JSON
/// metadata layer and tensor registry, and lazily reads normals + outliers streams on `get()`.
pub struct GrimProvider {
    file: GrimFile,
    /// Memory-mapped file. Lazy normals/outliers reads slice directly from this (zero copy) via a
    /// per-call `Cursor`, so concurrent `get()` calls are lock-free instead of serializing behind a `Mutex<BufReader<File>>`.
    mmap: memmap2::Mmap,
}

impl GrimProvider {
    /// Open a native `.grim` file for reading.
    pub fn open(path: &str) -> Result<Self> {
        let f = File::open(path)
            .map_err(|e| Error::Backend(format!("cannot open .grim file '{path}': {e}")))?;
        let mut reader = BufReader::new(f);
        let file = GrimFile::read(&mut reader)?;

        // Reopen for lazy reads — the BufReader above was consumed by the parse.
        let f = File::open(path)
            .map_err(|e| Error::Backend(format!("cannot reopen .grim file '{path}': {e}")))?;
        let mmap = unsafe {
            memmap2::Mmap::map(&f)
                .map_err(|e| Error::Backend(format!("cannot mmap .grim file '{path}': {e}")))?
        };
        Ok(Self { file, mmap })
    }

    /// Access the parsed `.grim` metadata.
    pub fn grim_metadata(&self) -> &GrimMetadata {
        &self.file.metadata
    }

    /// Target execution wavefront size (32 or 64) declared by `.grim` metadata,
    /// mirroring [`GgufProvider::wavefront_size`] for native `.grim` files.
    pub fn wavefront_size(&self) -> u32 {
        self.file.metadata.wavefront_size
    }

    /// Embedded sidecar attachment index (mmproj / imatrix / MTP-draft GGUFs),
    /// parsed from the end-of-file GRIMATT trailer. Empty when the file carries
    /// no attachments (or was written by a pre-attachment writer).
    pub fn attachment_index(&self) -> Result<Vec<EmbeddedAttachment>> {
        parse_attachment_index(&self.mmap, 0)
    }

    /// Extract one embedded attachment by kind ("mmproj" | "imatrix" | "mtp"),
    /// SHA-256 verified. `Ok(None)` when the file does not embed that sidecar —
    /// the caller then falls back to a sibling file if one exists.
    pub fn read_attachment(&self, kind: &str) -> Result<Option<Vec<u8>>> {
        for att in self.attachment_index()? {
            if att.kind == kind {
                return attachment_bytes_from_buf(&self.mmap, &att).map(Some);
            }
        }
        Ok(None)
    }

    /// Extract an embedded attachment to `dest` (parent dirs created). When
    /// `dest` already exists it is SHA-checked against the trailer and only
    /// rewritten on mismatch, so repeated loads do not re-copy a multi-GB
    /// projector. Returns the destination path, or `Ok(None)` when the kind
    /// is not embedded.
    pub fn extract_attachment(
        &self,
        kind: &str,
        dest: &std::path::Path,
    ) -> Result<Option<std::path::PathBuf>> {
        let att = match self.attachment_index()?.iter().find(|a| a.kind == kind) {
            Some(a) => a.clone(),
            None => return Ok(None),
        };
        // Reuse an earlier extraction only when the on-disk copy still hashes
        // to the trailer's digest — a same-length corrupt file must not pass.
        if std::fs::read(dest)
            .ok()
            .is_some_and(|existing| crate::format::attachment_matches(&existing, &att))
        {
            return Ok(Some(dest.to_path_buf()));
        }
        let bytes = attachment_bytes_from_buf(&self.mmap, &att)?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Error::Backend(format!("cannot create {}: {e}", parent.display())))?;
        }
        std::fs::write(dest, &bytes)
            .map_err(|e| Error::Backend(format!("cannot write {}: {e}", dest.display())))?;
        Ok(Some(dest.to_path_buf()))
    }

    /// Look up the per-tensor capability extension for `name`, if any.
    /// Returns `None` for plain version-1 tensors that carry no extension declaration.
    pub fn ext_for(&self, name: &str) -> Option<&crate::spec::GrimTensorExt> {
        self.file
            .metadata
            .ext_entries
            .iter()
            .find(|e| e.tensor_name == name)
    }

    /// Access the tensor registry.
    pub fn tensors(&self) -> &[GrimTensorEntry] {
        &self.file.tensors
    }

    /// Read the outliers stream for a tensor (lazily, from disk).
    pub fn outliers(&self, name: &str) -> Result<Vec<crate::format::GrimOutlier>> {
        let entry = self
            .file
            .tensor(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in .grim file")))?;
        let mut reader = std::io::Cursor::new(&self.mmap[..]);
        read_outliers(&mut reader, entry)
    }

    /// Construct a `GgufTokenizer` from the GGUF metadata embedded in this `.grim` file during conversion.
    /// Returns an error if no GGUF metadata was embedded (e.g.
    pub fn tokenizer(&self) -> Result<crate::tokenizer::GgufTokenizer> {
        let meta = self
            .file
            .metadata
            .gguf_metadata
            .as_ref()
            .ok_or_else(|| Error::Backend("no embedded GGUF metadata in .grim file".into()))?;
        crate::tokenizer::GgufTokenizer::from_metadata(meta)
    }
}

impl TensorProvider for GrimProvider {
    fn get(&self, name: &str) -> Result<RawTensor> {
        let entry = self
            .file
            .tensor(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in .grim file")))?;
        let mut reader = std::io::Cursor::new(&self.mmap[..]);
        let bytes = read_normals(&mut reader, entry)?;

        // An explicit `grim.quant_overrides` entry names the tensor's true
        // scheme and wins over every path below. This is the mechanism by
        // which the Raven/Crow family round-trips through `.grim`: their
        // payloads are packed kernel layouts that `dtype_from_bitwidth` --
        // which sees only a bit count -- cannot reconstruct, and that the
        // ExtFp8/block-16 heuristic below would actively misdecode.
        if let Some(ov) = self.file.metadata.override_for(name) {
            let dt = crate::gguf::map_gguf_dtype_to_storage(ov.override_dtype);
            if !matches!(
                dt.storage,
                grim_tensor::dtype::Storage::Unsupported(_)
            ) {
                return Ok(RawTensor {
                    bytes,
                    shape: entry.shape.clone(),
                    dtype: dt,
                    provenance: QuantProvenance::GrimNative,
                });
            }
        }

        if let Some(ext) = self.ext_for(name) {
            let residual = ext.scale_size != 0
                || ext.backup1.bpw != 0
                || ext.backup2.bpw != 0
                || entry.outlier_count != 0;
            if residual {
                let outliers = if entry.outlier_count != 0 {
                    read_outliers_with_encoding(&mut reader, entry, ext.outlier_index_encoding)?
                } else {
                    Vec::new()
                };
                let mut primary_scale_bytes = Vec::new();
                if ext.scale_size != 0 {
                    // `scale_offset` is payload-relative; add payload_offset to get the absolute file position.
                    // If the region is outside the file (e.g.
                    let start = entry.payload_offset + ext.scale_offset;
                    if let Ok(seek_pos) = reader.seek(std::io::SeekFrom::Start(start)) {
                        if seek_pos == start {
                            let mut buf = vec![0u8; ext.scale_size as usize];
                            if reader.read_exact(&mut buf).is_ok() {
                                primary_scale_bytes = buf;
                            } else {
                                eprintln!(
                                    "[grim-format] scale region for '{name}' at offset {start} \
                                     could not be fully read (file too short) — proceeding without scale bytes"
                                );
                            }
                        } else {
                            eprintln!(
                                "[grim-format] scale offset {start} for '{name}' past EOF — \
                                 proceeding without scale bytes"
                            );
                        }
                    }
                }
                let provenance = QuantProvenance::WithResiduals {
                    outlier_count: outliers.len(),
                    outlier_indices_offset: entry.outlier_offset as usize,
                    outlier_values_offset: entry.outlier_offset as usize,
                    outlier_indices: outliers.iter().map(|o| o.index).collect(),
                    outlier_values_bits: outliers.iter().map(|o| o.value.to_bits()).collect(),
                    primary_scale_offset: ext.scale_offset as usize,
                    primary_scale_size: ext.scale_size as usize,
                    primary_row_scale_dtype: ext.row_scale_dtype as u8,
                    primary_scale_bytes,
                    backup1_bpw: ext.backup1.bpw,
                    backup1_codes_offset: ext.backup1.codes_offset as usize,
                    backup1_scale_offset: ext.backup1.scale_offset as usize,
                    backup2_bpw: ext.backup2.bpw,
                    backup2_codes_offset: ext.backup2.codes_offset as usize,
                    backup2_scale_offset: ext.backup2.scale_offset as usize,
                };
                return Ok(RawTensor {
                    bytes,
                    shape: entry.shape.clone(),
                    dtype: DType {
                        arith: grim_tensor::dtype::ArithType::U8,
                        storage: Storage::ResidualPacked(
                            grim_tensor::dtype::ResidualPackedConfig {
                                bpw: ext.default_bpw.max(entry.base_bitwidth),
                            },
                        ),
                    },
                    provenance,
                });
            }
        }

        // P2-WI-1: if the per-tensor extension declares Fp8 block-scale mode (row_scale_dtype = Fp8, block_size = 16), dequantize on the fly to F32 instead of returning the raw packed bytes.
        // This is the single dispatch hook; all other metadata fields are passed through unchanged.
        if let Some(ext) = self.ext_for(name) {
            if ext.row_scale_dtype == crate::spec::RowScaleDtype::Fp8 && ext.block_size == 16 {
                // Total element count = product of shape dimensions.
                let num_values: usize = entry.shape.iter().product();
                let f32_vals = if entry.base_bitwidth == 4 {
                    grim_quant::dequant_fp4_block16(&bytes, num_values).map_err(|e| {
                        Error::Backend(format!("dequant_fp4_block16 for '{name}': {e}"))
                    })?
                } else {
                    // 8-bit FP8 block-scale (and any other bitwidth) falls to fp8 path.
                    grim_quant::dequant_fp8_block16(&bytes, num_values).map_err(|e| {
                        Error::Backend(format!("dequant_fp8_block16 for '{name}': {e}"))
                    })?
                };
                // Repack f32 values to bytes for the RawTensor carrier.
                let mut out_bytes = Vec::with_capacity(f32_vals.len() * 4);
                for v in &f32_vals {
                    out_bytes.extend_from_slice(&v.to_le_bytes());
                }
                return Ok(RawTensor {
                    bytes: out_bytes,
                    shape: entry.shape.clone(),
                    dtype: DType::F32,
                    provenance: QuantProvenance::GrimNative,
                });
            }
        }

        // Legacy / plain path: return packed bytes with bitwidth-derived dtype.
        Ok(RawTensor {
            bytes,
            shape: entry.shape.clone(),
            dtype: dtype_from_bitwidth(entry.base_bitwidth),
            provenance: QuantProvenance::GrimNative,
        })
    }

    fn provider_kind(&self) -> &'static str {
        "GrimProvider(.grim payloads)"
    }

    fn meta(&self, name: &str) -> Result<TensorMeta> {
        let entry = self
            .file
            .tensor(name)
            .ok_or_else(|| Error::Backend(format!("tensor '{name}' not found in .grim file")))?;
        let fusion_mask = self.ext_for(name).map(|ext| ext.fusion_mask).unwrap_or(0);
        // `meta` mirrors the override resolution in `get`: without it, a
        // WhiteRaven tensor reports Q80 here while `get` returns the blocked
        // dtype, and every consumer that trusts meta for layout decisions
        // dispatches the wrong kernel.
        let dt = self
            .file
            .metadata
            .override_for(name)
            .map(|ov| crate::gguf::map_gguf_dtype_to_storage(ov.override_dtype))
            .filter(|dt| {
                !matches!(
                    dt.storage,
                    grim_tensor::dtype::Storage::Unsupported(_)
                )
            })
            .unwrap_or_else(|| dtype_from_bitwidth(entry.base_bitwidth));
        Ok(TensorMeta {
            dtype: dt,
            provenance: QuantProvenance::GrimNative,
            shape: entry.shape.clone(),
            fusion_mask,
        })
    }
}

/// Map a `.grim` base bitwidth to the arithmetic `DType` used for dequant.
/// The packed normals are stored at `base_bitwidth` bits per weight; the arithmetic type is always.
fn dtype_from_bitwidth(base_bitwidth: u8) -> DType {
    match base_bitwidth {
        16 => DType::F16,
        8 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q80),
        },
        4 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp4),
        },
        3 | 2 => DType {
            arith: grim_tensor::ArithType::F32,
            storage: Storage::KQuant(KQuantScheme::Q2K),
        },
        _ => DType::F32,
    }
}

// ---------- Remapping Tensor Provider ---------- Wraps a `TensorProvider` and remaps tensor names using a provided mapping function.
// Useful for loading checkpoints with different naming conventions (e.g., Hugging Face → GGUF).
pub struct RemappingTensorProvider<'a> {
    inner: &'a dyn TensorProvider,
    remap: Box<dyn Fn(&str) -> String + Send + Sync + 'a>,
}

impl<'a> RemappingTensorProvider<'a> {
    pub fn new(
        inner: &'a dyn TensorProvider,
        remap: impl Fn(&str) -> String + Send + Sync + 'a,
    ) -> Self {
        Self {
            inner,
            remap: Box::new(remap),
        }
    }
}

impl<'a> TensorProvider for RemappingTensorProvider<'a> {
    fn get(&self, name: &str) -> Result<RawTensor> {
        let mapped = (self.remap)(name);
        self.inner.get(&mapped)
    }

    fn get_packed(&self, name: &str) -> Result<RawTensor> {
        let mapped = (self.remap)(name);
        if name.contains("ffn_gate_exps") {
            static ONCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if ONCE.load(std::sync::atomic::Ordering::Relaxed) < 2 {
                eprintln!(
                    "[remap] get_packed('{name}') -> '{mapped}' via {}",
                    self.inner.provider_kind()
                );
                let _ = ONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.inner.get_packed(&mapped)
    }
    fn provider_kind(&self) -> &'static str {
        self.inner.provider_kind()
    }

    fn get_packed_sharded(
        &self,
        name: &str,
        dim: usize,
        rank: usize,
        world_size: usize,
    ) -> Result<RawTensor> {
        let mapped = (self.remap)(name);
        self.inner
            .get_packed_sharded(&mapped, dim, rank, world_size)
    }

    fn meta(&self, name: &str) -> Result<TensorMeta> {
        let mapped = (self.remap)(name);
        self.inner.meta(&mapped)
    }

    fn source_path(&self) -> Option<&str> {
        self.inner.source_path()
    }

    fn get_range(&self, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        let mapped = (self.remap)(name);
        self.inner.get_range(&mapped, start, len)
    }

    fn tensor_names(&self) -> Vec<String> {
        // Enumerate under the remapped (loader-side) names so a `WeightSource` prefetch keyed by
        // those names lines up with the `full_name` keys the loader actually requests.
        self.inner
            .tensor_names()
            .into_iter()
            .map(|n| (self.remap)(&n))
            .collect()
    }
}

pub struct SplitGgufProvider {
    shards: Vec<GgufProvider>,
    tensor_map: HashMap<String, usize>,
    total_expected_tensors: usize,
    primary_path: String,
}

impl std::fmt::Debug for SplitGgufProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitGgufProvider")
            .field("shards", &self.shards.len())
            .field("tensors", &self.tensor_map.len())
            .field("total_expected_tensors", &self.total_expected_tensors)
            .finish()
    }
}

impl SplitGgufProvider {
    pub fn open(primary_path: &str) -> Result<Self> {
        let primary = GgufProvider::open(primary_path)?;
        let primary_arch = primary.architecture().unwrap_or("").to_string();

        let split_count = primary
            .metadata("split.count")
            .and_then(|v| v.as_u32())
            .unwrap_or(1) as usize;

        let expected_tensors = primary
            .metadata("split.tensors.count")
            .and_then(|v| v.as_u32())
            .map(|v| v as usize)
            .unwrap_or_else(|| primary.tensor_names().len());

        let mut shards_by_no: HashMap<usize, GgufProvider> = HashMap::new();
        let primary_no = primary
            .metadata("split.no")
            .and_then(|v| v.as_u32())
            .unwrap_or(0) as usize;
        shards_by_no.insert(primary_no, primary);

        // Header-driven companion search: supports 1 (monolithic), 2 (dual shard), or 3..6+ shards
        if split_count > 1 {
            let primary_file = std::path::Path::new(primary_path);
            let parent = primary_file.parent().unwrap_or(std::path::Path::new("."));

            for entry in std::fs::read_dir(parent).map_err(|e| Error::Backend(e.to_string()))? {
                let entry = entry.map_err(|e| Error::Backend(e.to_string()))?;
                let path = entry.path();
                let path_str = path.to_str().unwrap_or("");
                if path_str.ends_with(".gguf") && path_str != primary_path {
                    if let Ok(companion) = GgufProvider::open(path_str) {
                        // Split shards may carry only split.* metadata, with no
                        // general.architecture at all (e.g. a standalone
                        // n-gram/PLE table shard). Pair by split declaration:
                        // accept a companion whose architecture is absent or
                        // matches, and whose split.count agrees when declared.
                        let arch_ok = match companion.architecture() {
                            Some(comp_arch) => comp_arch == primary_arch,
                            None => true,
                        };
                        let count_ok = companion
                            .metadata("split.count")
                            .and_then(|v| v.as_u32())
                            .map(|c| c as usize == split_count)
                            .unwrap_or(true);
                        if arch_ok && count_ok {
                            if let Some(no_val) =
                                companion.metadata("split.no").and_then(|v| v.as_u32())
                            {
                                // First shard wins. The primary is inserted before
                                // the scan, and two unrelated models of the same
                                // architecture in one directory would otherwise
                                // silently evict each other's shard 0.
                                shards_by_no.entry(no_val as usize).or_insert(companion);
                            }
                        }
                    }
                }
            }

            if shards_by_no.len() < split_count {
                return Err(Error::Backend(format!(
                    "SplitGgufProvider: expected {} shards for architecture '{}', but found {}",
                    split_count,
                    primary_arch,
                    shards_by_no.len()
                )));
            }
        }

        let mut ordered_shards = Vec::with_capacity(shards_by_no.len());
        for i in 0..shards_by_no.len() {
            let shard = shards_by_no.remove(&i).ok_or_else(|| {
                Error::Backend(format!("SplitGgufProvider: missing split index {i}"))
            })?;
            ordered_shards.push(shard);
        }

        let mut tensor_map = HashMap::new();
        for (shard_idx, shard) in ordered_shards.iter().enumerate() {
            for name in shard.tensor_names() {
                tensor_map.entry(name).or_insert(shard_idx);
            }
        }

        if split_count > 1 && tensor_map.len() != expected_tensors {
            return Err(Error::Backend(format!(
                "SplitGgufProvider: expected {} tensors from split.tensors.count, but mapped {}",
                expected_tensors,
                tensor_map.len()
            )));
        }

        Ok(Self {
            shards: ordered_shards,
            tensor_map,
            total_expected_tensors: expected_tensors,
            primary_path: primary_path.to_string(),
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn total_expected_tensors(&self) -> usize {
        self.total_expected_tensors
    }

    pub fn metadata(&self, key: &str) -> Option<&crate::gguf::GgufValue> {
        self.shards.first().and_then(|s| s.metadata(key))
    }

    pub fn architecture(&self) -> Option<&str> {
        self.shards.first().and_then(|s| s.architecture())
    }

    pub fn tokenizer(&self) -> Result<crate::tokenizer::GgufTokenizer> {
        self.shards
            .first()
            .ok_or_else(|| Error::Backend("SplitGgufProvider has no shards".into()))
            .and_then(|s| s.tokenizer())
    }
}

impl TensorProvider for SplitGgufProvider {
    fn get(&self, name: &str) -> Result<RawTensor> {
        let idx = self.tensor_map.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found across GGUF splits"))
        })?;
        self.shards[*idx].get(name)
    }

    fn get_packed(&self, name: &str) -> Result<RawTensor> {
        let idx = self.tensor_map.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found across GGUF splits"))
        })?;
        self.shards[*idx].get_packed(name)
    }

    fn meta(&self, name: &str) -> Result<TensorMeta> {
        let idx = self.tensor_map.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found across GGUF splits"))
        })?;
        self.shards[*idx].meta(name)
    }

    fn source_path(&self) -> Option<&str> {
        Some(&self.primary_path)
    }

    fn get_range(&self, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
        let idx = self.tensor_map.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found across GGUF splits"))
        })?;
        self.shards[*idx].get_range(name, start, len)
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensor_map.keys().cloned().collect()
    }

    fn get_packed_sharded(
        &self,
        name: &str,
        dim: usize,
        rank: usize,
        world_size: usize,
    ) -> Result<RawTensor> {
        let idx = self.tensor_map.get(name).ok_or_else(|| {
            Error::Backend(format!("tensor '{name}' not found across GGUF splits"))
        })?;
        self.shards[*idx].get_packed_sharded(name, dim, rank, world_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::Write;

    use crate::gguf::{GGUF_MAGIC, GGUF_VERSION, GgufValue};

    /// Build a minimal GGUF byte stream with the given metadata KV pairs and zero tensors.
    /// Used by tprov accessor tests to exercise `GgufProvider::open` against real serialized bytes.
    fn write_minimal_gguf_bytes(metadata: &HashMap<&str, GgufValue>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.write_all(&GGUF_MAGIC.to_le_bytes())
            .expect("write magic");
        buf.write_all(&GGUF_VERSION.to_le_bytes())
            .expect("write version");
        buf.write_all(&0u64.to_le_bytes())
            .expect("write tensor count");
        buf.write_all(&(metadata.len() as u64).to_le_bytes())
            .expect("write metadata kv count");

        for (key, value) in metadata {
            let key_bytes = key.as_bytes();
            buf.write_all(&(key_bytes.len() as u64).to_le_bytes())
                .expect("write key len");
            buf.write_all(key_bytes).expect("write key bytes");

            match value {
                GgufValue::String(s) => {
                    buf.write_all(&8u32.to_le_bytes())
                        .expect("write string tag");
                    let s_bytes = s.as_bytes();
                    buf.write_all(&(s_bytes.len() as u64).to_le_bytes())
                        .expect("write string len");
                    buf.write_all(s_bytes).expect("write string bytes");
                }
                GgufValue::Array(items) => {
                    // GGUF array: tag=9, element_tag=8 (string), count=items.len(), then each string.
                    // Note: each array element re-emits its own tag (matches `read_gguf_value`).
                    buf.write_all(&9u32.to_le_bytes()).expect("write array tag");
                    buf.write_all(&8u32.to_le_bytes())
                        .expect("write array elem string tag");
                    buf.write_all(&(items.len() as u64).to_le_bytes())
                        .expect("write array count");
                    for item in items {
                        if let GgufValue::String(s) = item {
                            let s_bytes = s.as_bytes();
                            buf.write_all(&(s_bytes.len() as u64).to_le_bytes())
                                .expect("write elem string len");
                            buf.write_all(s_bytes).expect("write elem string bytes");
                        } else {
                            panic!("test helper only supports string array elements, got {item:?}");
                        }
                    }
                }
                other => {
                    panic!("test helper currently supports only string/array values, got {other:?}")
                }
            }
        }

        buf
    }

    /// Round-trip: write the byte stream to a temp file and open via `GgufProvider::open`.
    fn open_provider_from_metadata(metadata: HashMap<&str, GgufValue>) -> GgufProvider {
        let bytes = write_minimal_gguf_bytes(&metadata);
        let dir = tempfile::tempdir().expect("create tempdir");
        let path = dir.path().join("tiny.gguf");
        std::fs::write(&path, &bytes).expect("write gguf file");
        let provider = GgufProvider::open(path.to_str().unwrap()).expect("open gguf");
        // Keep the tempdir alive for the lifetime of the test by leaking it.
        std::mem::forget(dir);
        provider
    }

    #[test]
    fn train_quant_mode_returns_none_for_plain_gguf() {
        let provider = open_provider_from_metadata(HashMap::new());
        assert_eq!(provider.train_quant_mode(), None);
    }

    #[test]
    fn train_quant_mode_parses_bf16() {
        let mut meta = HashMap::new();
        meta.insert("grim.train.quant_mode", GgufValue::String("bf16".into()));
        let provider = open_provider_from_metadata(meta);
        assert_eq!(provider.train_quant_mode(), Some(GrimTrainQuantMode::Bf16));
    }

    #[test]
    fn rocm_fusion_ops_empty_for_plain_gguf() {
        let provider = open_provider_from_metadata(HashMap::new());
        assert!(provider.rocm_fusion_ops().is_empty());
    }

    #[test]
    fn has_rmsnorm_matmul_fusion_via_rocm_ops() {
        let mut meta = HashMap::new();
        meta.insert(
            "grim.rocm.fusion_ops",
            GgufValue::Array(vec![GgufValue::String("rmsnorm_matmul".into())]),
        );
        let provider = open_provider_from_metadata(meta);
        assert!(provider.has_rmsnorm_matmul_fusion());
        assert!(!provider.has_qkv_attention_fusion());
    }

    #[test]
    fn has_qkv_attention_fusion_via_train_ops() {
        let mut meta = HashMap::new();
        meta.insert(
            "grim.train.fusion_ops",
            GgufValue::Array(vec![GgufValue::String("qkv_attention".into())]),
        );
        let provider = open_provider_from_metadata(meta);
        assert!(provider.has_qkv_attention_fusion());
        assert!(!provider.has_rmsnorm_matmul_fusion());
    }

    #[test]
    fn rocm_fusion_ops_returns_empty_slice_for_unknown_string() {
        let mut meta = HashMap::new();
        meta.insert(
            "grim.rocm.fusion_ops",
            GgufValue::Array(vec![GgufValue::String("not_a_real_op".into())]),
        );
        let provider = open_provider_from_metadata(meta);
        assert!(provider.rocm_fusion_ops().is_empty());
    }

    #[test]
    fn test_dtype_from_gguf_block_mappings() {
        use crate::gguf::GgufDType;
        use grim_tensor::dtype::{KQuantScheme, Storage};

        let d_q4k = super::dtype_from_gguf(GgufDType::Q4K);
        assert_eq!(d_q4k.storage, Storage::KQuant(KQuantScheme::Q4K));

        let d_q5k = super::dtype_from_gguf(GgufDType::Q5K);
        assert_eq!(d_q5k.storage, Storage::KQuant(KQuantScheme::Q5K));

        let d_q6k = super::dtype_from_gguf(GgufDType::Q6K);
        assert_eq!(d_q6k.storage, Storage::KQuant(KQuantScheme::Q6K));

        let d_q80 = super::dtype_from_gguf(GgufDType::Q8_0);
        assert_eq!(d_q80.storage, Storage::KQuant(KQuantScheme::Q80));
    }

    /// Write a minimal native `.grim` file to a temp path, then open it
    /// with `GrimProvider` and verify `meta`/`get` round-trip the registry.
    fn write_minimal_grim_file(path: &std::path::Path) {
        use crate::format::{GrimFile, GrimHeader, GrimTensorEntry};
        use crate::gguf::{GrimMetadata, GrimRocmlProfile};
        use std::collections::HashMap;
        use std::io::Cursor;

        let metadata = GrimMetadata {
            magic: Some("grim-v1".into()),
            quant_version: Some(1),
            rocml_profile: GrimRocmlProfile::Rdna3,
            wavefront_size: 64,
            target_gcn: Some("gfx1100".into()),
            ..Default::default()
        };

        let tensor = GrimTensorEntry {
            name: "layer.0.weight".into(),
            shape: vec![4, 4],
            base_bitwidth: 4,
            payload_offset: 0,
            payload_size: 16, // 16 elements * 4 bits / 8 = 8 bytes, padded
            outlier_count: 1,
            outlier_offset: 0,
            ..Default::default()
        };

        let grim_file = GrimFile {
            header: GrimHeader::new(1, 0),
            metadata,
            tensors: vec![tensor.clone()],
            tensors_by_name: HashMap::new(),
            kv_blobs: HashMap::new(),
            wave: crate::format::WaveSize::W64,
        };

        let mut buf = Vec::new();
        let mut cursor = Cursor::new(&mut buf);
        let written = grim_file.write(&mut cursor).unwrap();
        let entry = &written[0];
        let normals_bytes = entry.payload_size as usize;

        // Pad from buf end to payload_offset, append normals, then the single outlier.
        let current_len = buf.len();
        if (current_len as u64) < entry.payload_offset {
            buf.resize(entry.payload_offset as usize, 0u8);
        }
        buf.resize(buf.len() + normals_bytes, 0u8);
        let outlier = crate::format::GrimOutlier {
            index: 0,
            value: 1.0,
        };
        buf.extend_from_slice(&outlier.encode());

        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn grim_provider_opens_native_file_and_reads_meta() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        write_minimal_grim_file(&path);

        let provider = GrimProvider::open(path.to_str().unwrap()).unwrap();
        assert_eq!(provider.grim_metadata().magic.as_deref(), Some("grim-v1"));
        assert_eq!(
            provider.grim_metadata().target_gcn.as_deref(),
            Some("gfx1100")
        );

        let meta = provider.meta("layer.0.weight").unwrap();
        assert_eq!(meta.shape, vec![4, 4]);
    }

    #[test]
    fn grim_provider_reads_normals_and_outliers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        write_minimal_grim_file(&path);

        let provider = GrimProvider::open(path.to_str().unwrap()).unwrap();
        let tensor = provider.get("layer.0.weight").unwrap();
        assert_eq!(tensor.shape, vec![4, 4]);
        assert!(!tensor.bytes.is_empty());

        let outliers = provider.outliers("layer.0.weight").unwrap();
        assert_eq!(outliers.len(), 1);
        assert_eq!(outliers[0].index, 0);
        assert!((outliers[0].value - 1.0).abs() < 1e-2);
    }


    #[test]
    fn grim_provider_reads_and_extracts_embedded_attachments() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        write_minimal_grim_file(&path);

        // Append two sidecars the way the oxidizer does: after all payloads.
        let mmproj = vec![0xABu8; 512];
        let mtp = b"mtp-draft-gguf-bytes".to_vec();
        {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            let n = crate::format::write_attachments(
                &mut f,
                &[
                    ("mmproj".to_string(), mmproj.clone()),
                    ("mtp".to_string(), mtp.clone()),
                ],
            )
            .unwrap();
            assert_eq!(n, 2);
        }

        let provider = GrimProvider::open(path.to_str().unwrap()).unwrap();
        let idx = provider.attachment_index().unwrap();
        assert_eq!(idx.len(), 2);
        assert_eq!(idx[0].kind, "mmproj");
        assert_eq!(idx[1].kind, "mtp");

        assert_eq!(
            provider.read_attachment("mmproj").unwrap(),
            Some(mmproj.clone())
        );
        assert_eq!(provider.read_attachment("mtp").unwrap(), Some(mtp.clone()));
        assert_eq!(provider.read_attachment("imatrix").unwrap(), None);

        // Extraction: exact bytes land on disk; a second call reuses them.
        let dest = dir.path().join("sidecars").join("mmproj.gguf");
        let extracted = provider
            .extract_attachment("mmproj", &dest)
            .unwrap()
            .expect("mmproj embedded");
        assert_eq!(extracted, dest);
        assert_eq!(std::fs::read(&dest).unwrap(), mmproj);
        provider.extract_attachment("mmproj", &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), mmproj);

        // A same-length corrupt extraction is detected and repaired.
        std::fs::write(&dest, vec![0u8; mmproj.len()]).unwrap();
        provider.extract_attachment("mmproj", &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), mmproj);

        // A kind that is not embedded yields None even with a dest.
        let none = provider
            .extract_attachment("imatrix", &dir.path().join("im.gguf"))
            .unwrap();
        assert_eq!(none, None);
    }

    #[test]
    fn grim_provider_attachment_index_empty_without_trailer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        write_minimal_grim_file(&path);
        let provider = GrimProvider::open(path.to_str().unwrap()).unwrap();
        assert!(provider.attachment_index().unwrap().is_empty());
        assert_eq!(provider.read_attachment("mmproj").unwrap(), None);
    }

    #[test]
    fn grim_provider_rejects_unknown_tensor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.grim");
        write_minimal_grim_file(&path);

        let provider = GrimProvider::open(path.to_str().unwrap()).unwrap();
        assert!(provider.get("nonexistent").is_err());
        assert!(provider.meta("nonexistent").is_err());
    }

    /// P0-WI-2 (WI-F2) regression: a plain (non-quantized) safetensors file must round-trip with `GrimNative` provenance and unchanged bytes.
    /// This guards the plain path while GPTQ `.qweight` groups are delegated to `GptqProvider` (which stamps.
    #[test]
    fn plain_safetensors_keeps_grim_native_provenance() {
        // Header: one F32 tensor "w" of shape [4] (16 bytes), no metadata.
        let header = r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let header_len = header.len() as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        // 4 × f32 little-endian.
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plain.safetensors");
        std::fs::write(&path, &bytes).unwrap();

        let provider = SafetensorsProvider::open(path.to_str().unwrap()).unwrap();
        let meta = provider.meta("w").unwrap();
        assert_eq!(
            meta.provenance,
            QuantProvenance::GrimNative,
            "plain safetensors tensors must stay GrimNative"
        );
        assert_eq!(meta.dtype, DType::F32);

        let raw = provider.get("w").unwrap();
        assert_eq!(raw.provenance, QuantProvenance::GrimNative);
        assert_eq!(raw.shape, vec![4]);
        assert_eq!(raw.bytes.len(), 16);
        // Bytes are read verbatim — no silent reinterpretation.
        let read_back: Vec<f32> = raw
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(read_back, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// Verifies `RemappingTensorProvider` translates tensor name queries correctly.
    #[test]
    fn test_remapping_tensor_provider_name_translation() {
        let header = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let header_len = header.len() as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        std::fs::write(&path, &bytes).unwrap();

        let inner = SafetensorsProvider::open(path.to_str().unwrap()).unwrap();
        let remapped = RemappingTensorProvider::new(&inner, |name| {
            if name == "blk.0.attn_q.weight" {
                "model.layers.0.self_attn.q_proj.weight".to_string()
            } else {
                name.to_string()
            }
        });

        let meta = remapped
            .meta("blk.0.attn_q.weight")
            .expect("mapped meta lookup");
        assert_eq!(meta.shape, vec![2, 2]);

        let raw = remapped
            .get("blk.0.attn_q.weight")
            .expect("mapped get lookup");
        assert_eq!(raw.bytes.len(), 16);
    }

    /// DeepSeek-style block-FP8 arm: an F8_E4M3 weight with a separate
    /// `weight_scale_inv` F32 sibling must dequant to F32 inline
    /// (`w[i][j] = fp8(code[i][j]) * scale_inv[i/BR][j/BC]`), and an F8_E4M3
    /// weight WITHOUT the sibling must still fail loudly (unsupported dtype).
    /// `get` and `meta` must never disagree on a quantized weight's dtype.
    fn raw_dtype_of(p: &SafetensorsProvider, name: &str) -> DType {
        p.get(name).unwrap().dtype
    }

    #[test]
    fn fp8_block_fold_dequants_with_sibling_and_fails_without() {
        // 2x4 fp8 codes, 2x2 f32 scale_inv (128x128 layout scaled down 64x).
        // codes[0] = 0x38 (1.0), codes[1] = 0x3C (1.5), codes[2] = 0xC0 (-2.0),
        // codes[3] = 0x00 (0.0); row 1: 0x38, 0x38, 0x3C, 0x38.
        let codes: [u8; 8] = [0x38, 0x3C, 0xC0, 0x00, 0x38, 0x38, 0x3C, 0x38];
        let scales: [f32; 4] = [2.0, 4.0, 1.0, 8.0];
        let header = format!(
            r#"{{"w.weight":{{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]}},"w.weight_scale_inv":{{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]}}}}"#
        );
        let header_len = header.len() as u64;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&codes);
        for v in scales {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fp8.safetensors");
        std::fs::write(&path, &bytes).unwrap();

        let provider = SafetensorsProvider::open(path.to_str().unwrap()).unwrap();

        let meta = provider.meta("w.weight").unwrap();
        // The fold packs rather than dequantizes, so the weight stays FP8-resident.
        // `meta` and `get` must agree, or the loader reinterprets codes as F32.
        assert_eq!(
            meta.dtype,
            DType {
                arith: ArithType::F32,
                storage: Storage::Block(grim_tensor::dtype::BlockDtype::Fp8Block128),
            },
            "block-FP8 fold must report the packed dtype"
        );
        assert_eq!(raw_dtype_of(&provider, "w.weight"), meta.dtype);
        let raw = provider.get("w.weight").unwrap();
        assert_eq!(raw.shape, vec![2, 4]);
        // Exact packed layout: 20-byte header (magic, out, in, grid rows/cols)
        // + the 2x2 f32 scale grid + 8 raw codes. A real 1024x1024 weight is
        // 1 MiB of codes + 256 B of scales, versus 4 MiB for the F32 fold.
        assert_eq!(
            raw.bytes.len(),
            20 + 2 * 2 * 4 + 8,
            "packed blob must be header + scale grid + codes, nothing expanded"
        );
        // Unpacking must reproduce the old F32 fold EXACTLY, bit for bit:
        // w[i][j] = fp8(code) * scale_inv[i/2][j/2], row 0 scales (2.0, 4.0),
        // row 1 scales (1.0, 8.0).
        let w = grim_quant::dequant_fp8_block128(&raw.bytes).unwrap();
        let expect: [f32; 8] = [
            1.0 * 2.0,
            1.5 * 2.0,
            -2.0 * 4.0,
            0.0 * 4.0,
            1.0 * 1.0,
            1.0 * 1.0,
            1.5 * 8.0,
            1.0 * 8.0,
        ];
        assert_eq!(w.len(), expect.len(), "dequant length must match the fold");
        for (i, (got, want)) in w.iter().zip(expect.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "w[{i}] = {got}, expected {want} (bit-exact vs the F32 fold)"
            );
        }

        // Without the sibling, the F8_E4M3 tag must still fail loudly.
        let header_bare = r#"{"w.weight":{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]}}"#;
        let header_len_bare = header_bare.len() as u64;
        let mut bytes_bare = Vec::new();
        bytes_bare.extend_from_slice(&header_len_bare.to_le_bytes());
        bytes_bare.extend_from_slice(header_bare.as_bytes());
        bytes_bare.extend_from_slice(&codes);
        let dir_bare = tempfile::tempdir().unwrap();
        let path_bare = dir_bare.path().join("fp8_bare.safetensors");
        std::fs::write(&path_bare, &bytes_bare).unwrap();
        let provider_bare = SafetensorsProvider::open(path_bare.to_str().unwrap()).unwrap();
        assert!(
            provider_bare.get("w.weight").is_err(),
            "F8_E4M3 without weight_scale_inv must fail loudly, not dequant unscaled"
        );
        assert!(
            provider_bare.meta("w.weight").is_err(),
            "meta must agree with get: an unscaled F8_E4M3 weight has no dtype"
        );
    }

    #[test]
    fn remapping_tensor_provider_forwards_source_path_and_get_range() {
        struct StubProvider {
            path: String,
        }
        impl TensorProvider for StubProvider {
            fn get(&self, _name: &str) -> Result<RawTensor> {
                unreachable!()
            }
            fn meta(&self, _name: &str) -> Result<TensorMeta> {
                unreachable!()
            }
            fn tensor_names(&self) -> Vec<String> {
                vec!["inner.weight".to_string()]
            }
            fn source_path(&self) -> Option<&str> {
                Some(&self.path)
            }
            fn get_range(&self, name: &str, start: u64, len: u64) -> Result<Vec<u8>> {
                assert_eq!(name, "inner.weight");
                assert_eq!(start, 4);
                assert_eq!(len, 3);
                Ok(vec![10, 20, 30])
            }
        }

        let inner = StubProvider {
            path: "/models/qwen4-00001-of-00002.gguf".to_string(),
        };
        let remapped = RemappingTensorProvider::new(&inner, |n| {
            if n == "outer.weight" {
                "inner.weight".to_string()
            } else {
                n.to_string()
            }
        });
        assert_eq!(
            remapped.source_path(),
            Some("/models/qwen4-00001-of-00002.gguf"),
            "RemappingTensorProvider must forward source_path() so OffloadedPleTable and ExpertOffloadBanks stay SSD/mmap-backed"
        );
        assert_eq!(
            remapped.get_range("outer.weight", 4, 3).unwrap(),
            vec![10, 20, 30],
            "RemappingTensorProvider must forward get_range() with remapped tensor name"
        );
    }
}
