//! Serving, execution routing, memory, and graph capture operations for `CudaDevice`.

use std::ffi::c_void;

use grim_tensor::dtype::{ArithType, DType};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, CollectiveOps, GraphCaptureOps, MemoryOps, Shape};

use crate::device::cuda_device::CudaDevice;
use crate::device::handles::{
    cuLaunchKernel, cuModuleGetFunction, cudaMemcpy, cudaMemcpyAsync, cudaMemcpyDeviceToDevice,
    cudaMemcpyDeviceToHost, cudaMemcpyHostToDevice, cudaMemcpyPeer, cudaSetDevice,
    cudaStreamSynchronize, cudaSuccess,
};
use crate::device::jit_cache::compile_and_load_kernel;
use crate::kernels::device_sampler::SAMPLER_BLOCK;
use crate::kernels::registry::KernelId;
use crate::memory::storage::CudaStorage;

impl CudaDevice {
    pub fn launch_speculative_rejection_sample(
        &self,
        target_probs_storage: &CudaStorage,
        draft_probs_storage: &CudaStorage,
        draft_tokens_storage: &CudaStorage,
        uniform_rands_storage: &CudaStorage,
        accepted_tokens_storage: &CudaStorage,
        accepted_lens_storage: &CudaStorage,
        batch_size: usize,
        num_draft_tokens: usize,
        vocab_size: usize,
    ) -> Result<()> {
        let tp_ptr = target_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: target_probs has no device ptr".into()))?;
        let dp_ptr = draft_probs_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_probs has no device ptr".into()))?;
        let dt_ptr = draft_tokens_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: draft_tokens has no device ptr".into()))?;
        let ur_ptr = uniform_rands_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: uniform_rands has no device ptr".into()))?;
        let at_ptr = accepted_tokens_storage.device_ptr.ok_or_else(|| {
            Error::Backend("spec_sample: accepted_tokens has no device ptr".into())
        })?;
        let al_ptr = accepted_lens_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("spec_sample: accepted_lens has no device ptr".into()))?;

        let module = compile_and_load_kernel(
            KernelId::SPECULATIVE_REJECTION_SAMPLE.source(),
            self.ordinal,
        )?;
        let mut kernel: *mut c_void = std::ptr::null_mut();
        let name = std::ffi::CString::new(KernelId::SPECULATIVE_REJECTION_SAMPLE.name()).unwrap();
        unsafe {
            let res = cuModuleGetFunction(&mut kernel, module, name.as_ptr());
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuModuleGetFunction failed for {}: {res}",
                    KernelId::SPECULATIVE_REJECTION_SAMPLE.name()
                )));
            }

            let mut tp = tp_ptr as *mut c_void;
            let mut dp = dp_ptr as *mut c_void;
            let mut dt = dt_ptr as *mut c_void;
            let mut ur = ur_ptr as *mut c_void;
            let mut at = at_ptr as *mut c_void;
            let mut al = al_ptr as *mut c_void;
            let mut bs = batch_size as i32;
            let mut ndt = num_draft_tokens as i32;
            let mut vs = vocab_size as i32;

            let mut args: [*mut c_void; 9] = [
                &mut tp as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut dt as *mut _ as *mut c_void,
                &mut ur as *mut _ as *mut c_void,
                &mut at as *mut _ as *mut c_void,
                &mut al as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void,
                &mut ndt as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
            ];

            let res = cuLaunchKernel(
                kernel,
                batch_size as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            );
            if res != 0 {
                return Err(Error::Backend(format!(
                    "cuLaunchKernel failed for {}: {res}",
                    KernelId::SPECULATIVE_REJECTION_SAMPLE.name()
                )));
            }
        }
        Ok(())
    }

    /// Device pointer to the `[vocab]` f32 tail of a logits storage.
    ///
    /// The engine's logits table can be wider than the model vocabulary; the
    /// host-side CPU sampler slices to the LAST `vocab` entries, so the device
    /// path mirrors that exactly instead of sampling from the first row.
    fn sampler_logits_ptr(logits: &CudaStorage, vocab: usize) -> Result<*mut c_void> {
        let needed = vocab
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| Error::Backend("sampler: vocab byte size overflow".into()))?;
        if logits.bytes() < needed {
            return Err(Error::Backend(format!(
                "sampler: logits hold {} bytes, less than vocab {vocab} f32 ({needed})",
                logits.bytes()
            )));
        }
        let base = logits
            .device_ptr
            .ok_or_else(|| Error::Backend("sampler: logits has no device pointer".into()))?;
        Ok((base + (logits.bytes() - needed) as u64) as *mut c_void)
    }

    /// Launches `grim_sample_logits_stochastic` for one logits row and returns
    /// the sampled token id. Only the 8-byte (token, status) pair crosses back
    /// to the host. `temperature` must be > 0: the greedy path is the host
    /// shortcut in [`grim_tensor::SamplingOps::sample_on_device`].
    pub fn launch_sample_logits_stochastic(
        &self,
        logits: &CudaStorage,
        vocab: usize,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        seed: u32,
        position: i32,
    ) -> Result<u32> {
        let logits_ptr = Self::sampler_logits_ptr(logits, vocab)?;
        // [0] = sampled token, [1] = status word (0 ok, 1 non-finite max).
        let out = CudaStorage::alloc_gpu(&Shape::new(vec![2]), DType::U32, self.ordinal)?;
        let out_ptr = out
            .device_ptr
            .ok_or_else(|| Error::Backend("sampler: output buffer has no device pointer".into()))?;

        let mut logits_arg = logits_ptr;
        let mut out_arg = out_ptr as *mut c_void;
        // SAFETY: the buffer is two u32 words; the status word starts after the
        // first and stays inside the allocation.
        let mut status_arg = unsafe { (out_ptr as *mut c_void).add(std::mem::size_of::<u32>()) };
        let mut vocab_i = vocab as i32;
        let mut temp = temperature;
        let mut topk = top_k;
        let mut topp = top_p;
        let mut seed_u = seed;
        let mut pos = position;

        self.launch_kernel_config(
            KernelId::SAMPLE_LOGITS_STOCHASTIC,
            (1, 1, 1),
            (SAMPLER_BLOCK, 1, 1),
            0,
            &mut [
                &mut logits_arg as *mut *mut c_void as *mut c_void,
                &mut out_arg as *mut *mut c_void as *mut c_void,
                &mut status_arg as *mut *mut c_void as *mut c_void,
                &mut vocab_i as *mut i32 as *mut c_void,
                &mut temp as *mut f32 as *mut c_void,
                &mut topk as *mut i32 as *mut c_void,
                &mut topp as *mut f32 as *mut c_void,
                &mut seed_u as *mut u32 as *mut c_void,
                &mut pos as *mut i32 as *mut c_void,
            ],
        )?;

        let mut host = [0u32; 2];
        let copy_res = unsafe {
            cudaMemcpyAsync(
                host.as_mut_ptr() as *mut c_void,
                out_ptr as *const c_void,
                std::mem::size_of_val(&host),
                cudaMemcpyDeviceToHost,
                self.stream(),
            )
        };
        if copy_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "sampler: cudaMemcpyAsync D2H of the token failed: {copy_res}"
            )));
        }
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "sampler: cudaStreamSynchronize failed: {sync_res}"
            )));
        }
        if host[1] != 0 {
            return Err(Error::Backend(
                "sample_on_device: logits have non-finite maximum".into(),
            ));
        }
        Ok(host[0])
    }

    /// Applies the repeat penalty in place to the `[vocab]` f32 tail of
    /// `logits`. `hist_ids` must be UNIQUE (host-deduped, mirror of the CPU
    /// HashSet): duplicates would double-apply.
    pub fn launch_repeat_penalty_apply(
        &self,
        logits: &CudaStorage,
        vocab: usize,
        hist_ids: &[u32],
        penalty: f32,
    ) -> Result<()> {
        if penalty <= 1.0 || hist_ids.is_empty() || vocab == 0 {
            return Ok(());
        }
        let logits_ptr = Self::sampler_logits_ptr(logits, vocab)?;

        let mut hist_bytes = Vec::with_capacity(hist_ids.len() * std::mem::size_of::<u32>());
        for id in hist_ids {
            hist_bytes.extend_from_slice(&id.to_le_bytes());
        }
        let hist = CudaStorage::copy_from_host_raw_bytes(
            &hist_bytes,
            &Shape::new(vec![hist_ids.len()]),
            DType::U32,
            self.ordinal,
        )?;
        let hist_ptr = hist
            .device_ptr
            .ok_or_else(|| Error::Backend("repeat_penalty: history has no device pointer".into()))?;

        let mut logits_arg = logits_ptr;
        let mut hist_arg = hist_ptr as *mut c_void;
        let mut len_i = hist_ids.len() as i32;
        let mut vocab_i = vocab as i32;
        let mut pen = penalty;

        // Same stream as the sampler that follows: no sync needed between the
        // two launches. `hist` outlives the launch; cudaFree on drop orders
        // after the queued work regardless.
        self.launch_kernel_config(
            KernelId::REPEAT_PENALTY_APPLY,
            (1, 1, 1),
            (SAMPLER_BLOCK, 1, 1),
            0,
            &mut [
                &mut logits_arg as *mut *mut c_void as *mut c_void,
                &mut hist_arg as *mut *mut c_void as *mut c_void,
                &mut len_i as *mut i32 as *mut c_void,
                &mut vocab_i as *mut i32 as *mut c_void,
                &mut pen as *mut f32 as *mut c_void,
            ],
        )?;
        Ok(())
    }

    /// Launches `grim_speculative_tree_verify`: one block evaluates every
    /// candidate path and writes the winning `(path, accepted prefix len)`.
    pub fn launch_speculative_tree_verify(
        &self,
        candidate_paths: &CudaStorage,
        target_logits: &CudaStorage,
        path_lens: &CudaStorage,
        best_path_idx: &CudaStorage,
        best_accepted_len: &CudaStorage,
        num_paths: usize,
        max_path_len: usize,
        vocab_size: usize,
    ) -> Result<()> {
        // The kernel's shared arrays hold one entry per thread and the block is
        // fixed at 256, so a larger path set would be silently ignored.
        if num_paths > 256 {
            return Err(Error::Shape(format!(
                "speculative_tree_verify: num_paths {num_paths} exceeds the 256-entry block reduction"
            )));
        }
        // The kernel indexes these buffers as int*/float*; refuse short ones
        // instead of reading past the allocation.
        let one_word = std::mem::size_of::<u32>();
        let require = |label: &str, storage: &CudaStorage, bytes: usize| -> Result<()> {
            if storage.bytes() < bytes {
                return Err(Error::Shape(format!(
                    "speculative_tree_verify: {label} holds {} bytes, needs {bytes}",
                    storage.bytes()
                )));
            }
            Ok(())
        };
        require(
            "candidate_paths",
            candidate_paths,
            num_paths
                .checked_mul(max_path_len)
                .and_then(|n| n.checked_mul(one_word))
                .ok_or_else(|| Error::Shape("speculative_tree_verify: shape overflow".into()))?,
        )?;
        require(
            "target_logits",
            target_logits,
            max_path_len
                .checked_mul(vocab_size)
                .and_then(|n| n.checked_mul(one_word))
                .ok_or_else(|| Error::Shape("speculative_tree_verify: shape overflow".into()))?,
        )?;
        require("path_lens", path_lens, num_paths * one_word)?;
        require("best_path_idx", best_path_idx, one_word)?;
        require("best_accepted_len", best_accepted_len, one_word)?;
        let cp_ptr = candidate_paths
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_verify: candidate_paths has no device ptr".into()))?;
        let tl_ptr = target_logits
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_verify: target_logits has no device ptr".into()))?;
        let pl_ptr = path_lens
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_verify: path_lens has no device ptr".into()))?;
        let bpi_ptr = best_path_idx
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_verify: best_path_idx has no device ptr".into()))?;
        let bal_ptr = best_accepted_len
            .device_ptr
            .ok_or_else(|| Error::Backend("tree_verify: best_accepted_len has no device ptr".into()))?;

        let mut cp = cp_ptr as *mut c_void;
        let mut tl = tl_ptr as *mut c_void;
        let mut pl = pl_ptr as *mut c_void;
        let mut bpi = bpi_ptr as *mut c_void;
        let mut bal = bal_ptr as *mut c_void;
        let mut np = num_paths as i32;
        let mut mpl = max_path_len as i32;
        let mut vs = vocab_size as i32;

        self.launch_kernel_config(
            KernelId::SPECULATIVE_TREE_VERIFY,
            (1, 1, 1),
            (256, 1, 1),
            0,
            &mut [
                &mut cp as *mut *mut c_void as *mut c_void,
                &mut tl as *mut *mut c_void as *mut c_void,
                &mut pl as *mut *mut c_void as *mut c_void,
                &mut bpi as *mut *mut c_void as *mut c_void,
                &mut bal as *mut *mut c_void as *mut c_void,
                &mut np as *mut i32 as *mut c_void,
                &mut mpl as *mut i32 as *mut c_void,
                &mut vs as *mut i32 as *mut c_void,
            ],
        )?;
        Ok(())
    }

    /// Cross-device direct copy between CUDA devices using cudaMemcpyPeer or staging fallback.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn copy_via_route(
        &self,
        src_ordinal: i32,
        dst_ordinal: i32,
        src_ptr: *const c_void,
        dst_ptr: *mut c_void,
        bytes: usize,
    ) -> Result<()> {
        // Kept synchronous on purpose: this route copies between arbitrary
        // ordinals, which need not include the device owning `self.stream()`,
        // so the stream cannot be assumed to belong to the active device.
        // Legacy-default-stream ordering keeps these copies correct.
        if src_ordinal == dst_ordinal {
            unsafe {
                let res = cudaMemcpy(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice);
                if res != cudaSuccess {
                    return Err(Error::Backend(format!(
                        "copy_via_route D2D failed on device {dst_ordinal}: {res}"
                    )));
                }
            }
            return Ok(());
        }

        // Try direct peer memcpy
        unsafe {
            let res = cudaMemcpyPeer(dst_ptr, dst_ordinal, src_ptr, src_ordinal, bytes);
            if res == cudaSuccess {
                return Ok(());
            }

            // Fallback via host staging buffer
            let mut staging = vec![0u8; bytes];
            let res_d2h = cudaMemcpy(
                staging.as_mut_ptr() as *mut c_void,
                src_ptr,
                bytes,
                cudaMemcpyDeviceToHost,
            );
            if res_d2h != cudaSuccess {
                return Err(Error::Backend(format!(
                    "copy_via_route D2H fallback failed: {res_d2h}"
                )));
            }
            let _ = cudaSetDevice(dst_ordinal);
            let res_h2d = cudaMemcpy(
                dst_ptr,
                staging.as_ptr() as *const c_void,
                bytes,
                cudaMemcpyHostToDevice,
            );
            if res_h2d != cudaSuccess {
                return Err(Error::Backend(format!(
                    "copy_via_route H2D fallback failed: {res_h2d}"
                )));
            }
        }
        Ok(())
    }
}

impl CollectiveOps for CudaDevice {
    fn estimate_gemm_latency_ms(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        _placement: &grim_tensor::backend::ScythePlacement,
    ) -> f64 {
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let tflops = match dtype.arith {
            ArithType::F16 | ArithType::BF16 => 150.0,
            ArithType::F32 => 75.0,
            _ => 40.0,
        };
        (flops / (tflops * 1e12) * 1000.0).max(0.01)
    }
}

impl MemoryOps for CudaDevice {
    fn from_cpu_bytes(
        &self,
        data: &[u8],
        shape: &Shape,
        dtype: DType,
    ) -> Result<Box<dyn BackendStorage>> {
        // Packed quantized storage (KQuant, FloatPack, Block, GroupInt) is smaller than `elem_count * arith.byte_size`; allocate the exact byte length so `CudaStorage::bytes()` reflects the real packed payload.
        // For Native storage `data.len()` already equals `elem_count * byte_size`, so this remains correct for both.
        let storage = CudaStorage::copy_from_host_raw_bytes(data, shape, dtype, self.ordinal)?;
        let dev_ptr = storage.device_ptr.ok_or_else(|| {
            Error::Backend("from_cpu_bytes: device_ptr is null after raw byte alloc".into())
        })? as *mut c_void;

        // Issue the H2D copy on the device stream so it is ordered with the
        // kernel chain and legal inside a stream capture region; the host
        // slice must outlive the copy, so wait for the stream before returning.
        let res = unsafe {
            cudaMemcpyAsync(
                dev_ptr,
                data.as_ptr() as *const c_void,
                data.len(),
                cudaMemcpyHostToDevice,
                self.stream(),
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaMemcpyAsync from_cpu_bytes failed: {}",
                res
            )));
        }
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaStreamSynchronize from_cpu_bytes failed: {}",
                sync_res
            )));
        }

        Ok(Box::new(storage))
    }

    fn alloc_storage(&self, shape: &Shape, dtype: DType) -> Result<Box<dyn BackendStorage>> {
        CudaStorage::alloc_gpu(shape, dtype, self.ordinal)
            .map(|s| Box::new(s) as Box<dyn BackendStorage>)
    }

    fn copy_slice_into(
        &self,
        dst: &dyn BackendStorage,
        src: &dyn BackendStorage,
        dst_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        self.copy_slice_range(dst, dst_elem_offset, src, 0, count)
    }

    fn copy_bytes_into(
        &self,
        dst: &dyn BackendStorage,
        dst_byte_offset: usize,
        src: &dyn BackendStorage,
        src_byte_offset: usize,
        count: usize,
    ) -> Result<()> {
        let dst_ptr = dst
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_bytes_into: dst lacks a device pointer".into()))?;
        let src_ptr = src
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_bytes_into: src lacks a device pointer".into()))?;
        if dst.device_ordinal() != src.device_ordinal() {
            return Err(Error::Backend(format!(
                "copy_bytes_into: cross-device D2D (dst ordinal {}, src ordinal {})",
                dst.device_ordinal(),
                src.device_ordinal()
            )));
        }
        let dst_storage = dst
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("copy_bytes_into: dst is not CudaStorage".into()))?;
        let src_storage = src
            .as_any()
            .downcast_ref::<CudaStorage>()
            .ok_or_else(|| Error::Backend("copy_bytes_into: src is not CudaStorage".into()))?;
        let dst_len = dst_storage.bytes();
        let src_len = src_storage.bytes();
        if dst_byte_offset + count > dst_len {
            return Err(Error::Shape(format!(
                "copy_bytes_into: dst overflow (offset={dst_byte_offset} + count={count} > {dst_len})"
            )));
        }
        if src_byte_offset + count > src_len {
            return Err(Error::Shape(format!(
                "copy_bytes_into: src overflow (offset={src_byte_offset} + count={count} > {src_len})"
            )));
        }
        // Stream-ordered D2D copy: legal inside a capture region, then wait so
        // the caller observes the copy as complete on return.
        let res = unsafe {
            cudaMemcpyAsync(
                (dst_ptr as *mut c_void).add(dst_byte_offset),
                (src_ptr as *const c_void).add(src_byte_offset),
                count,
                cudaMemcpyDeviceToDevice,
                self.stream(),
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "copy_bytes_into: cudaMemcpyAsync D2D failed: {res}"
            )));
        }
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "copy_bytes_into: cudaStreamSynchronize failed: {sync_res}"
            )));
        }
        Ok(())
    }

    fn copy_slice_range(
        &self,
        dst: &dyn BackendStorage,
        dst_elem_offset: usize,
        src: &dyn BackendStorage,
        src_elem_offset: usize,
        count: usize,
    ) -> Result<()> {
        let dst_ptr = dst
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_slice_range: dst lacks a device pointer".into()))?;
        let src_ptr = src
            .device_ptr()
            .ok_or_else(|| Error::Backend("copy_slice_range: src lacks a device pointer".into()))?;
        if dst.device_ordinal() != src.device_ordinal() {
            return Err(Error::Backend(format!(
                "copy_slice_range: cross-device D2D (dst ordinal {}, src ordinal {})",
                dst.device_ordinal(),
                src.device_ordinal()
            )));
        }
        if dst_elem_offset + count > dst.shape().elem_count() {
            return Err(Error::Shape(format!(
                "copy_slice_range: dst overflow (offset={dst_elem_offset} + count={count} > {})",
                dst.shape().elem_count()
            )));
        }
        if src_elem_offset + count > src.shape().elem_count() {
            return Err(Error::Shape(format!(
                "copy_slice_range: src overflow (offset={src_elem_offset} + count={count} > {})",
                src.shape().elem_count()
            )));
        }
        // Element width follows the storage dtype: U8 KV pages are 1 byte,
        // f16 arenas 2 bytes - a hardcoded f32 width would overrun both.
        let elem_size = match dst.dtype().arith {
            ArithType::U8 => 1usize,
            ArithType::F16 | ArithType::BF16 => 2usize,
            ArithType::I64 => 8usize,
            _ => 4usize,
        };
        let bytes = count * elem_size;
        // Stream-ordered D2D copy: legal inside a capture region, then wait so
        // the caller observes the copy as complete on return.
        let res = unsafe {
            cudaMemcpyAsync(
                (dst_ptr as *mut c_void).add(dst_elem_offset * elem_size),
                (src_ptr as *const c_void).add(src_elem_offset * elem_size),
                bytes,
                cudaMemcpyDeviceToDevice,
                self.stream(),
            )
        };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "copy_slice_range: cudaMemcpyAsync D2D failed: {res}"
            )));
        }
        let sync_res = unsafe { cudaStreamSynchronize(self.stream()) };
        if sync_res != cudaSuccess {
            return Err(Error::Backend(format!(
                "copy_slice_range: cudaStreamSynchronize failed: {sync_res}"
            )));
        }
        Ok(())
    }
}

impl GraphCaptureOps for CudaDevice {
    fn begin_graph_capture(&self, key: &str) -> Result<()> {
        self.graph_capture.begin_named_capture(key, self.stream())
    }

    fn end_graph_capture(&self, key: &str) -> Result<()> {
        self.graph_capture.end_named_capture(key)
    }

    fn replay_graph(&self, key: &str) -> Result<bool> {
        self.graph_capture.replay_named(key, self.stream())
    }

    fn has_captured_graph(&self, key: &str) -> bool {
        self.graph_capture.has_named(key)
    }
}
