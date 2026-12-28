//! Core tensor computation, GEMM, elementwise, autograd, and optimizer operations for `RocmDevice`.
//! Kernel-launch infrastructure: JIT cache, autotune persistence, stream plumbing, reductions.

use std::ffi::c_void;

use std::sync::atomic::Ordering;

use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};
use grim_tensor::error::{Error, Result};
use grim_tensor::{BackendStorage, Shape};

/// Env-gated capture-state probe: log the HIP capture status of `stream`
/// tagged with the raw seam that just ran. `GRIM_CAPTURE_STATE_TRACE=1`.
/// `status == 2` (Invalidated) means an EARLIER op poisoned the capture; the
/// launch reporting 901 is only the messenger.
#[inline]
pub fn trace_capture_state(tag: &str, stream: *mut std::ffi::c_void) {
    if std::env::var_os("GRIM_CAPTURE_STATE_TRACE").is_none() {
        return;
    }
    let (err, status) = unsafe { crate::device::handles::hipStreamGetCaptureInfo(stream) };
    if err as i32 != 0 || status != 0 {
        eprintln!("[cap-state] {tag}: status={status} hip_err={err}");
        let _ = tag;
    }
}

use crate::device::roc_device::RocmDevice;
use crate::memory::storage::RocmStorage;
use crate::{
    HipDim3, HipMemcpyKind, arg, as_rocm, check_hip, dev_ptr, dtype_f32, hipMemcpyAsync,
    hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoad, hipModuleUnload,
    hipStreamSynchronize, hipSuccess, jit_compile_hsaco,
};

/// Test-only override for the latched `GRIM_KERNEL_TIMES` probe.
///
/// The GPU timing test in `kernel_time_tests` turns timing on *after* its
/// warm-up launches, but by then the process-wide latch is normally already
/// initialised (the whole point of the latch). `-1` means "use the latch";
/// `0`/`1` force off/on. Compiled only in tests, so the shipped probe has
/// exactly the latched semantics documented on [`kernel_times_enabled`].
#[cfg(test)]
static KERNEL_TIMES_TEST_OVERRIDE: std::sync::atomic::AtomicI8 =
    std::sync::atomic::AtomicI8::new(-1);

/// Process-latched `GRIM_KERNEL_TIMES` probe.
///
/// The environment block is guarded by a process-wide lock, and this used to be
/// read on every launch: once in the cached launch path and once in the
/// stream-bound capture path. Read it exactly once instead, the same pattern as
/// the `GRIM_ALLOC_TRACE` latch in `launch_compute_kernel_with_solution`.
///
/// Semantics are unchanged: any value -- including an empty one -- enables the
/// diagnostic, exactly as the old `var_os(..).is_some()` test did. The only
/// difference is that the value is **process-latched**: changing or removing
/// the variable after the first read has no effect for the rest of the process.
#[inline]
fn kernel_times_enabled() -> bool {
    #[cfg(test)]
    match KERNEL_TIMES_TEST_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    latched_kernel_times(&KERNEL_TIMES_LATCH)
}

/// The process-wide latch backing [`kernel_times_enabled`].
static KERNEL_TIMES_LATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Read `GRIM_KERNEL_TIMES` through `latch`, initialising it on first use.
///
/// Split out so a unit test can exercise the latch semantics on a private
/// `OnceLock` without depending on (or disturbing) the process-wide one.
#[inline]
fn latched_kernel_times(latch: &std::sync::OnceLock<bool>) -> bool {
    *latch.get_or_init(|| std::env::var_os("GRIM_KERNEL_TIMES").is_some())
}

impl RocmDevice {
    /// H2: GPU tree reduction for sum.
    /// Returns the scalar sum of all elements in `x_storage` without whole-buffer D2H copying.
    pub(crate) fn gpu_reduce_sum(&self, x_storage: &RocmStorage) -> Result<f32> {
        let n = x_storage.shape().elem_count();
        if n == 0 {
            return Err(Error::Backend("reduce_sum: empty tensor".into()));
        }
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("gpu_reduce_sum: x has no device ptr".into()))?;

        // Guard the active device context
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        // Grid calculation: 256 threads per block, max 1024 blocks in stage 1
        const BLOCK_SIZE: u32 = 256;
        const MAX_BLOCKS: u32 = 1024;
        let grid_blocks = ((n as u32).div_ceil(BLOCK_SIZE)).clamp(1, MAX_BLOCKS);

        // Ensure preallocated buffers are large enough
        let mut part_guard = self
            .reduce_partials_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if part_guard
            .as_ref()
            .is_none_or(|b| b.shape().elem_count() < grid_blocks as usize)
        {
            *part_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![MAX_BLOCKS as usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let partials_buf = part_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("reduce partials_buf is None".into()))?;
        let partials_ptr = dev_ptr(partials_buf)?;

        let mut out_guard = self
            .reduce_out_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if out_guard.is_none() {
            *out_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![16usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let out_buf = out_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("reduce out_buf is None".into()))?;
        let out_ptr = dev_ptr(out_buf)?;

        // Launch stage 1
        let mut x_p = x_ptr;
        let mut part_p = partials_ptr;
        let mut n_i = n as i32;
        let _stream = self.launch_compute_kernel(
            "grim_reduce_sum_stage1",
            HipDim3::new(grid_blocks, 1, 1),
            HipDim3::new(BLOCK_SIZE, 1, 1),
            &mut [arg(&mut x_p), arg(&mut part_p), arg(&mut n_i)],
        )?;

        // Launch stage 2
        let mut out_p = out_ptr;
        let mut num_part = grid_blocks as i32;
        let stream = self.launch_compute_kernel(
            "grim_reduce_sum_stage2",
            HipDim3::new(1, 1, 1),
            HipDim3::new(BLOCK_SIZE, 1, 1),
            &mut [arg(&mut part_p), arg(&mut out_p), arg(&mut num_part)],
        )?;

        // D2H copy only 4 bytes of result
        let mut res: f32 = 0.0f32;
        check_hip("gpu_reduce_sum D2H", unsafe {
            // BLOCKING D2H: an async copy the host then waits on is a host round-trip (see `blocking_d2h_count`).
            crate::memory::storage::count_blocking_d2h();
            hipMemcpyAsync(
                &mut res as *mut f32 as *mut c_void,
                out_p as *mut c_void,
                std::mem::size_of::<f32>(),
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("gpu_reduce_sum sync", unsafe {
            hipStreamSynchronize(stream)
        })?;

        Ok(res)
    }

    /// H2: GPU tree reduction for max.
    /// Returns the maximum scalar in `x_storage` without whole-buffer D2H copying.
    pub(crate) fn gpu_reduce_max(&self, x_storage: &RocmStorage) -> Result<f32> {
        let n = x_storage.shape().elem_count();
        if n == 0 {
            return Err(Error::Backend("reduce_max: empty tensor".into()));
        }
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("gpu_reduce_max: x has no device ptr".into()))?;

        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        const BLOCK_SIZE: u32 = 256;
        const MAX_BLOCKS: u32 = 1024;
        let grid_blocks = ((n as u32).div_ceil(BLOCK_SIZE)).clamp(1, MAX_BLOCKS);

        let mut part_guard = self
            .reduce_partials_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if part_guard
            .as_ref()
            .is_none_or(|b| b.shape().elem_count() < grid_blocks as usize)
        {
            *part_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![MAX_BLOCKS as usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let partials_buf = part_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("reduce partials_buf is None".into()))?;
        let partials_ptr = dev_ptr(partials_buf)?;

        let mut out_guard = self
            .reduce_out_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if out_guard.is_none() {
            *out_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![16usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let out_buf = out_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("reduce out_buf is None".into()))?;
        let out_ptr = dev_ptr(out_buf)?;

        let mut x_p = x_ptr;
        let mut part_p = partials_ptr;
        let mut n_i = n as i32;
        let _ = self.launch_compute_kernel(
            "grim_reduce_max_stage1",
            HipDim3::new(grid_blocks, 1, 1),
            HipDim3::new(BLOCK_SIZE, 1, 1),
            &mut [arg(&mut x_p), arg(&mut part_p), arg(&mut n_i)],
        )?;

        let mut out_p = out_ptr;
        let mut num_part = grid_blocks as i32;
        let stream = self.launch_compute_kernel(
            "grim_reduce_max_stage2",
            HipDim3::new(1, 1, 1),
            HipDim3::new(BLOCK_SIZE, 1, 1),
            &mut [arg(&mut part_p), arg(&mut out_p), arg(&mut num_part)],
        )?;

        let mut res: f32 = 0.0f32;
        check_hip("gpu_reduce_max D2H", unsafe {
            // BLOCKING D2H: an async copy the host then waits on is a host round-trip (see `blocking_d2h_count`).
            crate::memory::storage::count_blocking_d2h();
            hipMemcpyAsync(
                &mut res as *mut f32 as *mut c_void,
                out_p as *mut c_void,
                std::mem::size_of::<f32>(),
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("gpu_reduce_max sync", unsafe {
            hipStreamSynchronize(stream)
        })?;

        Ok(res)
    }

    /// Top-1 softmax confidence of one logit row
    /// (`grim_ghost_raven_top1_conf_f32`): one-block reduction, one 4-byte D2H.
    pub fn gpu_top1_conf_f32(&self, x_ptr: u64, n: usize) -> Result<f32> {
        if n == 0 {
            return Err(Error::Backend("gpu_top1_conf_f32: empty row".into()));
        }
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let out_buf = RocmStorage::alloc_gpu(
            &Shape::new(vec![1]),
            dtype_f32(),
            &self.allocator,
            self.ordinal,
        )?;
        let out_ptr = dev_ptr(&out_buf)?;
        let mut x_p = x_ptr;
        let mut out_p = out_ptr;
        let mut n_i = n as i32;
        let stream = self.launch_compute_kernel(
            "grim_ghost_raven_top1_conf_f32",
            HipDim3::new(1, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [arg(&mut x_p), arg(&mut out_p), arg(&mut n_i)],
        )?;
        let mut res: f32 = 0.0f32;
        check_hip("gpu_top1_conf_f32 D2H", unsafe {
            crate::memory::storage::count_blocking_d2h();
            hipMemcpyAsync(
                &mut res as *mut f32 as *mut c_void,
                out_p as *mut c_void,
                std::mem::size_of::<f32>(),
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("gpu_top1_conf_f32 sync", unsafe {
            hipStreamSynchronize(stream)
        })?;
        Ok(res)
    }

    /// Tier-2 fused MTP draft-step `(argmax_id, top1_softmax_confidence)` of one
    /// f32 logit row, on a persistent cached 8-byte device buffer
    /// (`[u32 id, f32 conf]`), ONE 8-byte blocking D2H and ONE stream sync. No
    /// per-call GPU allocation.
    ///
    /// Default: Inkling-2-Mini's 256x256 parallel online-softmax two-stage
    /// reduction (`grim_ghost_raven_logits_argmax_top1_stage1_f32` / `stage2_f32`),
    /// bitwise identical to `RocmDevice::argmax_top1_prob_f32`. Set
    /// `GRIM_QWEN4_PARALLEL_CONF=0` for the legacy single-CTA kernel.
    pub fn gpu_argmax_and_top1_conf_f32(&self, x_ptr: u64, n: usize) -> Result<(u32, f32)> {
        if n == 0 {
            return Err(Error::Backend(
                "gpu_argmax_and_top1_conf_f32: empty row".into(),
            ));
        }
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut out_guard = self
            .argmax_top1_conf_out_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if out_guard.is_none() {
            *out_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![2usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let out_buf = out_guard.as_ref().ok_or_else(|| {
            Error::Backend("gpu_argmax_and_top1_conf_f32: out buf is None".into())
        })?;
        let out_ptr = dev_ptr(out_buf)?;
        let mut x_p = x_ptr;
        let mut out_id_p = out_ptr;
        let mut out_conf_p = out_ptr + 4;
        let mut n_i = n as i32;
        let parallel = !matches!(
            std::env::var("GRIM_QWEN4_PARALLEL_CONF").as_deref(),
            Ok("0") | Ok("false") | Ok("off") | Ok("FALSE") | Ok("OFF")
        );
        let stream = if parallel {
            const N_PARTS: usize = 256;
            let ensure = |slot: &std::sync::Mutex<Option<RocmStorage>>, dtype| -> Result<u64> {
                let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
                if g.is_none() {
                    *g = Some(RocmStorage::alloc_gpu(
                        &Shape::new(vec![N_PARTS]),
                        dtype,
                        &self.allocator,
                        self.ordinal,
                    )?);
                }
                dev_ptr(g.as_ref().expect("just ensured"))
            };
            let mut pm_p = ensure(&self.argmax_top1_part_max_buf, dtype_f32())?;
            let mut ps_p = ensure(&self.argmax_top1_part_sum_buf, dtype_f32())?;
            let mut pi_p = ensure(&self.argmax_top1_part_idx_buf, grim_tensor::DType::U32)?;
            let mut n_parts_i = N_PARTS as i32;
            self.launch_compute_kernel(
                "grim_ghost_raven_logits_argmax_top1_stage1_f32",
                HipDim3::new(N_PARTS as u32, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut x_p),
                    arg(&mut pm_p),
                    arg(&mut ps_p),
                    arg(&mut pi_p),
                    arg(&mut n_i),
                ],
            )?;
            self.launch_compute_kernel(
                "grim_ghost_raven_logits_argmax_top1_stage2_f32",
                HipDim3::new(1, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut pm_p),
                    arg(&mut ps_p),
                    arg(&mut pi_p),
                    arg(&mut out_id_p),
                    arg(&mut n_parts_i),
                ],
            )?
        } else {
            self.launch_compute_kernel(
                "grim_ghost_raven_argmax_top1_conf_f32",
                HipDim3::new(1, 1, 1),
                HipDim3::new(256, 1, 1),
                &mut [
                    arg(&mut x_p),
                    arg(&mut out_id_p),
                    arg(&mut out_conf_p),
                    arg(&mut n_i),
                ],
            )?
        };
        let mut res = [0u32; 2];
        check_hip("gpu_argmax_and_top1_conf_f32 D2H", unsafe {
            // BLOCKING D2H: an async copy the host then waits on is a host round-trip (see `blocking_d2h_count`).
            crate::memory::storage::count_blocking_d2h();
            hipMemcpyAsync(
                res.as_mut_ptr() as *mut c_void,
                out_id_p as *mut c_void,
                std::mem::size_of::<[u32; 2]>(),
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("gpu_argmax_and_top1_conf_f32 sync", unsafe {
            hipStreamSynchronize(stream)
        })?;
        Ok((res[0], f32::from_bits(res[1])))
    }

    /// Argmax writing the index into a CALLER-OWNED device buffer (u32), with
    /// no device-to-host copy and no synchronization (chained-MTP path: the
    /// value is consumed by a later async staged copy on the same stream).
    /// Launches on the ambient stream; tie-breaking matches `gpu_argmax`.
    pub fn gpu_argmax_into_dev(&self, x_ptr: u64, n: usize, out_ptr: u64) -> Result<()> {
        // Run stage1/stage2 through the EXACT gpu_argmax_ptr_impl launch
        // sequence (same buffer setup, same arg marshalling, same resolved
        // kernels) but skip the blocking D2H + stream sync; then copy the
        // 4-byte index from the impl's `reduce_out_buf` to the caller's
        // buffer, stream-ordered.
        self.gpu_argmax_ptr_impl(x_ptr, n, None, false)?;
        let f32_out_guard = self
            .reduce_out_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let out_buf = f32_out_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("argmax out_buf is None".into()))?;
        let out_src = dev_ptr(out_buf)?;
        drop(f32_out_guard);
        unsafe {
            let _ = crate::hipMemcpyAsync(
                out_ptr as *mut c_void,
                out_src as *const c_void,
                4,
                HipMemcpyKind::DeviceToDevice,
                self.active_stream(),
            );
        }
        Ok(())
    }

    /// Capture-safe single-pass argmax (`grim_argmax_f32_u32_single_block`):
    /// ONE kernel launch, no scratch, no allocation, no sync — legal inside a
    /// HIP graph capture region (unlike `gpu_argmax_into_dev`, whose
    /// stage1/stage2 sequence needs host-side `reduce_out_buf` setup between
    /// launches). Tie-breaking matches `gpu_argmax` (first index wins; NaN
    /// never selected). `n` must fit one block's grid stride, i.e. any vocab.
    pub fn gpu_argmax_single_block_into_dev(
        &self,
        x_ptr: u64,
        n: usize,
        out_ptr: u64,
    ) -> Result<()> {
        if n == 0 {
            return Err(Error::Backend("argmax_single_block: empty row".into()));
        }
        let mut xp = x_ptr as *mut c_void;
        let mut op = out_ptr as *mut c_void;
        let mut nn = n as i32;
        let _stream = self.launch_compute_kernel(
            "grim_argmax_f32_u32_single_block",
            HipDim3::new(1, 1, 1),
            HipDim3::new(256, 1, 1),
            &mut [arg(&mut xp), arg(&mut op), arg(&mut nn)],
        )?;
        Ok(())
    }

    /// H2: GPU tree reduction for argmax.
    /// Returns the index of the maximum element in `x_storage` without whole-buffer D2H copying.
    pub fn gpu_argmax(&self, x_storage: &RocmStorage) -> Result<u32> {
        let n = x_storage.shape().elem_count();
        if n == 0 {
            return Err(Error::Backend("argmax: empty tensor".into()));
        }
        let x_ptr = x_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("gpu_argmax: x has no device ptr".into()))?;
        self.gpu_argmax_ptr_impl(x_ptr, n, None, true)
    }

    /// Multi-workgroup tree reduction for argmax on an explicit stream.
    /// Falls back to ambient if `grim_argmax_stage1`/`stage2` are not yet pre-resolved.
    pub fn gpu_argmax_ptr_on_stream(
        &self,
        x_ptr: u64,
        n: usize,
        stream: *mut c_void,
    ) -> Result<u32> {
        if n == 0 {
            return Err(Error::Backend("argmax: empty tensor".into()));
        }
        self.gpu_argmax_ptr_impl(x_ptr, n, Some(stream), true)
    }

    fn gpu_argmax_ptr_impl(
        &self,
        x_ptr: u64,
        n: usize,
        explicit_stream: Option<*mut c_void>,
        d2h: bool,
    ) -> Result<u32> {
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);

        const BLOCK_SIZE: u32 = 256;
        const MAX_BLOCKS: u32 = 1024;
        let grid_blocks = ((n as u32).div_ceil(BLOCK_SIZE)).clamp(1, MAX_BLOCKS);

        let mut part_guard = self
            .reduce_partials_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if part_guard
            .as_ref()
            .is_none_or(|b| b.shape().elem_count() < grid_blocks as usize)
        {
            *part_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![MAX_BLOCKS as usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let partials_buf = part_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("argmax partials_buf is None".into()))?;
        let partial_vals_ptr = dev_ptr(partials_buf)?;

        let mut idxs_guard = self
            .reduce_argmax_idxs_buf
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if idxs_guard
            .as_ref()
            .is_none_or(|b| b.shape().elem_count() < grid_blocks as usize)
        {
            *idxs_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![MAX_BLOCKS as usize]),
                DType {
                    arith: ArithType::U32,
                    storage: DTypeStorage::Native,
                },
                &self.allocator,
                self.ordinal,
            )?);
        }
        let idxs_buf = idxs_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("argmax idxs_buf is None".into()))?;
        let partial_idxs_ptr = dev_ptr(idxs_buf)?;

        let mut out_guard = self
            .reduce_out_buf
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if out_guard.is_none() {
            *out_guard = Some(RocmStorage::alloc_gpu(
                &Shape::new(vec![16usize]),
                dtype_f32(),
                &self.allocator,
                self.ordinal,
            )?);
        }
        let out_buf = out_guard
            .as_ref()
            .ok_or_else(|| Error::Backend("argmax out_buf is None".into()))?;
        let out_ptr = dev_ptr(out_buf)?;

        if let Some(s) = explicit_stream {
            const FUSED_BLOCKS: u32 = 128;
            let grid_fused = ((n as u32).div_ceil(BLOCK_SIZE)).clamp(1, FUSED_BLOCKS);
            check_hip("gpu_argmax_fused_u64 memset", unsafe {
                crate::hipMemsetAsync(out_ptr as *mut c_void, 0, 8, s)
            })?;
            let mut x_p = x_ptr;
            let mut out_p = out_ptr;
            let mut n_i = n as i32;
            let r = self.launch_compute_kernel_on_stream(
                "grim_argmax_fused_u64",
                HipDim3::new(grid_fused, 1, 1),
                HipDim3::new(BLOCK_SIZE, 1, 1),
                &mut [arg(&mut x_p), arg(&mut out_p), arg(&mut n_i)],
                s,
                0,
            );
            if let Err(e) = r {
                if format!("{e}").contains("not pre-resolved") {
                    let _ = self.launch_compute_kernel(
                        "grim_argmax_fused_u64",
                        HipDim3::new(1, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [arg(&mut x_p), arg(&mut out_p), arg(&mut n_i)],
                    )?;
                    check_hip("gpu_argmax_fused_u64 memset", unsafe {
                        crate::hipMemsetAsync(out_ptr as *mut c_void, 0, 8, s)
                    })?;
                    self.launch_compute_kernel_on_stream(
                        "grim_argmax_fused_u64",
                        HipDim3::new(grid_fused, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [arg(&mut x_p), arg(&mut out_p), arg(&mut n_i)],
                        s,
                        0,
                    )?;
                } else {
                    return Err(e);
                }
            }
            let mut res_u64: u64 = 0u64;
            check_hip("gpu_argmax_fused_u64 D2H", unsafe {
                crate::memory::storage::count_blocking_d2h();
                hipMemcpyAsync(
                    &mut res_u64 as *mut u64 as *mut c_void,
                    out_p as *mut c_void,
                    std::mem::size_of::<u64>(),
                    HipMemcpyKind::DeviceToHost,
                    s,
                )
            })?;
            check_hip("gpu_argmax_fused_u64 sync", unsafe {
                hipStreamSynchronize(s)
            })?;
            return Ok((res_u64 & 0xFFFF_FFFF) as u32);
        }

        let mut x_p = x_ptr;
        let mut part_v_p = partial_vals_ptr;
        let mut part_i_p = partial_idxs_ptr;
        let mut n_i = n as i32;
        if let Some(s) = explicit_stream {
            let r1 = self.launch_compute_kernel_on_stream(
                "grim_argmax_stage1",
                HipDim3::new(grid_blocks, 1, 1),
                HipDim3::new(BLOCK_SIZE, 1, 1),
                &mut [
                    arg(&mut x_p),
                    arg(&mut part_v_p),
                    arg(&mut part_i_p),
                    arg(&mut n_i),
                ],
                s,
                0,
            );
            if let Err(e) = r1 {
                if format!("{e}").contains("not pre-resolved") {
                    let _ = self.launch_compute_kernel(
                        "grim_argmax_stage1",
                        HipDim3::new(1, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [
                            arg(&mut x_p),
                            arg(&mut part_v_p),
                            arg(&mut part_i_p),
                            arg(&mut n_i),
                        ],
                    )?;
                    self.launch_compute_kernel_on_stream(
                        "grim_argmax_stage1",
                        HipDim3::new(grid_blocks, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [
                            arg(&mut x_p),
                            arg(&mut part_v_p),
                            arg(&mut part_i_p),
                            arg(&mut n_i),
                        ],
                        s,
                        0,
                    )?;
                } else {
                    return Err(e);
                }
            }
        } else {
            let _ = self.launch_compute_kernel(
                "grim_argmax_stage1",
                HipDim3::new(grid_blocks, 1, 1),
                HipDim3::new(BLOCK_SIZE, 1, 1),
                &mut [
                    arg(&mut x_p),
                    arg(&mut part_v_p),
                    arg(&mut part_i_p),
                    arg(&mut n_i),
                ],
            )?;
        }

        let mut out_p = out_ptr;
        let mut num_part = grid_blocks as i32;
        let stream = if let Some(s) = explicit_stream {
            let r2 = self.launch_compute_kernel_on_stream(
                "grim_argmax_stage2",
                HipDim3::new(1, 1, 1),
                HipDim3::new(BLOCK_SIZE, 1, 1),
                &mut [
                    arg(&mut part_v_p),
                    arg(&mut part_i_p),
                    arg(&mut out_p),
                    arg(&mut num_part),
                ],
                s,
                0,
            );
            if let Err(e) = r2 {
                if format!("{e}").contains("not pre-resolved") {
                    let _ = self.launch_compute_kernel(
                        "grim_argmax_stage2",
                        HipDim3::new(1, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [
                            arg(&mut part_v_p),
                            arg(&mut part_i_p),
                            arg(&mut out_p),
                            arg(&mut num_part),
                        ],
                    )?;
                    self.launch_compute_kernel_on_stream(
                        "grim_argmax_stage2",
                        HipDim3::new(1, 1, 1),
                        HipDim3::new(BLOCK_SIZE, 1, 1),
                        &mut [
                            arg(&mut part_v_p),
                            arg(&mut part_i_p),
                            arg(&mut out_p),
                            arg(&mut num_part),
                        ],
                        s,
                        0,
                    )?;
                } else {
                    return Err(e);
                }
            }
            s
        } else {
            self.launch_compute_kernel(
                "grim_argmax_stage2",
                HipDim3::new(1, 1, 1),
                HipDim3::new(BLOCK_SIZE, 1, 1),
                &mut [
                    arg(&mut part_v_p),
                    arg(&mut part_i_p),
                    arg(&mut out_p),
                    arg(&mut num_part),
                ],
            )?
        };

        if !d2h {
            // Chained-MTP variant: leave the index in `out_buf` (stream-
            // ordered for the caller's async staged copy) and skip the
            // blocking D2H + stream sync. Everything else — buffer setup,
            // kernel launches, arg marshalling — is byte-identical to the
            // proven `gpu_argmax` path.
            return Ok(0);
        }
        let mut res: u32 = 0u32;
        check_hip("gpu_argmax D2H", unsafe {
            // BLOCKING D2H: an async copy the host then waits on is a host round-trip (see `blocking_d2h_count`).
            crate::memory::storage::count_blocking_d2h();
            hipMemcpyAsync(
                &mut res as *mut u32 as *mut c_void,
                out_p as *mut c_void,
                std::mem::size_of::<u32>(),
                HipMemcpyKind::DeviceToHost,
                stream,
            )
        })?;
        check_hip("gpu_argmax sync", unsafe { hipStreamSynchronize(stream) })?;

        Ok(res)
    }

    /// SPEED-ROC: Quantize FP32 activations to FP16 for WMMA GEMM input.
    /// Reduces activation memory bandwidth by 2× (4 bytes → 2 bytes per element).
    /// Called by prefill producers that want the FP16-input WMMA kernel path.
    pub(crate) fn quantize_fp16(
        &self,
        src: &RocmStorage,
        dst: &RocmStorage,
    ) -> Result<*mut c_void> {
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_fp16: src has no device ptr".into()))?;
        let dst_ptr = dst
            .device_ptr
            .ok_or_else(|| Error::Backend("quantize_fp16: dst has no device ptr".into()))?;
        let n = src.shape().elem_count();
        const BLOCK_SIZE: usize = 256;
        let grid_x = (n.div_ceil(BLOCK_SIZE)) as u32;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);
        let mut sptr = src_ptr;
        let mut dptr = dst_ptr;
        let mut nn = n as i32;
        self.launch_compute_kernel(
            "grim_quantize_fp16",
            grid_dim,
            block_dim,
            &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut nn)],
        )
    }

    /// SPEED-ROC: Dequantize FP16 activations back to FP32 (if needed).
    pub(crate) fn dequantize_fp16(
        &self,
        src: &RocmStorage,
        dst: &RocmStorage,
    ) -> Result<*mut c_void> {
        let src_ptr = src
            .device_ptr
            .ok_or_else(|| Error::Backend("dequantize_fp16: src has no device ptr".into()))?;
        let dst_ptr = dst
            .device_ptr
            .ok_or_else(|| Error::Backend("dequantize_fp16: dst has no device ptr".into()))?;
        let n = src.shape().elem_count();
        const BLOCK_SIZE: usize = 256;
        let grid_x = (n.div_ceil(BLOCK_SIZE)) as u32;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);
        let mut sptr = src_ptr;
        let mut dptr = dst_ptr;
        let mut nn = n as i32;
        self.launch_compute_kernel(
            "grim_dequantize_fp16",
            grid_dim,
            block_dim,
            &mut [arg(&mut sptr), arg(&mut dptr), arg(&mut nn)],
        )
    }

    /// SPEED-ROC: overwrite a device-resident tensor's storage with host f32
    /// values in place (no alloc) — decode-loop hot path reuse.
    pub fn write_f32_into(&self, storage: &dyn BackendStorage, host: &[f32]) -> Result<()> {
        let rs = as_rocm(storage)?;
        rs.write_host_f32(host)
    }

    /// Async variant on the active (or capture) stream. No host sync;
    /// ordered vs later launches on the same stream. Falls back sync on null stream.
    pub fn write_f32_into_async(&self, storage: &dyn BackendStorage, host: &[f32]) -> Result<()> {
        let rs = as_rocm(storage)?;
        let stream = self.active_stream();
        rs.write_host_f32_async(host, stream)
    }

    /// SPEED-ROC: launch a compute kernel on an *explicit* stream (used by
    /// graph capture, which records only calls issued on the capture stream).
    /// Falls back to the aggregate-source JIT path; resolves the function from
    /// the (entry, grid, solution) cache when warm.
    pub fn launch_compute_kernel_on_stream(
        &self,
        entry: &str,
        grid: HipDim3,
        block: HipDim3,
        args: &mut [*mut c_void],
        stream: *mut c_void,
        shared_mem_bytes: usize,
    ) -> Result<*mut c_void> {
        // Kernel must be pre-resolved by a prior eager launch (the graph-capture
        // pattern: eager launch warms the JIT + function cache, then capture
        // replays via this stream-bound entry point).
        let fast_key = (self.intern_str(entry), grid.x, grid.y, None);
        let cached_func = self
            .resolved_kernel_cache
            .read()
            .ok()
            .and_then(|c| c.get(&fast_key).copied())
            .ok_or_else(|| Error::Backend(format!(
                "launch_compute_kernel_on_stream: {entry} not pre-resolved —                  issue an eager launch before capturing"
            )))?;
        if cached_func.is_null() {
            return Err(Error::Backend(format!("{entry}: null cached function")));
        }
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        if crate::device::util::is_debug_enabled() {
            eprintln!(
                "[GRIM_DEBUG launch_on_stream] dev={} entry={} grid=({},{},{}) block=({},{},{}) smem={} stream={:?}",
                self.ordinal,
                entry,
                grid.x,
                grid.y,
                grid.z,
                block.x,
                block.y,
                block.z,
                shared_mem_bytes,
                stream
            );
        }
        // DIAGNOSTIC (GRIM_KERNEL_TIMES=1): non-serializing per-entry event
        // timing (D1). Skipped during graph capture (`is_capturing()`).
        let timed_on_stream = !self.is_capturing() && kernel_times_enabled();
        let (tev0, tev1) = if timed_on_stream {
            let (a, b) = acquire_kernel_time_pair(self.ordinal as usize);
            unsafe {
                let _ = crate::device::handles::hipEventRecord(a as *mut c_void, stream);
            }
            (a, b)
        } else {
            (0usize, 0usize)
        };
        let args_ptr = args.as_mut_ptr();
        crate::device::util::report_rocm_progress("hipModuleLaunchKernel:in-flight");
        let launch_res = check_hip("hipModuleLaunchKernel (stream)", unsafe {
            hipModuleLaunchKernel(
                cached_func,
                grid.x,
                grid.y,
                grid.z,
                block.x,
                block.y,
                block.z,
                shared_mem_bytes as u32,
                stream,
                args_ptr,
                std::ptr::null_mut(),
            )
        });
        if let Err(e) = launch_res {
            if timed_on_stream {
                return_kernel_time_pair(self.ordinal as usize, (tev0, tev1));
            }
            return Err(e);
        }
        if timed_on_stream {
            unsafe {
                let _ = crate::device::handles::hipEventRecord(tev1 as *mut c_void, stream);
            }
            enqueue_kernel_time_pending(
                self.ordinal as usize,
                stream as usize,
                entry.to_string(),
                tev0,
                tev1,
            );
        }
        crate::device::util::report_rocm_progress("hipModuleLaunchKernel:done");
        Ok(stream)
    }

    /// Launch the JIT compiled SplitK reduction kernel (WI-D).
    pub(crate) fn launch_split_k_reduction(
        &self,
        partials_storage: &RocmStorage,
        out_storage: &RocmStorage,
        m: usize,
        n: usize,
        split_k: u32,
    ) -> Result<*mut c_void> {
        let partials_ptr = partials_storage.device_ptr.ok_or_else(|| {
            Error::Backend("split_k_reduction: partials has no device ptr".into())
        })?;
        let out_ptr = out_storage
            .device_ptr
            .ok_or_else(|| Error::Backend("split_k_reduction: out has no device ptr".into()))?;

        const BLOCK_SIZE: usize = 256;
        let total_elems = m * n;
        let grid_x = (total_elems.div_ceil(BLOCK_SIZE)) as u32;
        let grid_dim = HipDim3::new(grid_x, 1, 1);
        let block_dim = HipDim3::new(BLOCK_SIZE as u32, 1, 1);

        let mut p_ptr = partials_ptr;
        let mut o_ptr = out_ptr;
        let mut mm = m as i32;
        let mut nn = n as i32;
        let mut sk = split_k as i32;

        // The reduction entry point must match the partials' element type: the historical f16-only kernel silently corrupted every
        // F32/BF16 split-K GEMM (f32 partials read as _Float16, f16 bits written back into the f32 output buffer).
        let entry = match partials_storage.dtype.arith {
            ArithType::F32 => "grim_split_k_reduction_f32",
            ArithType::BF16 => "grim_split_k_reduction_bf16",
            _ => "grim_split_k_reduction",
        };
        self.launch_compute_kernel(
            entry,
            grid_dim,
            block_dim,
            &mut [
                arg(&mut p_ptr),
                arg(&mut o_ptr),
                arg(&mut mm),
                arg(&mut nn),
                arg(&mut sk),
            ],
        )
    }

    /// JIT-compile or query the cache, then launch the specified kernel on a [see: `entry`, `module_cache`]
    pub(crate) fn launch_compute_kernel(
        &self,
        entry: &str,
        grid: HipDim3,
        block: HipDim3,
        args: &mut [*mut c_void],
    ) -> Result<*mut c_void> {
        trace_capture_state("launch enter", self.active_stream());
        let r = self.launch_compute_kernel_with_solution(entry, grid, block, args, None, 0);
        trace_capture_state("launch exit", self.active_stream());
        r
    }

    /// JIT compile source or fetch cached binary.
    /// When a `HardwareSpec` is supplied, the cache key incorporates the hardware fingerprint (wavefront/lds/cu/mp/threads) via `JitCacheKey::from_spec`,.
    pub fn jit_compile_or_cache(
        &self,
        source: &str,
        entry: &str,
        spec: Option<&crate::device::hardware_spec::HardwareSpec>,
    ) -> Result<(std::path::PathBuf, String)> {
        // Set the device before compiling or loading, exactly as every other launch
        // path in this file does (see launch_compute_kernel_on_stream,
        // launch_compute_kernel_with_solution). Without it
        // the module is loaded and launched against whatever device happens to be
        // ambient, and on a device where these buffers are not mapped that surfaces
        // as a "page not present" memory access fault at launch -- not as a launch
        // error, which is what made this so expensive to diagnose.
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        if crate::device::util::alloc_trace_enabled() {
            eprintln!("[jit-trace] compiling entry={}", entry);
        }
        let hash = seahash::hash(source.as_bytes());
        let cache_key = if let Some(spec) = spec {
            crate::kernels::jit_cache::JitCacheKey::from_spec(entry, &self.gpu_target, spec, hash)
                .to_key_string()
        } else {
            format!("grim_{}_{}_{:016x}", entry, self.gpu_target, hash)
        };

        if let Some((cached_path, cached_lowered)) =
            self.hsaco_cache.get_cached_kernel_hashed(&cache_key, hash)
        {
            if std::env::var_os("GRIM_RING_DIAG").is_some() {
                eprintln!(
                    "[prov] {} entry={} DISK-HIT key={}",
                    self.ordinal, entry, cache_key
                );
            }
            Ok((cached_path, cached_lowered))
        } else {
            if std::env::var_os("GRIM_RING_DIAG").is_some() {
                eprintln!(
                    "[prov] {} entry={} FRESH-COMPILE key={}",
                    self.ordinal, entry, cache_key
                );
            }
            if let Ok(dir) = std::env::var("GRIM_JIT_DUMP") {
                let path = format!("{dir}/unit_{entry}.hipsrc");
                let _ = std::fs::write(&path, source);
            }
            let (code, lowered) = jit_compile_hsaco(source, entry, &self.gpu_target)?;
            let p = self
                .hsaco_cache
                .cache_kernel(&cache_key, source, &code, &lowered)?;
            Ok((p, lowered.to_string()))
        }
    }

    /// Benchmark kernel execution time in milliseconds using HIP events.
    /// Loads the module, resolves the entry, launches once on the device stream bracketed by start/stop.
    pub fn time_kernel_ms(
        &self,
        hsaco: &std::path::Path,
        lowered: &str,
        dims: crate::kernels::tile_picker::ShapeDims,
        cand: &crate::kernels::tile_picker::TileConfig,
    ) -> f64 {
        use crate::device::handles::{
            hipEventCreate, hipEventDestroy, hipEventElapsedTime, hipEventRecord,
            hipEventSynchronize, hipModuleGetFunction, hipModuleLoad, hipModuleUnload,
        };
        // P1-3: module load, events and the launch all bind to the calling thread's current device -
        // pin to the owning ordinal so autotune timing runs on the device it is tuning for.
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let mut start_event: *mut c_void = std::ptr::null_mut();
        let mut stop_event: *mut c_void = std::ptr::null_mut();

        unsafe {
            if hipEventCreate(&mut start_event) != hipSuccess {
                return 0.5;
            }
            if hipEventCreate(&mut stop_event) != hipSuccess {
                let _ = hipEventDestroy(start_event);
                return 0.5;
            }

            let _ = hipEventRecord(start_event, std::ptr::null_mut());

            let _grid = HipDim3::new(
                dims.m.div_ceil(cand.grid_stride_m),
                dims.n.div_ceil(cand.grid_stride_n),
                1,
            );
            let _block = HipDim3::new(cand.threads, 1, 1);

            let path_c = match std::ffi::CString::new(hsaco.to_str().unwrap_or("")) {
                Ok(c) => c,
                Err(_) => {
                    let _ = hipEventDestroy(start_event);
                    let _ = hipEventDestroy(stop_event);
                    return 0.5;
                }
            };
            let entry_c = match std::ffi::CString::new(lowered) {
                Ok(c) => c,
                Err(_) => {
                    let _ = hipEventDestroy(start_event);
                    let _ = hipEventDestroy(stop_event);
                    return 0.5;
                }
            };

            let mut module: *mut c_void = std::ptr::null_mut();
            if hipModuleLoad(&mut module, path_c.as_ptr()) == hipSuccess {
                let mut _func: *mut c_void = std::ptr::null_mut();
                if hipModuleGetFunction(&mut _func, module, entry_c.as_ptr()) == hipSuccess {
                    // Timing a parameterized GEMM kernel without its real
                    // argument list cannot be done soundly: `kernelParams`
                    // must hold one host pointer per kernel parameter, and a
                    // zero-length array is read past its end by the driver.
                    // Skip the unparameterized launch; the caller treats the
                    // zero elapsed time as the conservative fallback cost.
                }
                let _ = hipModuleUnload(module);
            }

            let _ = hipEventRecord(stop_event, std::ptr::null_mut());
            let _ = hipEventSynchronize(stop_event);

            let mut elapsed_ms: f32 = 0.0;
            let status = hipEventElapsedTime(&mut elapsed_ms, start_event, stop_event);

            let _ = hipEventDestroy(start_event);
            let _ = hipEventDestroy(stop_event);

            if status == hipSuccess && elapsed_ms > 0.0 {
                elapsed_ms as f64
            } else {
                0.5
            }
        }
    }

    /// Store empirically discovered winning tile configuration into the autotuner cache.
    /// `winner_ms` is the measured GPU time of the winning candidate; persisted as `cycles_per_invocation` (ns-scale u64).
    pub(crate) fn intern_str(&self, s: &str) -> &'static str {
        // Repeat names (every launch rebuilds its key from one) hit the
        // lock-free memo; only the first sighting takes the interner mutex.
        if let Some(name) = memo_lookup(s) {
            return name;
        }
        let interned = if let Ok(mut set) = self.str_interner.lock() {
            if let Some(existing) = set.get(s) {
                *existing
            } else {
                let leaked: &'static str = Box::leak(s.to_string().into_boxed_str());
                set.insert(leaked);
                leaked
            }
        } else {
            // Poisoned interner: fall back to a one-shot leak (correctness
            // over boundedness).
            Box::leak(s.to_string().into_boxed_str())
        };
        memo_insert(s, interned);
        interned
    }

    pub fn store_tune_cache(
        &self,
        entry: &str,
        _spec: &crate::device::hardware_spec::HardwareSpec,
        dims: crate::kernels::tile_picker::ShapeDims,
        winner: &crate::kernels::tile_picker::TileConfig,
        winner_ms: f64,
    ) {
        let mut autotuner = self.autotuner.write().unwrap_or_else(|e| e.into_inner());
        // &'static str keys via the interner — one leak per unique
        // (entry, arch) pair, not per call.
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let entry_leak: &'static str = self.intern_str(entry);
        let key = crate::autotune::KernelKey {
            kernel: entry_leak,
            gpu_arch: arch_leak,
            m: dims.m as usize,
            n: dims.n as usize,
            k: dims.k as usize,
        };
        let config = crate::autotune::AutotuneConfig {
            block_dim: winner.threads,
            tile_kv: winner.block_k,
            grid_stride: winner.grid_stride_m,
            cycles_per_invocation: (winner_ms * 1e6) as u64,
            spec_gamma: 4,
            spec_acceptance_threshold: 0.6,
            spec_alpha: 0.0,
            split_k: winner.split_k,
            arm: 0,
        };
        let _ = autotuner.record(key, config);
    }

    /// SPEED-ROC-3: read-only lookup of the persisted GEMM autotune table for
    /// the canonical workload entries (`grim_decode_gemm`, `grim_prefill_gemm`,
    /// `grim_lm_head`). Unlike `get_or_tune_tiles`, this NEVER triggers the
    /// FCP search — on a miss the caller falls back to the static heuristic
    /// table. Only fields the rocBLAS dispatch consumes (split_k) are honored;
    /// older tables without a recorded `split_k` (0) are ignored.
    pub(crate) fn lookup_tuned_gemm_split_k(
        &self,
        entry: &'static str,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<u32> {
        let autotuner = self.autotuner.read().ok()?;
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let key = crate::autotune::KernelKey {
            kernel: entry,
            gpu_arch: arch_leak,
            m,
            n,
            k,
        };
        let split_k = autotuner.lookup(key)?.split_k;
        (split_k > 1).then_some(split_k)
    }

    /// Persist the in-memory autotune cache to a JSON file at `path`.
    pub fn save_autotune_cache(&self, path: &std::path::Path) -> Result<()> {
        let autotuner = self.autotuner.read().unwrap_or_else(|e| e.into_inner());
        autotuner.save_to_file(path)
    }

    /// Persist the in-memory autotune cache to the default location `.autotune_cache/{gpu_target}.json`.
    pub fn save_default_autotune_cache(&self) -> Result<()> {
        let dir = std::path::Path::new(".autotune_cache");
        if !dir.exists() {
            let _ = std::fs::create_dir_all(dir);
        }
        let path = dir.join(format!("{}.json", self.gpu_target));
        self.save_autotune_cache(&path)
    }

    /// Return a fresh HardwareSpec snapshot describing this device.
    pub fn hardware_spec(&self) -> crate::device::hardware_spec::HardwareSpec {
        crate::device::hardware_spec::HardwareSpec::from(self)
    }

    /// Read-through tile-cache lookup. On a hit, maps the stored `AutotuneConfig` back to a `TileConfig`.
    pub fn get_or_tune_tiles(
        &self,
        entry: &str,
        spec: &crate::device::hardware_spec::HardwareSpec,
        dims: crate::kernels::tile_picker::ShapeDims,
        shape_class: crate::autotune::ShapeClass,
    ) -> crate::kernels::tile_picker::TileConfig {
        // Same interning as store_tune_cache — one leak per unique (entry, arch).
        let arch_leak: &'static str = self.intern_str(&self.gpu_target);
        let entry_leak: &'static str = self.intern_str(entry);
        let key = crate::autotune::KernelKey {
            kernel: entry_leak,
            gpu_arch: arch_leak,
            m: dims.m as usize,
            n: dims.n as usize,
            k: dims.k as usize,
        };

        // 1. Hot path: in-memory table hit.
        {
            let autotuner = self.autotuner.read().unwrap_or_else(|e| e.into_inner());
            if let Some(cfg) = autotuner.lookup(key) {
                return crate::kernels::tile_picker::TileConfig {
                    block_m: 0,
                    block_n: 0,
                    block_k: cfg.tile_kv,
                    split_k: 1,
                    grid_stride_m: cfg.grid_stride,
                    grid_stride_n: cfg.grid_stride,
                    lds_double_buffer: 64 * 1024
                        >= 2 * (2
                            * (cfg.tile_kv * (spec.wavefront_size.max(16))
                                + cfg.tile_kv * (spec.wavefront_size.max(16))
                                + (spec.wavefront_size.max(16)) * (spec.wavefront_size.max(16)))),
                    use_wmma: spec.gcn_arch.starts_with("gfx11")
                        || spec.gcn_arch.starts_with("gfx12"),
                    use_mfma: spec.gcn_arch.starts_with("gfx12")
                        || spec.gcn_arch.starts_with("gfx9"),
                    threads: cfg.block_dim,
                }
                .with_block_geometry(spec, shape_class);
            }
        }

        // 2. Cold path: empirical FCP search. Self-persists, so the next call hits step 1.
        crate::kernels::tile_picker::fcp_fallback_tile_search(self, spec, entry, dims, shape_class)
    }

    /// WI-M2/M3: stamp (self_dev, ctx_dev) for the drift gates and print the launch trace - called while this
    /// device's P1-3 guard is held, so the recorded `ctx_dev` is the context the kernel actually launches under.
    fn stamp_launch_post_pin(&self, trace_on: bool, entry: &str, grid: HipDim3) {
        if !(trace_on || cfg!(test)) {
            return;
        }
        let mut cur_dev: i32 = -1;
        unsafe {
            crate::device::handles::hipGetDevice(&mut cur_dev);
        }
        #[cfg(test)]
        crate::device::util::stamp_launch_context(self.ordinal as i32, cur_dev);
        if trace_on {
            eprintln!(
                "[launch-trace] self_dev={} ctx_dev={} {} grid=({},{},{})",
                self.ordinal, cur_dev, entry, grid.x, grid.y, grid.z
            );
        }
    }

    /// Compile `source` as a **standalone** module and launch `entry` from it.
    ///
    /// Deliberately independent of `compute_kernel_source()`. A diagnostic
    /// kernel that needs a few dozen lines should not be hostage to a compile
    /// error somewhere else in the ~30k-line aggregate -- and while a
    /// neighbouring kernel is mid-edit, the aggregate fails to compile and
    /// takes *every* launch with it, including ones that share no code. A
    /// module containing exactly the code under test is also easier to reason
    /// about when the answer is surprising: there is nothing else in the binary
    /// that could be responsible.
    ///
    /// Results are still cached by source hash, so repeated launches of the same
    /// source compile once. The route counter is recorded under `entry` exactly
    /// as the aggregate path does, so route assertions behave the same.
    /// Preload the cached `.hsaco` modules for `entries` into `module_cache`
    /// on this device using the exact same `jit-hw-adaptive` / standard key
    /// derivation as `launch_compute_kernel_with_solution`.
    pub fn prewarm_compute_entries(&self, entries: &[&str]) {
        crate::device::util::note_current_device(-1);
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        #[cfg(feature = "jit-hw-adaptive")]
        let spec = self.hardware_spec();
        for &entry in entries {
            #[cfg(feature = "jit-hw-adaptive")]
            let (path, lowered_name, cache_key) = {
                // Prewarm both decode-class (grid.y == 1) and prefill-class (grid.y > 1) keys.
                let dims = crate::kernels::tile_picker::ShapeDims::new(64, 2, 64);
                let shape_class = crate::autotune::ShapeClass::from_m(64);
                let kernel_source = crate::kernels::source_asm::compute_kernel_source_with_spec(
                    &spec,
                    entry,
                    shape_class,
                    dims,
                    0,
                    1,
                    None,
                );
                let Ok((p, lowered)) =
                    self.jit_compile_or_cache(&kernel_source, entry, Some(&spec))
                else {
                    continue;
                };
                let key = format!(
                    "grim_{}_{}_{:016x}",
                    entry,
                    self.gpu_target,
                    seahash::hash(kernel_source.as_bytes())
                );
                (p, lowered, key)
            };
            #[cfg(not(feature = "jit-hw-adaptive"))]
            let (path, lowered_name, cache_key) = {
                let kernel_source = crate::kernels::source_asm::compute_kernel_source();
                let hash = seahash::hash(kernel_source.as_bytes());
                let cache_key = format!("grim_{}_{}_{:016x}", entry, self.gpu_target, hash);
                let (p, l) = if let Some((p, l)) =
                    self.hsaco_cache.get_cached_kernel_hashed(&cache_key, hash)
                {
                    (p, l)
                } else if let Ok((code, l)) =
                    jit_compile_hsaco(&kernel_source, entry, &self.gpu_target)
                {
                    match self
                        .hsaco_cache
                        .cache_kernel(&cache_key, &kernel_source, &code, &l)
                    {
                        Ok(p) => (p, l),
                        Err(_) => continue,
                    }
                } else {
                    continue;
                };
                (p, l, cache_key)
            };
            let Ok(path_c) = std::ffi::CString::new(path.to_str().unwrap_or("")) else {
                continue;
            };
            let Ok(entry_c) = std::ffi::CString::new(lowered_name.as_str()) else {
                continue;
            };
            let mut module_cache = self.module_cache.lock().unwrap_or_else(|e| e.into_inner());
            if module_cache.contains_key(&cache_key) {
                continue;
            }
            let mut module: *mut c_void = std::ptr::null_mut();
            if unsafe { hipModuleLoad(&mut module, path_c.as_ptr()) } != hipSuccess {
                continue;
            }
            let mut func: *mut c_void = std::ptr::null_mut();
            if unsafe { hipModuleGetFunction(&mut func, module, entry_c.as_ptr()) } != hipSuccess {
                unsafe {
                    let _ = hipModuleUnload(module);
                }
                continue;
            }
            module_cache.insert(cache_key, (module, func));
        }
    }

    pub fn launch_from_source(
        &self,
        source: &str,
        entry: &str,
        grid: HipDim3,
        block: HipDim3,
        args: &mut [*mut c_void],
    ) -> Result<*mut c_void> {
        use std::ffi::CString;
        // Unguarded seam — jit_compile_or_cache releases its DeviceGuard on
        // return, leaving hipModuleLoad unguarded. Add guard.
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        let (path, lowered) = self.jit_compile_or_cache(source, entry, None)?;

        // Load each .hsaco exactly once and reuse the HIP module across launches.
        //
        // This is a correctness fix, not an optimisation. On this APU's driver,
        // `hipModuleLoad` of a *new* module discards whatever is still pending on
        // the stream: the queued kernel's body never runs (its debug writes never
        // land and its output buffer reads back as zeros) while every HIP call
        // returns success. `launch_from_source` used to reload the module on every
        // call, so a second launch — a different entry or source — silently
        // dropped the still-pending first kernel. Caching by hsaco path removes
        // the per-launch load; the one remaining first-time load is preceded by a
        // stream drain so it cannot discard a pending launch either.
        //
        // The key is the absolute hsaco path (a source+target identity), NOT the
        // per-entry cache key: two entries compiled from the same source share one
        // module and therefore must share one load.
        let module_key = format!("path::{}", path.to_string_lossy());
        let module = {
            let cached = self
                .module_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&module_key)
                .map(|(m, _)| *m);
            match cached {
                Some(m) => m,
                None => {
                    // Drain pending work before a first-time load. A load of a new
                    // module drops in-flight launches on this driver, so work
                    // queued for a *different* module must finish first. Illegal
                    // during stream capture (graph replay), where every module is
                    // expected to be prewarmed anyway.
                    if !self.default_stream.is_null() && !self.is_capturing() {
                        let _ = unsafe { hipStreamSynchronize(self.default_stream) };
                    }
                    let path_c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| {
                        Error::Backend(format!("launch_from_source: bad path: {e}"))
                    })?;
                    let mut module: *mut c_void = std::ptr::null_mut();
                    let load_res = unsafe { hipModuleLoad(&mut module, path_c.as_ptr()) };
                    if load_res != hipSuccess {
                        return Err(Error::Backend(format!(
                            "launch_from_source: hipModuleLoad failed ({load_res}) for {entry}"
                        )));
                    }
                    let mut cache = self.module_cache.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((existing, _)) = cache.get(&module_key) {
                        // Another thread loaded the same module first; keep it.
                        let existing = *existing;
                        drop(cache);
                        unsafe {
                            let _ = hipModuleUnload(module);
                        }
                        existing
                    } else {
                        cache.insert(module_key, (module, std::ptr::null_mut()));
                        drop(cache);
                        self.module_load_count.fetch_add(1, Ordering::SeqCst);
                        module
                    }
                }
            }
        };

        let entry_c = CString::new(lowered.as_str())
            .map_err(|e| Error::Backend(format!("launch_from_source: bad entry: {e}")))?;
        let mut func: *mut c_void = std::ptr::null_mut();
        let res = unsafe { hipModuleGetFunction(&mut func, module, entry_c.as_ptr()) };
        if res != hipSuccess {
            return Err(Error::Backend(format!(
                "launch_from_source: hipModuleGetFunction failed ({res}) for {entry}; \
                 is the entry point guarded out by an #if for this target?"
            )));
        }

        let stream = self.default_stream;
        let res = unsafe {
            hipModuleLaunchKernel(
                func,
                grid.x,
                grid.y,
                grid.z,
                block.x,
                block.y,
                block.z,
                0,
                stream,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        check_hip("launch_from_source: hipModuleLaunchKernel", res)?;
        record_kernel_route(entry);
        Ok(func)
    }

    pub(crate) fn launch_compute_kernel_with_solution(
        &self,
        entry: &str,
        grid: HipDim3,
        block: HipDim3,
        args: &mut [*mut c_void],
        solution_index: Option<i32>,
        shared_mem_bytes: usize,
    ) -> Result<*mut c_void> {
        // Fast path: a previously resolved hipFunction for this (entry, grid-shape, solution_index) launches directly - no source rebuild, no seahash, no CString, no module-cache walk.
        // Same solution_index is required because different indices map to different on-disk hsaco files (cache_key includes.
        // SPEED-CEREMONY: the env probe is latched process-wide (see `alloc_trace_enabled`).
        let trace_on = crate::device::util::alloc_trace_enabled();
        if trace_on {
            eprintln!("[launch-done] {}", entry);
        }
        // SPEED-ROC-12: intern once per unique entry (one leaked &str) — the
        // old `entry.to_string()` heap-allocated on every launch lookup.
        let fast_key = (self.intern_str(entry), grid.x, grid.y, solution_index);
        let cached_func: Option<*mut c_void> = self
            .resolved_kernel_cache
            .read()
            .ok()
            .and_then(|c| c.get(&fast_key).copied());
        if let Some(func) = cached_func {
            if !func.is_null() {
                // P1-3 discipline: the launching thread's HIP context may be parked on another device (profiler probes, multi-device loaders).
                // Pin THIS device or the kernel executes against foreign pointers - observed as GPU page.
                let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
                self.stamp_launch_post_pin(trace_on, entry, grid);
                let stream = self.active_stream();
                if crate::device::util::is_debug_enabled() {
                    eprintln!(
                        "[GRIM_DEBUG launch_cached] dev={} entry={} grid=({},{},{}) block=({},{},{}) smem={} stream={:?}",
                        self.ordinal,
                        entry,
                        grid.x,
                        grid.y,
                        grid.z,
                        block.x,
                        block.y,
                        block.z,
                        shared_mem_bytes,
                        stream
                    );
                }
                // Direct-AQL prototype (GRIM_AQL_SUBMIT=1): an allowlisted
                // kernel family runs on the native AQL queue instead of HIP.
                // The bridge drains this stream first and the host waits for
                // the AQL completion before returning, so cross-queue order
                // is explicit. The HIP path stays the default and fallback.
                if !self.is_capturing() {
                    match crate::device::aql::bridge::try_aql_launch(
                        entry,
                        None,
                        [grid.x, grid.y, grid.z],
                        [block.x, block.y, block.z],
                        shared_mem_bytes,
                        args,
                        stream,
                        self.ordinal as usize,
                    ) {
                        crate::device::aql::bridge::AqlLaunch::Done => {
                            self.launch_counter.fetch_add(1, Ordering::Relaxed);
                            record_kernel_route(entry);
                            drop(_dev_guard);
                            return Ok(stream);
                        }
                        crate::device::aql::bridge::AqlLaunch::Failed(reason) => {
                            return Err(Error::Backend(format!(
                                "AQL dispatch failed after publication: {reason}"
                            )));
                        }
                        _ => {}
                    }
                }
                // DIAGNOSTIC (GRIM_KERNEL_TIMES=1): non-serializing per-entry
                // event timing (D1). Skipped during graph capture.
                let timed = !self.is_capturing() && kernel_times_enabled();
                let (ev0, ev1) = if timed {
                    let (a, b) = acquire_kernel_time_pair(self.ordinal as usize);
                    unsafe {
                        let _ = crate::device::handles::hipEventRecord(a as *mut c_void, stream);
                    }
                    (a, b)
                } else {
                    (0usize, 0usize)
                };
                // Any open AQL batch must finish before HIP work resumes:
                // this kernel may consume its results.
                crate::device::aql::bridge::flush_pending();
                let args_ptr = args.as_mut_ptr();
                trace_capture_state("pre-launch (cached)", stream);
                let launch_res = check_hip("hipModuleLaunchKernel (cached)", unsafe {
                    hipModuleLaunchKernel(
                        func,
                        grid.x,
                        grid.y,
                        grid.z,
                        block.x,
                        block.y,
                        block.z,
                        shared_mem_bytes as u32,
                        stream,
                        args_ptr,
                        std::ptr::null_mut(),
                    )
                });
                if let Err(e) = launch_res {
                    if timed {
                        return_kernel_time_pair(self.ordinal as usize, (ev0, ev1));
                    }
                    return Err(e);
                }
                trace_capture_state("post-launch (cached)", stream);
                self.launch_counter.fetch_add(1, Ordering::Relaxed);
                record_kernel_route(entry);
                if timed {
                    unsafe {
                        let _ = crate::device::handles::hipEventRecord(ev1 as *mut c_void, stream);
                    }
                    enqueue_kernel_time_pending(
                        self.ordinal as usize,
                        stream as usize,
                        entry.to_string(),
                        ev0,
                        ev1,
                    );
                }
                drop(_dev_guard);
                return Ok(stream);
            }
        }

        // Slow path from here on: this launch is the first for (entry, grid,
        // solution) on this device. Resolving it JIT-compiles a new code object
        // (and later `hipModuleLoad`s it), and on this APU's driver the JIT/first
        // load silently discards whatever is still queued on the stream -- a
        // preceding launch's body never runs while every HIP call returns
        // success. `HIP_LAUNCH_BLOCKING=1` hides it. Drain *before* the compile,
        // not immediately before `hipModuleLoad`: the drop happens earlier, so a
        // drain placed at the load site is already too late to save the pending
        // work. Illegal during stream capture, where modules are expected to be
        // prewarmed before `hipStreamBeginCapture`.
        if !self.is_capturing() {
            let _ = unsafe { hipStreamSynchronize(self.active_stream()) };
        }

        // Build the kernel source. Under `jit-hw-adaptive`, inject hardware-specific #defines (wavefront/LDS/CU +
        // tile geometry) via `compute_kernel_source_with_spec` and route the compile through the fingerprinted `jit_compile_or_cache`.
        #[cfg(feature = "jit-hw-adaptive")]
        let (path, lowered_name, cache_key) = {
            let spec = self.hardware_spec();
            // `launch_compute_kernel` is a generic launcher (no GEMM M/N/K in its signature), so infer a coarse (m, n) from the grid dims; the per-op TLOLog tagging is handled at the `matmul_op` layer, not here.
            // K is unknown to the generic launcher; use a conservative default - split-K is derived.
            let (m_val, n_val) = if grid.y > 1 { (grid.x, grid.y) } else { (1, 1) };
            let shape_class = crate::autotune::ShapeClass::from_m(m_val as usize);
            let dims = crate::kernels::tile_picker::ShapeDims::new(m_val, n_val, 64);
            let kernel_source = crate::kernels::source_asm::compute_kernel_source_with_spec(
                &spec,
                entry,
                shape_class,
                dims,
                0,
                1,
                None,
            );
            let (p, lowered) = self.jit_compile_or_cache(&kernel_source, entry, Some(&spec))?;
            let mut key = format!(
                "grim_{}_{}_{:016x}",
                entry,
                self.gpu_target,
                seahash::hash(kernel_source.as_bytes())
            );
            if let Some(sol) = solution_index {
                key = format!("{}_sol{}", key, sol);
            }
            (p, lowered, key)
        };

        #[cfg(not(feature = "jit-hw-adaptive"))]
        let (path, lowered_name, cache_key) = {
            let kernel_source = crate::kernels::source_asm::compute_kernel_source();
            let hash = seahash::hash(kernel_source.as_bytes());
            let base_key = format!("grim_{}_{}_{:016x}", entry, self.gpu_target, hash);
            let cache_key = if let Some(sol) = solution_index {
                format!("{}_sol{}", base_key, sol)
            } else {
                base_key
            };
            let (path, lowered_name) = if let Some((cached_path, cached_lowered)) =
                self.hsaco_cache.get_cached_kernel_hashed(&cache_key, hash)
            {
                (cached_path, cached_lowered)
            } else {
                let (code, lowered) = jit_compile_hsaco(&kernel_source, entry, &self.gpu_target)?;
                let p =
                    self.hsaco_cache
                        .cache_kernel(&cache_key, &kernel_source, &code, &lowered)?;
                (p, lowered)
            };
            (path, lowered_name, cache_key)
        };

        let path_c = std::ffi::CString::new(path.to_str().unwrap_or(""))
            .map_err(|e| Error::Backend(format!("hsaco path CString: {}", e)))?;
        let entry_c = std::ffi::CString::new(lowered_name.as_str())
            .map_err(|e| Error::Backend(format!("entry CString: {}", e)))?;

        // Load the HIP module once per unique kernel; reuse the cached module +
        // Pin the current device to self.ordinal before loading.
        //
        // This guard is correct but is NOT the explanation for status 209. A
        // measured failure on ordinal 1 printed `gpu_target=gfx1200,
        // self.ordinal=1, ctx_device=1, ctx_arch=gfx1200, hsa_override=None` -
        // code object, cached ordinal and real context all agreed, with the
        // request asking for ~36 GB on a 17.1 GB card. 209 there was the driver
        // failing to materialize a code object under VRAM exhaustion, reported
        // through the "no binary for gpu" code, and the failing entry moved
        // between runs (grim_silu_mul, then grim_rms_norm) which an arch fault
        // would not do. Check the bytes, not just the ordinals, before blaming
        // the context.
        // Force a real hipSetDevice — CUR_DEV cache can be stale (drifted thread
        // context during graph capture) causing hipModuleLoad 209.
        crate::device::util::note_current_device(-1);
        let _dev_guard = crate::device::util::DeviceGuard::set(self.ordinal as i32);
        self.stamp_launch_post_pin(trace_on, entry, grid);
        let mut module_cache = self.module_cache.lock().unwrap_or_else(|e| e.into_inner());
        let (_module, func) = if let Some(cached) = module_cache.get(&cache_key) {
            let (m, f) = *cached;
            if let Ok(mut fast) = self.resolved_kernel_cache.write() {
                fast.insert(fast_key, f);
            }
            (m, f)
        } else {
            if PREWARM_COMPLETE.load(std::sync::atomic::Ordering::Relaxed)
                && std::env::var_os("GRIM_WARN_LATE_MODULE_LOAD").is_some()
            {
                eprintln!(
                    "[rocm-late-module-load] dev={} entry={} path={}",
                    self.ordinal,
                    entry,
                    path.display()
                );
            }
            // The pending-work drain lives at the top of the slow path, before
            // the JIT compile — a drain here, immediately before `hipModuleLoad`,
            // is too late because the drop already happened during the compile.
            let mut module: *mut c_void = std::ptr::null_mut();
            let load_res = unsafe { hipModuleLoad(&mut module, path_c.as_ptr()) };
            if load_res != hipSuccess {
                // Report the real HIP context alongside the cached ordinal, and
                // free VRAM alongside both. When these agree (`ctx_device ==
                // self.ordinal`, `ctx_arch == gpu_target`) the 209 is not a
                // context problem - look at how much memory was being asked for.
                let mut ctx_dev: i32 = -1;
                unsafe {
                    let _ = crate::device::handles::hipGetDevice(&mut ctx_dev);
                }
                let ctx_arch = crate::device::util::detect_gpu_arch(ctx_dev);
                let hsa_override = std::env::var("HSA_OVERRIDE_GFX_VERSION").ok();
                let (vram_free, vram_total) = crate::vram_info(self.ordinal);
                let spilled = crate::memory::budget::managed_fallback_bytes();
                return Err(Error::Backend(format!(
                    "hipModuleLoad failed: {load_res} (entry={entry}, path={}, \
                     gpu_target={}, self.ordinal={}, ctx_device={ctx_dev}, \
                     ctx_arch={ctx_arch}, hsa_override={hsa_override:?}, \
                     vram_free={:.2}/{:.2} GB, managed_fallback={:.2} GB)",
                    path.display(),
                    self.gpu_target,
                    self.ordinal,
                    vram_free as f64 / 1e9,
                    vram_total as f64 / 1e9,
                    spilled as f64 / 1e9
                )));
            }
            let mut func: *mut c_void = std::ptr::null_mut();
            let res = unsafe { hipModuleGetFunction(&mut func, module, entry_c.as_ptr()) };
            if res != hipSuccess {
                unsafe {
                    hipModuleUnload(module);
                }
                return Err(Error::Backend(format!(
                    "hipModuleGetFunction failed: {} for entry={:?} (path={})",
                    res,
                    entry_c.to_string_lossy(),
                    path.display()
                )));
            }
            self.module_load_count.fetch_add(1, Ordering::SeqCst);
            module_cache.insert(cache_key, (module, func));
            if let Ok(mut fast) = self.resolved_kernel_cache.write() {
                fast.insert(fast_key, func);
            }
            (module, func)
        };
        drop(module_cache);

        let stream = self.active_stream();
        if crate::device::util::is_debug_enabled() {
            eprintln!(
                "[GRIM_DEBUG launch] dev={} entry={} grid=({},{},{}) block=({},{},{}) smem={} stream={:?}",
                self.ordinal,
                entry,
                grid.x,
                grid.y,
                grid.z,
                block.x,
                block.y,
                block.z,
                shared_mem_bytes,
                stream
            );
        }

        if !self.is_capturing() {
            match crate::device::aql::bridge::try_aql_launch(
                entry,
                Some(&path),
                [grid.x, grid.y, grid.z],
                [block.x, block.y, block.z],
                shared_mem_bytes,
                args,
                stream,
                self.ordinal as usize,
            ) {
                crate::device::aql::bridge::AqlLaunch::Done => {
                    self.launch_counter.fetch_add(1, Ordering::Relaxed);
                    record_kernel_route(entry);
                    return Ok(stream);
                }
                crate::device::aql::bridge::AqlLaunch::Failed(reason) => {
                    return Err(Error::Backend(format!(
                        "AQL dispatch failed after publication: {reason}"
                    )));
                }
                _ => {}
            }
        }
        // Any open AQL batch must finish before HIP work resumes.
        crate::device::aql::bridge::flush_pending();
        let args_ptr = args.as_mut_ptr();
        check_hip("hipModuleLaunchKernel", unsafe {
            hipModuleLaunchKernel(
                func,
                grid.x,
                grid.y,
                grid.z,
                block.x,
                block.y,
                block.z,
                shared_mem_bytes as u32,
                stream,
                args_ptr,
                std::ptr::null_mut(),
            )
        })?;
        self.launch_counter.fetch_add(1, Ordering::Relaxed);
        record_kernel_route(entry);
        Ok(stream)
    }
}

// ----- lock-free memo for interned entry names ------------------------------
//
// `intern_str` guards `str_interner` with a `Mutex`, and the launch path calls
// it once per launch just to rebuild the resolved-kernel key `(interned entry,
// grid.x, grid.y, solution_index)` -- plus twice per autotune-key construction.
// An entry name is immutable once constructed, so the first dispatch interns it
// and publishes the `&'static str` here; every later launch reads it back with
// one acquire load and a short string compare, no lock. The mutex-backed
// interner stays as the fallback for misses (and for a full table), so
// correctness never depends on the memo.

const ENTRY_MEMO_SLOTS: usize = 512; // power of two, open-addressed

struct InternedName {
    name: &'static str,
}

static ENTRY_MEMO: [std::sync::atomic::AtomicPtr<InternedName>; ENTRY_MEMO_SLOTS] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; ENTRY_MEMO_SLOTS];

#[inline]
fn memo_slot(hash: usize, probe: usize) -> usize {
    hash.wrapping_add(probe) & (ENTRY_MEMO_SLOTS - 1)
}

/// Look up an already-interned name. `None` means "not memoized (yet)" and the
/// caller must fall back to the interner.
#[inline]
fn memo_lookup(s: &str) -> Option<&'static str> {
    let hash = seahash::hash(s.as_bytes()) as usize;
    for probe in 0..ENTRY_MEMO_SLOTS {
        let slot = ENTRY_MEMO[memo_slot(hash, probe)].load(Ordering::Acquire);
        if slot.is_null() {
            return None;
        }
        // SAFETY: slots only ever hold leaked `InternedName`s (never freed),
        // published with `Release` after full initialisation, so the `Acquire`
        // load above sees an immutable, fully-initialised value.
        let name = unsafe { (*slot).name };
        if name == s {
            return Some(name);
        }
    }
    None
}

/// Publish `interned` under `s`. `interned` is the interned form of `s` and
/// must compare equal to it -- the memo identifies names by content, so a
/// handle with different content would never be found. Best effort: a full
/// table or a lost race just leaves the entry unmemoized -- correct, only
/// slower.
fn memo_insert(s: &str, interned: &'static str) {
    let hash = seahash::hash(s.as_bytes()) as usize;
    for probe in 0..ENTRY_MEMO_SLOTS {
        let atom = &ENTRY_MEMO[memo_slot(hash, probe)];
        let slot = atom.load(Ordering::Acquire);
        if !slot.is_null() {
            // SAFETY: as in `memo_lookup`.
            if unsafe { (*slot).name } == s {
                return;
            }
            continue;
        }
        let fresh = Box::into_raw(Box::new(InternedName { name: interned }));
        match atom.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::Release,
            Ordering::Acquire,
        ) {
            Ok(_) => return,
            Err(_) => {
                // Another thread filled this slot first; ours is unused.
                // SAFETY: `fresh` was just boxed here and never shared.
                unsafe { drop(Box::from_raw(fresh)) };
            }
        }
    }
}

#[cfg(test)]
mod entry_memo_tests {
    use super::*;

    /// One handle per name: the first insert wins and later lookups return it,
    /// while different content (including a prefix of an existing name) misses.
    #[test]
    fn entry_memo_returns_one_handle_per_name() {
        let raw = "memo_test::grim_add";
        assert_eq!(memo_lookup(raw), None, "fresh name misses");
        let first: &'static str = Box::leak(raw.to_string().into_boxed_str());
        memo_insert(raw, first);
        assert_eq!(memo_lookup(raw), Some(first));
        // A second interning of the same content must not replace the handle.
        let second: &'static str = Box::leak(raw.to_string().into_boxed_str());
        assert_ne!(first.as_ptr(), second.as_ptr());
        memo_insert(raw, second);
        assert_eq!(memo_lookup(raw), Some(first));
        assert_eq!(memo_lookup("memo_test::grim_add2"), None);
        assert_eq!(memo_lookup("memo_test::grim_ad"), None);
    }

    /// Concurrent first-sightings must all agree on one handle and every later
    /// lookup must hit.
    #[test]
    fn entry_memo_is_thread_safe() {
        const NAMES: usize = 32;
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for i in 0..NAMES {
                        let raw = format!("memo_thread::{i}");
                        let hit = memo_lookup(&raw).unwrap_or_else(|| {
                            let leaked: &'static str = Box::leak(raw.clone().into_boxed_str());
                            memo_insert(&raw, leaked);
                            memo_lookup(&raw).expect("inserted name is visible")
                        });
                        assert_eq!(hit, raw);
                    }
                });
            }
        });
        for i in 0..NAMES {
            let raw = format!("memo_thread::{i}");
            assert_eq!(memo_lookup(&raw), Some(raw.as_str()));
        }
    }
}

// ----- S4: dispatch route counter -------------------------------------------
//
// Every workstream's T2 journey test asserts "route counter > 0" to prove a
// model actually dispatched to the kernel under test. Before this, the only
// number available was `RocmDevice::launch_counter`, a per-device **total**, so
// such a test could not distinguish "my kernel ran" from "some other kernel ran
// 40 times". A journey test that passes because an unrelated kernel incremented
// a shared total is worse than no test: it reports success for a fallback.
//
// The table below is lock-free: one open-addressed slot array of (leaked name,
// relaxed count). A repeat launch hashes, probes, compares the name and does
// one relaxed add -- no `RwLock`, no `HashMap`, no `Arc` clone, no allocation.
// The previous shape cloned an `Arc` out of a shared `RwLock` on every launch;
// the map is still there, it is just fixed-size now. Relaxed ordering is
// correct: increments are independent per launch and a reader only needs
// eventual visibility, not a total order across kernels.
//
// `routes_enabled()` is the process-latched diagnostic switch. It defaults on
// (journey tests and the mcut sweep read the counters), and
// `GRIM_ROUTE_COUNTERS=0` turns recording into one relaxed branch.

/// Whether load-time kernel prewarm has completed; set by
/// [`mark_prewarm_complete`] so late `hipModuleLoad` calls can be flagged when
/// `GRIM_WARN_LATE_MODULE_LOAD=1`.
static PREWARM_COMPLETE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Mark load-time kernel prewarm complete so late `hipModuleLoad` calls can be
/// flagged when `GRIM_WARN_LATE_MODULE_LOAD=1`.
pub fn mark_prewarm_complete() {
    PREWARM_COMPLETE.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Process-latched route-counting probe (`GRIM_ROUTE_COUNTERS=0` disables).
fn routes_enabled() -> bool {
    route_counting_enabled(&crate::device::util::knobs::GRIM_ROUTE_COUNTERS)
}

/// The latch policy, split out so a test can pin it on a private knob instead
/// of mutating the process-wide one (which concurrent tests read).
fn route_counting_enabled(knob: &crate::device::util::EnvKnob) -> bool {
    !matches!(knob.get(), Ok("0" | "false" | "off"))
}

/// One slot of the lock-free route table: a leaked name plus its count.
struct RouteSlot {
    name: std::sync::atomic::AtomicPtr<RouteName>,
    count: std::sync::atomic::AtomicU64,
}

/// A registered route name. Leaked on first sighting; never removed (a reset
/// only zeroes counts), so a non-null slot pointer is stable forever.
struct RouteName {
    name: String,
}

impl RouteSlot {
    const fn new() -> Self {
        Self {
            name: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
            count: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

const ROUTE_SLOTS: usize = 1024;

static ROUTE_TABLE: [RouteSlot; ROUTE_SLOTS] = [const { RouteSlot::new() }; ROUTE_SLOTS];

/// Registrations that found no free slot (or racing registrations already
/// counted through the winner). Counted so a full table is never silent.
static ROUTE_OVERFLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record one successful launch of `entry`.
///
/// Called from the launch path next to the existing `launch_counter` increment,
/// so it counts *successful* launches only: a failed `hipModuleLaunchKernel`
/// returns early via `check_hip(...)?` and never reaches here.
pub fn record_kernel_route(entry: &str) {
    record_kernel_route_inner(entry, &ROUTE_TABLE, routes_enabled());
}

/// The recording body with the table and the switch injected, so a test can
/// prove both the per-entry counting and the off-branch on a private table
/// without touching process-global counters that other tests reset.
fn record_kernel_route_inner(entry: &str, table: &[RouteSlot], enabled: bool) {
    if !enabled {
        return;
    }
    let hash = seahash::hash(entry.as_bytes()) as usize;
    for probe in 0..table.len() {
        let slot = &table[hash.wrapping_add(probe) % table.len()];
        let name = slot.name.load(Ordering::Acquire);
        if name.is_null() {
            // First sighting: allocation happens here and only here.
            let fresh = Box::into_raw(Box::new(RouteName {
                name: entry.to_string(),
            }));
            match slot.name.compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    slot.count.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(_) => {
                    // Lost the registration race: drop our copy and count
                    // against the winner (the slot can never go null again).
                    // SAFETY: `fresh` came from `Box::into_raw` above and was
                    // never published, so this reconstitutes its only owner.
                    unsafe { drop(Box::from_raw(fresh)) };
                    let name = slot.name.load(Ordering::Acquire);
                    if !name.is_null() && unsafe { (*name).name == entry } {
                        slot.count.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    continue;
                }
            }
        }
        // SAFETY: a non-null slot name is a leaked `RouteName` that lives for
        // the process lifetime (entries are never removed).
        if unsafe { (*name).name == entry } {
            slot.count.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    ROUTE_OVERFLOW.fetch_add(1, Ordering::Relaxed);
}

/// Launches recorded for `entry`, or 0 if it has never run.
///
/// Reading an unknown name does **not** create an entry: a journey test that
/// accidentally registered a phantom route would make the next test's "counter
/// > 0" assertion pass for the wrong reason.
pub fn rocm_kernel_route_counter(entry: &str) -> u64 {
    lookup_route_count(entry, &ROUTE_TABLE)
}

fn lookup_route_count(entry: &str, table: &[RouteSlot]) -> u64 {
    let hash = seahash::hash(entry.as_bytes()) as usize;
    for probe in 0..table.len() {
        let slot = &table[hash.wrapping_add(probe) % table.len()];
        let name = slot.name.load(Ordering::Acquire);
        if name.is_null() {
            return 0;
        }
        // SAFETY: as in the recording path.
        if unsafe { (*name).name == entry } {
            return slot.count.load(Ordering::Relaxed);
        }
    }
    0
}

/// Every recorded route as `(name, count)`, sorted by name.
///
/// Sorted so a multi-kernel failure message is stable across runs; unsorted
/// output is the sort of noise that gets a real regression dismissed.
/// Per-entry cumulative kernel time for the GRIM_KERNEL_TIMES diagnostic.
/// (entry -> count, total microseconds). Snapshot returns entries sorted.
fn kernel_time_map() -> &'static std::sync::Mutex<std::collections::HashMap<String, (u64, u64)>> {
    static TIMES: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, (u64, u64)>>,
    > = std::sync::OnceLock::new();
    TIMES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

pub fn kernel_times_snapshot() -> Vec<(String, u64, u64)> {
    drain_kernel_time_events(None);
    let m = kernel_time_map();
    let mut v: Vec<(String, u64, u64)> = m
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(k, (c, us))| (k.clone(), *c, *us))
        .collect();
    v.sort_by(|a, b| b.2.cmp(&a.2));
    v
}

const KERNEL_TIME_POOL_INIT_CAP: usize = 256;
const KERNEL_TIME_POOL_MAX_CAP: usize = 4096;

trait KernelTimeEventOps {
    fn create_pair(&mut self, device: usize) -> (usize, usize);
    fn sync_event(&mut self, device: usize, ev: usize);
    fn elapsed_ms(&mut self, device: usize, ev0: usize, ev1: usize) -> f32;
}

struct HipKernelTimeEventOps;

impl KernelTimeEventOps for HipKernelTimeEventOps {
    fn create_pair(&mut self, device: usize) -> (usize, usize) {
        let _guard = crate::device::util::DeviceGuard::set(device as i32);
        let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
        unsafe {
            let _ = crate::device::handles::hipEventCreate(&mut a);
            let _ = crate::device::handles::hipEventCreate(&mut b);
        }
        (a as usize, b as usize)
    }

    fn sync_event(&mut self, device: usize, ev: usize) {
        let _guard = crate::device::util::DeviceGuard::set(device as i32);
        unsafe {
            let _ = crate::device::handles::hipEventSynchronize(ev as *mut c_void);
        }
    }

    fn elapsed_ms(&mut self, device: usize, ev0: usize, ev1: usize) -> f32 {
        let _guard = crate::device::util::DeviceGuard::set(device as i32);
        let mut ms = 0.0f32;
        unsafe {
            let _ = crate::device::handles::hipEventElapsedTime(
                &mut ms,
                ev0 as *mut c_void,
                ev1 as *mut c_void,
            );
        }
        ms
    }
}

#[derive(Default)]
struct DeviceEventPool {
    free: std::collections::VecDeque<(usize, usize)>,
    allocated: usize,
}

struct KernelTimeEventState {
    init_cap: usize,
    max_cap: usize,
    pools: std::collections::HashMap<usize, DeviceEventPool>,
    /// Pending timed launches keyed by `(device_ordinal, stream_ptr)`.
    pending: std::collections::HashMap<
        (usize, usize),
        std::collections::VecDeque<(String, usize, usize)>,
    >,
}

impl KernelTimeEventState {
    fn new(init_cap: usize, max_cap: usize) -> Self {
        Self {
            init_cap,
            max_cap,
            pools: std::collections::HashMap::new(),
            pending: std::collections::HashMap::new(),
        }
    }

    fn acquire_pair(
        &mut self,
        device: usize,
        ops: &mut impl KernelTimeEventOps,
        acc: &mut std::collections::HashMap<String, (u64, u64)>,
    ) -> (usize, usize) {
        let needs_drain = {
            let pool = self.pools.entry(device).or_default();
            if let Some(pair) = pool.free.pop_front() {
                return pair;
            }
            if pool.allocated < self.max_cap {
                let target_grow = if pool.allocated == 0 {
                    self.init_cap.min(self.max_cap)
                } else {
                    pool.allocated.min(self.max_cap - pool.allocated)
                };
                for _ in 0..target_grow {
                    let pair = ops.create_pair(device);
                    pool.free.push_back(pair);
                    pool.allocated += 1;
                }
                if let Some(pair) = pool.free.pop_front() {
                    return pair;
                }
            }
            true
        };

        if needs_drain {
            self.drain_oldest_half(device, ops, acc);
        }

        let pool = self.pools.entry(device).or_default();
        if let Some(pair) = pool.free.pop_front() {
            pair
        } else {
            // Fallback if all pairs were somehow held outside `pending`.
            let pair = ops.create_pair(device);
            pool.allocated += 1;
            pair
        }
    }

    fn return_pair(&mut self, device: usize, pair: (usize, usize)) {
        self.pools.entry(device).or_default().free.push_back(pair);
    }

    fn enqueue_pending(
        &mut self,
        device: usize,
        stream: usize,
        entry: String,
        ev0: usize,
        ev1: usize,
    ) {
        self.pending
            .entry((device, stream))
            .or_default()
            .push_back((entry, ev0, ev1));
    }

    fn drain_oldest_half(
        &mut self,
        device: usize,
        ops: &mut impl KernelTimeEventOps,
        acc: &mut std::collections::HashMap<String, (u64, u64)>,
    ) {
        let mut keys: Vec<(usize, usize)> = self
            .pending
            .iter()
            .filter(|((d, _), q)| *d == device && !q.is_empty())
            .map(|(k, _)| *k)
            .collect();
        keys.sort_unstable();

        for key in keys {
            let mut batch = Vec::new();
            if let Some(q) = self.pending.get_mut(&key) {
                let take = q.len().div_ceil(2);
                batch.reserve(take);
                for _ in 0..take {
                    if let Some(item) = q.pop_front() {
                        batch.push(item);
                    }
                }
            }
            self.resolve_batch(key.0, batch, ops, acc);
        }
    }

    fn drain(
        &mut self,
        device: Option<usize>,
        ops: &mut impl KernelTimeEventOps,
        acc: &mut std::collections::HashMap<String, (u64, u64)>,
    ) {
        let mut keys: Vec<(usize, usize)> = self
            .pending
            .iter()
            .filter(|((d, _), q)| device.is_none_or(|target| *d == target) && !q.is_empty())
            .map(|(k, _)| *k)
            .collect();
        keys.sort_unstable();

        for key in keys {
            if let Some(q) = self.pending.remove(&key) {
                let batch: Vec<(String, usize, usize)> = q.into_iter().collect();
                self.resolve_batch(key.0, batch, ops, acc);
            }
        }
    }

    fn resolve_batch(
        &mut self,
        device: usize,
        batch: Vec<(String, usize, usize)>,
        ops: &mut impl KernelTimeEventOps,
        acc: &mut std::collections::HashMap<String, (u64, u64)>,
    ) {
        if batch.is_empty() {
            return;
        }
        // Synchronize ONCE on the newest pending ev1 for this (device, stream).
        let newest_ev1 = batch.last().expect("non-empty batch").2;
        ops.sync_event(device, newest_ev1);

        let dev_key = format!("__dev{device}_total__");
        let pool = self.pools.entry(device).or_default();
        for (entry, ev0, ev1) in batch {
            let ms = ops.elapsed_ms(device, ev0, ev1);
            let us = (ms.max(0.0) * 1000.0) as u64;
            let e = acc.entry(entry).or_insert((0, 0));
            e.0 += 1;
            e.1 += us;
            let de = acc.entry(dev_key.clone()).or_insert((0, 0));
            de.0 += 1;
            de.1 += us;
            pool.free.push_back((ev0, ev1));
        }
    }
}

fn kernel_time_event_state() -> &'static std::sync::Mutex<KernelTimeEventState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<KernelTimeEventState>> =
        std::sync::OnceLock::new();
    STATE.get_or_init(|| {
        std::sync::Mutex::new(KernelTimeEventState::new(
            KERNEL_TIME_POOL_INIT_CAP,
            KERNEL_TIME_POOL_MAX_CAP,
        ))
    })
}

fn acquire_kernel_time_pair(device: usize) -> (usize, usize) {
    let mut state = kernel_time_event_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut acc = kernel_time_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut ops = HipKernelTimeEventOps;
    state.acquire_pair(device, &mut ops, &mut acc)
}

fn return_kernel_time_pair(device: usize, pair: (usize, usize)) {
    let mut state = kernel_time_event_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    state.return_pair(device, pair);
}

fn enqueue_kernel_time_pending(
    device: usize,
    stream: usize,
    entry: String,
    ev0: usize,
    ev1: usize,
) {
    let mut state = kernel_time_event_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    state.enqueue_pending(device, stream, entry, ev0, ev1);
}

/// Drain pending non-serializing kernel-time events for `device` (or all
/// devices when `None`), synchronizing once on the newest `ev1` per matching
/// `(device, stream)` and accumulating elapsed times into `kernel_time_map()`.
pub(crate) fn drain_kernel_time_events(device: Option<usize>) {
    let mut state = kernel_time_event_state()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut acc = kernel_time_map().lock().unwrap_or_else(|e| e.into_inner());
    let mut ops = HipKernelTimeEventOps;
    state.drain(device, &mut ops, &mut acc);
}

pub fn kernel_route_snapshot() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = ROUTE_TABLE
        .iter()
        .filter_map(|slot| {
            let count = slot.count.load(Ordering::Relaxed);
            if count == 0 {
                return None;
            }
            let name = slot.name.load(Ordering::Acquire);
            if name.is_null() {
                return None;
            }
            // SAFETY: a non-null slot name is a leaked `RouteName` that lives
            // for the process lifetime.
            Some((unsafe { (*name).name.clone() }, count))
        })
        .collect();
    v.sort();
    v
}

/// Clear every counter. For test isolation.
///
/// Names stay registered (they are leaked and immutable); zeroing the counts
/// is what makes [`kernel_route_snapshot`] empty again and keeps a later
/// re-registration from allocating.
pub fn reset_kernel_route_counters() {
    for slot in &ROUTE_TABLE {
        slot.count.store(0, Ordering::Relaxed);
    }
    ROUTE_OVERFLOW.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod route_table_tests {
    use super::*;
    use crate::device::util::EnvKnob;

    fn private_table() -> &'static [RouteSlot] {
        let table: [RouteSlot; ROUTE_SLOTS] = std::array::from_fn(|_| RouteSlot::new());
        Box::leak(Box::new(table))
    }

    /// T1.5/T1.6: with the diagnostic off, recording is a branch that changes
    /// nothing; with it on, one per-entry atomic increments per launch. Runs
    /// on a private table so it cannot race the process-global counters.
    #[test]
    fn recording_is_latched_and_counts_per_entry() {
        let table = private_table();
        record_kernel_route_inner("grim_ws1_route_probe", table, false);
        assert_eq!(
            lookup_route_count("grim_ws1_route_probe", table),
            0,
            "off: recording must not create an entry or move a counter"
        );
        record_kernel_route_inner("grim_ws1_route_probe", table, true);
        record_kernel_route_inner("grim_ws1_route_probe", table, true);
        record_kernel_route_inner("grim_ws1_route_other", table, true);
        assert_eq!(lookup_route_count("grim_ws1_route_probe", table), 2);
        assert_eq!(lookup_route_count("grim_ws1_route_other", table), 1);
        assert_eq!(lookup_route_count("grim_ws1_route_absent", table), 0);
    }

    /// The latch policy on a private knob: default on, `0`/`false`/`off` off.
    #[test]
    fn route_counting_latch_policy() {
        let unset = EnvKnob::new("GRIM_TEST_ROUTE_COUNTERS_UNSET");
        temp_env::with_var_unset("GRIM_TEST_ROUTE_COUNTERS_UNSET", || {
            assert!(route_counting_enabled(&unset), "unset defaults on");
        });
        let off = EnvKnob::new("GRIM_TEST_ROUTE_COUNTERS_OFF");
        temp_env::with_var("GRIM_TEST_ROUTE_COUNTERS_OFF", Some("0"), || {
            assert!(!route_counting_enabled(&off));
        });
        let on = EnvKnob::new("GRIM_TEST_ROUTE_COUNTERS_ON");
        temp_env::with_var("GRIM_TEST_ROUTE_COUNTERS_ON", Some("1"), || {
            assert!(route_counting_enabled(&on));
        });
    }

    /// A repeated name reuses one slot: no growth, no re-registration.
    #[test]
    fn repeated_recording_reuses_one_slot() {
        let table = private_table();
        for _ in 0..1000 {
            record_kernel_route_inner("grim_ws1_route_repeat", table, true);
        }
        assert_eq!(lookup_route_count("grim_ws1_route_repeat", table), 1000);
        let occupied = table
            .iter()
            .filter(|s| !s.name.load(Ordering::Acquire).is_null())
            .count();
        assert_eq!(occupied, 1, "one name must occupy exactly one slot");
    }
}

#[cfg(test)]
mod kernel_time_tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    struct MockEventOps {
        next_id: usize,
        sync_calls: Vec<(usize, usize)>,
        elapsed_calls: Vec<(usize, usize, usize)>,
    }

    impl MockEventOps {
        fn new() -> Self {
            Self {
                next_id: 1,
                sync_calls: Vec::new(),
                elapsed_calls: Vec::new(),
            }
        }
    }

    impl KernelTimeEventOps for MockEventOps {
        fn create_pair(&mut self, _device: usize) -> (usize, usize) {
            let a = self.next_id;
            let b = self.next_id + 1;
            self.next_id += 2;
            (a, b)
        }

        fn sync_event(&mut self, device: usize, ev: usize) {
            self.sync_calls.push((device, ev));
        }

        fn elapsed_ms(&mut self, device: usize, ev0: usize, ev1: usize) -> f32 {
            self.elapsed_calls.push((device, ev0, ev1));
            // Deterministic 0.010 ms = 10 us per pair.
            0.010
        }
    }

    #[test]
    fn d1_pool_no_pair_reused_before_resolved() {
        let mut state =
            KernelTimeEventState::new(KERNEL_TIME_POOL_INIT_CAP, KERNEL_TIME_POOL_MAX_CAP);
        let mut ops = MockEventOps::new();
        let mut acc: HashMap<String, (u64, u64)> = HashMap::new();

        let mut in_flight = HashSet::new();
        let mut pairs = Vec::new();
        // Acquire 256 + 1 pairs without draining: no pair may be reused while pending,
        // and the 257th must trigger pool growth (256 -> 512).
        for i in 0..(KERNEL_TIME_POOL_INIT_CAP + 1) {
            let pair = state.acquire_pair(0, &mut ops, &mut acc);
            assert!(
                in_flight.insert(pair),
                "event pair {pair:?} reused before being resolved at launch {i}"
            );
            state.enqueue_pending(0, 0x1000, format!("k_{i}"), pair.0, pair.1);
            pairs.push(pair);
        }

        let pool = state.pools.get(&0).expect("device 0 pool");
        assert_eq!(pool.allocated, 512);
        assert_eq!(
            ops.sync_calls.len(),
            0,
            "no sync during non-serializing launches"
        );

        // Drain device 0: must sync ONCE on the newest ev1 and resolve in launch order.
        state.drain(Some(0), &mut ops, &mut acc);
        assert_eq!(ops.sync_calls, vec![(0, pairs.last().unwrap().1)]);
        assert_eq!(ops.elapsed_calls.len(), 257);
        for (i, &(ev0, ev1)) in pairs.iter().enumerate() {
            assert_eq!(ops.elapsed_calls[i], (0, ev0, ev1));
        }

        let pool = state.pools.get(&0).expect("device 0 pool");
        assert_eq!(
            pool.free.len(),
            pool.allocated,
            "no leaked events after drain"
        );
        assert_eq!(acc.get("__dev0_total__"), Some(&(257, 257 * 10)));
    }

    /// `GRIM_KERNEL_TIMES` is read once and latched, exactly like
    /// `GRIM_ALLOC_TRACE`: on first use the cached value matches a direct
    /// environment read for both set and unset, and changing the variable
    /// afterwards does not change behaviour.
    ///
    /// Uses private `OnceLock`s (through `latched_kernel_times`) so it neither
    /// depends on nor disturbs the process-wide latch.
    #[test]
    fn kernel_times_probe_matches_direct_read_and_latches() {
        // --- set ---
        temp_env::with_var("GRIM_KERNEL_TIMES", Some("1"), || {
            let latch = std::sync::OnceLock::new();
            assert_eq!(
                latched_kernel_times(&latch),
                std::env::var_os("GRIM_KERNEL_TIMES").is_some(),
                "set: cached value must match a direct read"
            );
            assert!(latched_kernel_times(&latch));
            // A change after the first read must not change behaviour.
            unsafe { std::env::remove_var("GRIM_KERNEL_TIMES") };
            assert!(
                latched_kernel_times(&latch),
                "latched on: removing the variable later must not disable timing"
            );
            assert!(std::env::var_os("GRIM_KERNEL_TIMES").is_none());
        });
        // --- unset ---
        temp_env::with_var_unset("GRIM_KERNEL_TIMES", || {
            let latch = std::sync::OnceLock::new();
            assert_eq!(
                latched_kernel_times(&latch),
                std::env::var_os("GRIM_KERNEL_TIMES").is_some(),
                "unset: cached value must match a direct read"
            );
            assert!(!latched_kernel_times(&latch));
            // Any value counts as set (the old `var_os(..).is_some()` semantics),
            // but the latch keeps the first read.
            unsafe { std::env::set_var("GRIM_KERNEL_TIMES", "0") };
            assert!(
                !latched_kernel_times(&latch),
                "latched off: setting the variable later must not enable timing"
            );
        });
    }

    #[test]
    fn d1_pool_growth_and_oldest_half_drain_on_exhaustion() {
        let mut state = KernelTimeEventState::new(4, 8);
        let mut ops = MockEventOps::new();
        let mut acc: HashMap<String, (u64, u64)> = HashMap::new();

        let mut pairs = Vec::new();
        for _ in 0..8 {
            let pair = state.acquire_pair(0, &mut ops, &mut acc);
            state.enqueue_pending(0, 0x2000, "kern".to_string(), pair.0, pair.1);
            pairs.push(pair);
        }
        assert_eq!(state.pools[&0].allocated, 8);
        assert_eq!(state.pools[&0].free.len(), 0);
        assert_eq!(ops.sync_calls.len(), 0);

        // 9th acquire hits max_cap=8 -> must drain oldest half (4 pairs),
        // syncing once on the 4th pair's ev1, and return one of the freed pairs.
        let p9 = state.acquire_pair(0, &mut ops, &mut acc);
        assert_eq!(state.pools[&0].allocated, 8, "must not exceed max_cap");
        assert_eq!(ops.sync_calls, vec![(0, pairs[3].1)]);
        assert_eq!(ops.elapsed_calls.len(), 4);
        assert_eq!(acc.get("kern"), Some(&(4, 40)));
        assert_eq!(p9, pairs[0], "oldest drained pair is recycled first");
        assert_eq!(state.pools[&0].free.len(), 3);
        assert_eq!(state.pending[&(0, 0x2000)].len(), 4);

        // Enqueue p9 and drain remaining 5.
        state.enqueue_pending(0, 0x2000, "kern".to_string(), p9.0, p9.1);
        state.drain(None, &mut ops, &mut acc);
        assert_eq!(acc.get("kern"), Some(&(9, 90)));
        assert_eq!(state.pools[&0].free.len(), state.pools[&0].allocated);
    }

    #[test]
    fn d1_gpu_non_serializing_timing_accuracy_leak_and_capture() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            return;
        }
        use grim_tensor::CoreTensorOps;
        let dev = RocmDevice::new(0);
        // A timing-accuracy test: serialize with the other GPU tests so no
        // concurrent kernel skews the event deltas.
        let _lock = crate::device::util::gpu_test_lock();
        let n = 4 * 1024 * 1024usize; // 4M f32 elements (~16 MB)
        let host = vec![1.25f32; n];
        let shape = Shape::new(vec![n]);
        let a = dev.from_cpu(&host, &shape, dtype_f32()).expect("upload a");
        let b = dev.from_cpu(&host, &shape, dtype_f32()).expect("upload b");

        // Warm up JIT + resolved_kernel_cache + GPU boost clocks so both phases run at steady state.
        for _ in 0..200 {
            let _ = dev.add(a.as_ref(), b.as_ref(), &shape).expect("warmup add");
        }
        dev.synchronize();

        // Enable the GRIM_KERNEL_TIMES diagnostic. The real probe is latched
        // process-wide by the warm-up launches above, so the test forces the
        // value through the test-only override instead of mutating the
        // environment (which a change after the first read would not observe).
        KERNEL_TIMES_TEST_OVERRIDE.store(1, Ordering::Relaxed);

        // 1 & 2. Compare serialized (sync per launch) vs non-serializing (queued) totals.
        // Run 3 interleaved rounds and take the minimum (steady-state boosted clock) of each
        // so cold-GPU P-state transitions do not skew the comparison.
        const N_BENCH: usize = 80;
        let mut ser_best: Option<(u64, u64)> = None;
        let mut async_best: Option<(u64, u64)> = None;
        for _ in 0..3 {
            drain_kernel_time_events(None);
            kernel_time_map()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            for _ in 0..N_BENCH {
                let _ = dev.add(a.as_ref(), b.as_ref(), &shape).expect("async add");
            }
            let async_snap = kernel_times_snapshot();
            let a_us = async_snap
                .iter()
                .find(|(k, _, _)| k == "__dev0_total__")
                .map(|(_, c, us)| (*c, *us))
                .expect("async __dev0_total__");
            if async_best.map_or(true, |b| a_us.1 < b.1) {
                async_best = Some(a_us);
            }

            drain_kernel_time_events(None);
            kernel_time_map()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            for _ in 0..N_BENCH {
                let _ = dev
                    .add(a.as_ref(), b.as_ref(), &shape)
                    .expect("serialized add");
                dev.synchronize();
            }
            let ser_snap = kernel_times_snapshot();
            let s_us = ser_snap
                .iter()
                .find(|(k, _, _)| k == "__dev0_total__")
                .map(|(_, c, us)| (*c, *us))
                .expect("serialized __dev0_total__");
            if ser_best.map_or(true, |b| s_us.1 < b.1) {
                ser_best = Some(s_us);
            }
        }
        let ser_us = ser_best.unwrap();
        let async_us = async_best.unwrap();
        assert!(
            ser_us.0 >= N_BENCH as u64,
            "expected at least {N_BENCH} launches, got {}",
            ser_us.0
        );
        assert_eq!(async_us.0, ser_us.0, "launch count mismatch");
        let diff_pct =
            ((async_us.1 as f64 - ser_us.1 as f64).abs() / (ser_us.1.max(1) as f64)) * 100.0;
        eprintln!(
            "[D1 GPU] serialized={}us async={}us diff={:.2}%",
            ser_us.1, async_us.1, diff_pct
        );
        assert!(
            diff_pct <= 5.0,
            "non-serializing total {}us drifted {:.2}% (>5%) from serialized {}us",
            async_us.1,
            diff_pct,
            ser_us.1
        );

        // 3. No leaked events across 1,000 launches.
        let small_shape = Shape::new(vec![1024]);
        let small = dev
            .from_cpu(&vec![1.0f32; 1024], &small_shape, dtype_f32())
            .expect("upload small");
        for _ in 0..1000 {
            let _ = dev
                .add(small.as_ref(), small.as_ref(), &small_shape)
                .expect("1000x add");
        }
        dev.synchronize();
        {
            let st = kernel_time_event_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let pending_cnt: usize = st.pending.values().map(|q| q.len()).sum();
            assert_eq!(
                pending_cnt, 0,
                "all pending events must be drained on synchronize()"
            );
            let pool = st.pools.get(&0).expect("device 0 pool");
            assert_eq!(
                pool.free.len(),
                pool.allocated,
                "leaked events: free={} allocated={}",
                pool.free.len(),
                pool.allocated
            );
            assert!(
                pool.allocated <= KERNEL_TIME_POOL_MAX_CAP,
                "pool exceeded max cap: {}",
                pool.allocated
            );
        }

        // 4. Timing is skipped during graph capture (`is_capturing()`).
        drain_kernel_time_events(None);
        kernel_time_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        dev.begin_graph_capture_force("d1_capture_skip_test")
            .expect("begin_graph_capture_force");
        assert!(dev.is_capturing());
        let _ = dev
            .add(small.as_ref(), small.as_ref(), &small_shape)
            .expect("captured add");
        {
            let st = kernel_time_event_state()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let pending_cnt: usize = st.pending.values().map(|q| q.len()).sum();
            assert_eq!(
                pending_cnt, 0,
                "no timing events may be recorded during graph capture"
            );
        }
        let _ = dev.end_graph_capture("d1_capture_skip_test");
        let cap_snap = kernel_times_snapshot();
        assert!(
            cap_snap.is_empty(),
            "no kernel times should be accumulated during graph capture, got {cap_snap:?}"
        );

        KERNEL_TIMES_TEST_OVERRIDE.store(-1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod launch_overhead_tests {
    use super::*;

    /// A cached gfx1201 code object that contains `kernel`, newest first.
    fn cached_tu_with_kernel(kernel: &str) -> Option<std::path::PathBuf> {
        use crate::device::aql::hsaco::HsacoImage;
        let dir = std::env::var("HOME")
            .ok()
            .map(|h| std::path::PathBuf::from(h).join(".cache/grim/hsaco_cache"))?;
        let mut candidates: Vec<(std::time::SystemTime, std::path::PathBuf)> =
            std::fs::read_dir(dir)
                .ok()?
                .flatten()
                .filter_map(|entry| {
                    let path = entry.path();
                    let name = path.file_name()?.to_string_lossy().into_owned();
                    if name.starts_with("tu_gfx1201_") && name.ends_with(".hsaco") {
                        let mtime = std::fs::metadata(&path).ok()?.modified().ok()?;
                        Some((mtime, path))
                    } else {
                        None
                    }
                })
                .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, path) in candidates {
            if let Ok(bytes) = std::fs::read(&path) {
                if let Ok(image) = HsacoImage::parse(&bytes) {
                    if image.kernel(kernel).is_ok() {
                        return Some(path);
                    }
                }
            }
        }
        None
    }

    /// The same `grim_add` launch through HIP and through the native AQL
    /// queue must produce the same output. GPU-gated.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_add_matches_hip() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("skipping: GPU test gate off");
            return;
        }
        use crate::device::aql::bridge::AqlLaunch;
        use crate::device::aql::{AQL_SUBMIT_TEST_OVERRIDE, bridge};
        use grim_tensor::CoreTensorOps;
        let dev = RocmDevice::new(0);
        let _lock = crate::device::util::gpu_test_lock();
        let n = 1024usize;
        let shape = Shape::new(vec![n]);
        let host_a: Vec<f32> = (0..n).map(|i| (i % 17) as f32 - 8.0).collect();
        let host_b: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.5).collect();
        let a = dev
            .from_cpu(&host_a, &shape, dtype_f32())
            .expect("upload a");
        let b = dev
            .from_cpu(&host_b, &shape, dtype_f32())
            .expect("upload b");

        fn read_f32(s: &dyn grim_tensor::BackendStorage) -> Vec<f32> {
            let bytes = as_rocm(s)
                .expect("rocm storage")
                .copy_to_host()
                .expect("read back");
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // HIP reference on the real buffers.
        let (out_hip, _h) = dev.add(a.as_ref(), b.as_ref(), &shape).expect("hip add");
        let want = read_f32(out_hip.as_ref());

        // AQL on the same input buffers, separate output.
        let out_storage =
            RocmStorage::alloc_gpu(&shape, dtype_f32(), &dev.allocator, 0).expect("alloc out");
        let mut out_ptr = dev_ptr(&out_storage).expect("out ptr");
        let mut a_ptr = dev_ptr(as_rocm(a.as_ref()).expect("a storage")).expect("a ptr");
        let mut b_ptr = dev_ptr(as_rocm(b.as_ref()).expect("b storage")).expect("b ptr");
        let mut nn = n as i32;
        let (grid, block) = crate::device::util::linear_launch(n);
        let tu = cached_tu_with_kernel("grim_add").expect("a cached TU with grim_add");
        AQL_SUBMIT_TEST_OVERRIDE.store(1, Ordering::Relaxed);
        let outcome = bridge::try_aql_launch(
            "grim_add",
            Some(&tu),
            [grid.x, grid.y, grid.z],
            [block.x, block.y, block.z],
            0,
            &mut [
                arg(&mut a_ptr),
                arg(&mut b_ptr),
                arg(&mut out_ptr),
                arg(&mut nn),
            ],
            dev.active_stream(),
            0,
        );
        AQL_SUBMIT_TEST_OVERRIDE.store(-1, Ordering::Relaxed);
        match outcome {
            AqlLaunch::Done => {}
            other => panic!("AQL launch did not run: {other:?}"),
        }
        let got = read_f32(&out_storage);
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "AQL add differs from HIP: max diff {max_diff}"
        );
    }

    /// Output + route parity for repeated launches through the resolved-kernel
    /// fast path (the path the interning memo serves). GPU-gated.
    #[test]
    fn launch_output_and_route_parity() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("skipping: GPU test gate off");
            return;
        }
        use grim_tensor::CoreTensorOps;
        let dev = RocmDevice::new(0);
        let _lock = crate::device::util::gpu_test_lock();
        let n = 1024usize;
        let shape = Shape::new(vec![n]);
        let host_a: Vec<f32> = (0..n).map(|i| (i % 17) as f32 - 8.0).collect();
        let host_b: Vec<f32> = (0..n).map(|i| (i % 13) as f32 * 0.5).collect();
        let a = dev
            .from_cpu(&host_a, &shape, dtype_f32())
            .expect("upload a");
        let b = dev
            .from_cpu(&host_b, &shape, dtype_f32())
            .expect("upload b");

        fn read_f32(s: &dyn BackendStorage) -> Vec<f32> {
            let bytes = as_rocm(s)
                .expect("rocm storage")
                .copy_to_host()
                .expect("read back");
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        // First launches populate the resolved-kernel cache; the repeats run
        // the fast path.
        let (mut add_out, mut mul_out) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            let (o, _h) = dev.add(a.as_ref(), b.as_ref(), &shape).expect("add");
            add_out = read_f32(o.as_ref());
            let (o, _h) = dev.mul(a.as_ref(), b.as_ref(), &shape).expect("mul");
            mul_out = read_f32(o.as_ref());
        }
        let want_add: Vec<f32> = host_a.iter().zip(&host_b).map(|(x, y)| x + y).collect();
        let want_mul: Vec<f32> = host_a.iter().zip(&host_b).map(|(x, y)| x * y).collect();
        let max_diff = |got: &[f32], want: &[f32]| {
            got.iter()
                .zip(want)
                .map(|(g, w)| (g - w).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_diff(&add_out, &want_add) < 1e-5,
            "add output changed (max diff {})",
            max_diff(&add_out, &want_add)
        );
        assert!(
            max_diff(&mul_out, &want_mul) < 1e-5,
            "mul output changed (max diff {})",
            max_diff(&mul_out, &want_mul)
        );
        assert!(
            rocm_kernel_route_counter("grim_add") > 0,
            "add route counter missing"
        );
        assert!(
            rocm_kernel_route_counter("grim_mul") > 0,
            "mul route counter missing"
        );
        eprintln!("[parity] routes={:?}", kernel_route_snapshot());
    }

    /// Host-side launch-overhead microbenchmark (GPU-gated, `#[ignore]`d).
    ///
    /// Reports the best-of-rounds wall time to enqueue `BATCH` launches of one
    /// tiny elementwise kernel (no per-launch sync) and the isolated cost of
    /// one `intern_str` call, which the launch path performs once per launch.
    /// Run with:
    /// `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --lib launch_overhead_microbench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn launch_overhead_microbench() {
        if std::env::var("GRIM_GPU_TEST").as_deref() != Ok("1") {
            eprintln!("skipping: GPU test gate off");
            return;
        }
        use grim_tensor::CoreTensorOps;
        let dev = RocmDevice::new(0);
        let _lock = crate::device::util::gpu_test_lock();
        let n = 1024usize;
        let shape = Shape::new(vec![n]);
        let a = dev
            .from_cpu(&vec![1.0f32; n], &shape, dtype_f32())
            .expect("upload a");
        let b = dev
            .from_cpu(&vec![2.0f32; n], &shape, dtype_f32())
            .expect("upload b");
        // Warm up the JIT, module cache and resolved-kernel cache.
        for _ in 0..300 {
            let _ = dev.add(a.as_ref(), b.as_ref(), &shape).expect("warmup add");
        }
        dev.synchronize();

        const BATCH: usize = 2000;
        const ROUNDS: usize = 15;
        let mut best_enqueue = u128::MAX;
        let mut best_total = u128::MAX;
        for _ in 0..ROUNDS {
            let t0 = std::time::Instant::now();
            for _ in 0..BATCH {
                let _ = dev.add(a.as_ref(), b.as_ref(), &shape).expect("bench add");
            }
            let enqueue = t0.elapsed().as_nanos();
            let t1 = std::time::Instant::now();
            dev.synchronize();
            let total = enqueue + t1.elapsed().as_nanos();
            best_enqueue = best_enqueue.min(enqueue);
            best_total = best_total.min(total);
        }

        // Interner cost in isolation: the per-launch cost this plan removes.
        const INTERN_ITERS: usize = 200_000;
        const INTERN_ROUNDS: usize = 7;
        let mut best_intern = u128::MAX;
        for _ in 0..INTERN_ROUNDS {
            let t0 = std::time::Instant::now();
            for _ in 0..INTERN_ITERS {
                std::hint::black_box(dev.intern_str(std::hint::black_box("grim_add")));
            }
            best_intern = best_intern.min(t0.elapsed().as_nanos());
        }

        eprintln!(
            "[launch-bench] enqueue={:.1} ns/launch total(with sync)={:.1} ns/launch intern={:.1} ns/call (best of {ROUNDS}/{INTERN_ROUNDS})",
            best_enqueue as f64 / BATCH as f64,
            best_total as f64 / BATCH as f64,
            best_intern as f64 / INTERN_ITERS as f64,
        );
    }
}
