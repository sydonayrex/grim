//! Code-object loading and dispatch submission on the native AQL queue.
//!
//! [`AqlExecutor`] owns one [`AqlQueue`], one loaded HSACO code object, a
//! completion signal slot, and per-kernel kernarg buffers. A dispatch is:
//! assemble kernargs from the metadata layout, arm the signal, encode the
//! packet, publish it, and poll the signal.

use std::ffi::c_void;

use super::hsaco::{HsacoError, HsacoImage, KernelInfo};
use super::kfd::{AqlQueue, KfdBuffer, KfdDevice, KfdError, KfdResult};
use super::packet::{AqlPacket, AqlSignal, DispatchGeometry, FenceScopes, HeaderBarrier};

/// Dispatch-side failures.
#[derive(Debug)]
pub enum AqlDispatchError {
    Kfd(KfdError),
    Hsaco(HsacoError),
    /// The caller's argument list does not match the kernel metadata.
    ArgumentCount {
        expected: usize,
        got: usize,
    },
    /// The completion signal never reached zero.
    Timeout,
}

impl std::fmt::Display for AqlDispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AqlDispatchError::Kfd(e) => write!(f, "kfd: {e}"),
            AqlDispatchError::Hsaco(e) => write!(f, "hsaco: {e}"),
            AqlDispatchError::ArgumentCount { expected, got } => {
                write!(f, "kernel expects {expected} args, got {got}")
            }
            AqlDispatchError::Timeout => write!(f, "AQL dispatch completion timed out"),
        }
    }
}

impl std::error::Error for AqlDispatchError {}

impl From<KfdError> for AqlDispatchError {
    fn from(e: KfdError) -> Self {
        AqlDispatchError::Kfd(e)
    }
}

impl From<HsacoError> for AqlDispatchError {
    fn from(e: HsacoError) -> Self {
        AqlDispatchError::Hsaco(e)
    }
}

/// Result alias for dispatch operations.
pub type AqlResult<T> = Result<T, AqlDispatchError>;

/// Default spin budget for completion waits (iterations, not time).
pub const DEFAULT_SPIN_LIMIT: u64 = 1 << 30;

/// Fill a kernarg buffer for one launch.
///
/// Explicit argument values are copied from `args` at the offsets and sizes
/// the code object metadata declares. The implicit geometry arguments that the
/// HSA runtime normally supplies (`hidden_block_count_*`, `hidden_group_size_*`,
/// grid remainders, global offsets) are then written from the launch geometry;
/// a kernel reading `blockDim`/`blockIdx` consumes them. Anything else
/// (printf buffer, default queue, completion action) stays zero.
pub fn fill_kernarg(
    kernarg: *mut u8,
    kernel: &KernelInfo,
    grid: [u32; 3],
    block: [u32; 3],
    args: &[*const c_void],
) -> Result<(), &'static str> {
    if args.len() != kernel.args.len() {
        return Err("argument count mismatch");
    }
    unsafe { std::ptr::write_bytes(kernarg, 0, kernel.kernarg_size as usize) };
    for (arg, ptr) in kernel.args.iter().zip(args.iter()) {
        if arg.size == 0 {
            continue;
        }
        if ptr.is_null() {
            return Err("null argument");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                *ptr as *const u8,
                kernarg.add(arg.offset as usize),
                arg.size as usize,
            );
        }
    }
    for hidden in &kernel.hidden_args {
        let value: u64 = match hidden.value_kind.as_str() {
            "hidden_block_count_x" => grid[0] as u64,
            "hidden_block_count_y" => grid[1] as u64,
            "hidden_block_count_z" => grid[2] as u64,
            "hidden_group_size_x" => block[0] as u64,
            "hidden_group_size_y" => block[1] as u64,
            "hidden_group_size_z" => block[2] as u64,
            // The packet grid is a whole number of workgroups, so there is
            // never a partial workgroup; offsets are zero for an origin grid.
            "hidden_remainder_x" | "hidden_remainder_y" | "hidden_remainder_z" => 0,
            "hidden_global_offset_x" | "hidden_global_offset_y" | "hidden_global_offset_z" => 0,
            // Always dispatched with three encoded dimensions (inactive axes
            // are one).
            "hidden_grid_dims" => 3,
            _ => 0,
        };
        unsafe {
            let dst = kernarg.add(hidden.offset as usize);
            match hidden.size {
                8 => std::ptr::write_unaligned(dst as *mut u64, value),
                4 => std::ptr::write_unaligned(dst as *mut u32, value as u32),
                2 => std::ptr::write_unaligned(dst as *mut u16, value as u16),
                1 => *dst = value as u8,
                _ => {}
            }
        }
    }
    Ok(())
}

/// Executor state for native AQL dispatch.
pub struct AqlExecutor<'a> {
    device: &'a KfdDevice,
    queue: AqlQueue<'a>,
    /// Loaded code objects: GPU image plus parsed metadata.
    code: Vec<(KfdBuffer<'a>, HsacoImage)>,
    /// 64-byte completion signal slot, reused per dispatch.
    signal: KfdBuffer<'a>,
    /// Per-kernel kernarg buffers, keyed by kernel name.
    kernargs: Vec<(String, KfdBuffer<'a>)>,
}

impl<'a> AqlExecutor<'a> {
    /// Create the queue and the signal slot on `device`.
    pub fn new(device: &'a KfdDevice) -> KfdResult<Self> {
        let queue = AqlQueue::create(device)?;
        let mut signal = device.alloc_memory(
            64,
            super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
            true,
        )?;
        device.map_to_gpu(&mut signal)?;
        signal.zero();
        Ok(AqlExecutor {
            device,
            queue,
            code: Vec::new(),
            signal,
            kernargs: Vec::new(),
        })
    }

    /// The underlying queue.
    pub fn queue(&self) -> &AqlQueue<'a> {
        &self.queue
    }

    /// The KFD device this executor runs on.
    pub fn device(&self) -> &'a KfdDevice {
        self.device
    }

    /// Publish pending host writes to the GPU (HDP flush when needed).
    pub fn flush_host_writes(&self) -> KfdResult<()> {
        self.device.flush_host_writes()
    }

    /// Load an HSACO image into device memory and keep it for dispatch.
    ///
    /// The whole ELF image is placed at one base address so every segment
    /// keeps its relative offset and the kernel descriptor keeps its
    /// `kernel_code_entry_byte_offset` relative to the entry.
    pub fn load_code_object(&mut self, bytes: &[u8]) -> AqlResult<()> {
        let image = HsacoImage::parse(bytes)?;
        let size = image.image_size() as usize;
        let mut code = self.device.alloc_memory(
            size,
            super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
                | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
            true,
        )?;
        self.device.map_to_gpu(&mut code)?;
        code.zero();
        for segment in &image.segments {
            let src = bytes
                .get(segment.offset as usize..(segment.offset + segment.filesz) as usize)
                .ok_or(HsacoError::Truncated("segment payload"))?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    code.cpu_ptr().add(segment.vaddr as usize),
                    src.len(),
                );
            }
        }
        self.code.push((code, image));
        Ok(())
    }

    /// Resolve one kernel from the loaded code objects (first match wins).
    pub fn kernel(&self, name: &str) -> AqlResult<KernelInfo> {
        for (_, image) in &self.code {
            if let Ok(kernel) = image.kernel(name) {
                return Ok(kernel);
            }
        }
        Err(HsacoError::Missing("kernel in loaded code objects").into())
    }

    /// GPU address of a kernel's descriptor.
    pub fn descriptor_address(&self, kernel: &KernelInfo) -> AqlResult<u64> {
        for (buffer, image) in &self.code {
            if image.kernel(&kernel.name).is_ok() {
                return Ok(buffer.gpu_addr() + kernel.descriptor_vaddr);
            }
        }
        Err(HsacoError::Missing("descriptor's code object").into())
    }

    /// Dispatch `kernel` with `grid` workgroups of `block` workitems.
    ///
    /// `args` are pointers to each argument's value, in signature order - the
    /// same shape as grim's existing launch argument array. Argument sizes and
    /// offsets come from the code object metadata, so no size information is
    /// guessed from the pointer.
    pub fn dispatch(
        &mut self,
        kernel_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[*const c_void],
    ) -> AqlResult<()> {
        let kernel = self.kernel(kernel_name)?;
        if args.len() != kernel.args.len() {
            return Err(AqlDispatchError::ArgumentCount {
                expected: kernel.args.len(),
                got: args.len(),
            });
        }
        let descriptor = self.descriptor_address(&kernel)?;

        // Kernarg buffer: allocated once per kernel, rewritten per dispatch.
        let kernarg_index = self
            .kernargs
            .iter()
            .position(|(name, _)| name == kernel_name);
        let kernarg_size = (kernel.kernarg_size as usize).max(1);
        let kernarg_index = match kernarg_index {
            Some(index) => index,
            None => {
                let mut buffer = self.device.alloc_memory(
                    kernarg_size,
                    super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                        | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                        | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                    true,
                )?;
                self.device.map_to_gpu(&mut buffer)?;
                buffer.zero();
                self.kernargs.push((kernel_name.to_string(), buffer));
                self.kernargs.len() - 1
            }
        };
        let kernarg_addr = {
            let buffer = &mut self.kernargs[kernarg_index].1;
            fill_kernarg(buffer.cpu_ptr(), &kernel, grid, block, args)
                .map_err(|reason| AqlDispatchError::Kfd(KfdError::Invariant(reason)))?;
            buffer.gpu_addr()
        };
        self.device.flush_host_writes()?;
        self.dispatch_prepared(&kernel, descriptor, kernarg_addr, grid, block, 0)
            .map_err(AqlDispatchError::Kfd)
    }

    /// Arm the completion signal and publish one dispatch packet.
    ///
    /// `kernarg_addr` must already hold this launch's arguments, and host
    /// writes for it must already be flushed. `extra_group_bytes` is dynamic
    /// LDS on top of the kernel's static group segment.
    pub fn dispatch_prepared(
        &mut self,
        kernel: &KernelInfo,
        descriptor: u64,
        kernarg_addr: u64,
        grid: [u32; 3],
        block: [u32; 3],
        extra_group_bytes: u32,
    ) -> KfdResult<()> {
        // Arm the completion signal: one decrement on completion.
        unsafe {
            let signal = self.signal.cpu_ptr() as *mut AqlSignal;
            signal.write_volatile(AqlSignal::user(1));
        }

        let packet = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 3,
                workgroup_size: [block[0] as u16, block[1] as u16, block[2] as u16],
                grid_size: [
                    grid[0].saturating_mul(block[0]),
                    grid[1].saturating_mul(block[1]),
                    grid[2].saturating_mul(block[2]),
                ],
            },
            kernel.private_segment_size,
            kernel.group_segment_size.saturating_add(extra_group_bytes),
            descriptor,
            kernarg_addr,
            self.signal.gpu_addr(),
            FenceScopes::SYSTEM,
        );
        self.queue.publish(packet)?;
        Ok(())
    }

    /// Mutable queue access (diagnostics and barrier probes).
    pub fn queue_mut(&mut self) -> &mut AqlQueue<'a> {
        &mut self.queue
    }

    /// Arm the completion signal for one completion.
    pub fn arm_signal(&mut self) {
        unsafe {
            let signal = self.signal.cpu_ptr() as *mut AqlSignal;
            signal.write_volatile(AqlSignal::user(1));
        }
    }

    /// GPU address of the completion signal block.
    pub fn signal_gpu_address(&self) -> u64 {
        self.signal.gpu_addr()
    }

    /// Host address of the completion signal's value word (diagnostics).
    pub fn signal_value_address(&self) -> u64 {
        unsafe { (self.signal.cpu_ptr() as *const u64).add(1) as u64 }
    }

    /// Poll the completion signal until it reaches zero.
    pub fn wait(&self, spin_limit: u64) -> KfdResult<()> {
        // The signal block's `value` field is the second 64-bit word.
        let signal = unsafe { (self.signal.cpu_ptr() as *const u64).add(1) };
        let mut spins = 0u64;
        loop {
            let value = unsafe { std::ptr::read_volatile(signal) };
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            if value == 0 {
                return Ok(());
            }
            spins += 1;
            if spins > spin_limit {
                return Err(KfdError::Invariant("AQL completion signal timed out"));
            }
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// End-to-end native AQL dispatch: create a KFD queue, load a freshly
    /// compiled code object, dispatch a probe kernel, and verify its output.
    ///
    /// Requires the GPU: `GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --lib
    /// aql -- --ignored --test-threads=1`.
    /// Same probe, but inside a process where the HIP runtime already owns
    /// the GPU VM - the integration scenario.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_in_process_probe_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        // Initialize the HIP runtime for device 0 first.
        let _hip = crate::RocmDevice::shared(0);
        for entry in std::fs::read_dir("/proc/self/fd").expect("fds") {
            let Ok(entry) = entry else { continue };
            if let Ok(link) = std::fs::read_link(entry.path()) {
                let link = link.to_string_lossy().into_owned();
                if link.contains("/dev/dri") {
                    eprintln!(
                        "[aql-probe] fd {} -> {}",
                        entry.file_name().to_string_lossy(),
                        link
                    );
                }
            }
        }
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_aql_probe2(int* out, int value) {
  int i = (int)threadIdx.x;
  out[i] = value + i;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_aql_probe2", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let _kernel = executor.kernel("grim_aql_probe2").expect("kernel info");
        let mut out = device
            .alloc_memory(
                256,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("allocate output");
        device.map_to_gpu(&mut out).expect("map output");
        out.zero();
        let mut out_ptr = out.gpu_addr();
        let mut value: i32 = 2000;
        let args = [
            &mut out_ptr as *mut u64 as *const c_void,
            &mut value as *mut i32 as *const c_void,
        ];
        eprintln!("[aql-probe] has_hdp={}", device.has_hdp());
        // Barrier probe first: does the queue execute anything at all in a
        // HIP-owned process?
        executor.arm_signal();
        let barrier = AqlPacket::barrier(
            super::super::packet::BarrierType::And,
            HeaderBarrier::Disabled,
            executor.signal_gpu_address(),
            &[0; 5],
            FenceScopes::SYSTEM,
        );
        executor
            .queue_mut()
            .publish(barrier)
            .expect("barrier publish");
        match executor.wait(DEFAULT_SPIN_LIMIT) {
            Ok(()) => eprintln!("[aql-probe] barrier probe completed"),
            Err(e) => {
                eprintln!(
                    "[aql-probe] barrier probe FAILED: {e}; read_index={}",
                    executor.queue().read_index()
                );
                panic!("barrier probe failed");
            }
        }
        executor
            .dispatch("grim_aql_probe2", [1, 1, 1], [64, 1, 1], &args)
            .expect("dispatch");
        if let Err(e) = executor.wait(DEFAULT_SPIN_LIMIT) {
            let signal = unsafe { (executor.signal_value_address() as *const u64).read_volatile() };
            let q = executor.queue();
            eprintln!(
                "[aql-probe] wait failed: {e}; read_index={} published={} signal={signal}",
                q.read_index(),
                q.published()
            );
            eprintln!(
                "[aql-probe] control: wdid={:#x} rdid={:#x} rd_off={} inactive={:#x} err_payload={:#x} {:#x} {:#x} {:#x}",
                q.control_word(56) as u64 | ((q.control_word(60) as u64) << 32),
                q.control_word(128) as u64 | ((q.control_word(132) as u64) << 32),
                q.control_word(136),
                q.control_word(256) as u64 | ((q.control_word(260) as u64) << 32),
                q.control_word(320) as u64 | ((q.control_word(324) as u64) << 32),
                q.control_word(328),
                q.control_word(332),
                q.control_word(336),
            );
            eprintln!(
                "[aql-probe] ring slot0: {:#x} {:#x} {:#x} {:#x}",
                ((q.ring_word(0) as u64) | ((q.ring_word(1) as u64) << 32)),
                ((q.ring_word(2) as u64) | ((q.ring_word(3) as u64) << 32)),
                ((q.ring_word(8) as u64) | ((q.ring_word(9) as u64) << 32)),
                ((q.ring_word(10) as u64) | ((q.ring_word(11) as u64) << 32))
            );
            panic!("completion timeout");
        }
        for i in 0..64 {
            let observed = unsafe { (out.cpu_ptr() as *const i32).add(i).read_volatile() };
            assert_eq!(observed, 2000 + i as i32, "lane {i}");
        }
    }

    /// Workgroup extent probe: four workgroups of 64 threads each write their
    /// own `blockIdx.x` to distinct slots. A single executed workgroup leaves
    /// 64 written slots; aliased ids write distinct slots with value 0.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_workgroup_extent_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_wg_probe(int* out) {
  out[blockIdx.x * 64 + threadIdx.x] = (int)blockIdx.x;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_wg_probe", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let _kernel = executor.kernel("grim_wg_probe").expect("kernel info");
        let mut out = device
            .alloc_memory(
                1024,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("allocate output");
        device.map_to_gpu(&mut out).expect("map output");
        out.zero();
        let mut out_ptr = out.gpu_addr();
        let args = [&mut out_ptr as *mut u64 as *const c_void];
        executor
            .dispatch("grim_wg_probe", [4, 1, 1], [64, 1, 1], &args)
            .expect("dispatch");
        executor.wait(DEFAULT_SPIN_LIMIT).expect("completion");
        let words: Vec<i32> = (0..1024)
            .map(|i| unsafe { (out.cpu_ptr() as *const i32).add(i).read_volatile() })
            .collect();
        let written = words
            .iter()
            .take(256)
            .filter(|&&w| w == 0 || w == 1 || w == 2 || w == 3)
            .count();
        let distinct: std::collections::HashSet<i32> = words[..256].iter().copied().collect();
        eprintln!("[wg-probe] written slots {written}/256, distinct values {distinct:?}");
        eprintln!(
            "[wg-probe] first 8: {:?} slots 64..72: {:?}",
            &words[..8],
            &words[64..72]
        );
    }

    /// Two dispatches published back to back, each with its own completion
    /// signal, and one wait on the last signal: the exact batched completion
    /// protocol the launch bridge uses. Both kernels must produce correct
    /// output, and every buffer stays alive until the wait returns.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_batched_two_dispatches_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        use super::super::packet::{AqlPacket, DispatchGeometry, FenceScopes, HeaderBarrier};
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_batch_probe(int* out, int value) {
  int i = (int)threadIdx.x;
  out[i] = value + i;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_batch_probe", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let kernel = executor.kernel("grim_batch_probe").expect("kernel info");
        // N arms, each writing 64 distinct output slots: arm i fills
        // out[i*64 .. i*64+64] with 5000+i+threadIdx. N > ring capacity forces
        // ring-slot reuse while the queue is live.
        let arm_count: usize = std::env::var("GRIM_BATCH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let arms: Vec<(u64, i32)> = (0..arm_count)
            .map(|i| ((i * 64) as u64, 5000 + i as i32))
            .collect();
        let mut out = device
            .alloc_memory(
                arm_count * 64 * 4,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("allocate output");
        device.map_to_gpu(&mut out).expect("map output");
        out.zero();

        // Prepare every kernarg and signal first; all of them stay alive.
        let mut signals = Vec::new();
        let mut kernargs = Vec::new();
        for &(slot, value) in &arms {
            let mut signal = device
                .alloc_memory(
                    64,
                    super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                        | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                        | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                    true,
                )
                .expect("signal");
            device.map_to_gpu(&mut signal).expect("map signal");
            unsafe { (signal.cpu_ptr() as *mut AqlSignal).write_volatile(AqlSignal::user(1)) };
            let mut kernarg = device
                .alloc_memory(
                    kernel.kernarg_size.max(64) as usize,
                    super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                        | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                        | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                    true,
                )
                .expect("kernarg");
            device.map_to_gpu(&mut kernarg).expect("map kernarg");
            let mut out_ptr = out.gpu_addr() + slot * 4;
            let mut v = value;
            fill_kernarg(
                kernarg.cpu_ptr(),
                &kernel,
                [1, 1, 1],
                [64, 1, 1],
                &[
                    &mut out_ptr as *mut u64 as *const c_void,
                    &mut v as *mut i32 as *const c_void,
                ],
            )
            .expect("fill kernarg");
            signals.push(signal);
            kernargs.push(kernarg);
        }
        executor.flush_host_writes().expect("flush");
        for i in 0..arms.len() {
            let packet = AqlPacket::dispatch(
                HeaderBarrier::Enabled,
                DispatchGeometry {
                    dimensions: 3,
                    workgroup_size: [64, 1, 1],
                    grid_size: [64, 1, 1],
                },
                kernel.private_segment_size,
                kernel.group_segment_size,
                executor.descriptor_address(&kernel).expect("descriptor"),
                kernargs[i].gpu_addr(),
                signals[i].gpu_addr(),
                FenceScopes::SYSTEM,
            );
            executor.queue_mut().publish(packet).expect("publish");
        }
        // One wait covers the batch: the queue is in-order.
        let value_ptr = unsafe { (signals.last().expect("an arm").cpu_ptr() as *const u64).add(1) };
        let mut spins = 0u64;
        while unsafe { std::ptr::read_volatile(value_ptr) } != 0 {
            spins += 1;
            assert!(spins < DEFAULT_SPIN_LIMIT, "batch completion timed out");
            std::hint::spin_loop();
        }
        for arm in 0..arms.len() {
            for i in 0..64 {
                let observed = unsafe {
                    (out.cpu_ptr() as *const i32)
                        .add(arm * 64 + i)
                        .read_volatile()
                };
                assert_eq!(
                    observed,
                    5000 + arm as i32 + i as i32,
                    "dispatch {arm} lane {i}"
                );
            }
        }
    }

    /// Does the completion signal mean kernel completion? Dispatch a kernel
    /// that spins for a known cycle count and time the host wait. A wait that
    /// returns in ~0 time while the kernel spins proves the signal is
    /// decremented before the kernel retires (early completion).
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_signal_means_completion_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        use super::super::packet::{AqlPacket, DispatchGeometry, FenceScopes, HeaderBarrier};
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_spin_probe(int* out, long long cycles) {
  long long t0 = clock64();
  while (clock64() - t0 < cycles) { }
  out[threadIdx.x] = 1;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_spin_probe", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let kernel = executor.kernel("grim_spin_probe").expect("kernel info");
        let mut out = device
            .alloc_memory(
                256,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("allocate output");
        device.map_to_gpu(&mut out).expect("map output");
        out.zero();
        let mut signal = device
            .alloc_memory(
                64,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("signal");
        device.map_to_gpu(&mut signal).expect("map signal");
        unsafe { (signal.cpu_ptr() as *mut AqlSignal).write_volatile(AqlSignal::user(1)) };
        let mut kernarg = device
            .alloc_memory(
                kernel.kernarg_size.max(64) as usize,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("kernarg");
        device.map_to_gpu(&mut kernarg).expect("map kernarg");
        let mut out_ptr = out.gpu_addr();
        // ~200M cycles at ~2 GHz is on the order of 100 ms.
        let mut cycles: i64 = 200_000_000;
        fill_kernarg(
            kernarg.cpu_ptr(),
            &kernel,
            [1, 1, 1],
            [64, 1, 1],
            &[
                &mut out_ptr as *mut u64 as *const c_void,
                &mut cycles as *mut i64 as *const c_void,
            ],
        )
        .expect("fill kernarg");
        executor.flush_host_writes().expect("flush");
        let packet = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 3,
                workgroup_size: [64, 1, 1],
                grid_size: [64, 1, 1],
            },
            kernel.private_segment_size,
            kernel.group_segment_size,
            executor.descriptor_address(&kernel).expect("descriptor"),
            kernarg.gpu_addr(),
            signal.gpu_addr(),
            FenceScopes::SYSTEM,
        );
        executor.queue_mut().publish(packet).expect("publish");
        let start = std::time::Instant::now();
        let value_ptr = unsafe { (signal.cpu_ptr() as *const u64).add(1) };
        while unsafe { std::ptr::read_volatile(value_ptr) } != 0 {
            std::hint::spin_loop();
        }
        let wait_ms = start.elapsed().as_secs_f64() * 1000.0;
        // If the signal means completion, the wait covers the spin; if it is
        // early, it returns almost immediately.
        eprintln!("[signal-probe] wait {wait_ms:.3} ms for a ~100 ms spin kernel");
        assert!(
            wait_ms > 20.0,
            "completion signal fired after {wait_ms:.3} ms: it does not mean kernel completion"
        );
    }

    /// An AND barrier waits for its dependency value to equal zero. The
    /// dependency starts at one, so the barrier must not complete until the
    /// host writes zero.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_barrier_dependency_waits_for_zero_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        use super::super::packet::{AqlPacket, AqlSignal, BarrierType, FenceScopes, HeaderBarrier};
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        let flags = super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        let mut dependency = device.alloc_memory(64, flags, true).expect("dependency");
        device.map_to_gpu(&mut dependency).expect("map dependency");
        let mut completion = device.alloc_memory(64, flags, true).expect("completion");
        device.map_to_gpu(&mut completion).expect("map completion");
        // The CP operates on the signal block's `value` field at offset 8.
        let dependency_value = || unsafe { (dependency.cpu_ptr() as *mut u64).add(1) };
        unsafe {
            dependency_value().write_volatile(1);
            (completion.cpu_ptr() as *mut AqlSignal).write_volatile(AqlSignal::user(1));
        }
        executor.flush_host_writes().expect("flush");
        let barrier = AqlPacket::barrier(
            BarrierType::And,
            HeaderBarrier::Disabled,
            completion.gpu_addr(),
            &[dependency.gpu_addr(), 0, 0, 0, 0],
            FenceScopes::SYSTEM,
        );
        executor.queue_mut().publish(barrier).expect("publish");
        // 5 ms of grace: with zero semantics the barrier is still waiting.
        std::thread::sleep(std::time::Duration::from_millis(5));
        let value_ptr = unsafe { (completion.cpu_ptr() as *const u64).add(1) };
        let before = unsafe { std::ptr::read_volatile(value_ptr) };
        assert_eq!(before, 1, "barrier completed while dependency was 1");
        unsafe { dependency_value().write_volatile(0) };
        executor.flush_host_writes().expect("flush");
        let mut spins = 0u64;
        while unsafe { std::ptr::read_volatile(value_ptr) } != 0 {
            spins += 1;
            assert!(
                spins < DEFAULT_SPIN_LIMIT,
                "barrier never completed after dependency reached zero"
            );
            std::hint::spin_loop();
        }
    }

    /// Probe 1: does `hipStreamWaitValue64` reliably order HIP work after an
    /// AQL batch when the waited-on buffer is HIP signal memory?
    ///
    /// A slow AQL spin kernel followed by a gate kernel stores epoch 1 into the
    /// signal buffer. The HIP stream waits for that value, then synchronizes.
    /// If the wait is enforced, the synchronize takes about as long as the
    /// spin; if it is a no-op it returns immediately.
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_stream_wait_on_signal_memory_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        use super::super::packet::{AqlPacket, DispatchGeometry, FenceScopes, HeaderBarrier};
        // HIP must be initialized before hipExtMallocWithFlags.
        let hip_device = crate::RocmDevice::new(0);
        let stream = hip_device.active_stream();
        let mut signal: *mut c_void = std::ptr::null_mut();
        // Try the documented signal-memory allocation; fall back to an ordinary
        // device allocation for the ordering probe if the platform refuses it.
        let mut rc = unsafe {
            grim_hip_sys::hipExtMallocWithFlags(
                &mut signal,
                4096,
                grim_hip_sys::hipMallocSignalMemory,
            )
        };
        let signal_memory = rc == grim_hip_sys::hipSuccess;
        if !signal_memory {
            eprintln!("[probe1] hipMallocSignalMemory refused (rc {rc}); using hipMalloc");
            rc = unsafe { grim_hip_sys::hipMalloc(&mut signal, 4096) };
            assert_eq!(rc, grim_hip_sys::hipSuccess, "device allocation");
        }
        let signal_addr = signal as u64;

        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_probe_spin(int* out, long long cycles, unsigned long long* epoch, unsigned long long value) {
  long long t0 = clock64();
  while (clock64() - t0 < cycles) { }
  *epoch = value;
  out[threadIdx.x] = 1;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_probe_spin", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let kernel = executor.kernel("grim_probe_spin").expect("kernel info");
        let mut out = device
            .alloc_memory(
                256,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("out");
        device.map_to_gpu(&mut out).expect("map out");
        out.zero();
        let mut kernarg = device
            .alloc_memory(
                kernel.kernarg_size.max(64) as usize,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("kernarg");
        device.map_to_gpu(&mut kernarg).expect("map kernarg");
        let mut out_ptr = out.gpu_addr();
        // ~50M cycles is on the order of 25 ms.
        let mut cycles: i64 = 50_000_000;
        let mut epoch_ptr = signal_addr;
        let mut epoch_value: u64 = 1;
        fill_kernarg(
            kernarg.cpu_ptr(),
            &kernel,
            [1, 1, 1],
            [64, 1, 1],
            &[
                &mut out_ptr as *mut u64 as *const c_void,
                &mut cycles as *mut i64 as *const c_void,
                &mut epoch_ptr as *mut u64 as *const c_void,
                &mut epoch_value as *mut u64 as *const c_void,
            ],
        )
        .expect("fill kernarg");
        executor.flush_host_writes().expect("flush");
        let packet = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 3,
                workgroup_size: [64, 1, 1],
                grid_size: [64, 1, 1],
            },
            kernel.private_segment_size,
            kernel.group_segment_size,
            executor.descriptor_address(&kernel).expect("descriptor"),
            kernarg.gpu_addr(),
            // A completion is required: a packet without one does not retire.
            {
                // Borrow the executor's own signal for the completion.
                executor.arm_signal();
                executor.signal_gpu_address()
            },
            FenceScopes::SYSTEM,
        );
        executor.queue_mut().publish(packet).expect("publish");

        // HIP waits for the AQL kernel's epoch store.
        let rc = unsafe {
            grim_hip_sys::hipStreamWaitValue64(
                stream as *mut _,
                signal,
                1,
                grim_hip_sys::hipStreamWaitValueGte,
                u64::MAX,
            )
        };
        assert_eq!(rc, grim_hip_sys::hipSuccess, "stream wait enqueue");
        let start = std::time::Instant::now();
        let rc = unsafe { grim_hip_sys::hipStreamSynchronize(stream as *mut _) };
        let waited_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rc, grim_hip_sys::hipSuccess, "stream synchronize");
        eprintln!(
            "[probe1] signal_memory={signal_memory} stream synchronize waited {waited_ms:.3} ms for the AQL epoch"
        );
        assert!(
            waited_ms > 5.0,
            "hipStreamWaitValue64 was not enforced on signal memory ({waited_ms:.3} ms)"
        );
        unsafe { grim_hip_sys::hipFree(signal) };
    }

    /// Probe 2: AND-barrier dependency on a signal the CP already tracks as a
    /// packet completion address (not arbitrary host-written memory).
    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_barrier_dependency_on_tracked_signal_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        use super::super::packet::{
            AqlPacket, BarrierType, DispatchGeometry, FenceScopes, HeaderBarrier,
        };
        // HIP must be initialized for the HIP allocations below.
        let _hip_device = crate::RocmDevice::new(0);
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        let flags = super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        // Match the working reference (Radiance's gate signals): the tracked
        // signal lives in HIP-allocated memory, and the host writes it with
        // release stores.
        let mut tracked_hip: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { grim_hip_sys::hipMalloc(&mut tracked_hip, 4096) },
            grim_hip_sys::hipSuccess,
            "tracked hipMalloc"
        );
        let mut completion_hip: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { grim_hip_sys::hipMalloc(&mut completion_hip, 4096) },
            grim_hip_sys::hipSuccess,
            "completion hipMalloc"
        );
        let tracked_addr = tracked_hip as u64;
        let completion_addr = completion_hip as u64;
        let mut out = device.alloc_memory(256, flags, true).expect("out");
        device.map_to_gpu(&mut out).expect("map out");
        out.zero();
        let mut kernarg = device.alloc_memory(256, flags, true).expect("kernarg");
        device.map_to_gpu(&mut kernarg).expect("map kernarg");

        // The CP tracks `tracked` as a completion signal of a real dispatch.
        let (hsaco, _lowered) = crate::jit_compile_hsaco(
            r#"
extern "C" __global__ void grim_probe_nop(int* out) { out[0] = 42; }
"#,
            "grim_probe_nop",
            &format!(
                "gfx{}{}{}",
                device.node().gfx_ip().0,
                device.node().gfx_ip().1,
                device.node().gfx_ip().2
            ),
        )
        .expect("compile probe");
        executor.load_code_object(&hsaco).expect("load code object");
        let kernel = executor.kernel("grim_probe_nop").expect("kernel info");
        let mut out_ptr = out.gpu_addr();
        fill_kernarg(
            kernarg.cpu_ptr(),
            &kernel,
            [1, 1, 1],
            [1, 1, 1],
            &[&mut out_ptr as *mut u64 as *const c_void],
        )
        .expect("fill kernarg");
        // Signal blocks: the CP reads/writes the value field at offset 8.
        let tracked_value = || unsafe { (tracked_addr as *mut u64).add(1) };
        let completion_value = || unsafe { (completion_addr as *mut u64).add(1) };
        unsafe {
            tracked_value().write_volatile(1);
            completion_value().write_volatile(1);
        }
        executor.flush_host_writes().expect("flush");
        let dispatch = AqlPacket::dispatch(
            HeaderBarrier::Disabled,
            DispatchGeometry {
                dimensions: 3,
                workgroup_size: [1, 1, 1],
                grid_size: [1, 1, 1],
            },
            kernel.private_segment_size,
            kernel.group_segment_size,
            executor.descriptor_address(&kernel).expect("descriptor"),
            kernarg.gpu_addr(),
            tracked_addr,
            FenceScopes::SYSTEM,
        );
        executor
            .queue_mut()
            .publish(dispatch)
            .expect("publish dispatch");
        // Wait for the dispatch; the tracked signal is now a known CP signal.
        let tracked_poll = tracked_value();
        let mut spins = 0u64;
        while unsafe { tracked_poll.read_volatile() } != 0 {
            spins += 1;
            assert!(spins < DEFAULT_SPIN_LIMIT, "dispatch never completed");
            std::hint::spin_loop();
        }

        // Re-arm from the host with a release store and depend on it.

        unsafe {
            let atomic = &*(tracked_value() as *const std::sync::atomic::AtomicU64);
            atomic.store(1, std::sync::atomic::Ordering::Release);
        }
        let barrier = AqlPacket::barrier(
            BarrierType::And,
            HeaderBarrier::Disabled,
            completion_addr,
            &[tracked_addr, 0, 0, 0, 0],
            FenceScopes::SYSTEM,
        );
        executor
            .queue_mut()
            .publish(barrier)
            .expect("publish barrier");
        std::thread::sleep(std::time::Duration::from_millis(5));
        let completion_poll = completion_value();
        let before = unsafe { completion_poll.read_volatile() };
        assert_eq!(
            before, 1,
            "barrier completed while tracked dependency was 1"
        );
        unsafe {
            let atomic = &*(tracked_value() as *const std::sync::atomic::AtomicU64);
            atomic.store(0, std::sync::atomic::Ordering::Release);
        }
        executor.flush_host_writes().expect("flush");
        let mut spins = 0u64;
        while unsafe { completion_poll.read_volatile() } != 0 {
            spins += 1;
            assert!(
                spins < DEFAULT_SPIN_LIMIT,
                "barrier never completed after zero"
            );
            std::hint::spin_loop();
        }
    }

    #[test]
    #[ignore = "GPU test; run with GRIM_GPU_TEST=1, one AQL GPU test per process"]
    fn aql_dispatch_probe_gpu() {
        if std::env::var_os("GRIM_GPU_TEST").is_none() {
            return;
        }
        let device = super::super::kfd::shared_device().expect("open KFD device");
        let (major, minor, step) = device.node().gfx_ip();
        let arch = format!("gfx{major}{minor}{step}");
        let source = r#"
extern "C" __global__ void grim_aql_probe(int* out, int value) {
  int i = (int)threadIdx.x;
  out[i] = value + i;
}
"#;
        let (hsaco, _lowered) =
            crate::jit_compile_hsaco(source, "grim_aql_probe", &arch).expect("compile probe");
        let mut executor = AqlExecutor::new(&device).expect("create AQL executor");
        executor.load_code_object(&hsaco).expect("load code object");
        let kernel = executor.kernel("grim_aql_probe").expect("kernel info");
        assert_eq!(kernel.args.len(), 2, "probe signature has two arguments");
        assert!(kernel.kernarg_size >= 12);

        // Output buffer, host-visible GTT.
        let mut out = device
            .alloc_memory(
                256,
                super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
                    | super::super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                true,
            )
            .expect("allocate output");
        device.map_to_gpu(&mut out).expect("map output");
        out.zero();

        let mut out_ptr = out.gpu_addr();
        let mut value: i32 = 1000;
        let args = [
            &mut out_ptr as *mut u64 as *const c_void,
            &mut value as *mut i32 as *const c_void,
        ];
        executor
            .dispatch("grim_aql_probe", [1, 1, 1], [64, 1, 1], &args)
            .expect("dispatch");
        executor.wait(DEFAULT_SPIN_LIMIT).expect("completion");
        executor
            .queue()
            .wait_idle(DEFAULT_SPIN_LIMIT)
            .expect("queue drained");

        eprintln!(
            "[aql-gpu] dispatched: kernarg={} group={} private={} published={}",
            kernel.kernarg_size,
            kernel.group_segment_size,
            kernel.private_segment_size,
            executor.queue().published()
        );
        // Verify every lane's output.
        for i in 0..64 {
            let observed = unsafe { (out.cpu_ptr() as *const i32).add(i).read_volatile() };
            assert_eq!(observed, 1000 + i as i32, "lane {i}");
        }
    }
}
