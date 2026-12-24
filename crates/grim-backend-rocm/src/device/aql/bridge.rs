//! Hook between grim's HIP launch path and the native AQL queue.
//!
//! `GRIM_AQL_SUBMIT=1` routes allowlisted kernel families through the AQL
//! queue. The HIP path remains the default and the fallback on any failure,
//! and every fallback is counted and printed once.
//!
//! ## Cross-queue ordering (no host waits)
//!
//! Two signals order the queues without the host draining either one:
//!
//! - `hip_gate` (HIP-written): the HIP stream enqueues a write of zero after
//!   its earlier commands, and each batch opens with an AQL AND barrier whose
//!   dependency is that address (an AND barrier waits for its dependencies to
//!   equal zero). So AQL work follows HIP work.
//! - `aql_epoch` (AQL-written): the batch closes with a small gate kernel
//!   that restores `hip_gate` to one and stores a monotonically increasing
//!   epoch. The HIP stream then enqueues `hipStreamWaitValue64(epoch, Gte)`,
//!   so later HIP work follows AQL completion.
//!
//! The host never waits between batches; it only advances arenas and ring
//! positions. Arenas (kernarg, completion signals, gate kernargs) are reused
//! only once the epoch proves the packets that used them completed.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};

use super::dispatch::{AqlExecutor, DEFAULT_SPIN_LIMIT, fill_kernarg};
use super::hsaco::KernelInfo;
use super::kfd::KfdBuffer;
use super::packet::{AqlPacket, AqlSignal, FenceScopes, HeaderBarrier};
use super::{aql_submit_enabled, record_aql_dispatch, record_aql_fallback};

/// Kernel families routed through the AQL queue: the hottest entries of the
/// Qwen3.5 decode stream.
pub const AQL_ALLOWLIST: &[&str] = &[
    "grim_add",
    "grim_quantize_q8_1",
    "grim_rms_norm_decode",
    "grim_silu_mul",
    "grim_dot4_q4k_q81_gemv_4row_u4",
    "grim_dot4_q5k_q81_gemv_4row_u4",
    "grim_fp32_gemv_4wave_1row",
    "grim_kda_head_norm_gate",
    "grim_short_conv1d_causal_step",
    "argmax_fused_u64",
];

/// Source of the gate kernel: restores the HIP gate and publishes the epoch.
const GATE_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void grim_aql_gate(unsigned long long* hip_gate,
                                         unsigned long long* aql_epoch,
                                         unsigned long long epoch) {
  *hip_gate = 1;
  *aql_epoch = epoch;
}
"#;

/// What the launch path should do after consulting the bridge.
#[derive(Debug)]
pub enum AqlLaunch {
    /// The launch was enqueued on the AQL queue.
    Done,
    /// AQL is not in play for this launch (flag off, or graph capture).
    Skip,
    /// AQL could not take the launch before publishing anything; run HIP.
    Fallback(&'static str),
    /// The packet was published but did not complete. The HIP launch must be
    /// skipped too (re-running would double-execute), and the caller's output
    /// check is the only oracle left.
    Failed(&'static str),
}

/// Kernarg slots per kernel. A slot is reused only after the epoch proves the
/// batch that used it completed.
const KERNARG_SLOTS: usize = 4096;

/// Completion-signal slots; same lifetime rule as the kernarg slots.
const SIGNAL_SLOTS: usize = 4096;

/// Gate-kernel kernarg slots (one per epoch).
const GATE_SLOTS: usize = 4096;

struct KernelSlot {
    descriptor: u64,
    info: KernelInfo,
    kernargs: KfdBuffer<'static>,
    stride: usize,
    used_in_batch: usize,
}

struct GateSlot {
    descriptor: u64,
    info: KernelInfo,
    kernargs: KfdBuffer<'static>,
}

struct Bridge {
    executor: AqlExecutor<'static>,
    kernels: HashMap<String, KernelSlot>,
    loaded_paths: Vec<PathBuf>,
    reported: Vec<&'static str>,
    /// Packets enqueued in the open batch (0 = no batch open).
    pending: u64,
    /// Totals for the diagnostics.
    packets: u64,
    batches: u64,
    max_batch: u64,
    /// Ring position of the first packet in the open batch.
    batch_start: u64,
    /// Headers of the open batch's packets, in ring order.
    headers: Vec<u32>,
    /// HIP-written gate: AQL waits for zero.
    hip_gate: KfdBuffer<'static>,
    /// AQL-written epoch: HIP waits for >= the published epoch.
    aql_epoch: KfdBuffer<'static>,
    /// Next epoch to publish.
    epoch: u64,
    /// Stream of the last AQL launch.
    last_stream: *mut c_void,
    /// Per-packet completion signals.
    signals: KfdBuffer<'static>,
    signals_used: usize,
    last_signal: usize,
    /// Gate kernel and its kernarg arena.
    gate: GateSlot,
}

/// The process-wide bridge cell.
///
/// SAFETY: the bridge is a singleton accessed only under its `Mutex`; every
/// raw pointer it holds is a process-lifetime KFD device mapping that stays
/// valid until exit, and the AQL queue has a single producer (the lock
/// holder). No reference into the cell is handed out past a locked section.
struct BridgeCell(Mutex<Option<Bridge>>);
unsafe impl Send for BridgeCell {}
unsafe impl Sync for BridgeCell {}

static BRIDGE: OnceLock<BridgeCell> = OnceLock::new();

/// Lock-free mirror of `Bridge::pending` for the cheap flush check.
static AQL_PENDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stream the last AQL batch was ordered on (mirror for cheap comparison).
static AQL_LAST_STREAM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn bridge_cell() -> &'static Mutex<Option<Bridge>> {
    &BRIDGE.get_or_init(|| BridgeCell(Mutex::new(None))).0
}

fn report_once(reason: &'static str) {
    static PRINTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !PRINTED.swap(true, Ordering::Relaxed) {
        eprintln!("[aql-submit] falling back to HIP: {reason}");
    }
}

/// Allocate a host-visible, GPU-mapped GTT buffer.
fn alloc_shared<'a>(
    device: &'a super::kfd::KfdDevice,
    size: usize,
) -> Result<KfdBuffer<'a>, super::kfd::KfdError> {
    let mut buffer = device.alloc_memory(
        size,
        super::abi::KFD_IOC_ALLOC_MEM_FLAGS_GTT
            | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | super::abi::KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
        true,
    )?;
    device.map_to_gpu(&mut buffer)?;
    Ok(buffer)
}

/// Initialize the bridge on first use. Returns a fallback reason on failure.
fn with_bridge(f: impl FnOnce(&mut Bridge) -> Result<AqlLaunch, &'static str>) -> AqlLaunch {
    let mut guard = match bridge_cell().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.is_none() {
        match super::kfd::shared_device() {
            Ok(device) => {
                // The AQL executor lives for the process lifetime: the KFD
                // connection and queue have no owner to borrow from.
                let executor = match AqlExecutor::new(device) {
                    Ok(executor) => executor,
                    Err(e) => {
                        record_aql_fallback();
                        eprintln!("[aql-submit] AQL queue init failed ({e}); staying on HIP");
                        return AqlLaunch::Fallback("queue init failed");
                    }
                };
                let init = (|| -> Result<Bridge, &'static str> {
                    let mut hip_gate =
                        alloc_shared(device, 64).map_err(|_| "gate allocation failed")?;
                    let mut aql_epoch =
                        alloc_shared(device, 64).map_err(|_| "epoch allocation failed")?;
                    let mut signals = alloc_shared(device, SIGNAL_SLOTS * 64)
                        .map_err(|_| "signal allocation failed")?;
                    hip_gate.zero();
                    aql_epoch.zero();
                    signals.zero();
                    // Signal blocks: the CP and the wait engine operate on the
                    // value field at offset 8.
                    unsafe {
                        (hip_gate.cpu_ptr() as *mut u64).add(1).write_volatile(1);
                        (aql_epoch.cpu_ptr() as *mut u64).add(1).write_volatile(0);
                    }
                    let mut executor = executor;
                    let (major, minor, step) = device.node().gfx_ip();
                    let arch = format!("gfx{major}{minor}{step}");
                    let (hsaco, _lowered) =
                        crate::jit_compile_hsaco(GATE_KERNEL_SOURCE, "grim_aql_gate", &arch)
                            .map_err(|_| "gate kernel compile failed")?;
                    executor
                        .load_code_object(&hsaco)
                        .map_err(|_| "gate code object load failed")?;
                    let info = executor
                        .kernel("grim_aql_gate")
                        .map_err(|_| "gate kernel missing")?;
                    let descriptor = executor
                        .descriptor_address(&info)
                        .map_err(|_| "gate descriptor failed")?;
                    let mut kernargs = alloc_shared(device, 64 * GATE_SLOTS)
                        .map_err(|_| "gate kernarg allocation failed")?;
                    kernargs.zero();
                    eprintln!(
                        "[aql-submit] cross-queue ordering: hip_gate={:#x} aql_epoch={:#x} ring={:#x}",
                        hip_gate.gpu_addr(),
                        aql_epoch.gpu_addr(),
                        executor.queue().ring_address()
                    );
                    Ok(Bridge {
                        executor,
                        kernels: HashMap::new(),
                        loaded_paths: Vec::new(),
                        reported: Vec::new(),
                        pending: 0,
                        packets: 0,
                        batches: 0,
                        max_batch: 0,
                        batch_start: 0,
                        headers: Vec::new(),
                        hip_gate,
                        aql_epoch,
                        epoch: 0,
                        last_stream: std::ptr::null_mut(),
                        signals,
                        signals_used: 0,
                        last_signal: 0,
                        gate: GateSlot {
                            descriptor,
                            info,
                            kernargs,
                        },
                    })
                })();
                match init {
                    Ok(bridge) => *guard = Some(bridge),
                    Err(reason) => {
                        record_aql_fallback();
                        eprintln!("[aql-submit] {reason}; staying on HIP");
                        return AqlLaunch::Fallback(reason);
                    }
                }
            }
            Err(e) => {
                record_aql_fallback();
                eprintln!("[aql-submit] KFD device open failed ({e}); staying on HIP");
                return AqlLaunch::Fallback("kfd open failed");
            }
        }
    }
    let bridge = guard.as_mut().expect("bridge initialized above");
    match f(bridge) {
        Ok(outcome) => outcome,
        Err(reason) => {
            record_aql_fallback();
            if !bridge.reported.contains(&reason) {
                bridge.reported.push(reason);
                report_once(reason);
            }
            AqlLaunch::Fallback(reason)
        }
    }
}

/// Register a kernel from a code object path (first launch of an entry).
fn register(bridge: &mut Bridge, entry: &str, hsaco_path: &Path) -> Result<(), &'static str> {
    if bridge.kernels.contains_key(entry) {
        return Ok(());
    }
    if !bridge.loaded_paths.iter().any(|p| p == hsaco_path) {
        let bytes = std::fs::read(hsaco_path).map_err(|_| "hsaco read failed")?;
        bridge
            .executor
            .load_code_object(&bytes)
            .map_err(|_| "code object load failed")?;
        bridge.loaded_paths.push(hsaco_path.to_path_buf());
    }
    let info = bridge
        .executor
        .kernel(entry)
        .map_err(|_| "kernel absent from code object")?;
    if info.private_segment_size != 0 || info.uses_dynamic_stack {
        // No scratch ring is configured on the prototype queue.
        return Err("kernel needs scratch");
    }
    let descriptor = bridge
        .executor
        .descriptor_address(&info)
        .map_err(|_| "descriptor address failed")?;
    let device = bridge.executor.device();
    // 1 KiB slots: no argument fetch shares a cache line with the next slot
    // (the reference implementation's isolation rule).
    let stride = ((info.kernarg_size as usize).max(8) + 1023) & !1023;
    let mut kernargs =
        alloc_shared(device, stride * KERNARG_SLOTS).map_err(|_| "kernarg allocation failed")?;
    kernargs.zero();
    eprintln!(
        "[aql-submit] registered {entry} from {} (kernarg={} args={} hidden={} lds={} scratch={}) code={:#x} kernargs={:#x}",
        hsaco_path.display(),
        info.kernarg_size,
        info.args.len(),
        info.hidden_args.len(),
        info.group_segment_size,
        info.private_segment_size,
        descriptor,
        kernargs.gpu_addr()
    );
    bridge.kernels.insert(
        entry.to_string(),
        KernelSlot {
            descriptor,
            info,
            kernargs,
            stride,
            used_in_batch: 0,
        },
    );
    Ok(())
}

/// Enqueue one launch on the AQL queue.
#[allow(clippy::too_many_arguments)]
pub fn try_aql_launch(
    entry: &str,
    hsaco_path: Option<&Path>,
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: usize,
    args: &[*mut c_void],
    stream: *mut c_void,
    ordinal: usize,
) -> AqlLaunch {
    if !aql_submit_enabled() {
        return AqlLaunch::Skip;
    }
    // Diagnostic override: GRIM_AQL_ALLOWLIST=a,b replaces the built-in set.
    static ALLOWLIST_OVERRIDE: OnceLock<Option<Vec<String>>> = OnceLock::new();
    let override_list = ALLOWLIST_OVERRIDE.get_or_init(|| {
        std::env::var("GRIM_AQL_ALLOWLIST")
            .ok()
            .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
    });
    let allowed = match override_list {
        Some(list) => list.iter().any(|name| name == entry),
        None => AQL_ALLOWLIST.contains(&entry),
    };
    if !allowed {
        return AqlLaunch::Skip;
    }
    // The AQL queue is opened for the first HIP-visible device
    // (HIP_VISIBLE_DEVICES), which is grim's ordinal 0.
    if ordinal != 0 {
        return AqlLaunch::Skip;
    }
    with_bridge(|bridge| {
        if let Some(path) = hsaco_path {
            register(bridge, entry, path)?;
        }
        // Diagnostic: GRIM_AQL_BATCH_LIMIT=N caps the batch length.
        static BATCH_LIMIT: OnceLock<u64> = OnceLock::new();
        let batch_limit = *BATCH_LIMIT.get_or_init(|| {
            std::env::var("GRIM_AQL_BATCH_LIMIT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(u64::MAX)
        });
        if bridge.pending >= batch_limit {
            flush_locked(bridge);
        }
        // Diagnostic: stop routing after N packets.
        static MAX_PACKETS: OnceLock<u64> = OnceLock::new();
        let max_packets = *MAX_PACKETS.get_or_init(|| {
            std::env::var("GRIM_AQL_MAX_PACKETS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(u64::MAX)
        });
        if bridge.packets >= max_packets {
            return Err("packet cap reached");
        }

        if bridge.pending == 0 {
            // Batch opens: drain the HIP stream so every input is complete.
            // (The AQL barrier dependency does not wait on a host-written
            // value on this firmware - measured - so this drain is the only
            // correct HIP-to-AQL ordering available.)
            let sync = unsafe { crate::hipStreamSynchronize(stream) };
            if sync as i32 != 0 {
                return Err("hip stream sync failed");
            }
        }
        bridge.last_stream = stream;
        AQL_LAST_STREAM.store(stream as usize, Ordering::Release);

        // Signal arena: one completion per packet; the epoch proves reuse.
        if bridge.signals_used == SIGNAL_SLOTS {
            flush_locked(bridge);
            if let Err(reason) = wait_epoch(bridge, bridge.epoch) {
                return Err(reason);
            }
            bridge.signals_used = 0;
            for slot in bridge.kernels.values_mut() {
                slot.used_in_batch = 0;
            }
        }
        let Bridge {
            executor,
            kernels,
            pending,
            packets,
            signals,
            signals_used,
            last_signal,
            ..
        } = bridge;
        let slot = kernels.get_mut(entry).ok_or("kernel not registered")?;
        let queue = executor.queue_mut();
        let arena_index = slot.used_in_batch;
        slot.used_in_batch += 1;
        let kernarg = unsafe { slot.kernargs.cpu_ptr().add(arena_index * slot.stride) };
        let args: &[*const c_void] = unsafe {
            std::slice::from_raw_parts(args.as_ptr() as *const *const c_void, args.len())
        };
        fill_kernarg(kernarg, &slot.info, grid, block, args).map_err(|reason| {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                eprintln!("[aql-submit] {entry}: {reason}");
            }
            reason
        })?;
        let signal_index = *signals_used;
        *signals_used += 1;
        *last_signal = signal_index;
        let signal_addr = signals.gpu_addr() + (signal_index * 64) as u64;
        unsafe {
            let slot_ptr = signals.cpu_ptr().add(signal_index * 64) as *mut AqlSignal;
            slot_ptr.write_volatile(AqlSignal::user(1));
        }
        let kernarg_addr = slot.kernargs.gpu_addr() + (arena_index * slot.stride) as u64;
        let packet = AqlPacket::dispatch(
            // HIP streams serialize kernels; an AQL queue overlaps them
            // unless each packet waits for its predecessor. grim's kernels
            // assume stream order.
            HeaderBarrier::Enabled,
            super::packet::DispatchGeometry {
                dimensions: 3,
                workgroup_size: [block[0] as u16, block[1] as u16, block[2] as u16],
                grid_size: [
                    grid[0].saturating_mul(block[0]),
                    grid[1].saturating_mul(block[1]),
                    grid[2].saturating_mul(block[2]),
                ],
            },
            slot.info.private_segment_size,
            slot.info
                .group_segment_size
                .saturating_add(shared_mem_bytes as u32),
            slot.descriptor,
            kernarg_addr,
            signal_addr,
            FenceScopes::SYSTEM,
        );
        let position = queue
            .write_body(&packet)
            .map_err(|_| "packet body write failed")?;
        if *pending == 0 {
            bridge.batch_start = position;
        }
        bridge.headers.push(packet.words[0]);
        *pending += 1;
        *packets += 1;
        AQL_PENDING.store(*pending, Ordering::Release);
        record_aql_dispatch();
        Ok(AqlLaunch::Done)
    })
}

/// Spin until the AQL-written epoch reaches `target` (host wait; only used
/// when an arena wraps or before a blocking release).
fn wait_epoch(bridge: &Bridge, target: u64) -> Result<(), &'static str> {
    if target == 0 {
        return Ok(());
    }
    let ptr = unsafe { (bridge.aql_epoch.cpu_ptr() as *const u64).add(1) };
    let mut spins = 0u64;
    loop {
        let value = unsafe { std::ptr::read_volatile(ptr) };
        std::sync::atomic::fence(Ordering::Acquire);
        if value >= target {
            return Ok(());
        }
        spins += 1;
        if spins > DEFAULT_SPIN_LIMIT {
            return Err("epoch wait timed out");
        }
        std::hint::spin_loop();
    }
}

/// Close the open AQL batch: commit the bodies, publish the gate kernel, and
/// enqueue the HIP-side epoch wait. No host wait.
fn flush_locked(bridge: &mut Bridge) {
    if bridge.pending == 0 {
        return;
    }
    let batch = bridge.pending;
    bridge.pending = 0;
    AQL_PENDING.store(0, Ordering::Release);
    bridge.batches += 1;
    bridge.max_batch = bridge.max_batch.max(batch);
    {
        let Bridge {
            executor,
            headers,
            batch_start,
            ..
        } = bridge;
        if let Err(e) = executor.queue_mut().commit(*batch_start, headers) {
            eprintln!("[aql-submit] batch commit failed: {e}");
            headers.clear();
            return;
        }
        headers.clear();
    }
    // Direct completion wait on the batch's last packet: the only ordering
    // mechanism measured to be reliable in the full model (the gate/epoch
    // experiment below is retained but cannot lie about completion).
    // GRIM_AQL_NO_HOST_WAIT=1 skips it for the stream-wait experiment.
    static NO_HOST_WAIT: OnceLock<bool> = OnceLock::new();
    if !*NO_HOST_WAIT.get_or_init(|| std::env::var_os("GRIM_AQL_NO_HOST_WAIT").is_some()) {
        let signal =
            unsafe { (bridge.signals.cpu_ptr().add(bridge.last_signal * 64) as *const u64).add(1) };
        let mut spins = 0u64;
        while unsafe { std::ptr::read_volatile(signal) } != 0 {
            spins += 1;
            if spins > DEFAULT_SPIN_LIMIT {
                eprintln!("[aql-submit] batch completion timed out");
                break;
            }
            std::hint::spin_loop();
        }
        std::sync::atomic::fence(Ordering::Acquire);
    }
    let epoch = bridge.epoch + 1;
    // Gate kernel: hip_gate = 1, aql_epoch = epoch. Its kernarg slot is safe
    // because the epoch proves the previous gate completed.
    let gate_index = (epoch as usize) % GATE_SLOTS;
    if epoch as usize > GATE_SLOTS {
        if let Err(reason) = wait_epoch(bridge, epoch - GATE_SLOTS as u64 + 1) {
            eprintln!("[aql-submit] {reason}");
            return;
        }
    }
    let gate_kernarg = unsafe { bridge.gate.kernargs.cpu_ptr().add(gate_index * 64) };
    let mut hip_gate_ptr = bridge.hip_gate.gpu_addr() + 8;
    let mut aql_epoch_ptr = bridge.aql_epoch.gpu_addr() + 8;
    let mut epoch_value = epoch;
    if fill_kernarg(
        gate_kernarg,
        &bridge.gate.info,
        [1, 1, 1],
        [1, 1, 1],
        &[
            &mut hip_gate_ptr as *mut u64 as *const c_void,
            &mut aql_epoch_ptr as *mut u64 as *const c_void,
            &mut epoch_value as *mut u64 as *const c_void,
        ],
    )
    .is_err()
    {
        eprintln!("[aql-submit] gate kernarg fill failed");
        return;
    }
    let signal_addr = {
        let index = bridge.signals_used;
        if index < SIGNAL_SLOTS {
            bridge.signals_used += 1;
            unsafe {
                (bridge.signals.cpu_ptr().add(index * 64) as *mut AqlSignal)
                    .write_volatile(AqlSignal::user(1));
            }
            bridge.signals.gpu_addr() + (index * 64) as u64
        } else {
            0
        }
    };
    let gate_packet = AqlPacket::dispatch(
        HeaderBarrier::Enabled,
        super::packet::DispatchGeometry {
            dimensions: 3,
            workgroup_size: [1, 1, 1],
            grid_size: [1, 1, 1],
        },
        bridge.gate.info.private_segment_size,
        bridge.gate.info.group_segment_size,
        bridge.gate.descriptor,
        bridge.gate.kernargs.gpu_addr() + (gate_index * 64) as u64,
        signal_addr,
        FenceScopes::SYSTEM,
    );
    if let Err(e) = bridge.executor.queue_mut().publish(gate_packet) {
        eprintln!("[aql-submit] gate publish failed: {e}");
        return;
    }
    bridge.epoch = epoch;
    // HIP waits for the epoch before running anything enqueued later.
    if !bridge.last_stream.is_null() {
        let rc = unsafe {
            grim_hip_sys::hipStreamWaitValue64(
                bridge.last_stream as *mut _,
                (bridge.aql_epoch.gpu_addr() + 8) as *mut c_void,
                epoch,
                grim_hip_sys::hipStreamWaitValueGte,
                u64::MAX,
            )
        };
        if rc != grim_hip_sys::hipSuccess {
            eprintln!("[aql-submit] epoch wait enqueue failed: {rc}");
        }
    }
}

/// Order a HIP-stream operation after the open AQL batch.
///
/// On the batch's own stream the stream-value wait already enqueued by the
/// flush covers it. An operation on another stream cannot be ordered by that
/// wait, so it takes the blocking flush instead (correct for every stream;
/// rare, since the model runs on one stream). A no-op when no batch is open.
pub fn flush_pending_for_stream(stream: *mut c_void) {
    if AQL_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    if AQL_LAST_STREAM.load(Ordering::Acquire) == stream as usize {
        flush_pending();
    } else {
        flush_pending_blocking();
    }
}

/// Close the open batch and wait for its completion on the host.
fn flush_and_wait_locked(bridge: &mut Bridge) {
    flush_locked(bridge);
    if let Err(reason) = wait_epoch(bridge, bridge.epoch) {
        eprintln!("[aql-submit] {reason}");
    }
}

/// Close the open batch without waiting for its completion.
pub fn flush_pending() {
    if AQL_PENDING.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = match bridge_cell().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(bridge) = guard.as_mut() {
        flush_locked(bridge);
    }
}

/// Close the open batch and wait for its completion. Only for paths that are
/// about to release or read memory (allocator, D2H copy).
pub fn flush_pending_blocking() {
    let mut guard = match bridge_cell().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    let Some(bridge) = guard.as_mut() else {
        return;
    };
    flush_and_wait_locked(bridge);
}

/// `(packets, batches, max batch length)` since process start.
pub fn batch_stats() -> (u64, u64, u64) {
    let guard = match bridge_cell().lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    match guard.as_ref() {
        Some(bridge) => (bridge.packets, bridge.batches, bridge.max_batch),
        None => (0, 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without any AQL work (a CPU test has no bridge), the flush the HIP
    /// release paths call must be a no-op: no panic, no counters.
    #[test]
    fn flush_without_a_batch_is_a_noop() {
        flush_pending();
        flush_pending();
        let (packets, batches, max_batch) = batch_stats();
        assert_eq!((packets, batches, max_batch), (0, 0, 0));
    }
}
