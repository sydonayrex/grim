// Phase-3 §3.2 - HIP graph capture/replay for the fused decode step.
//! `GraphCaptureManager` captures a closure's recorded stream into a `DecodeGraph`, caches it per-shape key, and replays.
//! P3: `DecodeBucketGraphPool` extends this with batch-sized fixed buffers per bucket,
//! capturing one graph per bucket and replaying the whole batch in one `hipGraphLaunch`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use grim_tensor::error::{Error, Result};

use crate::{
    HipErrorT, RocmDevice, hipGraphCreate, hipGraphDestroy, hipGraphExecDestroy,
    hipGraphExecKernelNodeSetParams, hipGraphInstantiate, hipGraphLaunch, hipStreamBeginCapture,
    hipStreamCreate, hipStreamDestroy, hipStreamEndCapture, hipStreamSynchronize, hipSuccess,
};

/// Key for the cached graph: every captured kernel sequence is keyed by the runtime shape of the decoder.
/// See `rocm-quantization-inference` / `rust-ai-ml-inference-guide` for how to materialize per-arch variants off the side-of-the-spec metadata (`target_gfx`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct DecodeGraphKey {
    pub batch: u32,
    pub seq_len: u32,
    pub kv_seq_len: u32,
    pub head_dim: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub fused_dequant: bool,
    /// SPEED-ROC-4: a captured HIP graph bakes in the device pointers of the
    /// buffers it was recorded against. Keying replay on those pointers keeps
    /// it correct under the caching allocator: if any buffer is recycled to a
    /// different address the key misses and the graph is re-captured instead
    /// of replaying against stale memory.
    pub a_ptr: usize,
    pub b_ptr: usize,
    pub out_ptr: usize,
}

impl DecodeGraphKey {
    /// Whether two keys describe the same captured topology: every shape and
    /// dispatch field agrees, so only the device buffers differ.
    fn same_topology(&self, other: &Self) -> bool {
        self.batch == other.batch
            && self.seq_len == other.seq_len
            && self.kv_seq_len == other.kv_seq_len
            && self.head_dim == other.head_dim
            && self.num_heads == other.num_heads
            && self.num_kv_heads == other.num_kv_heads
            && self.fused_dequant == other.fused_dequant
    }

    /// Whether any of the buffer addresses baked into the graph differs.
    fn pointers_differ(&self, other: &Self) -> bool {
        self.a_ptr != other.a_ptr || self.b_ptr != other.b_ptr || self.out_ptr != other.out_ptr
    }
}

/// Capture-affecting configuration that is not part of the numeric shape.
///
/// A HIP graph bakes in the node set it recorded. Whether the step applied
/// LoRA deltas (adapter segments, dispatched batched-LoRA accumulates) and
/// whether it ran MTP/nextn heads both change that node set even when every
/// [`DecodeGraphKey`] shape field agrees, so they partition the cache: two
/// steps that disagree on either flag must never share an executable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CaptureFlags {
    /// A LoRA path was active while the step was recorded.
    pub lora: bool,
    /// The step included MTP/nextn draft or verify heads.
    pub mtp: bool,
}

impl CaptureFlags {
    /// Plain decode step: no adapter, no MTP heads.
    pub const NONE: Self = Self {
        lora: false,
        mtp: false,
    };
}

/// Effective cache identity: the runtime shape/buffer key plus the capture
/// flags that change the recorded node set.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
struct GraphCacheKey {
    decode: DecodeGraphKey,
    flags: CaptureFlags,
}

impl GraphCacheKey {
    fn new(decode: DecodeGraphKey, flags: CaptureFlags) -> Self {
        Self { decode, flags }
    }
}

/// A captured HIP graph plus its instantiated executable.
/// Both handles are reclaimed on `Drop` so the device teardown never leaks graph resources even.
#[derive(Debug)]
pub struct DecodeGraph {
    graph: *mut c_void,
    exec: *mut c_void,
    /// Estimated device bytes this cached executable pins. Charged against
    /// the manager's byte budget so a handful of large graphs evict before
    /// dozens of small ones.
    size_bytes: usize,
}

impl DecodeGraph {
    fn from_handles(graph: *mut c_void, exec: *mut c_void, size_bytes: usize) -> Self {
        Self {
            graph,
            exec,
            size_bytes,
        }
    }

    pub fn exec_handle(&self) -> *mut c_void {
        self.exec
    }
    pub fn graph_handle(&self) -> *mut c_void {
        self.graph
    }
    /// Estimated device footprint charged to the graph cache budget.
    pub fn size_bytes(&self) -> usize {
        self.size_bytes
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = hipGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = hipGraphDestroy(self.graph);
            }
            self.graph = std::ptr::null_mut();
        }
    }
}

/// Closure type invoked once per cache miss on the capture stream.
pub type CaptureFn = Box<dyn FnOnce(*mut c_void) -> Result<()> + Send>;

#[derive(Debug, Default)]
struct GraphCacheState {
    cache: HashMap<GraphCacheKey, Arc<DecodeGraph>>,
    lru: Vec<GraphCacheKey>,
    /// Sum of the cached executables' estimated footprints. Aliased keys
    /// (pointer retargets) are charged per entry, which over-counts rather
    /// than under-counts - the budget stays an upper bound.
    bytes: usize,
    /// who-dat.md P3-12: hit/miss counters so allocator thrash (a transient
    /// buffer moving to a new address between steps) shows up as a falling
    /// hit ratio instead of silently re-capturing graphs.
    hits: u64,
    misses: u64,
    /// Misses served by patching an existing executable's kernel arguments
    /// instead of re-capturing it.
    pointer_updates: u64,
    /// `hipGraphInstantiate` calls that produced a cached executable.
    instantiations: u64,
}

impl GraphCacheState {
    /// Most-recently-used key matching `wanted` on topology and flags whose
    /// executable is not aliased by another cache key.
    fn retarget_source(&self, wanted: &GraphCacheKey) -> Option<(GraphCacheKey, Arc<DecodeGraph>)> {
        for old in self.lru.iter().rev() {
            if old.flags != wanted.flags
                || !old.decode.same_topology(&wanted.decode)
                || !old.decode.pointers_differ(&wanted.decode)
            {
                continue;
            }
            let Some(graph) = self.cache.get(old) else {
                continue;
            };
            // An executable held by another key (or by a caller) can be
            // stranded by a half-applied patch. Only retarget a sole owner.
            if Arc::strong_count(graph) != 1 {
                continue;
            }
            return Some((*old, graph.clone()));
        }
        None
    }
}

/// Counters for the decode-graph cache.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub pointer_updates: u64,
    pub instantiations: u64,
    pub cached_entries: usize,
    pub cached_bytes: usize,
}

fn touch_lru(state: &mut GraphCacheState, key: GraphCacheKey) {
    if let Some(pos) = state.lru.iter().position(|k| k == &key) {
        state.lru.remove(pos);
    }
    state.lru.push(key);
}

fn remove_entry(state: &mut GraphCacheState, key: GraphCacheKey) {
    if let Some(g) = state.cache.remove(&key) {
        state.bytes = state.bytes.saturating_sub(g.size_bytes);
    }
    if let Some(pos) = state.lru.iter().position(|k| k == &key) {
        state.lru.remove(pos);
    }
}

/// Insert `graph` under `key`, evicting least-recently-used entries until both
/// the entry cap and the byte budget admit it. The incoming entry is always
/// kept (an executable larger than the whole budget still gets to run), so the
/// budget is a soft cap for a single oversized graph and a hard cap otherwise.
fn insert_entry(
    state: &mut GraphCacheState,
    key: GraphCacheKey,
    graph: Arc<DecodeGraph>,
    max_entries: usize,
    max_bytes: usize,
) {
    remove_entry(state, key);
    let incoming = graph.size_bytes;
    while !state.lru.is_empty()
        && (state.cache.len() >= max_entries || state.bytes.saturating_add(incoming) > max_bytes)
    {
        let stale = state.lru.remove(0);
        if let Some(g) = state.cache.remove(&stale) {
            state.bytes = state.bytes.saturating_sub(g.size_bytes);
        }
    }
    state.bytes = state.bytes.saturating_add(incoming);
    state.cache.insert(key, graph);
    state.lru.push(key);
}

/// Conservative estimate of the device memory a cached executable stands for:
/// graph metadata plus the per-step working set the captured shape implies.
/// The executable owns only node metadata, but the recorded kernels address
/// the step's activation set, so charging both keeps the budget an upper
/// bound - a tight budget evicts early instead of OOMing.
fn estimated_exec_bytes(key: &DecodeGraphKey) -> usize {
    const GRAPH_METADATA_BYTES: usize = 64 * 1024;
    let hidden = key
        .num_heads
        .saturating_add(key.num_kv_heads.saturating_mul(2)) as usize
        * key.head_dim as usize;
    let step_elems = (key.batch as usize)
        .saturating_mul(key.seq_len.max(1) as usize)
        .saturating_mul(hidden.max(1));
    GRAPH_METADATA_BYTES.saturating_add(step_elems.saturating_mul(4))
}

/// Upper bound on kernel arguments inspected per node. HIP publishes no
/// argument count, so the walk is capped: a graph with more arguments simply
/// fails the coverage check and takes the capture path.
const MAX_KERNEL_ARGS: usize = 32;

/// Values of a kernel node's arguments, best effort.
///
/// `kernelParams` is an array of pointers to argument values with no count
/// attached. Only arguments whose low 32 bits match one of `probes` are read
/// as full 8-byte values (a real pointer argument); everything else is
/// recorded as a sentinel that can never match a pointer, so a 4-byte scalar
/// argument is never read past its width.
unsafe fn kernel_arg_values(
    params: &grim_hip_sys::hipKernelNodeParams,
    probes: &[usize],
) -> Vec<usize> {
    const NOT_A_POINTER: usize = usize::MAX;
    let mut values = Vec::new();
    if params.kernelParams.is_null() {
        return values;
    }
    for i in 0..MAX_KERNEL_ARGS {
        let arg = unsafe { *params.kernelParams.add(i) };
        if arg.is_null() {
            break;
        }
        let low = unsafe { *(arg as *const u32) } as usize;
        if probes.iter().any(|p| (*p as u32) as usize == low) {
            values.push(unsafe { *(arg as *const usize) });
        } else {
            values.push(NOT_A_POINTER);
        }
    }
    values
}

/// Decide which kernel-argument slots must be rewritten for a pointer-only
/// key change. `observed` pairs a node index with its argument values (as
/// returned by [`kernel_arg_values`]).
///
/// Returns `Err` when the change cannot be applied safely: a changed pointer
/// is absent from the recorded arguments, or one slot would need two
/// different values (aliased pointers that diverge).
fn plan_pointer_patches(
    observed: &[(usize, Vec<usize>)],
    old: &DecodeGraphKey,
    new: &DecodeGraphKey,
) -> std::result::Result<Vec<(usize, usize, usize)>, &'static str> {
    let need_a = old.a_ptr != new.a_ptr;
    let need_b = old.b_ptr != new.b_ptr;
    let need_out = old.out_ptr != new.out_ptr;
    if !(need_a || need_b || need_out) {
        return Err("pointers identical");
    }
    let (mut found_a, mut found_b, mut found_out) = (false, false, false);
    let mut plan = Vec::new();
    for (node, values) in observed {
        for (arg, &value) in values.iter().enumerate() {
            let mut replacement: Option<usize> = None;
            let mut stage = |needed: bool,
                             old_ptr: usize,
                             new_ptr: usize,
                             found: &mut bool|
             -> std::result::Result<(), &'static str> {
                if !needed || value != old_ptr {
                    return Ok(());
                }
                *found = true;
                match replacement {
                    Some(existing) if existing != new_ptr => {
                        Err("one argument would need two pointer values")
                    }
                    _ => {
                        replacement = Some(new_ptr);
                        Ok(())
                    }
                }
            };
            stage(need_a, old.a_ptr, new.a_ptr, &mut found_a)?;
            stage(need_b, old.b_ptr, new.b_ptr, &mut found_b)?;
            stage(need_out, old.out_ptr, new.out_ptr, &mut found_out)?;
            if let Some(value) = replacement {
                plan.push((*node, arg, value));
            }
        }
    }
    if (need_a && !found_a) || (need_b && !found_b) || (need_out && !found_out) {
        return Err("changed pointer not present in kernel arguments");
    }
    Ok(plan)
}

/// who-dat.md P3-10: decode-graph failure was previously permanent — one
/// transient error (JIT miss, OOM blip, hipModuleLaunchKernel 901 during
/// capture) disabled graph decode for the whole run. `GraphRetryPolicy`
/// allows re-entering capture after `retry_interval` eager steps, up to
/// `max_retries` times per run. Defaults are conservative; both knobs are
/// env-overridable (`GRIM_GRAPH_MAX_RETRIES`, `GRIM_GRAPH_RETRY_INTERVAL`).
#[derive(Debug, Clone)]
pub struct GraphRetryPolicy {
    failures: u32,
    last_fail_step: Option<usize>,
    max_retries: u32,
    retry_interval: usize,
}

impl GraphRetryPolicy {
    pub fn new(max_retries: u32, retry_interval: usize) -> Self {
        Self {
            failures: 0,
            last_fail_step: None,
            max_retries,
            retry_interval,
        }
    }

    /// Default policy: 3 retries, at least 32 eager steps apart.
    pub fn default_policy() -> Self {
        let max_retries = std::env::var("GRIM_GRAPH_MAX_RETRIES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        let retry_interval = std::env::var("GRIM_GRAPH_RETRY_INTERVAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        Self::new(max_retries, retry_interval)
    }

    /// Total failures observed so far.
    pub fn failures(&self) -> u32 {
        self.failures
    }

    /// Step of the most recent failure, if any.
    pub fn last_fail_step(&self) -> Option<usize> {
        self.last_fail_step
    }

    /// Record a capture/seed/replay failure at `step`.
    pub fn note_fail(&mut self, step: usize) {
        self.failures = self.failures.saturating_add(1);
        self.last_fail_step = Some(step);
    }

    /// Whether graph decode may be (re)attempted at `step`.
    /// Fresh runs have no failures and always attempt; after a failure the
    /// policy requires `retry_interval` eager steps to pass and caps the
    /// number of retries at `max_retries`.
    pub fn should_attempt(&self, step: usize) -> bool {
        match self.last_fail_step {
            None => true,
            Some(last) => {
                self.failures <= self.max_retries
                    && step.saturating_sub(last) >= self.retry_interval
            }
        }
    }

    /// Clear failure state (e.g. after a successful capture), keeping the
    /// budget configuration.
    pub fn note_success(&mut self) {
        self.failures = 0;
        self.last_fail_step = None;
    }
}

/// Cache of captured decode-step graphs, keyed by `DecodeGraphKey`.
#[derive(Debug)]
pub struct GraphCaptureManager {
    /// Owning the stream once and reusing it for every capture avoids
    /// the cost of allocating a fresh stream per capture.
    capture_stream: Mutex<Option<*mut c_void>>,
    state: Mutex<GraphCacheState>,
    /// The ordinal every capture-path FFI call must run against.
    ///
    /// `hipStreamCreate`, `hipGraphCreate`, `hipStreamBeginCapture`,
    /// `hipStreamEndCapture`, `hipGraphInstantiate` and `hipGraphLaunch` all
    /// act on the CALLING THREAD's current device, and the capture stream is
    /// cached for the manager's whole lifetime. A thread that arrived drifted
    /// would create the stream on the wrong ordinal and then capture a graph
    /// there holding pointers into another device's memory — the
    /// "Page not present" fault, reproduced by every later replay.
    ordinal: i32,
    /// Cache capacity — bounded by `(shape_cardinality)` in practice
    /// but exposed so callers can tune without surgery.
    pub max_entries: usize,
    /// Byte budget for cached executables. Entry count alone lets a batch of
    /// large-batch graphs pin unbounded VRAM; the budget evicts by estimated
    /// footprint so one big graph displaces several small ones.
    pub max_bytes: usize,
}

/// Default byte budget for one manager's cached executables (64 MiB).
pub const DEFAULT_GRAPH_BYTES: usize = 64 * 1024 * 1024;

impl GraphCaptureManager {
    /// Bind the manager to a device with default capacity (64 entries).
    pub fn for_device(dev: &RocmDevice) -> Self {
        Self::for_device_with_capacity(dev, 64)
    }

    /// Bind the manager to a device with explicit capacity.
    pub(crate) fn for_device_with_capacity(dev: &RocmDevice, max_entries: usize) -> Self {
        Self::for_device_with_limits(dev, max_entries, DEFAULT_GRAPH_BYTES)
    }

    /// Bind the manager to a device with explicit entry and byte capacity.
    pub(crate) fn for_device_with_limits(
        dev: &RocmDevice,
        max_entries: usize,
        max_bytes: usize,
    ) -> Self {
        Self {
            capture_stream: Mutex::new(None),
            state: Mutex::new(GraphCacheState::default()),
            ordinal: dev.ordinal as i32,
            max_entries,
            max_bytes,
        }
    }

    /// Create a manager with explicit cache capacity, bound to whichever
    /// device the calling thread is on right now.
    ///
    /// Prefer [`Self::for_device`] wherever a `RocmDevice` is in hand: this
    /// constructor can only observe the context as it happens to be, which is
    /// the very thing that drifts.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self::with_limits(max_entries, DEFAULT_GRAPH_BYTES)
    }

    /// Create a manager with explicit entry and byte capacity, bound to
    /// whichever device the calling thread is on right now.
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let mut ordinal: i32 = 0;
        // SAFETY: hipGetDevice only writes the out-pointer.
        unsafe {
            let _ = crate::device::handles::hipGetDevice(&mut ordinal);
        }
        Self {
            capture_stream: Mutex::new(None),
            state: Mutex::new(GraphCacheState::default()),
            ordinal,
            max_entries,
            max_bytes,
        }
    }

    /// Lazily create the capture stream. If creation fails, returns the error and keeps the cache empty;
    /// callers will get `Err` again on the next call (no silent CPU fallback per `rust-gpu-discipline` §3).
    /// The manager's (lazily created, cached) capture stream. The device's
    /// capture gate registers this so `active_stream()` returns it while the
    /// gate is up — launches that go through `active_stream()` are then
    /// recorded into the graph instead of silently missing it.
    pub fn capture_stream_handle(&self) -> Result<*mut c_void> {
        self.ensure_capture_stream()
    }

    fn ensure_capture_stream(&self) -> Result<*mut c_void> {
        if let Some(s) = *self
            .capture_stream
            .lock()
            .map_err(|_| Error::Backend("capture_stream mutex poisoned".into()))?
        {
            return Ok(s);
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        // The stream is cached and reused for every capture, so its ordinal is
        // decided once, here, and must be this manager's.
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
        let res: HipErrorT = unsafe { hipStreamCreate(&mut stream) };
        if res != hipSuccess {
            return Err(Error::Backend(format!(
                "GraphCaptureManager: hipStreamCreate failed: {}",
                res
            )));
        }
        *self
            .capture_stream
            .lock()
            .map_err(|_| Error::Backend("capture_stream mutex poisoned".into()))? = Some(stream);
        Ok(stream)
    }

    /// Capture-once, replay-many read-through cache.
    /// The closure runs **at most once per key**; subsequent calls hand back the same `Arc<DecodeGraph>`.
    pub fn get_or_capture<F>(&self, key: DecodeGraphKey, capture: F) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(*mut c_void) -> Result<()> + Send,
    {
        self.get_or_capture_with_flags(key, CaptureFlags::NONE, capture)
    }

    /// [`Self::get_or_capture`] with the capture-affecting flags folded into
    /// the cache key: an executable recorded with LoRA/MTP nodes is never
    /// handed to a step that would record without them, or the reverse.
    pub fn get_or_capture_with_flags<F>(
        &self,
        key: DecodeGraphKey,
        flags: CaptureFlags,
        capture: F,
    ) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(*mut c_void) -> Result<()> + Send,
    {
        self.get_or_capture_inner(key, flags, None, capture)
    }

    /// [`Self::get_or_capture_with_flags`] with an explicit footprint (bytes)
    /// for the cached executable, for callers that know the VRAM a graph
    /// pins better than the shape-derived estimate does.
    pub fn get_or_capture_sized<F>(
        &self,
        key: DecodeGraphKey,
        flags: CaptureFlags,
        size_bytes: usize,
        capture: F,
    ) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(*mut c_void) -> Result<()> + Send,
    {
        self.get_or_capture_inner(key, flags, Some(size_bytes), capture)
    }

    fn get_or_capture_inner<F>(
        &self,
        key: DecodeGraphKey,
        flags: CaptureFlags,
        size_override: Option<usize>,
        capture: F,
    ) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(*mut c_void) -> Result<()> + Send,
    {
        let cache_key = GraphCacheKey::new(key, flags);

        // Fast path: cache hit.
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Backend("graph cache mutex poisoned".into()))?;
            if let Some(g) = state.cache.get(&cache_key).cloned() {
                touch_lru(&mut state, cache_key);
                state.hits = state.hits.saturating_add(1);
                return Ok(g);
            }
            state.misses = state.misses.saturating_add(1);
        }

        // Pointer-only retarget: same topology and flags, different device
        // buffers. Patch the executable's kernel arguments instead of
        // re-capturing and re-instantiating.
        let retarget = self
            .state
            .lock()
            .ok()
            .and_then(|state| state.retarget_source(&cache_key));
        if let Some((old_key, old_graph)) = retarget {
            match self.retarget_pointers(&old_graph, &old_key.decode, &key) {
                Ok(true) => {
                    let mut state = self
                        .state
                        .lock()
                        .map_err(|_| Error::Backend("graph cache mutex poisoned".into()))?;
                    state.pointer_updates = state.pointer_updates.saturating_add(1);
                    insert_entry(
                        &mut state,
                        cache_key,
                        old_graph.clone(),
                        self.max_entries,
                        self.max_bytes,
                    );
                    return Ok(old_graph);
                }
                Ok(false) => {}
                Err(e) => {
                    // The executable was (possibly) half-patched; it must not
                    // be replayed under any key again. Retire it and capture.
                    if let Ok(mut state) = self.state.lock() {
                        remove_entry(&mut state, old_key);
                    }
                    eprintln!("[grim] graph-capture: pointer retarget failed ({e}); recapturing");
                }
            }
        }

        // Slow path: capture. Snapshot the closure before locking so we
        // don't hold the cache mutex while we run the user's code.
        //
        // Hold the guard across the whole capture, including the user closure:
        // every kernel it launches must be enqueued on a stream belonging to
        // this manager's ordinal, and the closure is what does the enqueuing.
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
        let stream = self.ensure_capture_stream()?;
        let mut graph: *mut c_void = std::ptr::null_mut();
        let mode = 2_u32; // hipStreamCaptureModeGlobal

        let res: HipErrorT = unsafe { hipGraphCreate(&mut graph, 0) };
        if res != hipSuccess {
            return Err(Error::Backend(format!("hipGraphCreate failed: {}", res)));
        }
        let begin: HipErrorT = unsafe { hipStreamBeginCapture(stream, mode) };
        if begin != hipSuccess {
            unsafe {
                let _ = hipGraphDestroy(graph);
            }
            return Err(Error::Backend(format!(
                "hipStreamBeginCapture failed: {}",
                begin
            )));
        }

        let capture_result = capture(stream);

        let end_status: HipErrorT = unsafe { hipStreamEndCapture(stream, &mut graph) };
        if end_status != hipSuccess {
            // EndCapture failed: the graph from hipGraphCreate is still ours.
            unsafe {
                let _ = hipGraphDestroy(graph);
            }
            return Err(Error::Backend(format!(
                "hipStreamEndCapture failed: {}",
                end_status
            )));
        }
        if let Err(e) = capture_result {
            // The closure failed, so this graph is never inserted into the
            // cache and Drop would never see it. Release it here instead of
            // leaking a HIP graph handle on every transient capture failure.
            unsafe {
                let _ = hipGraphDestroy(graph);
            }
            return Err(e);
        }

        let mut exec: *mut c_void = std::ptr::null_mut();
        let inst_res: HipErrorT = unsafe {
            hipGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if inst_res != hipSuccess {
            unsafe {
                let _ = hipGraphDestroy(graph);
            }
            return Err(Error::Backend(format!(
                "hipGraphInstantiate failed: {}",
                inst_res
            )));
        }
        let upload_res: HipErrorT = unsafe { crate::hipGraphUpload(exec, stream) };
        if upload_res != hipSuccess {
            unsafe {
                let _ = hipGraphExecDestroy(exec);
                let _ = hipGraphDestroy(graph);
            }
            return Err(Error::Backend(format!(
                "hipGraphUpload failed: {}",
                upload_res
            )));
        }

        // DecodeGraph holds raw HIP graph handles; access is serialized by the cache mutex,
        // so the Arc is deliberately shared despite the non-Send handle types.
        #[allow(clippy::arc_with_non_send_sync)]
        let g = Arc::new(DecodeGraph::from_handles(
            graph,
            exec,
            size_override.unwrap_or_else(|| estimated_exec_bytes(&key)),
        ));

        // Insert + LRU bookkeeping + budgeted eviction.
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Backend("graph cache mutex poisoned".into()))?;
        insert_entry(
            &mut state,
            cache_key,
            g.clone(),
            self.max_entries,
            self.max_bytes,
        );
        state.instantiations = state.instantiations.saturating_add(1);
        let (hits, misses) = (state.hits, state.misses);
        drop(state);
        // who-dat.md P3-12: one line per capture showing the running hit
        // ratio — repeated misses on a stable model mean pointer-key thrash.
        let total = hits + misses;
        eprintln!(
            "[grim] graph-capture: key miss (capture #{}); hit ratio {:.1}% ({}/{})",
            misses,
            100.0 * hits as f64 / total.max(1) as f64,
            hits,
            total,
        );
        Ok(g)
    }

    /// Rewrite an executable's kernel arguments from `old`'s device pointers
    /// to `new`'s, in place.
    ///
    /// Returns `Ok(false)` when the recorded arguments do not expose every
    /// changed pointer (the caller captures instead). `Err` means the
    /// executable may have been partially patched and must be retired.
    fn retarget_pointers(
        &self,
        graph: &DecodeGraph,
        old: &DecodeGraphKey,
        new: &DecodeGraphKey,
    ) -> Result<bool> {
        if graph.graph.is_null() || graph.exec.is_null() {
            return Ok(false);
        }
        // Zero means "no address supplied" - nothing to match against.
        if [
            old.a_ptr,
            old.b_ptr,
            old.out_ptr,
            new.a_ptr,
            new.b_ptr,
            new.out_ptr,
        ]
        .contains(&0)
        {
            return Ok(false);
        }
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
        // SAFETY: the handles belong to this manager's device and are kept
        // alive by the caller's Arc for the duration of the patch.
        unsafe {
            let nodes = crate::hipGraphGetKernelNodes(graph.graph);
            if nodes.is_empty() {
                return Ok(false);
            }
            let probes = [old.a_ptr, old.b_ptr, old.out_ptr];
            // Pass 1: observe, decide. Nothing is written until every changed
            // pointer is known to be reachable in the recorded arguments.
            let mut observed: Vec<(usize, Vec<usize>)> = Vec::with_capacity(nodes.len());
            for (idx, (node, _func)) in nodes.iter().enumerate() {
                let mut params: grim_hip_sys::hipKernelNodeParams = std::mem::zeroed();
                if grim_hip_sys::hipGraphKernelNodeGetParams(
                    *node as *mut grim_hip_sys::hipGraphNode,
                    &mut params,
                ) as u32
                    != 0
                {
                    continue;
                }
                observed.push((idx, kernel_arg_values(&params, &probes)));
            }
            let plan = match plan_pointer_patches(&observed, old, new) {
                Ok(plan) => plan,
                Err(_) => return Ok(false),
            };
            // Pass 2: write the new values into the argument slots and push
            // them into the executable node by node.
            for (node_idx, arg_idx, value) in plan {
                let node = nodes[node_idx].0;
                let mut params: grim_hip_sys::hipKernelNodeParams = std::mem::zeroed();
                if grim_hip_sys::hipGraphKernelNodeGetParams(
                    node as *mut grim_hip_sys::hipGraphNode,
                    &mut params,
                ) as u32
                    != 0
                {
                    return Err(Error::Backend(
                        "pointer retarget: node params disappeared".into(),
                    ));
                }
                let slot = *params.kernelParams.add(arg_idx) as *mut usize;
                *slot = value;
                let res: HipErrorT = hipGraphExecKernelNodeSetParams(
                    graph.exec,
                    node,
                    &params as *const _ as *const c_void,
                );
                if res != hipSuccess {
                    return Err(Error::Backend(format!(
                        "hipGraphExecKernelNodeSetParams failed: {res}"
                    )));
                }
            }
        }
        Ok(true)
    }

    /// who-dat.md P3-12: cumulative (hits, misses) for the graph-key cache.
    pub fn cache_stats(&self) -> (u64, u64) {
        self.state
            .lock()
            .map(|s| (s.hits, s.misses))
            .unwrap_or((0, 0))
    }

    /// Full snapshot of the cache counters and occupancy.
    pub fn graph_cache_stats(&self) -> GraphCacheStats {
        self.state
            .lock()
            .map(|s| GraphCacheStats {
                hits: s.hits,
                misses: s.misses,
                pointer_updates: s.pointer_updates,
                instantiations: s.instantiations,
                cached_entries: s.cache.len(),
                cached_bytes: s.bytes,
            })
            .unwrap_or_default()
    }

    /// Check whether a graph is cached for `key` (without capturing).
    pub fn has_graph(&self, key: DecodeGraphKey) -> bool {
        self.has_graph_with_flags(key, CaptureFlags::NONE)
    }

    /// Check whether a graph is cached for `key` recorded under `flags`.
    pub fn has_graph_with_flags(&self, key: DecodeGraphKey, flags: CaptureFlags) -> bool {
        let cache_key = GraphCacheKey::new(key, flags);
        self.state
            .lock()
            .map(|state| state.cache.contains_key(&cache_key))
            .unwrap_or(false)
    }

    /// Look up a cached graph, returning a cloned `Arc` so the captured
    /// executable stays alive for the caller's whole launch. Copying `g.exec`
    /// out of a temporary lock guard left a raw handle that a concurrent LRU
    /// eviction could free mid-`hipGraphLaunch`.
    fn cached_graph(&self, key: GraphCacheKey) -> Result<Arc<DecodeGraph>> {
        self.state
            .lock()
            .map_err(|_| Error::Backend("graph cache mutex poisoned".into()))?
            .cache
            .get(&key)
            .cloned()
            .ok_or_else(|| Error::Backend("no captured graph for key (replay)".into()))
    }

    /// Replay the cached graph for `key`. Returns `Err` if no capture
    /// has yet been recorded for that key.
    pub fn replay(&self, key: DecodeGraphKey) -> Result<()> {
        self.replay_with_flags(key, CaptureFlags::NONE)
    }

    /// Replay the cached graph for `key` recorded under `flags`.
    pub fn replay_with_flags(&self, key: DecodeGraphKey, flags: CaptureFlags) -> Result<()> {
        // Keep the Arc alive across hipGraphLaunch: the raw exec handle is
        // owned by DecodeGraph, and a concurrent LRU eviction may drop the
        // last other reference while the launch is in flight.
        let graph = self.cached_graph(GraphCacheKey::new(key, flags))?;
        let _guard = crate::device::util::DeviceGuard::set(self.ordinal);
        let stream = self.ensure_capture_stream()?;
        let launch_res: HipErrorT = unsafe { hipGraphLaunch(graph.exec, stream) };
        if launch_res != hipSuccess {
            return Err(Error::Backend(format!(
                "hipGraphLaunch failed: {}",
                launch_res
            )));
        }
        Ok(())
    }
}

/// Supported fixed decode batch buckets for HIP Graph capture.
/// Reduces kernel launch overhead by compiling static graphs for common batch cardinalities.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DecodeBatchBucket {
    /// Batch 1 (single-sequence decode).
    B1 = 1,
    /// Batch 2.
    B2 = 2,
    /// Batch 4.
    B4 = 4,
    /// Batch 8.
    B8 = 8,
    /// Batch 16.
    B16 = 16,
    /// Batch 32.
    B32 = 32,
}

impl DecodeBatchBucket {
    /// Return the raw integer batch size for this bucket.
    pub const fn batch_size(self) -> usize {
        self as usize
    }

    /// Map a runtime batch size to the smallest enclosing bucket $B \in \{1, 2, 4, 8, 16, 32\}$.
    /// Returns `None` if `batch == 0` or exceeds the maximum supported bucket (32).
    pub fn from_batch_size(batch: usize) -> Option<Self> {
        match batch {
            0 => None,
            1 => Some(Self::B1),
            2 => Some(Self::B2),
            3..=4 => Some(Self::B4),
            5..=8 => Some(Self::B8),
            9..=16 => Some(Self::B16),
            17..=32 => Some(Self::B32),
            _ => None,
        }
    }

    /// Return all supported fixed batch buckets in ascending order.
    pub const fn all_buckets() -> &'static [DecodeBatchBucket] {
        &[
            DecodeBatchBucket::B1,
            DecodeBatchBucket::B2,
            DecodeBatchBucket::B4,
            DecodeBatchBucket::B8,
            DecodeBatchBucket::B16,
            DecodeBatchBucket::B32,
        ]
    }
}

/// Bucket-specialized graph manager for fixed-size autoregressive decode execution.
/// P3: each bucket owns one `FullDecodeGraph` (fixed `DecodeGraphBuffers` at stable
/// device addresses + the captured `hipGraphExec` recorded against them). Replay
/// writes the batch's token IDs + position into the fixed slots and launches once.
#[derive(Debug, Default)]
pub struct DecodeBucketGraphPool {
    graphs: HashMap<DecodeBatchBucket, crate::decode_graph_buffers::DecodeGraph>,
}

impl DecodeBucketGraphPool {
    /// Create a new empty decode bucket graph pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Check if a graph executable is captured and instantiated for a bucket.
    pub fn contains_bucket(&self, bucket: DecodeBatchBucket) -> bool {
        self.graphs.get(&bucket).is_some_and(|g| g.is_captured)
    }

    /// Allocate a batch-sized decode graph (buffers + stream, not yet captured)
    /// for a bucket. Idempotent: existing entries are kept untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_buffers_for_bucket(
        &mut self,
        bucket: DecodeBatchBucket,
        dev: &RocmDevice,
        num_layers: usize,
        hidden_size: usize,
        n_q: usize,
        n_k: usize,
        n_v: usize,
        intermediate_size: usize,
        max_ctx: usize,
        vocab_size: usize,
        num_heads: usize,
    ) -> Result<()> {
        if self.graphs.contains_key(&bucket) {
            return Ok(());
        }
        // The stream is cached in this pool's graph entry and reused for every
        // capture and replay of this bucket, so it must belong to `dev`.
        let _guard = crate::device::util::DeviceGuard::set(dev.ordinal as i32);
        use std::ffi::c_void as RawVoid;
        let mut stream: *mut RawVoid = std::ptr::null_mut();
        let res: HipErrorT = unsafe { hipStreamCreate(&mut stream) };
        if res != hipSuccess {
            return Err(Error::Backend(format!(
                "DecodeBucketGraphPool: stream create for bucket {bucket:?} failed: {res}"
            )));
        }
        let graph = crate::decode_graph_buffers::DecodeGraph::allocate(
            dev,
            stream,
            num_layers,
            hidden_size,
            n_q,
            n_k,
            n_v,
            intermediate_size,
            max_ctx,
            vocab_size,
            num_heads,
            bucket.batch_size(),
        )?;
        self.graphs.insert(bucket, graph);
        Ok(())
    }

    /// Get the persistent buffers for a bucket (for input writes / logits reads).
    pub fn get_buffers(
        &self,
        bucket: DecodeBatchBucket,
    ) -> Option<&crate::decode_graph_buffers::DecodeGraphBuffers> {
        self.graphs.get(&bucket).map(|g| &g.buffers)
    }

    /// Get the stream for a bucket.
    pub fn get_stream(&self, bucket: DecodeBatchBucket) -> Option<*mut c_void> {
        self.graphs.get(&bucket).map(|g| g.stream)
    }

    /// Mutable access to a bucket's (not yet captured) graph — used to run
    /// eager warmup forwards through the pool's fixed buffers so JIT kernels
    /// are resolved before `capture_batch_graph` records (module load inside
    /// capture fails with hipModuleLaunchKernel 901).
    pub fn graph_mut(
        &mut self,
        bucket: DecodeBatchBucket,
    ) -> Option<&mut crate::decode_graph_buffers::DecodeGraph> {
        self.graphs.get_mut(&bucket)
    }

    /// Capture the batch decode graph for a bucket. The closure records the
    /// full model forward (all layers + output) against the bucket's fixed
    /// buffers on its stream. Buffers are only stable because the pool owns them.
    ///
    /// The recorded graph binds the exact device pointers of the bucket's
    /// buffers at capture time; replay with different token IDs rewrites only
    /// input slots, never the topology.
    pub fn capture_batch_graph<F>(&mut self, bucket: DecodeBatchBucket, model_fn: F) -> Result<()>
    where
        F: FnOnce(&mut crate::decode_graph_buffers::DecodeGraph) -> Result<()>,
    {
        let graph = self.graphs.get_mut(&bucket).ok_or_else(|| {
            Error::Backend(format!(
                "No buffers for bucket {bucket:?} — call allocate_buffers_for_bucket first"
            ))
        })?;
        graph.begin_capture()?;
        if let Err(e) = model_fn(graph) {
            let _ = graph.abort_capture();
            return Err(e);
        }
        graph.end_capture()?;
        Ok(())
    }

    /// Replay a batch decode graph: writes `token_ids` (len == bucket batch)
    /// into layer-0 input slots, refreshes the device position scalar, then
    /// launches the whole decode step in one `hipGraphLaunch`. Returns the
    /// batch logits storage `[batch, vocab]` for D2H or GPU sampling.
    pub fn replay_batch(
        &mut self,
        bucket: DecodeBatchBucket,
        dev: &RocmDevice,
        token_ids: &[u32],
    ) -> Result<&crate::RocmStorage> {
        let graph = self
            .graphs
            .get_mut(&bucket)
            .ok_or_else(|| Error::Backend(format!("No captured graph for bucket {bucket:?}")))?;
        if token_ids.len() != bucket.batch_size() {
            return Err(Error::Backend(format!(
                "replay_batch: token_ids len {} != bucket batch_size {}",
                token_ids.len(),
                bucket.batch_size()
            )));
        }
        crate::decode_graph_buffers::write_embeddings_to_buffer_batch(
            dev,
            &graph.buffers.token_ids_dev,
            token_ids,
        )?;
        // Refresh the device position scalar with the host mirror; the graph's
        // bump node advances it on device, so the mirror must not double-count.
        let pos = graph.buffers.current_pos;
        graph.buffers.write_pos_async(dev, pos, graph.stream)?;
        graph.replay()?;
        Ok(&graph.buffers.head_output)
    }

    /// P3 replay with per-slot positions: requests in a decode bucket may sit
    /// at different KV offsets; `positions[slot]` is written into
    /// `pos_dev[slot]` before launch. `positions.len()` must equal the bucket
    /// batch size.
    pub fn replay_batch_with_pos(
        &mut self,
        bucket: DecodeBatchBucket,
        dev: &RocmDevice,
        token_ids: &[u32],
        positions: &[u32],
    ) -> Result<&crate::memory::storage::RocmStorage> {
        let graph = self
            .graphs
            .get_mut(&bucket)
            .ok_or_else(|| Error::Backend(format!("No captured graph for bucket {bucket:?}")))?;
        if token_ids.len() != bucket.batch_size() || positions.len() != bucket.batch_size() {
            return Err(Error::Backend(format!(
                "replay_batch_with_pos: token_ids {} / positions {} != batch {}",
                token_ids.len(),
                positions.len(),
                bucket.batch_size()
            )));
        }
        crate::decode_graph_buffers::write_embeddings_to_buffer_batch(
            dev,
            &graph.buffers.token_ids_dev,
            token_ids,
        )?;
        graph
            .buffers
            .write_pos_slots_async(dev, positions, graph.stream)?;
        graph.replay()?;
        Ok(&graph.buffers.head_output)
    }
}

impl Drop for GraphCaptureManager {
    fn drop(&mut self) {
        // Tear down the capture stream if any was created.
        if let Ok(mut slot) = self.capture_stream.lock() {
            if let Some(s) = slot.take() {
                if !s.is_null() {
                    unsafe {
                        let _ = hipStreamDestroy(s);
                    }
                }
            }
        }
    }
}

// Legacy HIP graph wrapper (Item 5 first iteration - `hip_graph_launch` + `CapturedGraph` + `HipGraphExecutor`).
// Kept here so lib.rs stays small; the modern `GraphCaptureManager` above is the Phase-3 §3.2 implementation.

/// Thin `hipGraphLaunch` wrapper.
pub fn hip_graph_launch(graph_exec: *mut c_void, stream: *mut c_void) -> HipErrorT {
    unsafe { hipGraphLaunch(graph_exec, stream) }
}

/// A captured HIP graph plus its instantiated executable, owned under a key in `RocmDevice::captured_graphs`.
/// Frees both handles when dropped so a device teardown never leaks graph resources even if.
#[derive(Debug)]
pub struct CapturedGraph {
    pub(crate) graph: *mut c_void,
    pub(crate) exec: *mut c_void,
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        unsafe {
            hipGraphExecDestroy(self.exec);
            hipGraphDestroy(self.graph);
        }
    }
}

/// HIP Graph capture and replay for optimized kernel execution.
/// §4.1: Build once, replay many pattern.
pub struct HipGraphExecutor {
    graph: *mut c_void,
    exec: Option<*mut c_void>,
    stream: Option<*mut c_void>,
    device_ordinal: usize,
}

impl HipGraphExecutor {
    /// Create a new graph executor bound to `device_ordinal`.
    ///
    /// `hipGraphCreate` acts on the calling thread's current device, so the
    /// context is pinned to `device_ordinal` for the call. Previously this ran
    /// on whatever device the thread happened to be parked on, which is the
    /// context-drift fault the ordinal argument exists to prevent.
    pub fn new(device_ordinal: usize) -> Result<Self> {
        let _guard = crate::device::util::DeviceGuard::set(device_ordinal as i32);
        let mut graph: *mut c_void = std::ptr::null_mut();
        unsafe {
            let res = hipGraphCreate(&mut graph, 0);
            if res != hipSuccess {
                return Err(Error::Backend(format!("hipGraphCreate failed: {}", res)));
            }
        }

        Ok(Self {
            graph,
            exec: None,
            stream: None,
            device_ordinal,
        })
    }

    /// Instantiate the graph for replay. Must be called after all nodes are added.
    pub fn instantiate(&mut self) -> Result<()> {
        let _guard = crate::device::util::DeviceGuard::set(self.device_ordinal as i32);
        let mut exec: *mut c_void = std::ptr::null_mut();
        unsafe {
            let mut stream: *mut c_void = std::ptr::null_mut();
            let res = hipStreamCreate(&mut stream);
            if res != hipSuccess {
                return Err(Error::Backend(format!("hipStreamCreate failed: {}", res)));
            }

            // Instantiate graph before taking ownership of the stream.
            // If instantiation fails, we destroy the stream here and return - self.stream is never set,.
            let res = hipGraphInstantiate(
                &mut exec,
                self.graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            );
            if res != hipSuccess {
                let _ = hipStreamDestroy(stream);
                return Err(Error::Backend(format!(
                    "hipGraphInstantiate failed: {}",
                    res
                )));
            }

            // Now safe to take ownership — both graph instantiation and stream
            // creation succeeded; if later steps fail, Drop cleans up.
            self.stream = Some(stream);
            self.exec = Some(exec);
        }
        Ok(())
    }

    /// Launch the graph. Safe to call after instantiate().
    pub fn launch(&mut self) -> Result<()> {
        let (stream, exec) = match (self.stream, self.exec) {
            (Some(s), Some(e)) => (s, e),
            _ => return Err(Error::Backend("Graph not instantiated".into())),
        };

        // Pin the device (P1-7 discipline): the graph and its stream were created against `device_ordinal`'s context.
        // If the calling thread's current device differs, hipStreamSynchronize would target the wrong context and either.
        let _guard = crate::device::util::DeviceGuard::set(self.device_ordinal as i32);
        unsafe {
            let res = hipGraphLaunch(exec, stream);
            if res != hipSuccess {
                return Err(Error::Backend(format!("hipGraphLaunch failed: {}", res)));
            }
            let res = hipStreamSynchronize(stream);
            if res != hipSuccess {
                return Err(Error::Backend(format!(
                    "hipStreamSynchronize failed: {}",
                    res
                )));
            }
            Ok(())
        }
    }
}

impl Drop for HipGraphExecutor {
    fn drop(&mut self) {
        unsafe {
            if let Some(exec) = self.exec {
                let _ = hipGraphExecDestroy(exec);
            }
            if let Some(stream) = self.stream {
                let _ = hipStreamDestroy(stream);
            }
            if !self.graph.is_null() {
                let _ = hipGraphDestroy(self.graph);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_retry_policy_fresh_run_always_attempts() {
        let p = GraphRetryPolicy::new(3, 32);
        assert!(p.should_attempt(0));
        assert!(p.should_attempt(1));
        assert_eq!(p.failures(), 0);
        assert_eq!(p.last_fail_step(), None);
    }

    #[test]
    fn test_graph_retry_policy_blocks_until_interval() {
        let mut p = GraphRetryPolicy::new(3, 32);
        p.note_fail(10);
        assert!(!p.should_attempt(10), "same step must not retry");
        assert!(!p.should_attempt(41), "inside retry interval");
        assert!(p.should_attempt(42), "retry allowed after 32 eager steps");
    }

    #[test]
    fn test_graph_retry_policy_respects_max_retries() {
        let mut p = GraphRetryPolicy::new(2, 8);
        p.note_fail(0);
        assert!(p.should_attempt(8));
        p.note_fail(8);
        assert!(p.should_attempt(16));
        p.note_fail(16);
        assert!(
            !p.should_attempt(24),
            "budget exhausted (3 failures > 2 retries)"
        );
        assert!(!p.should_attempt(1000));
    }

    #[test]
    fn test_graph_retry_policy_success_resets_budget() {
        // ponytail: reset on success — a transient blip (e.g. first-run JIT
        // miss) must not burn the whole run's retry budget.
        let mut p = GraphRetryPolicy::new(1, 4);
        p.note_fail(0);
        assert!(p.should_attempt(4));
        p.note_success();
        assert_eq!(p.failures(), 0);
        assert_eq!(p.last_fail_step(), None);
        // Behaves like a fresh run again, and the budget is restored.
        p.note_fail(9);
        assert!(p.should_attempt(13));
    }

    #[test]
    fn test_graph_retry_policy_zero_retries_is_one_shot() {
        // GRIM_GRAPH_MAX_RETRIES=0 semantics: first failure disables forever.
        let mut p = GraphRetryPolicy::new(0, 1);
        p.note_fail(0);
        assert!(!p.should_attempt(1));
        assert!(!p.should_attempt(10_000));
    }

    #[test]
    fn test_graph_cache_stats_start_zero() {
        let mgr = GraphCaptureManager::with_capacity(4);
        assert_eq!(mgr.cache_stats(), (0, 0));
    }

    #[test]
    fn test_graph_cache_state_tracks_hits_and_misses() {
        let mut state = GraphCacheState::default();
        assert_eq!((state.hits, state.misses), (0, 0));
        state.misses = state.misses.saturating_add(1);
        state.hits = state.hits.saturating_add(3);
        assert_eq!((state.hits, state.misses), (3, 1));
    }

    #[test]
    fn test_decode_batch_bucket_mapping() {
        assert_eq!(DecodeBatchBucket::from_batch_size(0), None);
        assert_eq!(
            DecodeBatchBucket::from_batch_size(1),
            Some(DecodeBatchBucket::B1)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(2),
            Some(DecodeBatchBucket::B2)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(3),
            Some(DecodeBatchBucket::B4)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(4),
            Some(DecodeBatchBucket::B4)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(5),
            Some(DecodeBatchBucket::B8)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(8),
            Some(DecodeBatchBucket::B8)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(12),
            Some(DecodeBatchBucket::B16)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(16),
            Some(DecodeBatchBucket::B16)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(24),
            Some(DecodeBatchBucket::B32)
        );
        assert_eq!(
            DecodeBatchBucket::from_batch_size(32),
            Some(DecodeBatchBucket::B32)
        );
        assert_eq!(DecodeBatchBucket::from_batch_size(64), None);

        assert_eq!(DecodeBatchBucket::B1.batch_size(), 1);
        assert_eq!(DecodeBatchBucket::B2.batch_size(), 2);
        assert_eq!(DecodeBatchBucket::B4.batch_size(), 4);
        assert_eq!(DecodeBatchBucket::B8.batch_size(), 8);
        assert_eq!(DecodeBatchBucket::B16.batch_size(), 16);
        assert_eq!(DecodeBatchBucket::B32.batch_size(), 32);

        let buckets = DecodeBatchBucket::all_buckets();
        assert_eq!(buckets.len(), 6);
        assert_eq!(buckets[0], DecodeBatchBucket::B1);
        assert_eq!(buckets[5], DecodeBatchBucket::B32);
    }

    #[test]
    fn test_decode_bucket_graph_pool_init() {
        let pool = DecodeBucketGraphPool::new();
        assert!(!pool.contains_bucket(DecodeBatchBucket::B1));
        assert!(!pool.contains_bucket(DecodeBatchBucket::B8));
    }

    #[test]
    fn test_replay_lookup_keeps_graph_alive_across_eviction() {
        // RED: replay must own an Arc<DecodeGraph> for the duration of the
        // launch. Copying g.exec out of a temporary lock guard leaves a raw
        // handle that a concurrent LRU eviction can free mid-launch.
        let mgr = GraphCaptureManager::with_capacity(1);
        let key = GraphCacheKey::new(
            DecodeGraphKey {
                batch: 1,
                seq_len: 1,
                kv_seq_len: 1,
                head_dim: 64,
                num_heads: 1,
                num_kv_heads: 1,
                fused_dequant: false,
                a_ptr: 0,
                b_ptr: 0,
                out_ptr: 0,
            },
            CaptureFlags::NONE,
        );
        let graph = Arc::new(DecodeGraph::from_handles(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
        ));
        {
            let mut state = mgr.state.lock().unwrap();
            state.cache.insert(key, graph.clone());
        }
        let held = mgr.cached_graph(key).expect("cached graph must be found");
        assert_eq!(Arc::strong_count(&graph), 3); // local + cache + held
        // Simulate the LRU eviction that replay's old code could race with.
        mgr.state.lock().unwrap().cache.remove(&key);
        assert_eq!(
            Arc::strong_count(&graph),
            2,
            "the replay lookup must own an Arc so eviction cannot destroy the exec handle"
        );
        drop(held);
        assert_eq!(Arc::strong_count(&graph), 1);
    }

    fn base_key() -> DecodeGraphKey {
        DecodeGraphKey {
            batch: 1,
            seq_len: 1,
            kv_seq_len: 128,
            head_dim: 64,
            num_heads: 8,
            num_kv_heads: 8,
            fused_dequant: false,
            a_ptr: 0x1000,
            b_ptr: 0x2000,
            out_ptr: 0x3000,
        }
    }

    #[test]
    fn test_capture_flags_partition_graph_cache() {
        // Mutation gate: a graph recorded with LoRA/MTP off must MISS for a
        // request with either flag on, and a graph recorded with LoRA on must
        // miss for a request with LoRA off. Dropping the flags from the
        // effective key makes both directions hit and this test red.
        let mgr = GraphCaptureManager::with_capacity(4);
        let key = base_key();
        let lora_on = CaptureFlags {
            lora: true,
            mtp: false,
        };
        let mtp_on = CaptureFlags {
            lora: false,
            mtp: true,
        };

        // "Capture" with both flags off.
        let graph_off = fake_graph(1);
        {
            let mut state = mgr.state.lock().unwrap();
            insert_entry(
                &mut state,
                GraphCacheKey::new(key, CaptureFlags::NONE),
                graph_off.clone(),
                4,
                usize::MAX,
            );
        }
        assert!(mgr.has_graph_with_flags(key, CaptureFlags::NONE));
        assert!(
            !mgr.has_graph_with_flags(key, lora_on),
            "LoRA-on request must not share a LoRA-off graph"
        );
        assert!(
            !mgr.has_graph_with_flags(key, mtp_on),
            "MTP-on request must not share an MTP-off graph"
        );

        // Reverse direction: record with LoRA on under the same shape key.
        let graph_on = fake_graph(2);
        {
            let mut state = mgr.state.lock().unwrap();
            insert_entry(
                &mut state,
                GraphCacheKey::new(key, lora_on),
                graph_on.clone(),
                4,
                usize::MAX,
            );
        }
        let found_on = mgr
            .cached_graph(GraphCacheKey::new(key, lora_on))
            .expect("LoRA-on graph");
        assert!(
            Arc::ptr_eq(&found_on, &graph_on),
            "a LoRA-on request must get the LoRA-on graph"
        );
        let found_off = mgr
            .cached_graph(GraphCacheKey::new(key, CaptureFlags::NONE))
            .expect("LoRA-off graph");
        assert!(
            Arc::ptr_eq(&found_off, &graph_off),
            "a LoRA-off request must not get the LoRA-on graph"
        );
    }

    #[test]
    fn test_pointer_plan_rewrites_only_changed_args() {
        let old = base_key();
        let new = DecodeGraphKey {
            a_ptr: 0x1100,
            out_ptr: 0x3300,
            ..old
        };
        // One kernel: a, b, out, then a scalar sentinel.
        let observed = vec![(0usize, vec![0x1000usize, 0x2000, 0x3000, usize::MAX])];
        let plan = plan_pointer_patches(&observed, &old, &new).expect("plan");
        assert_eq!(plan, vec![(0, 0, 0x1100), (0, 2, 0x3300)]);
    }

    #[test]
    fn test_pointer_plan_rejects_missing_pointer() {
        // Mutation gate: if coverage of every changed pointer is not enforced,
        // this returns a plan and the caller would replay stale memory.
        let old = base_key();
        let new = DecodeGraphKey {
            out_ptr: 0x3300,
            ..old
        };
        let observed = vec![(0usize, vec![0x1000usize, 0x2000])];
        assert!(
            plan_pointer_patches(&observed, &old, &new).is_err(),
            "a changed pointer absent from the args must force a capture"
        );
    }

    #[test]
    fn test_pointer_plan_rejects_ambiguous_alias() {
        // a and b both hold the same address but diverge on the new key: one
        // slot cannot become two values.
        let old = DecodeGraphKey {
            a_ptr: 0x1000,
            b_ptr: 0x1000,
            ..base_key()
        };
        let new = DecodeGraphKey {
            a_ptr: 0x1100,
            b_ptr: 0x1200,
            ..old
        };
        let observed = vec![(0usize, vec![0x1000usize])];
        assert!(plan_pointer_patches(&observed, &old, &new).is_err());
    }

    fn fake_graph(size_bytes: usize) -> Arc<DecodeGraph> {
        Arc::new(DecodeGraph::from_handles(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            size_bytes,
        ))
    }

    fn budget_key(i: u32) -> GraphCacheKey {
        GraphCacheKey::new(
            DecodeGraphKey {
                batch: i,
                ..base_key()
            },
            CaptureFlags::NONE,
        )
    }

    #[test]
    fn test_graph_cache_byte_budget_evicts_large_before_small() {
        // Mutation gate: with only an entry cap, all five small graphs plus
        // the large one stay cached (6 entries) and the byte assertions fail.
        let mut state = GraphCacheState::default();
        let (max_entries, max_bytes) = (16usize, 1000usize);
        for i in 0..5u32 {
            insert_entry(
                &mut state,
                budget_key(i),
                fake_graph(100),
                max_entries,
                max_bytes,
            );
        }
        assert_eq!(state.cache.len(), 5);
        assert_eq!(state.bytes, 500);

        let big = budget_key(99);
        insert_entry(&mut state, big, fake_graph(800), max_entries, max_bytes);
        assert!(
            state.bytes <= max_bytes,
            "byte budget must hold, got {}",
            state.bytes
        );
        assert!(state.cache.contains_key(&big), "incoming graph is kept");
        assert_eq!(
            state.cache.len(),
            3,
            "the 800-byte graph displaced three 100-byte entries"
        );
        assert!(!state.cache.contains_key(&budget_key(0)));
        assert!(state.cache.contains_key(&budget_key(4)));
    }

    #[test]
    fn test_graph_cache_entry_cap_still_binds() {
        let mut state = GraphCacheState::default();
        for i in 0..5u32 {
            insert_entry(&mut state, budget_key(i), fake_graph(1), 3, usize::MAX);
        }
        assert_eq!(state.cache.len(), 3);
        assert_eq!(state.lru.len(), 3);
        assert_eq!(state.bytes, 3);
    }

    #[test]
    fn test_estimated_exec_bytes_grows_with_batch() {
        let small = estimated_exec_bytes(&DecodeGraphKey {
            batch: 1,
            ..base_key()
        });
        let large = estimated_exec_bytes(&DecodeGraphKey {
            batch: 32,
            ..base_key()
        });
        assert!(large > small);
    }

    /// Real-device gate for the pointer-retarget path. Captures `out = a + b`
    /// for one buffer triple, then asks for the same topology with a
    /// different triple: the executable must be patched in place (capture
    /// closure not re-run, no instantiate) and replay must produce the NEW
    /// triple's sum. A request that differs in capture flags must capture a
    /// separate graph instead of reusing this one.
    #[test]
    fn gpu_pointer_retarget_replays_new_buffers_without_instantiate() {
        use grim_tensor::{CoreTensorOps, DType, Shape};
        use std::sync::atomic::{AtomicBool, Ordering};
        if !crate::device::util::gpu_test_enabled() {
            return;
        }
        let _lock = crate::device::util::gpu_test_lock();
        let Ok(dev) = RocmDevice::try_new(0) else {
            return;
        };
        let shape = Shape::new(vec![8usize]);
        let alloc = |vals: &[f32]| {
            dev.from_cpu(vals, &shape, DType::F32)
                .expect("device upload")
        };
        let a1 = alloc(&[1.0; 8]);
        let b1 = alloc(&[2.0; 8]);
        let o1 = alloc(&[0.0; 8]);
        let a2 = alloc(&[3.0; 8]);
        let b2 = alloc(&[4.0; 8]);
        let o2 = alloc(&[0.0; 8]);
        dev.synchronize();

        fn plain(s: &dyn grim_tensor::BackendStorage) -> &crate::RocmStorage {
            s.as_any()
                .downcast_ref::<crate::RocmStorage>()
                .expect("rocm storage")
        }
        fn key(
            a: &crate::RocmStorage,
            b: &crate::RocmStorage,
            out: &crate::RocmStorage,
        ) -> DecodeGraphKey {
            DecodeGraphKey {
                batch: 8,
                seq_len: 1,
                kv_seq_len: 1,
                head_dim: 8,
                num_heads: 1,
                num_kv_heads: 1,
                fused_dequant: false,
                a_ptr: a.device_ptr_u64().expect("a ptr") as usize,
                b_ptr: b.device_ptr_u64().expect("b ptr") as usize,
                out_ptr: out.device_ptr_u64().expect("out ptr") as usize,
            }
        }
        #[allow(clippy::too_many_arguments)]
        fn run(
            mgr: &GraphCaptureManager,
            dev: &RocmDevice,
            key: DecodeGraphKey,
            flags: CaptureFlags,
            a: &crate::RocmStorage,
            b: &crate::RocmStorage,
            out: &crate::RocmStorage,
            ran: &AtomicBool,
        ) -> Result<Arc<DecodeGraph>> {
            mgr.get_or_capture_with_flags(key, flags, |stream| {
                ran.store(true, Ordering::SeqCst);
                dev.set_capture_gate(true, Some(stream));
                let r = dev.add_into(a, b, out);
                dev.set_capture_gate(false, None);
                r.map(|_| ())
            })
        }

        let k1 = key(plain(a1.as_ref()), plain(b1.as_ref()), plain(o1.as_ref()));
        let k2 = key(plain(a2.as_ref()), plain(b2.as_ref()), plain(o2.as_ref()));
        let mgr = GraphCaptureManager::with_limits(8, DEFAULT_GRAPH_BYTES);

        let ran1 = AtomicBool::new(false);
        run(
            &mgr,
            &dev,
            k1,
            CaptureFlags::NONE,
            plain(a1.as_ref()),
            plain(b1.as_ref()),
            plain(o1.as_ref()),
            &ran1,
        )
        .expect("first capture");
        assert!(ran1.load(Ordering::SeqCst));
        mgr.replay(k1).expect("replay first graph");
        dev.synchronize();
        assert_eq!(mgr.graph_cache_stats().instantiations, 1);
        assert_eq!(mgr.graph_cache_stats().pointer_updates, 0);

        // Same topology and flags, different buffers: patch, do not recapture.
        let ran2 = AtomicBool::new(false);
        run(
            &mgr,
            &dev,
            k2,
            CaptureFlags::NONE,
            plain(a2.as_ref()),
            plain(b2.as_ref()),
            plain(o2.as_ref()),
            &ran2,
        )
        .expect("pointer retarget");
        assert!(
            !ran2.load(Ordering::SeqCst),
            "pointer-only change must not re-run the capture closure"
        );
        let stats = mgr.graph_cache_stats();
        assert_eq!(stats.instantiations, 1, "no instantiate on retarget");
        assert_eq!(stats.pointer_updates, 1);

        mgr.replay(k2).expect("replay retargeted graph");
        dev.synchronize();
        let got = o2.to_cpu_vec_f32().expect("read back");
        for (i, v) in got.iter().enumerate() {
            assert!((v - 7.0).abs() < 1e-5, "slot {i}: {v} != 7.0 (a2+b2)");
        }

        // Different capture flags under the same shape: a separate graph.
        let ran3 = AtomicBool::new(false);
        let lora = CaptureFlags {
            lora: true,
            mtp: false,
        };
        run(
            &mgr,
            &dev,
            k2,
            lora,
            plain(a2.as_ref()),
            plain(b2.as_ref()),
            plain(o2.as_ref()),
            &ran3,
        )
        .expect("flag-partitioned capture");
        assert!(
            ran3.load(Ordering::SeqCst),
            "a flag change must capture, not reuse"
        );
        assert_eq!(mgr.graph_cache_stats().instantiations, 2);
    }
}
