//! CUDA graph capture and replay for the fused decode step (F10).
//! GraphCaptureManager captures a closure recorded stream into a DecodeGraph, caches it per-shape key, and replays.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use grim_tensor::error::{Error, Result};

use crate::device::handles::{cudaStreamCreateWithFlags, cudaStreamNonBlocking};
use crate::{
    CUstream, cudaGraphCreate, cudaGraphDestroy, cudaGraphExecDestroy, cudaGraphInstantiate,
    cudaGraphLaunch, cudaStreamBeginCapture, cudaStreamCreate, cudaStreamDestroy,
    cudaStreamEndCapture, cudaStreamSynchronize, cudaSuccess,
};

/// `cudaStreamCaptureModeThreadLocal`: unsafe host calls made by other threads
/// do not invalidate this thread's capture. Work enqueued to the capturing
/// stream is still recorded no matter which thread submits it.
const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

/// Key for the cached graph: every captured kernel sequence is keyed by
/// the runtime shape of the decoder.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct DecodeGraphKey {
    pub batch: u32,
    pub seq_len: u32,
    pub kv_seq_len: u32,
    pub head_dim: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub fused_dequant: bool,
}

/// A captured CUDA graph plus its instantiated executable.
#[derive(Debug)]
pub struct DecodeGraph {
    graph: *mut c_void,
    exec: *mut c_void,
}

unsafe impl Send for DecodeGraph {}
unsafe impl Sync for DecodeGraph {}

impl DecodeGraph {
    pub fn exec_handle(&self) -> *mut c_void {
        self.exec
    }
    pub fn graph_handle(&self) -> *mut c_void {
        self.graph
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = cudaGraphExecDestroy(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = cudaGraphDestroy(self.graph);
            }
            self.graph = std::ptr::null_mut();
        }
    }
}

pub type CaptureFn = Box<dyn FnOnce(CUstream) -> Result<()> + Send>;

#[derive(Debug, Default)]
struct GraphCacheState {
    cache: HashMap<DecodeGraphKey, Arc<DecodeGraph>>,
    lru: Vec<DecodeGraphKey>,
}

/// One capture session opened by [`GraphCaptureManager::begin_named_capture`].
#[derive(Debug)]
struct CaptureSession {
    key: String,
    stream: CUstream,
}

// SAFETY: `CUstream` is an opaque handle to driver-owned state; the CUDA
// driver serializes work submitted to it from multiple threads.
unsafe impl Send for CaptureSession {}

/// Named capture session plus the graphs it produced, for the
/// `GraphCaptureOps` begin/end/replay API.
#[derive(Debug, Default)]
struct NamedGraphState {
    session: Option<CaptureSession>,
    graphs: HashMap<String, Arc<DecodeGraph>>,
}

/// Cache of captured CUDA graphs.
///
/// Two key spaces share this manager: shape-keyed decode graphs
/// ([`DecodeGraphKey`], captured through [`Self::get_or_capture`]) and
/// caller-named graphs captured by an explicit begin/end bracket
/// ([`Self::begin_named_capture`] / [`Self::end_named_capture`]).
#[derive(Debug)]
pub struct GraphCaptureManager {
    capture_stream: Mutex<Option<CUstream>>,
    state: Mutex<GraphCacheState>,
    named: Mutex<NamedGraphState>,
    pub max_entries: usize,
}

// SAFETY: every field is behind a `Mutex`; `CUstream` is an opaque handle to
// driver-owned state and the CUDA driver serializes work submitted to it.
unsafe impl Send for GraphCaptureManager {}
unsafe impl Sync for GraphCaptureManager {}

impl Default for GraphCaptureManager {
    fn default() -> Self {
        Self::new(64)
    }
}

impl GraphCaptureManager {
    pub fn new(max_entries: usize) -> Self {
        Self {
            capture_stream: Mutex::new(None),
            state: Mutex::new(GraphCacheState::default()),
            named: Mutex::new(NamedGraphState::default()),
            max_entries,
        }
    }

    fn ensure_capture_stream(&self) -> Result<CUstream> {
        if let Some(s) = *self.capture_stream.lock().map_err(|_| {
            Error::Backend("GraphCaptureManager: capture_stream mutex poisoned".into())
        })? {
            return Ok(s);
        }

        let mut stream: CUstream = std::ptr::null_mut();
        // Non-blocking: the capture stream must not implicitly synchronize with
        // the legacy default stream while capture is active.
        let status = unsafe { cudaStreamCreateWithFlags(&mut stream, cudaStreamNonBlocking) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "GraphCaptureManager: cudaStreamCreate failed ({status})"
            )));
        }

        let mut slot = self.capture_stream.lock().map_err(|_| {
            Error::Backend("GraphCaptureManager: capture_stream mutex poisoned".into())
        })?;
        *slot = Some(stream);
        Ok(stream)
    }

    pub fn get_or_capture<F>(&self, key: DecodeGraphKey, record_fn: F) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(CUstream) -> Result<()> + Send,
    {
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Backend("GraphCaptureManager: state mutex poisoned".into()))?;
            if let Some(hit) = state.cache.get(&key).cloned() {
                if let Some(pos) = state.lru.iter().position(|k| k == &key) {
                    let k = state.lru.remove(pos);
                    state.lru.push(k);
                }
                return Ok(hit);
            }
        }

        let stream = self.ensure_capture_stream()?;

        let status = unsafe { cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "GraphCaptureManager: cudaStreamBeginCapture failed ({status})"
            )));
        }

        let record_result = record_fn(stream);

        let mut raw_graph: *mut c_void = std::ptr::null_mut();
        let end_status = unsafe { cudaStreamEndCapture(stream, &mut raw_graph) };

        if let Err(e) = record_result {
            if !raw_graph.is_null() {
                unsafe {
                    let _ = cudaGraphDestroy(raw_graph);
                }
            }
            return Err(Error::Backend(format!(
                "GraphCaptureManager: record_fn failed during capture: {e}"
            )));
        }

        if end_status != cudaSuccess || raw_graph.is_null() {
            if !raw_graph.is_null() {
                unsafe {
                    let _ = cudaGraphDestroy(raw_graph);
                }
            }
            return Err(Error::Backend(format!(
                "GraphCaptureManager: cudaStreamEndCapture failed ({end_status})"
            )));
        }

        let mut raw_exec: *mut c_void = std::ptr::null_mut();
        let mut error_node: *mut c_void = std::ptr::null_mut();
        let inst_status = unsafe {
            cudaGraphInstantiate(
                &mut raw_exec,
                raw_graph,
                &mut error_node,
                std::ptr::null_mut(),
                0,
            )
        };

        if inst_status != cudaSuccess || raw_exec.is_null() {
            unsafe {
                let _ = cudaGraphDestroy(raw_graph);
            }
            return Err(Error::Backend(format!(
                "GraphCaptureManager: cudaGraphInstantiate failed ({inst_status})"
            )));
        }

        let graph = Arc::new(DecodeGraph {
            graph: raw_graph,
            exec: raw_exec,
        });

        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| Error::Backend("GraphCaptureManager: state mutex poisoned".into()))?;
            while state.cache.len() >= self.max_entries && !state.lru.is_empty() {
                let evict_key = state.lru.remove(0);
                state.cache.remove(&evict_key);
            }
            state.cache.insert(key, graph.clone());
            state.lru.push(key);
        }

        Ok(graph)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn replay(&self, key: &DecodeGraphKey, stream: CUstream) -> Result<()> {
        let graph = {
            let state = self
                .state
                .lock()
                .map_err(|_| Error::Backend("GraphCaptureManager: state mutex poisoned".into()))?;
            state.cache.get(key).cloned().ok_or_else(|| {
                Error::Backend(format!("GraphCaptureManager: key {key:?} not in cache"))
            })?
        };

        let status = unsafe { cudaGraphLaunch(graph.exec, stream) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "GraphCaptureManager: cudaGraphLaunch failed ({status})"
            )));
        }
        Ok(())
    }

    /// Begin capturing the work submitted to `stream` under `key`.
    ///
    /// `stream` must be the stream every kernel launch and captured copy of the
    /// device is issued on, otherwise that work is not recorded. Capture runs
    /// in thread-local mode so unsafe host calls from other threads do not
    /// invalidate this thread's capture.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn begin_named_capture(&self, key: &str, stream: CUstream) -> Result<()> {
        let mut named = self
            .named
            .lock()
            .map_err(|_| Error::Backend("GraphCaptureManager: named mutex poisoned".into()))?;
        if let Some(session) = &named.session {
            return Err(Error::Backend(format!(
                "begin_graph_capture: capture session for {:?} is already active",
                session.key
            )));
        }
        if stream.is_null() {
            return Err(Error::Backend(
                "begin_graph_capture: device stream is null".into(),
            ));
        }
        let status =
            unsafe { cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "begin_graph_capture: cudaStreamBeginCapture failed ({status})"
            )));
        }
        named.session = Some(CaptureSession {
            key: key.to_string(),
            stream,
        });
        Ok(())
    }

    /// End the capture opened under `key`, instantiate it, and store the
    /// executable graph under that key (replacing an older one).
    pub fn end_named_capture(&self, key: &str) -> Result<()> {
        let mut named = self
            .named
            .lock()
            .map_err(|_| Error::Backend("GraphCaptureManager: named mutex poisoned".into()))?;
        let session = match named.session.take() {
            Some(session) if session.key == key => session,
            Some(session) => {
                // Keep the session active so the caller can still end it with
                // the right key; the stream stays in capture mode until then.
                let active = session.key.clone();
                named.session = Some(session);
                return Err(Error::Backend(format!(
                    "end_graph_capture: active session is for {active:?}, not {key:?}"
                )));
            }
            None => {
                return Err(Error::Backend(
                    "end_graph_capture: no capture session is active".into(),
                ));
            }
        };

        let mut graph: *mut c_void = std::ptr::null_mut();
        let status = unsafe { cudaStreamEndCapture(session.stream, &mut graph) };
        if status != cudaSuccess || graph.is_null() {
            if !graph.is_null() {
                unsafe {
                    let _ = cudaGraphDestroy(graph);
                }
            }
            return Err(Error::Backend(format!(
                "end_graph_capture: cudaStreamEndCapture failed ({status})"
            )));
        }

        let mut exec: *mut c_void = std::ptr::null_mut();
        let status = unsafe {
            cudaGraphInstantiate(
                &mut exec,
                graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if status != cudaSuccess || exec.is_null() {
            unsafe {
                let _ = cudaGraphDestroy(graph);
            }
            return Err(Error::Backend(format!(
                "end_graph_capture: cudaGraphInstantiate failed ({status})"
            )));
        }

        named
            .graphs
            .insert(key.to_string(), Arc::new(DecodeGraph { graph, exec }));
        Ok(())
    }

    /// Launch the graph captured under `key` on `stream` and wait for it to
    /// finish. Returns `Ok(false)` when no graph is stored under the key.
    ///
    /// The wait mirrors `CudaHandle::synchronize`: replay returns no handle, so
    /// it blocks on the stream itself before reporting success.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn replay_named(&self, key: &str, stream: CUstream) -> Result<bool> {
        let graph = {
            let named = self
                .named
                .lock()
                .map_err(|_| Error::Backend("GraphCaptureManager: named mutex poisoned".into()))?;
            if named.session.is_some() {
                return Err(Error::Backend(
                    "replay_graph: a capture session is active".into(),
                ));
            }
            match named.graphs.get(key) {
                Some(graph) => graph.clone(),
                None => return Ok(false),
            }
        };

        let status = unsafe { cudaGraphLaunch(graph.exec, stream) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "replay_graph: cudaGraphLaunch failed ({status})"
            )));
        }
        let status = unsafe { cudaStreamSynchronize(stream) };
        if status != cudaSuccess {
            return Err(Error::Backend(format!(
                "replay_graph: cudaStreamSynchronize failed ({status})"
            )));
        }
        Ok(true)
    }

    /// Whether an instantiated graph is stored under `key`.
    pub fn has_named(&self, key: &str) -> bool {
        self.named
            .lock()
            .map(|named| named.graphs.contains_key(key))
            .unwrap_or(false)
    }
}

impl Drop for GraphCaptureManager {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.capture_stream.lock() {
            if let Some(s) = slot.take() {
                if !s.is_null() {
                    unsafe {
                        let _ = cudaStreamDestroy(s);
                    }
                }
            }
        }
    }
}

/// Fixed decode batch buckets for zero-overhead graph replay.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum DecodeBatchBucket {
    B1 = 1,
    B2 = 2,
    B4 = 4,
    B8 = 8,
    B16 = 16,
    B32 = 32,
}

impl DecodeBatchBucket {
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

    pub fn batch_size(self) -> usize {
        self as usize
    }

    pub fn all_buckets() -> &'static [DecodeBatchBucket] {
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

/// Bucket-specialized graph manager for fixed-size autoregressive decode execution on CUDA.
#[derive(Debug, Default)]
pub struct DecodeBucketGraphPool {
    buckets: HashMap<DecodeBatchBucket, Arc<DecodeGraph>>,
}

impl DecodeBucketGraphPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn contains_bucket(&self, bucket: DecodeBatchBucket) -> bool {
        self.buckets.contains_key(&bucket)
    }

    pub fn get_or_capture<F>(
        &mut self,
        bucket: DecodeBatchBucket,
        manager: &GraphCaptureManager,
        key_template: DecodeGraphKey,
        record_fn: F,
    ) -> Result<Arc<DecodeGraph>>
    where
        F: FnOnce(CUstream) -> Result<()> + Send,
    {
        if let Some(graph) = self.buckets.get(&bucket) {
            return Ok(graph.clone());
        }

        let mut bucket_key = key_template;
        bucket_key.batch = bucket.batch_size() as u32;

        let graph = manager.get_or_capture(bucket_key, record_fn)?;
        self.buckets.insert(bucket, graph.clone());
        Ok(graph)
    }

    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn launch(&self, bucket: DecodeBatchBucket, stream: CUstream) -> Result<()> {
        let graph = self.buckets.get(&bucket).ok_or_else(|| {
            Error::Backend(format!("No captured CUDA graph for bucket {:?}", bucket))
        })?;

        let res = unsafe { cudaGraphLaunch(graph.exec, stream) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaGraphLaunch failed on bucket {:?}: {}",
                bucket, res
            )));
        }
        Ok(())
    }
}

/// CUDA Graph executor for explicit graph creation and instantiation.
pub struct CudaGraphExecutor {
    graph: *mut c_void,
    exec: Option<*mut c_void>,
    stream: Option<CUstream>,
}

impl Default for CudaGraphExecutor {
    fn default() -> Self {
        Self::new().unwrap_or(Self {
            graph: std::ptr::null_mut(),
            exec: None,
            stream: None,
        })
    }
}

impl CudaGraphExecutor {
    pub fn new() -> Result<Self> {
        let mut graph: *mut c_void = std::ptr::null_mut();
        let res = unsafe { cudaGraphCreate(&mut graph, 0) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!("cudaGraphCreate failed: {}", res)));
        }

        Ok(Self {
            graph,
            exec: None,
            stream: None,
        })
    }

    pub fn instantiate(&mut self) -> Result<()> {
        let mut exec: *mut c_void = std::ptr::null_mut();
        let mut stream: CUstream = std::ptr::null_mut();
        let res = unsafe { cudaStreamCreate(&mut stream) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!("cudaStreamCreate failed: {}", res)));
        }

        let res = unsafe {
            cudaGraphInstantiate(
                &mut exec,
                self.graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if res != cudaSuccess {
            unsafe {
                let _ = cudaStreamDestroy(stream);
            }
            return Err(Error::Backend(format!(
                "cudaGraphInstantiate failed: {}",
                res
            )));
        }

        self.stream = Some(stream);
        self.exec = Some(exec);
        Ok(())
    }

    pub fn launch(&mut self) -> Result<()> {
        let (stream, exec) = match (self.stream, self.exec) {
            (Some(s), Some(e)) => (s, e),
            _ => return Err(Error::Backend("Graph not instantiated".into())),
        };

        let res = unsafe { cudaGraphLaunch(exec, stream) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!("cudaGraphLaunch failed: {}", res)));
        }
        let res = unsafe { cudaStreamSynchronize(stream) };
        if res != cudaSuccess {
            return Err(Error::Backend(format!(
                "cudaStreamSynchronize failed: {}",
                res
            )));
        }
        Ok(())
    }
}

impl Drop for CudaGraphExecutor {
    fn drop(&mut self) {
        if let Some(exec) = self.exec {
            unsafe {
                let _ = cudaGraphExecDestroy(exec);
            }
        }
        if let Some(stream) = self.stream {
            unsafe {
                let _ = cudaStreamDestroy(stream);
            }
        }
        if !self.graph.is_null() {
            unsafe {
                let _ = cudaGraphDestroy(self.graph);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cuda_decode_batch_bucket_mapping() {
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
    fn test_cuda_decode_bucket_graph_pool_init() {
        let pool = DecodeBucketGraphPool::new();
        assert!(!pool.contains_bucket(DecodeBatchBucket::B1));
        assert!(!pool.contains_bucket(DecodeBatchBucket::B8));
    }

    #[test]
    fn test_named_capture_misses_without_a_device() {
        let manager = GraphCaptureManager::new(4);
        assert!(!manager.has_named("missing"));
        // A miss returns before touching CUDA, so it is safe without a device.
        assert!(!manager.replay_named("missing", std::ptr::null_mut()).unwrap());
        assert!(manager.end_named_capture("missing").is_err());
    }
}
