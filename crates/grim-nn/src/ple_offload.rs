//! SSD-tiered PLE n-gram embedding table (`OffloadedPleTable`).
//!
//! Reads individual rows from a file-backed GGUF tensor (such as the 28 GB
//! `per_layer_token_embd.weight` Q4_0 table) on demand via
//! `SplitGgufProvider::get_range` with a bounded DRAM row cache (~2.6 MB at
//! 4096 rows x 160 f32), preventing host OOM on 62 GB workstations.
//!
//! # Environment
//!
//! - `GRIM_PLE_CACHE_MB` (default 64, clamped to 1..=512): DRAM budget for the
//!   packed row cache. The row capacity is that budget - further capped at
//!   1/16 of the probed host RAM - divided by the packed row size, clamped to
//!   64..=2_097_152 rows. Raise it when a token window re-reads more distinct
//!   n-gram rows than fit; lower it on memory-constrained hosts.
//!
//! # Prefetch
//!
//! [`OffloadedPleTable::prefetch_rows`] enqueues rows on a bounded background
//! worker ([`PlePrefetcher`]) so the demand path finds them in DRAM instead of
//! waiting on NVMe. Enqueue never blocks the caller: a full queue drops the
//! request and counts it (`dropped`), never stalls sampling or the forward.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use grim_backend_cpu::CpuDevice;
use grim_format::tprov::SplitGgufProvider;
use grim_tensor::MemoryOps;
use grim_tensor::dtype::{ArithType, DType, QuantProvenance, Storage};
use grim_tensor::error::{Error, Result};
use grim_tensor::provider::TensorProvider;
use grim_tensor::{Device, Shape, Tensor};

const DEFAULT_ROW_CACHE_MB: usize = 64;
const ROW_CACHE_WAYS: usize = 8;
/// Pending prefetch jobs kept ahead of the worker. Each job is one token
/// window's row list, so four is several tokens of lookahead; deeper only
/// grows memory without improving the hit rate.
const PREFETCH_QUEUE_DEPTH: usize = 4;

/// 8-way set-associative row cache (inspired by `basalt::ngram::RowCache`).
/// Stores raw packed bytes per row (`row_bytes`) with round-robin per-set replacement,
/// eliminating HashMap overhead and full-cache flushes while 2–4x increasing row capacity.
pub struct PleRowCache {
    num_sets: usize,
    row_bytes: usize,
    /// `num_sets * ROW_CACHE_WAYS` tags (`usize::MAX` = empty).
    tags: Vec<usize>,
    /// Round-robin next victim way per set (`0..ROW_CACHE_WAYS`).
    rr: Vec<u8>,
    /// Flat packed byte storage: `num_sets * ROW_CACHE_WAYS * row_bytes`.
    data: Vec<u8>,
    pub hits: u64,
    pub misses: u64,
}

impl PleRowCache {
    pub fn new(cap_rows: usize, row_bytes: usize) -> Self {
        let num_sets = (cap_rows / ROW_CACHE_WAYS).max(1).next_power_of_two();
        let slots = num_sets * ROW_CACHE_WAYS;
        Self {
            num_sets,
            row_bytes,
            tags: vec![usize::MAX; slots],
            rr: vec![0; num_sets],
            data: vec![0u8; slots.saturating_mul(row_bytes)],
            hits: 0,
            misses: 0,
        }
    }

    #[inline]
    fn set_index(&self, row: usize) -> usize {
        // Fibonacci / splitmix hash to spread sequential & hashed ngram IDs across sets.
        let mut x = (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        (x as usize) & (self.num_sets - 1)
    }

    pub fn get(&mut self, row: usize) -> Option<&[u8]> {
        let set = self.set_index(row);
        let base = set * ROW_CACHE_WAYS;
        for w in 0..ROW_CACHE_WAYS {
            if self.tags[base + w] == row {
                self.hits += 1;
                let off = (base + w) * self.row_bytes;
                return Some(&self.data[off..off + self.row_bytes]);
            }
        }
        self.misses += 1;
        None
    }

    /// Presence check that leaves the hit/miss counters untouched, for the
    /// prefetcher (a prefetch probe is not a demand access).
    pub fn contains(&self, row: usize) -> bool {
        let set = self.set_index(row);
        let base = set * ROW_CACHE_WAYS;
        self.tags[base..base + ROW_CACHE_WAYS].contains(&row)
    }

    pub fn insert(&mut self, row: usize, bytes: &[u8]) {
        if bytes.len() != self.row_bytes {
            return;
        }
        let set = self.set_index(row);
        let base = set * ROW_CACHE_WAYS;
        // Prefer an empty slot or existing tag before evicting.
        let mut victim = None;
        for w in 0..ROW_CACHE_WAYS {
            if self.tags[base + w] == row || self.tags[base + w] == usize::MAX {
                victim = Some(w);
                break;
            }
        }
        let w = victim.unwrap_or_else(|| {
            let v = self.rr[set] as usize;
            self.rr[set] = ((v + 1) % ROW_CACHE_WAYS) as u8;
            v
        });
        self.tags[base + w] = row;
        let off = (base + w) * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(bytes);
    }

    pub fn capacity_rows(&self) -> usize {
        self.num_sets * ROW_CACHE_WAYS
    }

    /// Allocated packed-byte storage. Constant for the cache's lifetime, so a
    /// test can assert the cache is bounded no matter how many rows it sees.
    pub fn bytes_len(&self) -> usize {
        self.data.len()
    }
}

/// Counters for the bounded PLE prefetcher.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlePrefetchStats {
    /// Jobs accepted into the queue.
    pub accepted: u64,
    /// Jobs dropped because the queue was full (or the worker was gone).
    pub dropped: u64,
    /// Jobs whose fetch returned an error (the error was counted, not retried).
    pub failed: u64,
    /// Jobs the worker finished (success or failure).
    pub completed: u64,
}

enum PrefetchJob {
    Rows(Vec<usize>),
    Stop,
}

/// Bounded background row prefetcher: `enqueue` is a `try_send`, so it never
/// blocks the caller; a full queue drops the job and counts it.
pub struct PlePrefetcher {
    tx: std::sync::mpsc::SyncSender<PrefetchJob>,
    accepted: AtomicU64,
    dropped: AtomicU64,
    failed: Arc<AtomicU64>,
    done: Arc<DoneSignal>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

struct DoneSignal {
    count: Mutex<u64>,
    cv: Condvar,
}

impl PlePrefetcher {
    /// Starts one worker thread. `fetch` runs on the worker for every accepted
    /// job; its errors are counted in [`PlePrefetchStats::failed`], never
    /// swallowed silently.
    pub fn spawn<F>(queue_depth: usize, fetch: F) -> Result<Self>
    where
        F: Fn(&[usize]) -> Result<()> + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PrefetchJob>(queue_depth.max(1));
        let failed = Arc::new(AtomicU64::new(0));
        let done = Arc::new(DoneSignal {
            count: Mutex::new(0),
            cv: Condvar::new(),
        });
        let worker = {
            let failed = failed.clone();
            let done = done.clone();
            std::thread::Builder::new()
                .name("grim-ple-prefetch".into())
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        match job {
                            PrefetchJob::Rows(rows) => {
                                if fetch(&rows).is_err() {
                                    failed.fetch_add(1, Ordering::Relaxed);
                                }
                                let mut c =
                                    done.count.lock().unwrap_or_else(|e| e.into_inner());
                                *c += 1;
                                done.cv.notify_all();
                            }
                            PrefetchJob::Stop => break,
                        }
                    }
                })
                .map_err(|e| Error::Backend(format!("PLE prefetch worker spawn failed: {e}")))?
        };
        Ok(Self {
            tx,
            accepted: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            failed,
            done,
            worker: Mutex::new(Some(worker)),
        })
    }

    /// Non-blocking enqueue. Returns false when the job was dropped.
    pub fn enqueue(&self, rows: &[usize]) -> bool {
        if rows.is_empty() {
            return true;
        }
        match self.tx.try_send(PrefetchJob::Rows(rows.to_vec())) {
            Ok(()) => {
                self.accepted.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(std::sync::mpsc::TrySendError::Full(_))
            | Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    pub fn stats(&self) -> PlePrefetchStats {
        PlePrefetchStats {
            accepted: self.accepted.load(Ordering::Relaxed),
            dropped: self.dropped.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            completed: *self.done.count.lock().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Waits until every job accepted so far has completed, or `timeout`
    /// elapses. Returns false on timeout. Used by shutdown and tests; the
    /// demand path never waits.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let target = self.accepted.load(Ordering::Acquire);
        let deadline = Instant::now() + timeout;
        let mut done = self.done.count.lock().unwrap_or_else(|e| e.into_inner());
        while *done < target {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, res) = self
                .done
                .cv
                .wait_timeout(done, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            done = guard;
            if res.timed_out() && *done < target {
                return false;
            }
        }
        true
    }
}

impl Drop for PlePrefetcher {
    fn drop(&mut self) {
        // Stop after the queued jobs. `send` blocks only while the queue is
        // full, and the worker drains it; if the worker is already gone the
        // send fails immediately instead of blocking.
        let _ = self.tx.send(PrefetchJob::Stop);
        let worker = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = worker {
            let _ = handle.join();
        }
    }
}

/// Backing state shared by the table and its prefetch worker: the file-backed
/// provider and the packed row cache it fills.
struct PleShared {
    provider: SplitGgufProvider,
    tensor_name: String,
    row_bytes: usize,
    cache: Mutex<PleRowCache>,
}

impl PleShared {
    /// Fetches `rows` that are not already cached. Rows are assumed sorted and
    /// deduplicated by the caller. Cache hits do no I/O; a failed read aborts
    /// the job and is counted by the worker.
    fn fetch_missing(&self, rows: &[usize]) -> Result<()> {
        for &r in rows {
            if self
                .cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(r)
            {
                continue;
            }
            let offset = (r as u64).saturating_mul(self.row_bytes as u64);
            let bytes =
                self.provider
                    .get_range(&self.tensor_name, offset, self.row_bytes as u64)?;
            self.cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(r, &bytes);
        }
        Ok(())
    }
}

/// Where a PLE row read was served from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRowSource {
    /// Served from the packed DRAM row cache.
    Cache,
    /// Read from the file-backed provider and inserted into the cache.
    Ssd,
    /// Row id past `num_rows`; zeros were written (matches the historical
    /// `get_row_f32` behavior for padding rows).
    OutOfRange,
}

/// Decodes one packed PLE row into `out[..dim]`, writing every element.
///
/// Native rows (F32/F16/BF16) convert straight from `bytes` with no heap
/// allocation, which is what lets a cached row be decoded in place. Quantized
/// rows route through the canonical CPU codec (`grim_quant` through
/// `CpuDevice`); that codec's API returns an owned `Vec`, so a quantized decode
/// still allocates inside the codec - the PLE layer itself never copies the
/// packed row.
fn decode_row_into(
    dtype: &DType,
    provenance: &QuantProvenance,
    dim: usize,
    bytes: &[u8],
    out: &mut [f32],
) -> Result<()> {
    if out.len() < dim {
        return Err(Error::Shape(format!(
            "decode_row_into: out len {} < dim {dim}",
            out.len()
        )));
    }
    let out = &mut out[..dim];
    if matches!(dtype.storage, Storage::Native) {
        match dtype.arith {
            ArithType::F32 => {
                if bytes.len() < dim * 4 {
                    return Err(Error::Backend(format!(
                        "decode_row_into: need {} bytes for {dim} f32, got {}",
                        dim * 4,
                        bytes.len()
                    )));
                }
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                return Ok(());
            }
            ArithType::BF16 => {
                if bytes.len() < dim * 2 {
                    return Err(Error::Backend(format!(
                        "decode_row_into: need {} bytes for {dim} bf16, got {}",
                        dim * 2,
                        bytes.len()
                    )));
                }
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *o = crate::varbuilder::bf16_to_f32(c);
                }
                return Ok(());
            }
            ArithType::F16 => {
                if bytes.len() < dim * 2 {
                    return Err(Error::Backend(format!(
                        "decode_row_into: need {} bytes for {dim} f16, got {}",
                        dim * 2,
                        bytes.len()
                    )));
                }
                for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                    *o = crate::varbuilder::f16_to_f32_le(c);
                }
                return Ok(());
            }
            _ => {}
        }
    }
    // Canonical codec path for quantized (and uncommon native) rows.
    let dev = CpuDevice::new();
    let shape = Shape::new(vec![1, dim]);
    let storage = dev.from_cpu_bytes(bytes, &shape, dtype.clone())?;
    let t = Tensor::new(
        Arc::from(storage),
        shape,
        dtype.clone(),
        provenance.clone(),
        Device::Cpu,
    );
    let decoded = t.to_vec_f32()?;
    if decoded.len() < dim {
        return Err(Error::Backend(format!(
            "decode_row_into: codec produced {} values, expected {dim}",
            decoded.len()
        )));
    }
    out.copy_from_slice(&decoded[..dim]);
    Ok(())
}

/// On-demand SSD-backed PLE embedding table with an 8-way set-associative packed DRAM row cache
/// and a bounded background prefetcher.
pub struct OffloadedPleTable {
    shared: Arc<PleShared>,
    num_rows: usize,
    ngram_dim: usize,
    dtype: DType,
    provenance: QuantProvenance,
    prefetch: PlePrefetcher,
}

impl OffloadedPleTable {
    /// Opens the GGUF metadata for `tensor_name` without loading tensor data into RAM,
    /// and starts the bounded prefetch worker.
    pub fn open(path: &str, tensor_name: &str, ngram_dim: usize) -> Result<Self> {
        let provider = SplitGgufProvider::open(path)?;
        let meta = provider.meta(tensor_name)?;
        if meta.shape.len() != 2 {
            return Err(Error::Shape(format!(
                "OffloadedPleTable '{tensor_name}': expected 2D shape, got {:?}",
                meta.shape
            )));
        }
        let (num_rows, cols) = if meta.shape[1] == ngram_dim {
            (meta.shape[0], meta.shape[1])
        } else if meta.shape[0] == ngram_dim {
            (meta.shape[1], meta.shape[0])
        } else {
            return Err(Error::Shape(format!(
                "OffloadedPleTable '{tensor_name}': shape {:?} does not match ngram_dim={ngram_dim}",
                meta.shape
            )));
        };
        let row_bytes = meta.dtype.expected_bytes(cols).max(1);
        let cache_mb = std::env::var("GRIM_PLE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_ROW_CACHE_MB)
            .clamp(1, 512);
        let budget = grim_core::memory_certificate::probe_host_ram_budget();
        let max_bytes = ((cache_mb as u64) << 20).min(budget.available_bytes / 16);
        let cap_rows = ((max_bytes / row_bytes as u64) as usize).clamp(64, 2_097_152);
        let shared = Arc::new(PleShared {
            provider,
            tensor_name: tensor_name.to_string(),
            row_bytes,
            cache: Mutex::new(PleRowCache::new(cap_rows, row_bytes)),
        });
        let prefetch = {
            let shared = shared.clone();
            PlePrefetcher::spawn(PREFETCH_QUEUE_DEPTH, move |rows| shared.fetch_missing(rows))?
        };
        Ok(Self {
            shared,
            num_rows,
            ngram_dim: cols,
            dtype: meta.dtype,
            provenance: meta.provenance,
            prefetch,
        })
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn ngram_dim(&self) -> usize {
        self.ngram_dim
    }

    pub fn row_bytes(&self) -> usize {
        self.shared.row_bytes
    }

    /// Enqueues `rows` on the bounded prefetch worker. Never blocks: when the
    /// queue is full the request is dropped and counted in
    /// [`Self::prefetch_stats`]. Out-of-range rows are skipped. Returns true
    /// when the job was accepted.
    pub fn prefetch_rows(&self, rows: &[usize]) -> bool {
        let mut window: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|&r| r < self.num_rows)
            .collect();
        window.sort_unstable();
        window.dedup();
        self.prefetch.enqueue(&window)
    }

    pub fn prefetch_stats(&self) -> PlePrefetchStats {
        self.prefetch.stats()
    }

    /// Waits for accepted prefetch jobs to finish (shutdown/tests only).
    pub fn wait_prefetch_idle(&self, timeout: Duration) -> bool {
        self.prefetch.wait_idle(timeout)
    }

    /// Reads one row into `out` (`out.len() >= ngram_dim`), decoding a cache hit
    /// in place from the borrowed packed bytes: no packed-row copy and, for
    /// native rows, no heap allocation.
    pub fn get_row_f32_into(&self, row: usize, out: &mut [f32]) -> Result<PleRowSource> {
        if out.len() < self.ngram_dim {
            return Err(Error::Shape(format!(
                "get_row_f32_into: out len {} < ngram_dim {}",
                out.len(),
                self.ngram_dim
            )));
        }
        let out = &mut out[..self.ngram_dim];
        if row >= self.num_rows {
            out.fill(0.0);
            return Ok(PleRowSource::OutOfRange);
        }
        {
            let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(row) {
                decode_row_into(&self.dtype, &self.provenance, self.ngram_dim, hit, out)?;
                return Ok(PleRowSource::Cache);
            }
        }
        let offset = (row as u64).saturating_mul(self.shared.row_bytes as u64);
        let bytes =
            self.shared
                .provider
                .get_range(&self.shared.tensor_name, offset, self.shared.row_bytes as u64)?;
        {
            let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.insert(row, &bytes);
        }
        decode_row_into(&self.dtype, &self.provenance, self.ngram_dim, &bytes, out)?;
        Ok(PleRowSource::Ssd)
    }

    /// Reads and dequantizes a single row `[ngram_dim]` as `f32`, serving from the
    /// 8-way set-associative packed DRAM cache on hit or `SplitGgufProvider::get_range` on miss.
    pub fn get_row_f32(&self, row: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.ngram_dim];
        self.get_row_f32_into(row, &mut out)?;
        Ok(out)
    }

    /// Batch-fetch multiple rows with offset-sorted miss deduplication (eliminates
    /// redundant SSD reads during prefill and multi-head decode).
    pub fn get_rows_f32_batch(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let mut out: Vec<Vec<f32>> = (0..rows.len()).map(|_| Vec::new()).collect();
        let mut misses: Vec<(usize, usize)> = Vec::new();
        {
            let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &r) in rows.iter().enumerate() {
                if r >= self.num_rows {
                    out[i] = vec![0.0f32; self.ngram_dim];
                } else if let Some(hit) = cache.get(r) {
                    out[i] = vec![0.0f32; self.ngram_dim];
                    decode_row_into(
                        &self.dtype,
                        &self.provenance,
                        self.ngram_dim,
                        hit,
                        &mut out[i],
                    )?;
                } else {
                    misses.push((r, i));
                }
            }
        }
        if misses.is_empty() {
            return Ok(out);
        }
        // Sort misses by row (file offset) and deduplicate identical row IDs.
        misses.sort_unstable_by_key(|&(r, _)| r);
        let mut fetched: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut last_row: Option<usize> = None;
        for &(r, _) in &misses {
            if last_row == Some(r) {
                continue;
            }
            last_row = Some(r);
            let offset = (r as u64).saturating_mul(self.shared.row_bytes as u64);
            let bytes =
                self.shared
                    .provider
                    .get_range(&self.shared.tensor_name, offset, self.shared.row_bytes as u64)?;
            fetched.push((r, bytes));
        }
        {
            let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (r, bytes) in &fetched {
                cache.insert(*r, bytes);
            }
        }
        for &(r, orig_i) in &misses {
            if let Ok(pos) = fetched.binary_search_by_key(&r, |&(fr, _)| fr) {
                out[orig_i] = vec![0.0f32; self.ngram_dim];
                decode_row_into(
                    &self.dtype,
                    &self.provenance,
                    self.ngram_dim,
                    &fetched[pos].1,
                    &mut out[orig_i],
                )?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    // ---- per-thread allocation counter -------------------------------------
    // Thread-local so the other lib tests running in parallel cannot perturb
    // a measurement; delegates every request to the system allocator.
    thread_local! {
        static ALLOCS: Cell<u64> = const { Cell::new(0) };
        static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
    }

    struct CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|c| c.set(c.get() + layout.size() as u64));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|c| c.set(c.get() + new_size as u64));
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAlloc = CountingAlloc;

    fn measure_allocations<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
        let before = ALLOCS.with(Cell::get);
        let before_bytes = ALLOC_BYTES.with(Cell::get);
        let r = f();
        (
            r,
            ALLOCS.with(Cell::get) - before,
            ALLOC_BYTES.with(Cell::get) - before_bytes,
        )
    }

    fn provenance() -> QuantProvenance {
        QuantProvenance::GrimNative
    }

    #[test]
    fn ple_row_cache_8way_hit_miss_and_eviction() {
        let mut cache = PleRowCache::new(16, 4);
        assert_eq!(cache.capacity_rows(), 16);
        assert!(cache.get(42).is_none());
        assert_eq!(cache.misses, 1);

        cache.insert(42, &[1, 2, 3, 4]);
        assert_eq!(cache.get(42), Some(&[1, 2, 3, 4][..]));
        assert_eq!(cache.hits, 1);

        // Insert 32 distinct rows into 16-slot cache: must evict via round-robin without panicking
        // and retain the most recently inserted rows.
        for r in 100..132 {
            let b = (r as u32).to_le_bytes();
            cache.insert(r, &b);
        }
        let mut retained = 0usize;
        for r in 100..132 {
            if let Some(got) = cache.get(r) {
                assert_eq!(got, &(r as u32).to_le_bytes()[..]);
                retained += 1;
            }
        }
        assert!(retained >= 8 && retained <= 16, "retained={retained}");
    }

    /// T2.3: scripted miss pattern with an exact expected hit rate, and the
    /// cache's byte footprint is fixed no matter how many rows flow through.
    #[test]
    fn ple_row_cache_scripted_pattern_hit_rate_and_bounded_memory() {
        let row_bytes = 8;
        let mut cache = PleRowCache::new(16, row_bytes);
        assert_eq!(cache.capacity_rows(), 16);
        let bounded = cache.bytes_len();
        assert_eq!(bounded, 16 * row_bytes);

        // Script: 24 distinct rows, each read twice back-to-back. The pair is
        // insert-then-read, so the script expects exactly one miss and one hit
        // per row regardless of hash placement: a cache that evicted between
        // the pair, mis-tagged, or lost a way would report fewer than 24 hits.
        for r in 0..24usize {
            let b = (r as u64).to_le_bytes();
            assert!(cache.get(r).is_none(), "first read of row {r} must miss");
            cache.insert(r, &b);
            assert_eq!(
                cache.get(r),
                Some(&b[..]),
                "second read of row {r} must hit"
            );
        }
        assert_eq!(cache.misses, 24);
        assert_eq!(cache.hits, 24);
        let hit_rate = cache.hits as f64 / (cache.hits + cache.misses) as f64;
        assert!((hit_rate - 0.5).abs() < 1e-12, "hit_rate={hit_rate}");

        // 24 rows went through a 16-row cache: storage never grew.
        assert_eq!(cache.bytes_len(), bounded);
    }

    /// T2.3/T2.4: enqueue is bounded and never blocks the caller; the worker
    /// drains every accepted job once it is allowed to proceed.
    #[test]
    fn ple_prefetch_enqueue_is_bounded_and_never_blocks_the_caller() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let fetched = Arc::new(AtomicU64::new(0));
        let pf = {
            let gate = gate.clone();
            let fetched = fetched.clone();
            PlePrefetcher::spawn(2, move |rows| {
                let (lock, cv) = &*gate;
                let mut go = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*go {
                    go = cv.wait(go).unwrap_or_else(|e| e.into_inner());
                }
                fetched.fetch_add(rows.len() as u64, Ordering::Relaxed);
                Ok(())
            })
            .expect("spawn prefetch worker")
        };

        // The worker blocks on the first job, so at most one running + two
        // queued are accepted; the rest are dropped, and this loop returns
        // (a blocking `send` would hang the test forever).
        let mut accepted = 0u64;
        for i in 0..10usize {
            if pf.enqueue(&[i]) {
                accepted += 1;
            }
        }
        assert!(
            (2..=3).contains(&accepted),
            "accepted={accepted} with queue depth 2 and one blocked worker"
        );
        let stats = pf.stats();
        assert_eq!(stats.accepted + stats.dropped, 10);
        assert_eq!(stats.dropped, 10 - accepted);

        // Release the gate; every accepted job completes.
        {
            let (lock, cv) = &*gate;
            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
            cv.notify_all();
        }
        assert!(pf.wait_idle(Duration::from_secs(30)), "worker did not drain");
        assert_eq!(pf.stats().completed, accepted);
        assert_eq!(fetched.load(Ordering::Relaxed), accepted);
    }

    /// T2.4: a scripted window pattern - first window misses (fetch), second
    /// window hits (no I/O) - through the real bounded worker.
    #[test]
    fn ple_prefetch_worker_populates_the_row_cache_for_the_next_window() {
        let cache = Arc::new(Mutex::new(PleRowCache::new(16, 4)));
        let fetched = Arc::new(Mutex::new(Vec::<usize>::new()));
        let pf = {
            let cache = cache.clone();
            let fetched = fetched.clone();
            PlePrefetcher::spawn(4, move |rows| {
                let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                let mut f = fetched.lock().unwrap_or_else(|e| e.into_inner());
                for &r in rows {
                    if !c.contains(r) {
                        f.push(r);
                        c.insert(r, &(r as u32).to_le_bytes());
                    }
                }
                Ok(())
            })
            .expect("spawn prefetch worker")
        };

        // Window 1: cold rows -> fetched once each.
        assert!(pf.enqueue(&[5, 6]));
        assert!(pf.wait_idle(Duration::from_secs(30)));
        {
            let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
            assert!(c.get(5).is_some(), "prefetched row 5 must be cached");
            assert!(c.get(6).is_some(), "prefetched row 6 must be cached");
        }

        // Window 2 repeats them: prefetch must do no new I/O.
        assert!(pf.enqueue(&[5, 6]));
        assert!(pf.wait_idle(Duration::from_secs(30)));
        assert_eq!(*fetched.lock().unwrap_or_else(|e| e.into_inner()), vec![5, 6]);
    }

    /// T2.4b: a cached row decodes into a caller buffer with zero heap
    /// allocations. Measured against the old copy-then-decode shape, which
    /// allocated once for the packed copy and again inside the codec.
    #[test]
    fn ple_cached_row_decodes_without_allocating() {
        let vals = [1.0f32, -2.5, 3.25, 0.5];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut cache = PleRowCache::new(16, raw.len());
        cache.insert(3, &raw);
        let dtype = DType::F32;
        let prov = provenance();
        let mut out = [0.0f32; 4];

        // Warm up the thread-local counters outside the measured region.
        {
            let hit = cache.get(3).expect("row present");
            decode_row_into(&dtype, &prov, 4, hit, &mut out).expect("decode");
        }

        let ((), allocs, alloc_bytes) = measure_allocations(|| {
            let hit = cache.get(3).expect("row present");
            decode_row_into(&dtype, &prov, 4, hit, &mut out).expect("decode");
        });
        assert_eq!(out, vals);
        assert_eq!(
            (allocs, alloc_bytes),
            (0, 0),
            "cache-hit decode must not allocate"
        );
    }

    /// T2.4c: in-place decode is value-identical to the canonical Vec path for
    /// a native row and for a Q4_0 row (grim_quant is the oracle).
    #[test]
    fn ple_decode_in_place_matches_the_vec_path() {
        let prov = provenance();

        let vals: Vec<f32> = (0..8).map(|i| i as f32 * 0.5 - 1.0).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = vec![0.0f32; 8];
        decode_row_into(&DType::F32, &prov, 8, &raw, &mut out).expect("f32 decode");
        assert_eq!(out, vals);

        // Q4_0: 18-byte block, f16 scale 0.5 (0x3800), nibble-packed halves.
        let dtype_q40 = DType {
            arith: ArithType::F32,
            storage: Storage::Block(grim_tensor::dtype::BlockDtype::Q4_0),
        };
        let mut raw = vec![0u8; 18];
        raw[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for j in 0..16u8 {
            raw[2 + j as usize] = (j & 0x0F) | ((15 - j) << 4);
        }
        let expected = grim_quant::dequant_q4_0(&raw, 32).expect("oracle decode");
        let mut out = vec![0.0f32; 32];
        decode_row_into(&dtype_q40, &prov, 32, &raw, &mut out).expect("q4_0 decode");
        assert_eq!(out, expected);

        // A too-short output buffer is a shape error, not silent truncation.
        let mut short = vec![0.0f32; 4];
        assert!(decode_row_into(&DType::F32, &prov, 8, &raw, &mut short).is_err());
    }
}
