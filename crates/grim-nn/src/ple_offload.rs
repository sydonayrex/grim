//! SSD-tiered PLE n-gram embedding table (`OffloadedPleTable`).
//!
//! Reads individual rows from a file-backed GGUF tensor (such as the 28 GB
//! `per_layer_token_embd.weight` Q4_0 table) on demand via
//! `SplitGgufProvider::get_range` with a bounded DRAM row cache (~2.6 MB at
//! 4096 rows x 160 f32), preventing host OOM on 62 GB workstations.

use std::sync::{Arc, Mutex};

use grim_backend_cpu::CpuDevice;
use grim_format::tprov::SplitGgufProvider;
use grim_tensor::MemoryOps;
use grim_tensor::dtype::{DType, QuantProvenance};
use grim_tensor::error::{Error, Result};
use grim_tensor::provider::TensorProvider;
use grim_tensor::{Device, Shape, Tensor};

const DEFAULT_ROW_CACHE_MB: usize = 64;
const ROW_CACHE_WAYS: usize = 8;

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
}

/// On-demand SSD-backed PLE embedding table with an 8-way set-associative packed DRAM row cache.
pub struct OffloadedPleTable {
    provider: SplitGgufProvider,
    tensor_name: String,
    num_rows: usize,
    ngram_dim: usize,
    row_bytes: usize,
    dtype: DType,
    provenance: QuantProvenance,
    cache: Mutex<PleRowCache>,
}

impl OffloadedPleTable {
    /// Opens the GGUF metadata for `tensor_name` without loading tensor data into RAM.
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
        Ok(Self {
            provider,
            tensor_name: tensor_name.to_string(),
            num_rows,
            ngram_dim: cols,
            row_bytes,
            dtype: meta.dtype,
            provenance: meta.provenance,
            cache: Mutex::new(PleRowCache::new(cap_rows, row_bytes)),
        })
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn ngram_dim(&self) -> usize {
        self.ngram_dim
    }

    fn decode_row_bytes(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let dev = CpuDevice::new();
        let shape = Shape::new(vec![1, self.ngram_dim]);
        let storage = dev.from_cpu_bytes(bytes, &shape, self.dtype.clone())?;
        let t = Tensor::new(
            Arc::from(storage),
            shape,
            self.dtype.clone(),
            self.provenance.clone(),
            Device::Cpu,
        );
        t.to_vec_f32()
    }

    /// Reads and dequantizes a single row `[ngram_dim]` as `f32`, serving from the
    /// 8-way set-associative packed DRAM cache on hit or `SplitGgufProvider::get_range` on miss.
    pub fn get_row_f32(&self, row: usize) -> Result<Vec<f32>> {
        if row >= self.num_rows {
            return Ok(vec![0.0f32; self.ngram_dim]);
        }
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit_bytes) = cache.get(row) {
                let raw_copy = hit_bytes.to_vec();
                drop(cache);
                return self.decode_row_bytes(&raw_copy);
            }
        }
        let offset = (row as u64).saturating_mul(self.row_bytes as u64);
        let bytes = self
            .provider
            .get_range(&self.tensor_name, offset, self.row_bytes as u64)?;
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.insert(row, &bytes);
        }
        self.decode_row_bytes(&bytes)
    }

    /// Batch-fetch multiple rows with offset-sorted miss deduplication (eliminates
    /// redundant SSD reads during prefill and multi-head decode).
    pub fn get_rows_f32_batch(&self, rows: &[usize]) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![Vec::new(); rows.len()];
        let mut misses: Vec<(usize, usize)> = Vec::new();
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &r) in rows.iter().enumerate() {
                if r >= self.num_rows {
                    out[i] = vec![0.0f32; self.ngram_dim];
                } else if let Some(hit) = cache.get(r) {
                    let copy = hit.to_vec();
                    out[i] = self.decode_row_bytes(&copy)?;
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
            let offset = (r as u64).saturating_mul(self.row_bytes as u64);
            let bytes = self
                .provider
                .get_range(&self.tensor_name, offset, self.row_bytes as u64)?;
            fetched.push((r, bytes));
        }
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            for (r, bytes) in &fetched {
                cache.insert(*r, bytes);
            }
        }
        for &(r, orig_i) in &misses {
            if let Ok(pos) = fetched.binary_search_by_key(&r, |&(fr, _)| fr) {
                out[orig_i] = self.decode_row_bytes(&fetched[pos].1)?;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
