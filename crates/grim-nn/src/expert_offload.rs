//! Expert weights kept as byte ranges in the mmap'd GGUF shards (SSD-backed,
//! OS-evictable) and staged to the compute device only for the experts the
//! router selects. Prevents materializing the full expert bank in RAM or VRAM.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use grim_backend_cpu::CpuDevice;
use grim_core::memory_certificate::ExpertByteModel;
use grim_format::tprov::SplitGgufProvider;
use grim_tensor::dtype::{DType, Device, QuantProvenance};
use grim_tensor::error::{Error, Result};
use grim_tensor::provider::TensorProvider;
use grim_tensor::shape::Shape;
use grim_tensor::{MemoryOps, Tensor};

use crate::Linear;

#[derive(Clone)]
struct BankSpec {
    name: String,
    shape: [usize; 2],
    stride: usize,
    dtype: DType,
    provenance: QuantProvenance,
}

/// Lazy per-expert source: stores only metadata + a re-opened provider handle,
/// so expert bytes live in the mmap (page cache) and are fetched per activation.
pub struct ExpertOffloadBanks {
    provider: SplitGgufProvider,
    gate: BankSpec,
    up: BankSpec,
    down: BankSpec,
    num_experts: usize,
    cache: Mutex<HashMap<usize, (Linear, Linear, Linear)>>,
    /// Statically pinned hot experts (never evicted by dynamic residency policy).
    pinned: Mutex<HashSet<usize>>,
    /// Use-capped / ClassLRU residency state (freq, last_seq, global_seq).
    use_stats: Mutex<ExpertUsageStats>,
    /// M2 Exclusive host-RAM arena: stores packed raw `(gate, up, down)` bytes for experts
    /// evicted from VRAM so they never hit SSD again and are never duplicated in VRAM + RAM.
    ram_arena: Mutex<HashMap<usize, (Vec<u8>, Vec<u8>, Vec<u8>)>>,
}

/// Static per-layer expert frequency profile (Basalt `.prof` or JSON sidecar)
/// for zero-cold-start hot-expert VRAM pinning.
#[derive(Debug, Clone, Default)]
pub struct ExpertFrequencyProfile {
    /// `layers[layer_idx]` lists expert IDs sorted hottest-first.
    pub layers: Vec<Vec<usize>>,
}

impl ExpertFrequencyProfile {
    /// Parse a `.prof` or JSON expert frequency profile from disk.
    ///
    /// Supports:
    /// - JSON: `{"layers": [[id0, id1, ...], ...]}`
    /// - Plain text `.prof`: one line per layer (`layer_idx: id0 id1 ...` or `id0,id1,...`)
    pub fn load_from_path(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Backend(format!("expert profile {}: {e}", path.display())))?;
        Self::parse(&text)
    }
    pub fn parse(text: &str) -> Result<Self> {
        let trimmed = text.trim();
        if trimmed.starts_with('{') {
            // Zero-dependency parser for `{"layers": [[id0, id1, ...], ...]}`.
            let key_pos = trimmed
                .find("\"layers\"")
                .ok_or_else(|| Error::Backend("expert profile JSON missing 'layers' key".into()))?;
            let rest = &trimmed[key_pos + "\"layers\"".len()..];
            let start = rest
                .find('[')
                .ok_or_else(|| Error::Backend("expert profile JSON missing '['".into()))?;
            let inner = &rest[start + 1..];
            let mut layers = Vec::new();
            let mut depth = 0usize;
            let mut buf = String::new();
            for ch in inner.chars() {
                match ch {
                    '[' => {
                        depth += 1;
                        if depth == 1 {
                            buf.clear();
                        }
                    }
                    ']' => {
                        if depth == 1 {
                            let ids: Vec<usize> = buf
                                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                                .filter(|s| !s.is_empty())
                                .filter_map(|s| s.parse::<usize>().ok())
                                .collect();
                            layers.push(ids);
                            depth = 0;
                        } else if depth == 0 {
                            break;
                        } else {
                            depth -= 1;
                        }
                    }
                    _ if depth >= 1 => buf.push(ch),
                    _ => {}
                }
            }
            return Ok(Self { layers });
        }

        let mut layers = Vec::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let payload = match line.split_once(':') {
                Some((_, rhs)) => rhs,
                None => line,
            };
            let ids: Vec<usize> = payload
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .filter_map(|s| s.parse::<usize>().ok())
                .collect();
            layers.push(ids);
        }
        Ok(Self { layers })
    }

    pub fn hot_experts_for_layer(&self, layer_idx: usize, max_pin: usize) -> &[usize] {
        match self.layers.get(layer_idx) {
            Some(v) => &v[..v.len().min(max_pin)],
            None => &[],
        }
    }
}

/// Use-capped / ClassLRU usage bookkeeping for the offloaded expert banks.
///
/// One access bumps a monotonic sequence, saturates the per-expert use count
/// at 15 (a 4-bit cap stored in a u16) and stamps recency. It is a plain data
/// type so the eviction policy and the public usage accessors can be tested
/// without a GGUF.
#[derive(Debug, Clone, Default)]
pub struct ExpertUsageStats {
    counts: Vec<u16>,
    last_used: Vec<u64>,
    seq: u64,
}

impl ExpertUsageStats {
    /// Empty stats over `n` experts.
    pub fn new(n: usize) -> Self {
        Self {
            counts: vec![0; n],
            last_used: vec![0; n],
            seq: 0,
        }
    }

    /// One access of `expert`: advance the sequence, cap-saturate the count,
    /// stamp recency. Out-of-range ids are ignored.
    pub fn record(&mut self, expert: usize) {
        self.seq = self.seq.wrapping_add(1);
        if let Some(c) = self.counts.get_mut(expert) {
            *c = c.saturating_add(1).min(15);
        }
        if let Some(t) = self.last_used.get_mut(expert) {
            *t = self.seq;
        }
    }

    /// Advance the eviction clock WITHOUT counting a use; returns the new time.
    pub fn tick(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    /// Per-expert use counts (saturated at 15).
    pub fn counts(&self) -> &[u16] {
        &self.counts
    }

    /// Per-expert last-use sequence stamps.
    pub fn last_used(&self) -> &[u64] {
        &self.last_used
    }

    /// Current sequence value.
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn count(&self, expert: usize) -> u16 {
        self.counts.get(expert).copied().unwrap_or(0)
    }

    pub fn last_used_seq(&self, expert: usize) -> u64 {
        self.last_used.get(expert).copied().unwrap_or(0)
    }

    pub fn len(&self) -> usize {
        self.counts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }

    /// `n` expert ids, hottest first: count desc, then most recent, then id.
    pub fn hottest(&self, n: usize) -> Vec<usize> {
        let mut ids: Vec<usize> = (0..self.counts.len()).collect();
        ids.sort_unstable_by(|&a, &b| {
            self.counts[b]
                .cmp(&self.counts[a])
                .then_with(|| self.last_used[b].cmp(&self.last_used[a]))
                .then_with(|| a.cmp(&b))
        });
        ids.truncate(n);
        ids
    }
}

impl ExpertOffloadBanks {
    pub fn open(
        path: &str,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        num_experts: usize,
    ) -> Result<Self> {
        let provider = SplitGgufProvider::open(path)?;
        let mut props = Vec::with_capacity(3);
        for name in [gate_name, up_name, down_name] {
            let meta = provider.meta(name)?;
            if meta.shape.len() != 3 || meta.shape[0] != num_experts {
                return Err(Error::Shape(format!(
                    "expert bank '{name}': expected [num_experts, out, in], got {:?}",
                    meta.shape
                )));
            }
            let out = meta.shape[1];
            let in_ = meta.shape[2];
            let elems = num_experts * out * in_;
            let total = meta.dtype.expected_bytes(elems);
            if total % num_experts != 0 {
                return Err(Error::Backend(format!(
                    "expert bank '{name}': {total} bytes not divisible by {num_experts}"
                )));
            }
            props.push(BankSpec {
                name: name.to_string(),
                shape: [out, in_],
                stride: total / num_experts,
                dtype: meta.dtype,
                provenance: meta.provenance,
            });
        }
        Ok(Self {
            provider,
            gate: props[0].clone(),
            up: props[1].clone(),
            down: props[2].clone(),
            num_experts,
            cache: Mutex::new(HashMap::new()),
            pinned: Mutex::new(HashSet::new()),
            use_stats: Mutex::new(ExpertUsageStats::new(num_experts)),
            ram_arena: Mutex::new(HashMap::new()),
        })
    }

    /// Number of experts in this bank.
    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    /// Bytes of one expert across the three banks (gate + up + down) in storage format.
    pub fn per_expert_bytes(&self) -> u64 {
        let (g, u, d) = self.bank_expert_bytes();
        g + u + d
    }

    /// Per-bank bytes of one expert `(gate, up, down)` - the size-class key.
    pub fn bank_expert_bytes(&self) -> (u64, u64, u64) {
        (
            self.gate.stride as u64,
            self.up.stride as u64,
            self.down.stride as u64,
        )
    }

    /// Fill `layer` of a shared byte model with this bank's per-expert bytes.
    pub fn fill_byte_model(&self, model: &mut ExpertByteModel, layer: usize) {
        model.set_expert_bytes(layer, self.per_expert_bytes());
    }

    /// Snapshot of the per-expert use counts (no lock held by the caller).
    pub fn usage_counts(&self) -> Vec<u16> {
        self.use_stats
            .lock()
            .map(|s| s.counts().to_vec())
            .unwrap_or_default()
    }

    /// Snapshot of the per-expert last-use sequence stamps.
    pub fn last_used_seq(&self) -> Vec<u64> {
        self.use_stats
            .lock()
            .map(|s| s.last_used().to_vec())
            .unwrap_or_default()
    }

    /// Current access sequence value.
    pub fn access_seq(&self) -> u64 {
        self.use_stats.lock().map(|s| s.seq()).unwrap_or(0)
    }

    /// `n` expert ids, hottest first (count desc, recency, id).
    pub fn hottest_experts(&self, n: usize) -> Vec<usize> {
        self.use_stats
            .lock()
            .map(|s| s.hottest(n))
            .unwrap_or_default()
    }

    /// Statically pinned expert ids, ascending.
    pub fn pinned_experts(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self
            .pinned
            .lock()
            .map(|p| p.iter().copied().collect())
            .unwrap_or_default();
        v.sort_unstable();
        v
    }

    /// Pre-pin `hot_ids` into VRAM on `target` at model load (never evicted).
    pub fn prepin_hot_experts(&self, hot_ids: &[usize], target: &Device) -> Result<usize> {
        let mut pinned_count = 0usize;
        for &idx in hot_ids {
            let triple = (
                self.staged_bank_tensor(&self.gate, idx)?,
                self.staged_bank_tensor(&self.up, idx)?,
                self.staged_bank_tensor(&self.down, idx)?,
            );
            let lins = (
                Linear::from_tensor(triple.0, None).staged_to(target)?,
                Linear::from_tensor(triple.1, None).staged_to(target)?,
                Linear::from_tensor(triple.2, None).staged_to(target)?,
            );
            self.cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(idx, lins);
            self.pinned
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(idx);
            pinned_count += 1;
        }
        Ok(pinned_count)
    }

    /// Returns `true` if expert `idx` is currently cached on `target` (e.g., VRAM-resident).
    pub fn is_resident_on(&self, idx: usize, target: &Device) -> bool {
        self.cache
            .lock()
            .ok()
            .and_then(|c| c.get(&idx).map(|h| h.0.weight.device() == target))
            .unwrap_or(false)
    }

    /// Stage expert `idx` directly on `Device::Cpu` for hybrid CPU/GPU co-execution
    /// (uses `grim-quant::packed_gemm` AVX2 SIMD without evicting VRAM hot experts).
    pub fn get_cpu(&self, idx: usize) -> Result<(Linear, Linear, Linear)> {
        let triple = (
            self.staged_bank_tensor(&self.gate, idx)?,
            self.staged_bank_tensor(&self.up, idx)?,
            self.staged_bank_tensor(&self.down, idx)?,
        );
        Ok((
            Linear::from_tensor(triple.0, None),
            Linear::from_tensor(triple.1, None),
            Linear::from_tensor(triple.2, None),
        ))
    }

    fn tensor_from_raw_bytes(&self, bank: &BankSpec, bytes: &[u8]) -> Result<Tensor> {
        let dev = CpuDevice::new();
        let storage = dev.from_cpu_bytes(
            bytes,
            &Shape::new(vec![bank.shape[0], bank.shape[1]]),
            bank.dtype.clone(),
        )?;
        Ok(Tensor::new(
            Arc::from(storage),
            Shape::new(vec![bank.shape[0], bank.shape[1]]),
            bank.dtype.clone(),
            bank.provenance.clone(),
            Device::Cpu,
        ))
    }

    fn staged_bank_tensor(&self, bank: &BankSpec, idx: usize) -> Result<Tensor> {
        let bytes = self
            .provider
            .get_range(&bank.name, (idx * bank.stride) as u64, bank.stride as u64)?;
        self.tensor_from_raw_bytes(bank, &bytes)
    }

    /// Fetch expert `idx`'s gate/up/down as staged device Linears.
    pub fn get(&self, idx: usize, target: &Device) -> Result<(Linear, Linear, Linear)> {
        let use_victim = std::env::var("GRIM_MOE_USE_VICTIM")
            .ok()
            .map(|v| {
                let v = v.trim();
                v == "1" || v.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false);
        if use_victim {
            if let Ok(mut st) = self.use_stats.lock() {
                st.record(idx);
            }
        }
        {
            let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.get(&idx) {
                if hit.0.weight.device() == target {
                    return Ok(hit.clone());
                }
            }
        }
        // M2 Exclusive VRAM + RAM Arena: check ram_arena first (popping it so it is never
        // duplicated in both VRAM and RAM); only read from SSD on a double-miss.
        let raw_triple = self
            .ram_arena
            .lock()
            .ok()
            .and_then(|mut arena| arena.remove(&idx));
        let triple = if let Some((gb, ub, db)) = raw_triple {
            (
                self.tensor_from_raw_bytes(&self.gate, &gb)?,
                self.tensor_from_raw_bytes(&self.up, &ub)?,
                self.tensor_from_raw_bytes(&self.down, &db)?,
            )
        } else {
            (
                self.staged_bank_tensor(&self.gate, idx)?,
                self.staged_bank_tensor(&self.up, idx)?,
                self.staged_bank_tensor(&self.down, idx)?,
            )
        };
        let lins = (
            Linear::from_tensor(triple.0, None).staged_to(target)?,
            Linear::from_tensor(triple.1, None).staged_to(target)?,
            Linear::from_tensor(triple.2, None).staged_to(target)?,
        );
        let pinned_guard = self.pinned.lock().unwrap_or_else(|e| e.into_inner());
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let dynamic_cap = std::env::var("GRIM_MOE_CACHE_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(4, 256);
        let evict_mode = std::env::var("GRIM_MOE_EVICT")
            .unwrap_or_else(|_| if use_victim { "use_cap".to_string() } else { "class_lru".to_string() });
        let dynamic_count = cache.keys().filter(|k| !pinned_guard.contains(k)).count();
        if dynamic_count >= dynamic_cap {
            if evict_mode.eq_ignore_ascii_case("class_lru") {
                // llama1-inspired ClassLRU (CRF) eviction: pick the single coldest victim
                // maximizing `age / 2^class`, avoiding full-cache flushes.
                if let Ok(mut st) = self.use_stats.lock() {
                    let now = st.tick();
                    let victim = cache
                        .keys()
                        .copied()
                        .filter(|k| !pinned_guard.contains(k))
                        .max_by(|&a, &b| {
                            let score = |id: usize| -> f64 {
                                let freq = st.count(id).min(7) as u32;
                                let age = now.saturating_sub(st.last_used_seq(id)) as f64;
                                age / (1u64 << freq) as f64
                            };
                            score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal)
                        });
                    if let Some(v) = victim {
                        cache.remove(&v);
                    }
                } else {
                    cache.retain(|k, _| pinned_guard.contains(k));
                }
            } else if use_victim {
                if let Ok(st) = self.use_stats.lock() {
                    let mut ids: Vec<usize> = cache
                        .keys()
                        .copied()
                        .filter(|k| !pinned_guard.contains(k))
                        .collect();
                    ids.sort_unstable_by(|a, b| {
                        st.count(*b)
                            .cmp(&st.count(*a))
                            .then_with(|| st.last_used_seq(*b).cmp(&st.last_used_seq(*a)))
                    });
                    let keep: HashSet<usize> = ids.into_iter().take(dynamic_cap.saturating_sub(1)).collect();
                    cache.retain(|k, _| pinned_guard.contains(k) || keep.contains(k));
                } else {
                    cache.retain(|k, _| pinned_guard.contains(k));
                }
            } else {
                cache.retain(|k, _| pinned_guard.contains(k));
            }
        }
        // Always update frequency & recency stats so ClassLRU tracks accesses even on hits.
        if let Ok(mut st) = self.use_stats.lock() {
            st.record(idx);
        }
        cache.insert(idx, lins.clone());
        Ok(lins)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_frequency_profile_parses_json_and_prof_formats() {
        let json = r#"{"layers": [[12, 3, 99, 4], [7, 1]]}"#;
        let p_json = ExpertFrequencyProfile::parse(json).unwrap();
        assert_eq!(p_json.hot_experts_for_layer(0, 3), &[12, 3, 99]);
        assert_eq!(p_json.hot_experts_for_layer(1, 5), &[7, 1]);
        assert_eq!(p_json.hot_experts_for_layer(2, 5), &[] as &[usize]);

        let prof = "# Qwen3.8-Flash-Next profile\n0: 12 3 99 4\n1: 7,1\n";
        let p_prof = ExpertFrequencyProfile::parse(prof).unwrap();
        assert_eq!(p_prof.hot_experts_for_layer(0, 3), &[12, 3, 99]);
        assert_eq!(p_prof.hot_experts_for_layer(1, 5), &[7, 1]);
    }

    /// T3.1: usage accessors are a pure, public snapshot - counts saturate at
    /// the u16 cap, `tick` advances recency without counting a use, and
    /// `hottest` orders by count, then recency, then id.
    #[test]
    fn usage_stats_snapshot_orders_hottest_first() {
        let mut st = ExpertUsageStats::new(4);
        assert_eq!(st.len(), 4);
        for _ in 0..20 {
            st.record(2);
        }
        st.record(0);
        st.record(3);
        st.record(0); // 0: two uses, most recent of the ties
        assert_eq!(st.counts(), &[2, 0, 15, 1]);
        assert_eq!(st.last_used()[0], 23, "every record advances the sequence");
        assert_eq!(st.seq(), 23);
        // tick stamps nothing; it only advances the eviction clock.
        let now = st.tick();
        assert_eq!(now, 24);
        assert_eq!(st.seq(), 24);
        assert_eq!(st.counts()[1], 0, "tick must not count a use");
        // Hottest: 2 (capped count), then 0 (count 2 > 3's 1), then 3.
        assert_eq!(st.hottest(3), vec![2, 0, 3]);
        assert_eq!(st.hottest(10).len(), 4, "never more than the experts");
        // Out-of-range records are ignored, not fatal.
        st.record(99);
        assert_eq!(st.counts(), &[2, 0, 15, 1]);
        assert!(ExpertUsageStats::default().is_empty());
        // Tie cases: equal count AND equal recency break by id; equal count
        // breaks by recency before id.
        assert_eq!(ExpertUsageStats::new(4).hottest(4), vec![0, 1, 2, 3]);
        let mut ties = ExpertUsageStats::new(4);
        ties.record(2);
        ties.record(1);
        assert_eq!(ties.hottest(2), vec![1, 2]);
    }
}
