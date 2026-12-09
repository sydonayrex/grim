//! Offline suffix-draft potential (Lane F, Task 10 step 1).
//!
//! Replays recorded greedy token streams through the prompt-lookup machinery
//! and reports, per decode step:
//! - the longest repeated suffix (match length) histogram,
//! - the projected E[tokens/step] for suffix windows k in {2,4,6,8},
//! - the same for MTP (1 + assumed acceptance) as a baseline.
//!
//! The go/no-go gate is: >= 20% of steps have match >= 4 AND the best suffix
//! projection beats the MTP-only projection.
//!
//! Token streams: any recorded greedy stream in the repo today
//! (`old/bonsai_ref_tokens.txt`, `plans/eval/corpus-*.txt.tokens.u32`); Lane A's
//! Task 1/2 streams can be passed the same way once they exist. Files ending in
//! `.u32` are read as little-endian u32; anything else as whitespace-separated
//! integers.
//!
//! Usage:
//!   cargo run -p grim-speculative --example suffix_potential -- \
//!       [FILE ...] [--max-tokens N] [--accept-p P] [--mtp-accept A] \
//!       [--capacity C] [--max-match M] [--no-drafter]

use grim_speculative::SuffixDrafter;
use std::collections::HashMap;

const KS: [usize; 4] = [2, 4, 6, 8];

struct Args {
    files: Vec<String>,
    max_tokens: usize,
    accept_p: f64,
    mtp_accept: f64,
    capacity: usize,
    max_match: usize,
    drafter: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            files: vec!["old/bonsai_ref_tokens.txt".to_string()],
            max_tokens: 200_000,
            accept_p: 0.7,
            mtp_accept: 0.7,
            capacity: 8192,
            max_match: 16,
            drafter: true,
        }
    }
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let mut files = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--max-tokens" => {
                a.max_tokens = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(a.max_tokens)
            }
            "--accept-p" => {
                a.accept_p = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.accept_p)
            }
            "--mtp-accept" => {
                a.mtp_accept = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(a.mtp_accept)
            }
            "--capacity" => {
                a.capacity = it.next().and_then(|v| v.parse().ok()).unwrap_or(a.capacity)
            }
            "--max-match" => {
                a.max_match = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(a.max_match)
            }
            "--no-drafter" => a.drafter = false,
            other => files.push(other.to_string()),
        }
    }
    if !files.is_empty() {
        a.files = files;
    }
    a
}

fn load_tokens(path: &str, max_tokens: usize) -> std::io::Result<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    let mut out = Vec::new();
    if path.ends_with(".u32") {
        for chunk in bytes.chunks_exact(4).take(max_tokens) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    } else {
        let text = String::from_utf8_lossy(&bytes);
        for tok in text.split_whitespace().take(max_tokens) {
            match tok.parse::<u32>() {
                Ok(t) => out.push(t),
                Err(_) => {
                    eprintln!("{path}: skipping non-numeric token {tok:?}");
                }
            }
        }
    }
    Ok(out)
}

fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
    // FNV-1a over the four tokens.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in [a, b, c, d] {
        for byte in t.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Exact longest repeated suffix ending at each position (non-overlapping,
/// capped by `max_match` and the ring capacity). Positions of 4-grams are kept
/// newest-first, capped, so a step costs O(candidates * max_match).
struct MatchIndex {
    tokens: Vec<u32>,
    capacity: usize,
    max_match: usize,
    index: HashMap<u64, Vec<usize>>,
}

const MAX_POS_PER_KEY: usize = 8;

impl MatchIndex {
    fn new(capacity: usize, max_match: usize) -> Self {
        Self {
            tokens: Vec::new(),
            capacity: capacity.max(4),
            max_match: max_match.max(4),
            index: HashMap::new(),
        }
    }

    fn base(&self) -> usize {
        self.tokens.len().saturating_sub(self.capacity)
    }

    fn get(&self, abs: usize) -> Option<u32> {
        let base = self.base();
        if abs < base || abs >= self.tokens.len() {
            return None;
        }
        Some(self.tokens[abs - base])
    }

    /// Push `tok`, return the longest repeated suffix length ending at it
    /// (0 when shorter than 4).
    fn push_and_match(&mut self, tok: u32) -> usize {
        let i = self.tokens.len();
        self.tokens.push(tok);
        if i < 3 {
            return 0;
        }
        let (a, b, c, d) = (
            self.get(i - 3).unwrap_or(0),
            self.get(i - 2).unwrap_or(0),
            self.get(i - 1).unwrap_or(0),
            tok,
        );
        let key = hash4(a, b, c, d);
        let mut best = 0usize;
        if let Some(cands) = self.index.get(&key) {
            for &e in cands.iter().rev() {
                // never overlap the tail: the candidate match must end before
                // the tail's own match starts
                let max_by_overlap = i - e;
                let mut m = 4usize;
                while m < self.max_match
                    && m < max_by_overlap
                    && e + 1 > m
                    && self.get(e + 1 - m) == self.get(i + 1 - m)
                {
                    m += 1;
                }
                best = best.max(m);
                if best >= self.max_match {
                    break;
                }
            }
        }
        let v = self.index.entry(key).or_default();
        if v.len() >= MAX_POS_PER_KEY {
            v.remove(0);
        }
        v.push(i);
        best
    }
}

fn chain_tokens(p: f64, k: usize) -> f64 {
    let mut acc = 1.0;
    let mut term = 1.0;
    for _ in 0..k {
        term *= p;
        acc += term;
    }
    acc
}

fn main() {
    let args = parse_args();
    println!(
        "suffix_potential: accept_p={:.2} mtp_accept={:.2} (ASSUMED - Lane A measurement pending) capacity={} max_match={}",
        args.accept_p, args.mtp_accept, args.capacity, args.max_match
    );

    let mut hist = [0u64; 6]; // 0-3, 4, 5, 6, 7, 8, 9+
    let mut steps = 0u64;
    let mut match_ge4 = 0u64;
    let mut proj = [0f64; KS.len()];
    let mut draft_hist = [0u64; 9]; // SuffixDrafter draft length 0..=8
    let mut draft_steps = 0u64;

    for file in &args.files {
        let tokens = match load_tokens(file, args.max_tokens) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("cannot read {file}: {e}");
                continue;
            }
        };
        let mut idx = MatchIndex::new(args.capacity, args.max_match);
        let mut drafter = if args.drafter {
            Some(SuffixDrafter::new(args.capacity))
        } else {
            None
        };
        let mut file_ge4 = 0u64;
        for &tok in &tokens {
            let m = idx.push_and_match(tok);
            steps += 1;
            let bucket = match m {
                0..=3 => 0,
                4 => 1,
                5 => 2,
                6 => 3,
                7 => 4,
                _ => 5, // 8+
            };
            hist[bucket] += 1;
            if m >= 4 {
                match_ge4 += 1;
                file_ge4 += 1;
            }
            for (ki, &k) in KS.iter().enumerate() {
                let drafted = k.min(m);
                proj[ki] += chain_tokens(args.accept_p, drafted);
            }
            if let Some(d) = drafter.as_mut() {
                d.append(&[tok]);
                let n = d.draft(3, 8).tokens.len();
                draft_hist[n.min(8)] += 1;
                draft_steps += 1;
            }
        }
        println!(
            "{file}: {} tokens, match>=4 {:.1}%",
            tokens.len(),
            if tokens.is_empty() {
                0.0
            } else {
                100.0 * file_ge4 as f64 / tokens.len() as f64
            }
        );
    }

    let n = steps.max(1) as f64;
    println!("\nmatch-length histogram (longest repeated suffix, non-overlapping):");
    for (label, c) in [
        ("0-3", hist[0]),
        ("4", hist[1]),
        ("5", hist[2]),
        ("6", hist[3]),
        ("7", hist[4]),
        ("8+", hist[5]),
    ] {
        println!("  {label:>5}: {:>10}  {:5.1}%", c, 100.0 * c as f64 / n);
    }
    println!(
        "  match>=4: {:.1}% of steps (gate: >= 20%)",
        100.0 * match_ge4 as f64 / n
    );

    if draft_steps > 0 {
        println!("\nSuffixDrafter draft-length histogram (min_match=3, max_len=8):");
        for (len, c) in draft_hist.iter().enumerate() {
            if *c > 0 {
                println!(
                    "  {len:>5}: {:>10}  {:5.1}%",
                    c,
                    100.0 * *c as f64 / draft_steps as f64
                );
            }
        }
    }

    let mtp = 1.0 + args.mtp_accept;
    println!("\nprojected E[tokens/step] (p={:.2} chain):", args.accept_p);
    let mut best = 0.0f64;
    for (ki, &k) in KS.iter().enumerate() {
        let e = proj[ki] / n;
        best = best.max(e);
        println!("  suffix k={k}: {e:.3}");
    }
    println!("  mtp       : {mtp:.3} (1 + assumed accept)");
    let go = (match_ge4 as f64 / n) >= 0.20 && best > mtp;
    println!(
        "\nVERDICT: {} (match>=4 {:.1}%, best suffix {:.3} vs mtp {:.3})",
        if go { "GO" } else { "STOP" },
        100.0 * match_ge4 as f64 / n,
        best,
        mtp
    );
}
