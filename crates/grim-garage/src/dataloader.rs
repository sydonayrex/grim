use grim_format::tokenizer::GgufTokenizer;
use grim_tensor::error::Result;
use grim_tensor::{Shape, Tensor};
use std::fs::File;
use std::io::{BufRead, BufReader};

/// Reads a `.jsonl` file where each line is `{"text": "..."}`, tokenizes each line, packs tokens into fixed-length sequences, and yields `(input_ids, labels)` tensor pairs.
/// Labels are input_ids shifted left by 1 position (next-token prediction).
pub struct JsonlBatchIterator {
    token_buffer: Vec<u32>,
    /// Separate streams for preference data: concatenating chosen then rejected tokens
    /// let a batch slice cut pairs in half and mixed the two sides.
    pref_chosen: Vec<u32>,
    pref_rejected: Vec<u32>,
    /// When shuffled, every source line is preloaded here and consumed by index.
    lines: Option<Vec<String>>,
    line_pos: usize,
    seq_len: usize,
    batch_size: usize,
    tokenizer: GgufTokenizer,
    reader: BufReader<File>,
    exhausted: bool,
    rank: usize,
    world_size: usize,
    line_index: usize,
}

impl JsonlBatchIterator {
    pub fn new(
        path: &str,
        tokenizer: GgufTokenizer,
        seq_len: usize,
        batch_size: usize,
    ) -> Result<Self> {
        Self::new_sharded(path, tokenizer, seq_len, batch_size, 0, 1)
    }

    /// Construct a deterministic data-parallel shard. Each rank consumes only
    /// source lines where `line_index % world_size == rank`.
    pub fn new_sharded(
        path: &str,
        tokenizer: GgufTokenizer,
        seq_len: usize,
        batch_size: usize,
        rank: usize,
        world_size: usize,
    ) -> Result<Self> {
        if world_size == 0 || rank >= world_size {
            return Err(grim_tensor::error::Error::Backend(format!(
                "invalid dataloader shard rank {rank}/{world_size}"
            )));
        }
        let file = File::open(path).map_err(|e| {
            grim_tensor::error::Error::Backend(format!(
                "failed to open dataloader path {path:?}: {e}"
            ))
        })?;
        Ok(Self {
            token_buffer: Vec::new(),
            pref_chosen: Vec::new(),
            pref_rejected: Vec::new(),
            lines: None,
            line_pos: 0,
            seq_len,
            batch_size,
            tokenizer,
            reader: BufReader::new(file),
            exhausted: false,
            rank,
            world_size,
            line_index: 0,
        })
    }

    /// Preload every remaining line and consume them in a seeded shuffled order.
    /// Deterministic for a given seed; the file is read once at construction.
    pub fn with_shuffled_lines(mut self, seed: u64) -> Result<Self> {
        let mut lines = Vec::new();
        let mut line = String::new();
        loop {
            line.clear();
            match self.reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => lines.push(line.clone()),
                Err(e) => return Err(grim_tensor::error::Error::Backend(e.to_string())),
            }
        }
        // xorshift64 Fisher-Yates: no extra dependency, deterministic per seed.
        let mut s = seed.max(1);
        for i in (1..lines.len()).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let j = (s as usize) % (i + 1);
            lines.swap(i, j);
        }
        self.lines = Some(lines);
        self.line_pos = 0;
        Ok(self)
    }

    /// Next source line, from the shuffled preload when enabled, else the reader.
    fn next_line(&mut self) -> Result<Option<String>> {
        if let Some(lines) = &self.lines {
            if self.line_pos < lines.len() {
                let line = lines[self.line_pos].clone();
                self.line_pos += 1;
                return Ok(Some(line));
            }
            return Ok(None);
        }
        let mut line = String::new();
        match self.reader.read_line(&mut line) {
            Ok(0) => Ok(None),
            Ok(_) => Ok(Some(line)),
            Err(e) => Err(grim_tensor::error::Error::Backend(e.to_string())),
        }
    }

    /// Returns the next batch as `(input_ids, labels)` tensors of shape
    /// `[batch_size, seq_len]`. Returns `Err` when the file is exhausted.
    pub fn next_batch(&mut self) -> Result<(Tensor, Tensor)> {
        let needed = self.batch_size * self.seq_len;
        while self.token_buffer.len() < needed && !self.exhausted {
            self.fill_buffer()?;
        }
        if self.token_buffer.is_empty() {
            return Err(grim_tensor::error::Error::Backend(
                "dataloader exhausted".into(),
            ));
        }
        let pad_id = self.tokenizer.pad_token_id();
        while self.token_buffer.len() < needed {
            self.token_buffer.push(pad_id);
        }
        let flat: Vec<u32> = self.token_buffer.drain(..needed).collect();
        let data_f32: Vec<f32> = flat.iter().map(|&x| x as f32).collect();
        let input_ids = grim_backend_cpu::cpu_tensor(
            data_f32,
            Shape::from_slice(&[self.batch_size, self.seq_len]),
        );
        let labels = Self::build_labels(&flat, self.batch_size, self.seq_len, pad_id);
        Ok((input_ids, labels))
    }

    /// Load the next preference optimization batch (chosen/rejected pairs).
    /// Returns `Ok(Some((chosen, rejected)))` when a batch is ready, `Ok(None)` when the file is exhausted, or.
    pub fn next_preference_batch(&mut self) -> Result<Option<(Tensor, Tensor)>> {
        let needed = self.batch_size * self.seq_len;
        while (self.pref_chosen.len() < needed || self.pref_rejected.len() < needed)
            && !self.exhausted
        {
            self.fill_preference_buffer()?;
        }

        if self.pref_chosen.is_empty() && self.pref_rejected.is_empty() {
            return Ok(None);
        }

        let pad_id = self.tokenizer.pad_token_id();
        while self.pref_chosen.len() < needed {
            self.pref_chosen.push(pad_id);
        }
        while self.pref_rejected.len() < needed {
            self.pref_rejected.push(pad_id);
        }

        let chosen_flat: Vec<u32> = self.pref_chosen.drain(..needed).collect();
        let rejected_flat: Vec<u32> = self.pref_rejected.drain(..needed).collect();

        let chosen_f32: Vec<f32> = chosen_flat.iter().map(|&x| x as f32).collect();
        let rejected_f32: Vec<f32> = rejected_flat.iter().map(|&x| x as f32).collect();

        let chosen_ids = grim_backend_cpu::cpu_tensor(
            chosen_f32,
            Shape::from_slice(&[self.batch_size, self.seq_len]),
        );
        let rejected_ids = grim_backend_cpu::cpu_tensor(
            rejected_f32,
            Shape::from_slice(&[self.batch_size, self.seq_len]),
        );

        // P2-14c: the `is_preferred` vector was computed but never consumed - every caller destructured
        // the return with `_` and discarded it, so drop it from the API entirely.
        Ok(Some((chosen_ids, rejected_ids)))
    }

    fn fill_preference_buffer(&mut self) -> Result<()> {
        // Load preference pairs from JSONL file
        // Format: {"prompt": "...", "chosen": "...", "rejected": "...", "preferred": true/false}
        let Some(line) = self.next_line()? else {
            self.exhausted = true;
            return Ok(());
        };
        let line_index = self.line_index;
        self.line_index += 1;
        if line_index % self.world_size != self.rank {
            return self.fill_preference_buffer();
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let v: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;

        // Load chosen and rejected texts
        let chosen_text = v["chosen"].as_str().unwrap_or("");
        let rejected_text = v["rejected"].as_str().unwrap_or("");

        let chosen_tokens = self.tokenizer.encode(chosen_text);
        let rejected_tokens = self.tokenizer.encode(rejected_text);

        self.pref_chosen.extend(chosen_tokens);
        self.pref_rejected.extend(rejected_tokens);
        Ok(())
    }

    fn fill_buffer(&mut self) -> Result<()> {
        loop {
            let Some(line) = self.next_line()? else {
                self.exhausted = true;
                break;
            };
            let line_index = self.line_index;
            self.line_index += 1;
            if line_index % self.world_size != self.rank {
                continue; // skip lines belonging to other ranks
            }
            let v: serde_json::Value = serde_json::from_str(line.trim())
                .map_err(|e| grim_tensor::error::Error::Backend(e.to_string()))?;
            let text = v["text"].as_str().unwrap_or("");
            let tokens = self.tokenizer.encode(text);
            self.token_buffer.extend(tokens);
            break;
        }
        Ok(())
    }

    fn build_labels(flat: &[u32], batch_size: usize, seq_len: usize, pad_token_id: u32) -> Tensor {
        let mut labels_flat = flat.to_vec();
        for row in 0..batch_size {
            let start = row * seq_len;
            for col in 0..(seq_len - 1) {
                labels_flat[start + col] = flat[start + col + 1];
            }
            labels_flat[start + seq_len - 1] = pad_token_id;
        }
        let data_f32: Vec<f32> = labels_flat.iter().map(|&x| x as f32).collect();
        grim_backend_cpu::cpu_tensor(data_f32, Shape::from_slice(&[batch_size, seq_len]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jsonl_batch_iterator_returns_correct_shapes() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("toy.jsonl");
        let mut f = std::fs::File::create(&path).unwrap();
        for _ in 0..10 {
            writeln!(f, r#"{{"text": "hello world"}}"#).unwrap();
        }
        let mut tokenizer = GgufTokenizer {
            tokens: vec!["hello".into(), "world".into()],
            ..GgufTokenizer::default()
        };
        tokenizer.token_to_id.insert("hello".into(), 1);
        tokenizer.token_to_id.insert("world".into(), 2);
        let mut loader = JsonlBatchIterator::new(path.to_str().unwrap(), tokenizer, 64, 2)
            .expect("datloader should construct");
        let (inputs, labels) = loader.next_batch().expect("first batch");
        assert_eq!(inputs.shape().dims(), &[2, 64]);
        assert_eq!(labels.shape().dims(), &[2, 64]);
    }

    #[test]
    fn sharded_iterator_rejects_invalid_rank() {
        let err = match JsonlBatchIterator::new_sharded(
            "/does/not/need/to/exist",
            GgufTokenizer::default(),
            8,
            1,
            2,
            2,
        ) {
            Ok(_) => panic!("rank equal to world size must be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("invalid dataloader shard rank"));
    }

    #[test]
    fn preference_batches_keep_chosen_and_rejected_streams_separate() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pref.jsonl");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            for _ in 0..4 {
                writeln!(f, r#"{{"chosen": "A A A", "rejected": "z z z"}}"#).unwrap();
            }
        }
        let mut tokenizer = GgufTokenizer {
            tokens: vec!["A".into(), "z".into()],
            ..GgufTokenizer::default()
        };
        tokenizer.token_to_id.insert("A".into(), 1);
        tokenizer.token_to_id.insert("z".into(), 2);
        let mut loader = JsonlBatchIterator::new(path.to_str().unwrap(), tokenizer, 8, 1).unwrap();
        let (chosen, rejected) = loader.next_preference_batch().unwrap().unwrap();
        let cv: Vec<u32> = chosen
            .storage()
            .to_cpu_vec_f32()
            .unwrap()
            .iter()
            .map(|&v| v as u32)
            .collect();
        let rv: Vec<u32> = rejected
            .storage()
            .to_cpu_vec_f32()
            .unwrap()
            .iter()
            .map(|&v| v as u32)
            .collect();
        assert!(cv.contains(&1), "chosen stream must contain chosen tokens");
        assert!(!cv.contains(&2), "chosen stream leaked rejected tokens");
        assert!(rv.contains(&2), "rejected stream must contain rejected tokens");
        assert!(!rv.contains(&1), "rejected stream leaked chosen tokens");
    }

    #[test]
    fn shuffled_lines_are_deterministic_per_seed() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shuffle.jsonl");
        {
            let mut f = std::fs::File::create(&path).unwrap();
            for i in 0..8 {
                let text = vec!["A"; i + 1].join(" ");
                writeln!(f, r#"{{"text": "{text}"}}"#).unwrap();
            }
        }
        let tokenizer = || {
            let mut t = GgufTokenizer {
                tokens: vec!["A".into()],
                ..GgufTokenizer::default()
            };
            t.token_to_id.insert("A".into(), 1);
            t
        };
        let first_batch = |seed: u64| {
            let it = JsonlBatchIterator::new(path.to_str().unwrap(), tokenizer(), 8, 1).unwrap();
            let mut it = it.with_shuffled_lines(seed).unwrap();
            let (inputs, _) = it.next_batch().unwrap();
            inputs.storage().to_cpu_vec_f32().unwrap()
        };
        assert_eq!(first_batch(7), first_batch(7), "same seed must be deterministic");
        assert_ne!(first_batch(7), first_batch(8), "different seeds must reorder");
    }
}
