//! Concrete `MarkovHead` impl: applies a position-conditioned bias to the base logits using only the prefix within the current block.
//! §5.3.2: the Markov head is *intra-block* - it doesn't see beyond the block, just the.

use std::sync::{Arc, Mutex};

use grim_core::error::Result;
use grim_tensor::Tensor;

use crate::markov_head::MarkovHead;

/// A small learned bias bank indexed by `(prefix_len, position_within_block)`.
/// The bias table is updated online from acceptance feedback via `observe`.
pub struct UniformMarkovHead {
    /// Interior-mutable bias table so `observe` can update weights through `&self`.
    pub bias_table: Mutex<Vec<f32>>,
    pub vocab_size: usize,
    pub max_block_len: usize,
    /// Online learning rate for the perceptron-style update.
    pub learning_rate: f32,
}

impl UniformMarkovHead {
    /// `bias_table.len() == max_block_len * max_block_len * vocab_size`.
    /// The first axis represents the prefix length observed, the second the query position within the.
    pub fn new(vocab_size: usize, max_block_len: usize, seed: u64) -> Self {
        Self::with_lr(vocab_size, max_block_len, seed, 0.01)
    }

    /// Create with an explicit learning rate.
    pub fn with_lr(vocab_size: usize, max_block_len: usize, seed: u64, learning_rate: f32) -> Self {
        let mut rng = grim_core::rng::SimpleRng::new(seed);
        let total = max_block_len * max_block_len * vocab_size;
        let bias_table = (0..total).map(|_| (rng.next_f32() - 0.5) * 0.05).collect();
        Self {
            bias_table: Mutex::new(bias_table),
            vocab_size,
            max_block_len,
            learning_rate,
        }
    }

    fn idx(&self, pos_in_block: usize, prefix_len: usize, v: usize) -> usize {
        (pos_in_block.min(self.max_block_len - 1) * self.max_block_len
            + prefix_len.min(self.max_block_len - 1))
            * self.vocab_size
            + v
    }
}

impl MarkovHead for UniformMarkovHead {
    fn bias(&self, prefix_within_block: &[u32], base_logits: &Tensor) -> Result<Tensor> {
        let prefix_len = prefix_within_block.len().min(self.max_block_len);
        let shape = base_logits.shape().dims().to_vec();
        if shape.len() != 2 || shape[1] != self.vocab_size {
            return Err(grim_core::error::Error::Shape(format!(
                "UniformMarkovHead expects (T, vocab={}), got {:?}",
                self.vocab_size, shape
            )));
        }
        let logits = base_logits.to_vec_f32()?;
        let tokens = shape[0];
        let table = self.bias_table.lock().unwrap_or_else(|e| e.into_inner());
        let mut biased = vec![0.0f32; logits.len()];
        for t in 0..tokens {
            let pos_in_block = t.min(self.max_block_len - 1);
            for v in 0..self.vocab_size {
                let idx = self.idx(pos_in_block, prefix_len, v);
                let b = table.get(idx).copied().unwrap_or(0.0);
                biased[t * self.vocab_size + v] = logits[t * self.vocab_size + v] + b;
            }
        }
        Ok(grim_backend_cpu::cpu_tensor(
            biased,
            grim_tensor::Shape::new(shape),
        ))
    }

    fn observe(&self, prefix_within_block: &[u32], accepted: &[u32], rejected: Option<u32>) {
        if self.learning_rate <= 0.0 {
            return;
        }
        let prefix_len = prefix_within_block.len().min(self.max_block_len);
        let mut table = self.bias_table.lock().unwrap_or_else(|e| e.into_inner());
        // Reinforce accepted tokens: push their bias up.
        for (t, &tok) in accepted.iter().enumerate() {
            let pos_in_block = t.min(self.max_block_len.saturating_sub(1));
            let v = tok as usize;
            if v < self.vocab_size {
                let idx = self.idx(pos_in_block, prefix_len, v);
                if idx < table.len() {
                    table[idx] += self.learning_rate;
                }
            }
        }
        // Suppress rejected token: push its bias down.
        if let Some(tok) = rejected {
            let t = accepted.len().min(self.max_block_len.saturating_sub(1));
            let v = tok as usize;
            if v < self.vocab_size {
                let idx = self.idx(t, prefix_len, v);
                if idx < table.len() {
                    table[idx] -= self.learning_rate;
                }
            }
        }
    }
}

impl From<UniformMarkovHead> for Arc<dyn MarkovHead> {
    fn from(m: UniformMarkovHead) -> Self {
        Arc::new(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grim_tensor::Shape;

    #[test]
    fn markov_head_returns_same_shape() {
        let head = UniformMarkovHead::new(32, 5, 0xCAFE_BABE);
        let logits = grim_backend_cpu::cpu_tensor(vec![0.0f32; 5 * 32], Shape::new(vec![5, 32]));
        let bias = head.bias(&[1, 2, 3], &logits).unwrap();
        assert_eq!(bias.shape().dims(), &[5, 32]);
    }

    #[test]
    fn markov_head_changes_logit_distribution() {
        let head = UniformMarkovHead::new(8, 4, 0x1234);
        let logits = grim_backend_cpu::cpu_tensor(vec![1.0f32; 2 * 8], Shape::new(vec![2, 8]));
        let baseline = logits.to_vec_f32().unwrap();
        let biased = head.bias(&[], &logits).unwrap().to_vec_f32().unwrap();
        // The biased output must differ at least somewhere from the baseline
        // (Markov bias should never be a no-op on a real weight initialization).
        assert_ne!(baseline, biased);
    }

    #[test]
    fn observe_updates_bias_table() {
        let head = UniformMarkovHead::with_lr(8, 4, 0x1234, 0.1);
        let before = head.bias_table.lock().unwrap()[0];
        head.observe(&[], &[0], Some(1));
        let after = head.bias_table.lock().unwrap()[0];
        // Accepted token 0 at position 0 should have increased bias
        assert!(after > before, "accepted bias should increase: {before} -> {after}");
    }

    #[test]
    fn observe_rejected_decreases_bias() {
        let head = UniformMarkovHead::with_lr(8, 4, 0x1234, 0.1);
        // First accept token 0 to establish a positive bias
        head.observe(&[], &[0], None);
        let before = head.bias_table.lock().unwrap()[(0 * 4 + 0) * 8 + 1];
        // Now reject token 1
        head.observe(&[], &[], Some(1));
        let after = head.bias_table.lock().unwrap()[(0 * 4 + 0) * 8 + 1];
        assert!(after < before, "rejected bias should decrease: {before} -> {after}");
    }
}