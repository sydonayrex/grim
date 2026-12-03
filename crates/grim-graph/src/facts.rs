//! hrx P2.1: SSA fact propagation (`range`, `multiple_of`, `power_of_two`, `encoding`)
//! for compile-time kernel specialization in `grim-graph`.

/// Compiler-visible integer/layout facts attached to an SSA dimension or config value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueFacts {
    pub min: u64,
    pub max: u64,
    pub multiple_of: u64,
    pub power_of_two: bool,
    pub encoding: Option<String>,
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl ValueFacts {
    pub fn constant(v: u64) -> Self {
        Self {
            min: v,
            max: v,
            multiple_of: if v == 0 { 1 } else { v },
            power_of_two: v.is_power_of_two(),
            encoding: None,
        }
    }

    pub fn assumed_range(min: u64, max: u64, multiple_of: u64, power_of_two: bool) -> Self {
        let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
        Self {
            min: lo,
            max: hi,
            multiple_of: multiple_of.max(1),
            power_of_two,
            encoding: None,
        }
    }

    /// Propagate facts across `min(self, other)` (preserves `power_of_two` when both are).
    pub fn join_min(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.min(other.max),
            multiple_of: gcd(self.multiple_of, other.multiple_of).max(1),
            power_of_two: self.power_of_two && other.power_of_two,
            encoding: None,
        }
    }

    /// Propagate facts across `self * other` (preserves `power_of_two` and multiplies divisibility).
    pub fn mul(&self, other: &Self) -> Self {
        Self {
            min: self.min.saturating_mul(other.min),
            max: self.max.saturating_mul(other.max),
            multiple_of: self.multiple_of.saturating_mul(other.multiple_of).max(1),
            power_of_two: self.power_of_two && other.power_of_two,
            encoding: None,
        }
    }

    /// True if `self` is provably divisible by `divisor` (eliminates tail-check branch).
    pub fn is_known_multiple_of(&self, divisor: u64) -> bool {
        divisor > 0 && (self.multiple_of % divisor == 0)
    }

    /// Deterministic specialization key for kernel cache lookup.
    pub fn specialization_key(&self) -> String {
        format!(
            "r{}..{}m{}p{}e{}",
            self.min,
            self.max,
            self.multiple_of,
            self.power_of_two as u8,
            self.encoding.as_deref().unwrap_or("none")
        )
    }
}
