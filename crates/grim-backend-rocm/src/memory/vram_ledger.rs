//! Explicit per-card VRAM ledger (M3).
//!
//! Every consumer of a card's memory is named and charged. An overcommit is
//! refused with the numbers (capacity, request, shortfall, entries) instead of
//! a per-layer warning storm - the failure mode that motivated this: expert
//! uploads failing layer by layer with no single place saying what did not fit.

use std::collections::BTreeMap;
use std::fmt;

/// A refusal: the charged total does not fit the card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramOvercommit {
    pub card: String,
    pub capacity: u64,
    pub requested: u64,
    pub entries: Vec<(String, u64)>,
}

impl VramOvercommit {
    pub fn shortfall(&self) -> u64 {
        self.requested.saturating_sub(self.capacity)
    }
}

impl fmt::Display for VramOvercommit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VRAM overcommit on {}: {} MiB requested > {} MiB capacity (short {} MiB); entries:",
            self.card,
            self.requested / (1 << 20),
            self.capacity / (1 << 20),
            self.shortfall() / (1 << 20),
        )?;
        for (name, bytes) in &self.entries {
            write!(f, " {name}={} MiB", bytes / (1 << 20))?;
        }
        Ok(())
    }
}

/// Named charges against one card's capacity. Deterministic: the same charges
/// always produce the same total and the same refusal.
#[derive(Debug, Clone, Default)]
pub struct VramLedger {
    card: String,
    capacity: u64,
    entries: BTreeMap<String, u64>,
}

impl VramLedger {
    pub fn new(card: impl Into<String>, capacity: u64) -> Self {
        Self {
            card: card.into(),
            capacity,
            entries: BTreeMap::new(),
        }
    }

    /// Charge `bytes` to `name` (accumulates for the same name).
    pub fn charge(&mut self, name: &str, bytes: u64) {
        *self.entries.entry(name.to_string()).or_insert(0) += bytes;
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn total(&self) -> u64 {
        self.entries.values().sum()
    }

    pub fn remaining(&self) -> u64 {
        self.capacity.saturating_sub(self.total())
    }

    /// `Ok(remaining)` when everything fits, `Err` naming every entry otherwise.
    pub fn check(&self) -> Result<u64, VramOvercommit> {
        let requested = self.total();
        if requested > self.capacity {
            return Err(VramOvercommit {
                card: self.card.clone(),
                capacity: self.capacity,
                requested,
                entries: self.entries.iter().map(|(k, v)| (k.clone(), *v)).collect(),
            });
        }
        Ok(self.capacity - requested)
    }

    /// One-line human report, largest entry first.
    pub fn report(&self) -> String {
        let mut items: Vec<(&String, &u64)> = self.entries.iter().collect();
        items.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let body = items
            .iter()
            .map(|(k, v)| format!("{k}={} MiB", *v / (1 << 20)))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "[vram-ledger] {}: {} / {} MiB used, {} MiB free | {body}",
            self.card,
            self.total() / (1 << 20),
            self.capacity / (1 << 20),
            self.remaining() / (1 << 20),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn charges_accumulate_and_fit() {
        let mut l = VramLedger::new("gfx1201", 16 * 1024 * MIB);
        l.charge("weights", 12000 * MIB);
        l.charge("kv", 112 * MIB);
        l.charge("kv", 56 * MIB);
        assert_eq!(l.total(), 12168 * MIB);
        assert_eq!(l.check().unwrap(), (16384 - 12168) * MIB);
    }

    #[test]
    fn overcommit_names_every_entry_and_the_shortfall() {
        let mut l = VramLedger::new("gfx1201", 1024 * MIB);
        l.charge("weights", 900 * MIB);
        l.charge("graph", 200 * MIB);
        let err = l.check().expect_err("must refuse");
        assert_eq!(err.shortfall(), 76 * MIB);
        let msg = err.to_string();
        assert!(msg.contains("weights=900 MiB"), "{msg}");
        assert!(msg.contains("graph=200 MiB"), "{msg}");
        assert!(msg.contains("short 76 MiB"), "{msg}");
    }

    #[test]
    fn refusal_is_deterministic() {
        let build = || {
            let mut l = VramLedger::new("gfx1200", 512 * MIB);
            l.charge("a", 400 * MIB);
            l.charge("b", 400 * MIB);
            l.check().unwrap_err()
        };
        assert_eq!(build(), build());
    }
}
