//! Per-stage decode step ledger (`GRIM_DECODE_LEDGER=1`; timing filled by Lane A).

/// One timed stage of a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Draft,
    Verify,
    Accept,
    Commit,
    Sync,
}

/// Wall time of one decode step split by stage, in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepLedger {
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub accept_ms: f64,
    pub commit_ms: f64,
    pub sync_ms: f64,
    pub wall_ms: f64,
}

impl StepLedger {
    pub fn stage_ms(&self, stage: Stage) -> f64 {
        match stage {
            Stage::Draft => self.draft_ms,
            Stage::Verify => self.verify_ms,
            Stage::Accept => self.accept_ms,
            Stage::Commit => self.commit_ms,
            Stage::Sync => self.sync_ms,
        }
    }

    /// Fraction of the step wall time the five stages explain. Below ~0.9 a
    /// stage is missing from the instrumentation.
    pub fn covered_frac(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            return 0.0;
        }
        (self.draft_ms + self.verify_ms + self.accept_ms + self.commit_ms + self.sync_ms)
            / self.wall_ms
    }

    /// One stage as a percentage of the step wall time.
    pub fn pct(&self, stage: Stage) -> f64 {
        if self.wall_ms <= 0.0 {
            return 0.0;
        }
        100.0 * self.stage_ms(stage) / self.wall_ms
    }
}
