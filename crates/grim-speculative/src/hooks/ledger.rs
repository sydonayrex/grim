//! Per-stage decode step ledger (`GRIM_DECODE_LEDGER=1`; timing filled by Lane A).

/// One timed stage of a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Base,
    Draft,
    Verify,
    Accept,
    Commit,
    Sync,
}

/// Wall time of one decode step split by stage, in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepLedger {
    pub base_ms: f64,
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
            Stage::Base => self.base_ms,
            Stage::Draft => self.draft_ms,
            Stage::Verify => self.verify_ms,
            Stage::Accept => self.accept_ms,
            Stage::Commit => self.commit_ms,
            Stage::Sync => self.sync_ms,
        }
    }

    /// Fraction of the step wall time the stages explain. Below ~0.9 a
    /// stage is missing from the instrumentation.
    pub fn covered_frac(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            return 0.0;
        }
        (self.base_ms
            + self.draft_ms
            + self.verify_ms
            + self.accept_ms
            + self.commit_ms
            + self.sync_ms)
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

/// `GRIM_DECODE_LEDGER=1` turns on per-step recording (and the device syncs at
/// stage edges). Pure so the gate is testable without touching the process env.
pub fn enabled_from(v: Option<&str>) -> bool {
    matches!(v, Some("1"))
}

/// Whether the ledger is on for this process. Off by default: unset, empty and
/// every value except exactly "1" are off.
pub fn enabled() -> bool {
    enabled_from(std::env::var("GRIM_DECODE_LEDGER").ok().as_deref())
}

/// Drain the device queue and return the elapsed milliseconds. Returns 0.0
/// (and touches no device) when the ledger is off or the target is not a GPU.
/// Call sites bracket this into `StepLedger::sync_ms`.
pub fn sync_ms(device: &grim_tensor::Device) -> f64 {
    if !enabled() {
        return 0.0;
    }
    let t = std::time::Instant::now();
    match device {
        grim_tensor::Device::Rocm(ord) => grim_backend_rocm::RocmDevice::shared(*ord).synchronize(),
        _ => return 0.0,
    }
    t.elapsed().as_secs_f64() * 1000.0
}

/// Holds recorded steps until the CLI drains them into a report.
#[derive(Debug, Default)]
pub struct Recorder {
    steps: Vec<StepLedger>,
}

impl Recorder {
    pub fn record(&mut self, l: StepLedger) {
        self.steps.push(l);
    }

    /// Take everything recorded so far, leaving the recorder empty.
    pub fn drain(&mut self) -> Vec<StepLedger> {
        std::mem::take(&mut self.steps)
    }
}

fn global() -> &'static std::sync::Mutex<Recorder> {
    static GLOBAL: std::sync::OnceLock<std::sync::Mutex<Recorder>> = std::sync::OnceLock::new();
    GLOBAL.get_or_init(|| std::sync::Mutex::new(Recorder::default()))
}

/// Record one step into the process-wide ring. The wrapper call site gates
/// this on [`enabled`]; recording is a Vec push, no device work.
pub fn record(l: StepLedger) {
    global().lock().unwrap_or_else(|e| e.into_inner()).record(l);
}

/// Take and clear the process-wide ring (the CLI calls this once per prompt).
pub fn drain() -> Vec<StepLedger> {
    global().lock().unwrap_or_else(|e| e.into_inner()).drain()
}

/// Aggregate of a decode run's per-step ledgers - the go/no-go table inputs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LedgerSummary {
    pub steps: usize,
    pub wall_ms_mean: f64,
    pub verify_ms_mean: f64,
    /// Nearest-rank p50 of per-step `covered_frac`.
    pub covered_frac_p50: f64,
    pub base_pct: f64,
    pub draft_pct: f64,
    pub verify_pct: f64,
    pub accept_pct: f64,
    pub commit_pct: f64,
    pub sync_pct: f64,
}

impl LedgerSummary {
    /// `None` for an empty sample set; percentages are of the summed wall time
    /// so they add up to the covered fraction (times 100).
    pub fn from_samples(samples: &[StepLedger]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let n = samples.len() as f64;
        let sum = |f: fn(&StepLedger) -> f64| samples.iter().map(f).sum::<f64>();
        let wall = sum(|l| l.wall_ms);
        let pct = |v: f64| {
            if wall > 0.0 { 100.0 * v / wall } else { 0.0 }
        };
        let mut covered: Vec<f64> = samples.iter().map(|l| l.covered_frac()).collect();
        covered.sort_by(|a, b| a.total_cmp(b));
        let idx = (((covered.len() as f64) * 0.5) as usize).clamp(1, covered.len()) - 1;
        Some(Self {
            steps: samples.len(),
            wall_ms_mean: wall / n,
            verify_ms_mean: sum(|l| l.verify_ms) / n,
            covered_frac_p50: covered[idx],
            base_pct: pct(sum(|l| l.base_ms)),
            draft_pct: pct(sum(|l| l.draft_ms)),
            verify_pct: pct(sum(|l| l.verify_ms)),
            accept_pct: pct(sum(|l| l.accept_ms)),
            commit_pct: pct(sum(|l| l.commit_ms)),
            sync_pct: pct(sum(|l| l.sync_ms)),
        })
    }

    /// Task 8 go/no-go: mean verify time over a plain M=1 decode step.
    pub fn verify_over_plain(&self, plain_step_ms: f64) -> f64 {
        if plain_step_ms > 0.0 {
            self.verify_ms_mean / plain_step_ms
        } else {
            0.0
        }
    }
}
