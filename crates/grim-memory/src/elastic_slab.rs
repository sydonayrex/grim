//! WS-5b: Elastic slab-backed weight/state/workspace pool
//! with Conflict #2 safety guard (refuses weight deactivation while pinned or when
//! non-VMM captured graphs are not invalidated).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabKind {
    /// Model parameter weights (1 GiB default slab, deactivatable when idle).
    Weight,
    /// Mutable session / KV / recurrent state (64 MiB default slab, preserved on weight deactivation).
    State,
    /// Reusable command workspace (trimmable when idle).
    Workspace,
}

#[derive(Debug, Clone)]
pub struct SlabEntry {
    pub id: u64,
    pub model_id: String,
    pub kind: SlabKind,
    pub bytes: u64,
    pub active_pins: u32,
    pub has_stable_va: bool,
    pub graph_invalidated: bool,
    pub last_used: Instant,
    pub resident: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReclaimOutcome {
    Reclaimed { bytes: u64 },
    SkippedPinned,
    SkippedLiveGraph,
    SkippedNotIdle,
    SkippedStatePreserved,
    BackendError(String),
}

/// Hardware backing hook for Path-A stable-VA physical slab detach/reattach.
pub trait PhysicalSlabBackend: Send + Sync {
    /// Detach and release physical backing while keeping the virtual address reserved.
    fn detach_slab(&self, slab_id: u64) -> Result<(), String>;
    /// Allocate and map fresh physical backing at the same reserved virtual address.
    fn reattach_slab(&self, slab_id: u64) -> Result<(), String>;
}

/// State of one asynchronous staging request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageState {
    /// The backend is still mapping; the slab MUST NOT be used yet.
    Pending,
    /// The mapping landed and the slab was admitted (resident).
    Landed,
    /// The mapping failed (or the ticket is stale); the slab stays detached.
    Failed(String),
}

/// Handle to one asynchronous reattach, returned by
/// [`ElasticSlabPool::begin_stage_reattach`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageTicket {
    slab_id: u64,
    generation: u64,
}

impl StageTicket {
    pub fn slab_id(&self) -> u64 {
        self.slab_id
    }
}

struct PendingStage {
    generation: u64,
    handle: std::thread::JoinHandle<Result<(), String>>,
}

/// Manages physical backing residency for weight, state, and workspace slabs.
pub struct ElasticSlabPool {
    pub parameter_idle: Duration,
    pub workspace_idle: Duration,
    slabs: HashMap<u64, SlabEntry>,
    next_id: u64,
    /// In-flight asynchronous reattaches, keyed by slab id.
    pending: HashMap<u64, PendingStage>,
    /// Monotonic ticket generation so a stale ticket can never admit twice.
    stage_generation: u64,
}

impl ElasticSlabPool {
    pub fn new(parameter_idle: Duration, workspace_idle: Duration) -> Self {
        Self {
            parameter_idle,
            workspace_idle,
            slabs: HashMap::new(),
            next_id: 1,
            pending: HashMap::new(),
            stage_generation: 0,
        }
    }

    pub fn register(
        &mut self,
        model_id: impl Into<String>,
        kind: SlabKind,
        bytes: u64,
        has_stable_va: bool,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.slabs.insert(
            id,
            SlabEntry {
                id,
                model_id: model_id.into(),
                kind,
                bytes,
                active_pins: 0,
                has_stable_va,
                graph_invalidated: false,
                last_used: Instant::now(),
                resident: true,
            },
        );
        id
    }

    pub fn pin(&mut self, id: u64) {
        if let Some(s) = self.slabs.get_mut(&id) {
            s.active_pins = s.active_pins.saturating_add(1);
            s.last_used = Instant::now();
        }
    }

    pub fn unpin(&mut self, id: u64) {
        if let Some(s) = self.slabs.get_mut(&id) {
            s.active_pins = s.active_pins.saturating_sub(1);
            s.last_used = Instant::now();
        }
    }

    pub fn mark_graph_invalidated(&mut self, id: u64) {
        if let Some(s) = self.slabs.get_mut(&id) {
            s.graph_invalidated = true;
        }
    }

    /// Attempt to reclaim a single slab at `now` enforcing Conflict #2 invariants.
    pub fn try_reclaim_one(&mut self, id: u64, now: Instant) -> ReclaimOutcome {
        // A slab with an in-flight reattach must not be detached underneath it.
        if self.pending.contains_key(&id) {
            return ReclaimOutcome::SkippedNotIdle;
        }
        let Some(s) = self.slabs.get_mut(&id) else {
            return ReclaimOutcome::SkippedNotIdle;
        };
        if !s.resident {
            return ReclaimOutcome::SkippedNotIdle;
        }
        if s.kind == SlabKind::State {
            return ReclaimOutcome::SkippedStatePreserved;
        }
        if s.active_pins > 0 {
            return ReclaimOutcome::SkippedPinned;
        }
        let idle_req = match s.kind {
            SlabKind::Weight => self.parameter_idle,
            SlabKind::Workspace => self.workspace_idle,
            SlabKind::State => return ReclaimOutcome::SkippedStatePreserved,
        };
        if now.saturating_duration_since(s.last_used) < idle_req {
            return ReclaimOutcome::SkippedNotIdle;
        }
        // Conflict #2 guard: weight slab deactivation requires stable VA OR invalidated graph.
        if s.kind == SlabKind::Weight && !s.has_stable_va && !s.graph_invalidated {
            return ReclaimOutcome::SkippedLiveGraph;
        }
        s.resident = false;
        ReclaimOutcome::Reclaimed { bytes: s.bytes }
    }

    /// Reclaim an idle slab and detach its physical backing via `backend` (Path-A VMM).
    pub fn reclaim_one_with_backend(
        &mut self,
        id: u64,
        now: Instant,
        backend: &dyn PhysicalSlabBackend,
    ) -> ReclaimOutcome {
        let outcome = self.try_reclaim_one(id, now);
        if let ReclaimOutcome::Reclaimed { bytes } = outcome {
            if let Err(err) = backend.detach_slab(id) {
                if let Some(s) = self.slabs.get_mut(&id) {
                    s.resident = true;
                }
                return ReclaimOutcome::BackendError(err);
            }
            return ReclaimOutcome::Reclaimed { bytes };
        }
        outcome
    }

    /// Ensure a slab has resident physical backing; remaps at the same VA if detached.
    /// Returns `Ok(true)` if physical backing was reattached, `Ok(false)` if already resident.
    /// Refused while an asynchronous stage owns the slab.
    pub fn ensure_resident_with_backend(
        &mut self,
        id: u64,
        backend: &dyn PhysicalSlabBackend,
    ) -> Result<bool, String> {
        if self.pending.contains_key(&id) {
            return Err(format!(
                "slab {id} is staging asynchronously; poll its StageTicket"
            ));
        }
        let Some(s) = self.slabs.get_mut(&id) else {
            return Err(format!("unknown slab id {id}"));
        };
        if s.resident {
            s.last_used = Instant::now();
            return Ok(false);
        }
        backend.reattach_slab(id)?;
        s.resident = true;
        s.last_used = Instant::now();
        Ok(true)
    }

    /// True while slab `id` has an in-flight asynchronous reattach.
    pub fn is_staging(&self, id: u64) -> bool {
        self.pending.contains_key(&id)
    }

    /// Begin reattaching physical backing for detached slab `id` on a worker
    /// thread. The slab is NOT admitted here: only
    /// [`Self::poll_stage`]/[`Self::wait_stage`] mark it resident, and only
    /// after the backend reports the mapping landed.
    pub fn begin_stage_reattach(
        &mut self,
        id: u64,
        backend: Arc<dyn PhysicalSlabBackend>,
    ) -> Result<StageTicket, String> {
        let Some(s) = self.slabs.get(&id) else {
            return Err(format!("unknown slab id {id}"));
        };
        if s.resident {
            return Err(format!("slab {id} is already resident"));
        }
        if self.pending.contains_key(&id) {
            return Err(format!("slab {id} is already staging"));
        }
        self.stage_generation = self.stage_generation.wrapping_add(1);
        let generation = self.stage_generation;
        let handle = std::thread::Builder::new()
            .name(format!("slab-stage-{id}"))
            .spawn(move || backend.reattach_slab(id))
            .map_err(|e| format!("cannot spawn staging worker: {e}"))?;
        self.pending.insert(id, PendingStage { generation, handle });
        Ok(StageTicket {
            slab_id: id,
            generation,
        })
    }

    /// Poll a staging ticket. Returns `Pending` until the worker has landed
    /// the mapping; on success the slab is admitted (resident) exactly once.
    pub fn poll_stage(&mut self, ticket: StageTicket) -> StageState {
        let Some(p) = self.pending.get(&ticket.slab_id) else {
            return StageState::Failed(format!(
                "no stage for slab {} (stale ticket)",
                ticket.slab_id
            ));
        };
        if p.generation != ticket.generation {
            return StageState::Failed(format!("stale stage ticket for slab {}", ticket.slab_id));
        }
        if !p.handle.is_finished() {
            return StageState::Pending;
        }
        let p = self
            .pending
            .remove(&ticket.slab_id)
            .expect("checked above");
        match p.handle.join() {
            Ok(Ok(())) => {
                if let Some(s) = self.slabs.get_mut(&ticket.slab_id) {
                    s.resident = true;
                    s.last_used = Instant::now();
                }
                StageState::Landed
            }
            Ok(Err(e)) => StageState::Failed(e),
            Err(_) => StageState::Failed("staging worker panicked".into()),
        }
    }

    /// Block until the staged mapping lands (or fails). Decode-loop/test
    /// helper; a scheduler should prefer polling.
    pub fn wait_stage(&mut self, ticket: StageTicket) -> Result<(), String> {
        loop {
            match self.poll_stage(ticket) {
                StageState::Pending => std::thread::yield_now(),
                StageState::Landed => return Ok(()),
                StageState::Failed(e) => return Err(e),
            }
        }
    }

    pub fn resident_bytes(&self, kind: SlabKind) -> u64 {
        self.slabs
            .values()
            .filter(|s| s.resident && s.kind == kind)
            .map(|s| s.bytes)
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::mpsc;

    /// Fake backend: records calls and can hold the reattach until released.
    struct GatedBackend {
        detached: Mutex<Vec<u64>>,
        reattached: Mutex<Vec<u64>>,
        gate: Mutex<Option<mpsc::Receiver<()>>>,
        release: Mutex<Option<mpsc::Sender<()>>>,
        fail: bool,
    }

    impl GatedBackend {
        fn new(gated: bool, fail: bool) -> Arc<Self> {
            let (release, gate) = if gated {
                let (tx, rx) = mpsc::channel();
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };
            Arc::new(Self {
                detached: Mutex::new(Vec::new()),
                reattached: Mutex::new(Vec::new()),
                gate: Mutex::new(gate),
                release: Mutex::new(release),
                fail,
            })
        }

        /// Let a gated reattach proceed.
        fn release(&self) {
            if let Some(tx) = self.release.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }
    }

    impl PhysicalSlabBackend for GatedBackend {
        fn detach_slab(&self, slab_id: u64) -> Result<(), String> {
            self.detached.lock().unwrap().push(slab_id);
            Ok(())
        }

        fn reattach_slab(&self, slab_id: u64) -> Result<(), String> {
            if let Some(rx) = self.gate.lock().unwrap().take() {
                let _ = rx.recv();
            }
            if self.fail {
                return Err("mapping failed".into());
            }
            self.reattached.lock().unwrap().push(slab_id);
            Ok(())
        }
    }

    fn detach(pool: &mut ElasticSlabPool, id: u64, backend: &dyn PhysicalSlabBackend) {
        let later = Instant::now() + Duration::from_secs(1);
        assert_eq!(
            pool.reclaim_one_with_backend(id, later, backend),
            ReclaimOutcome::Reclaimed { bytes: 4096 }
        );
        assert_eq!(pool.resident_bytes(SlabKind::Weight), 0);
    }

    /// T3.3: the async stage admits the slab ONLY after the mapping landed;
    /// reclaim and direct ensure are refused while staging.
    #[test]
    fn async_stage_admits_only_after_landing() {
        let backend = GatedBackend::new(true, false);
        let mut pool = ElasticSlabPool::new(Duration::ZERO, Duration::ZERO);
        let id = pool.register("m", SlabKind::Weight, 4096, true);
        detach(&mut pool, id, backend.as_ref());

        let ticket = pool.begin_stage_reattach(id, backend.clone()).unwrap();
        assert!(pool.is_staging(id));
        assert_eq!(pool.poll_stage(ticket), StageState::Pending);
        assert_eq!(
            pool.resident_bytes(SlabKind::Weight),
            0,
            "must not admit before landing"
        );
        // Reclaim and direct ensure are refused while a stage owns the slab.
        assert_eq!(
            pool.try_reclaim_one(id, Instant::now() + Duration::from_secs(5)),
            ReclaimOutcome::SkippedNotIdle
        );
        assert!(pool.ensure_resident_with_backend(id, backend.as_ref()).is_err());
        // A second stage on the same slab is refused.
        assert!(pool.begin_stage_reattach(id, backend.clone()).is_err());

        // Release the gate: the mapping lands, and only then is it admitted.
        backend.release();
        assert_eq!(pool.wait_stage(ticket), Ok(()));
        assert_eq!(pool.resident_bytes(SlabKind::Weight), 4096);
        assert_eq!(*backend.reattached.lock().unwrap(), vec![id]);
        // A stale ticket after landing reports failure, never a double admit.
        assert!(matches!(pool.poll_stage(ticket), StageState::Failed(_)));
    }

    /// T3.3: a failed mapping leaves the slab detached and is re-stageable.
    #[test]
    fn async_stage_failure_keeps_slab_detached() {
        let backend = GatedBackend::new(false, true);
        let mut pool = ElasticSlabPool::new(Duration::ZERO, Duration::ZERO);
        let id = pool.register("m", SlabKind::Weight, 4096, true);
        detach(&mut pool, id, backend.as_ref());

        let ticket = pool.begin_stage_reattach(id, backend.clone()).unwrap();
        let err = pool.wait_stage(ticket).unwrap_err();
        assert!(err.contains("mapping failed"), "{err}");
        assert_eq!(pool.resident_bytes(SlabKind::Weight), 0);
        assert!(!pool.is_staging(id));
        // Still detached: the pool can stage it again (backend now succeeds).
        let retry = GatedBackend::new(false, false);
        let ticket = pool.begin_stage_reattach(id, retry).unwrap();
        assert_eq!(pool.wait_stage(ticket), Ok(()));
        assert_eq!(pool.resident_bytes(SlabKind::Weight), 4096);
    }
}
