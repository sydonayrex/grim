//! WS-5b: Elastic slab-backed weight/state/workspace pool (`hrx` `loom-serve` pattern)
//! with Conflict #2 safety guard (refuses weight deactivation while pinned or when
//! non-VMM captured graphs are not invalidated).

use std::collections::HashMap;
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

/// Manages physical backing residency for weight, state, and workspace slabs.
pub struct ElasticSlabPool {
    pub parameter_idle: Duration,
    pub workspace_idle: Duration,
    slabs: HashMap<u64, SlabEntry>,
    next_id: u64,
}

impl ElasticSlabPool {
    pub fn new(parameter_idle: Duration, workspace_idle: Duration) -> Self {
        Self {
            parameter_idle,
            workspace_idle,
            slabs: HashMap::new(),
            next_id: 1,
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
    pub fn ensure_resident_with_backend(
        &mut self,
        id: u64,
        backend: &dyn PhysicalSlabBackend,
    ) -> Result<bool, String> {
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

    pub fn resident_bytes(&self, kind: SlabKind) -> u64 {
        self.slabs
            .values()
            .filter(|s| s.resident && s.kind == kind)
            .map(|s| s.bytes)
            .sum()
    }
}
