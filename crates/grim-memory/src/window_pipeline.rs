//! hrx P2.2: Bounded-window shared-backing weight pipeline (`libamdf` fabric pattern).
//!
//! Coordinates a fixed ring of `num_slots` working-storage windows (sized to the active
//! pipeline window, not the full model) between a producer (unpack/prefetch) and
//! independent consumers with explicit reader refcounts.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free,
    Writing,
    Ready { readers: u32 },
}

#[derive(Debug, Clone)]
pub struct WindowSlot {
    pub id: usize,
    pub bytes: usize,
    pub generation: u64,
    pub state: SlotState,
}

/// Bounded-window shared-backing ring buffer.
pub struct WindowPipeline {
    slots: Vec<WindowSlot>,
    next_gen: u64,
}

impl WindowPipeline {
    pub fn new(num_slots: usize, window_bytes: usize) -> Self {
        let slots = (0..num_slots.max(1))
            .map(|id| WindowSlot {
                id,
                bytes: window_bytes,
                generation: 0,
                state: SlotState::Free,
            })
            .collect();
        Self { slots, next_gen: 1 }
    }

    /// Total working memory footprint (bounded to `num_slots * window_bytes`, never full model).
    pub fn total_window_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.bytes).sum()
    }

    /// Producer acquires a `Free` slot for unpacking the next weight window.
    pub fn acquire_write(&mut self) -> Option<usize> {
        let slot = self.slots.iter_mut().find(|s| s.state == SlotState::Free)?;
        slot.state = SlotState::Writing;
        slot.generation = self.next_gen;
        self.next_gen += 1;
        Some(slot.id)
    }

    /// Producer publishes a filled window for `initial_readers` consumers.
    pub fn publish(&mut self, slot_id: usize, initial_readers: u32) -> Result<(), String> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or_else(|| format!("invalid slot {slot_id}"))?;
        if slot.state != SlotState::Writing {
            return Err(format!("slot {slot_id} is not in Writing state"));
        }
        slot.state = if initial_readers == 0 {
            SlotState::Free
        } else {
            SlotState::Ready {
                readers: initial_readers,
            }
        };
        Ok(())
    }

    /// Consumer releases its read claim; slot returns to `Free` once last reader finishes.
    pub fn release_read(&mut self, slot_id: usize) -> Result<bool, String> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or_else(|| format!("invalid slot {slot_id}"))?;
        match slot.state {
            SlotState::Ready { readers } if readers > 1 => {
                slot.state = SlotState::Ready {
                    readers: readers - 1,
                };
                Ok(false)
            }
            SlotState::Ready { readers: 1 } => {
                slot.state = SlotState::Free;
                Ok(true)
            }
            _ => Err(format!("slot {slot_id} is not Ready")),
        }
    }

    pub fn free_slots(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| s.state == SlotState::Free)
            .count()
    }
}
