//! Metal-backed Scythe ring exec.
//!
//! The ring runs on the Apple GPU through `MetalDevice`'s persistent worker
//! instead of being routed through ROCm's launcher. Descriptor slots and the
//! head/tail/stop words are ordinary Metal shared buffers, so the engine can
//! enqueue and drain a ring without naming ROCm types.
#![cfg(feature = "metal")]

use grim_backend_metal::{MetalDevice, MetalStorage};
use grim_tensor::dtype::{DType, Storage};
use grim_tensor::error::Result;
use grim_tensor::scythe::{RingWrite, ScytheRingWorker, ScytheTaskDescriptor};
use grim_tensor::{ArithType, CoreTensorOps, MemoryOps, Shape};

/// One Metal-resident Scythe ring (descriptor slots + head/tail/stop words).
pub struct MetalRingExec {
    device: MetalDevice,
    worker: ScytheRingWorker,
}

impl MetalRingExec {
    /// Allocate a ring of `capacity` 64-byte descriptor slots on device 0.
    pub fn new(capacity: u32) -> Result<Self> {
        let device = MetalDevice::new(0)?;
        let u32_dtype = DType {
            arith: ArithType::U32,
            storage: Storage::Native,
        };
        let slots = device.zeros(&Shape::new(vec![capacity as usize * 16]), u32_dtype.clone())?;
        let word = |v: u32| {
            device.from_cpu_bytes(&v.to_le_bytes(), &Shape::new(vec![1]), u32_dtype.clone())
        };
        let (head, tail, stop) = (word(0)?, word(0)?, word(0)?);
        Ok(Self {
            device,
            worker: ScytheRingWorker::new(slots, capacity, head, tail, stop),
        })
    }

    fn slots(&self) -> &MetalStorage {
        self.worker.slots().as_any().downcast_ref().unwrap()
    }

    fn head(&self) -> &MetalStorage {
        self.worker.head().as_any().downcast_ref().unwrap()
    }

    fn stop(&self) -> &MetalStorage {
        self.worker.stop().as_any().downcast_ref().unwrap()
    }

    /// Publish one descriptor and advance the head word; returns its slot.
    pub fn enqueue(&self, desc: &ScytheTaskDescriptor) -> Result<u32> {
        self.worker.enqueue(desc, self.slots(), self.head())
    }

    /// Drain up to `max_tasks` published descriptors and return the tail.
    pub fn run_batch(&self, max_tasks: u32) -> Result<u32> {
        let handle = self.worker.launch_bounded(&self.device, max_tasks)?;
        handle.synchronize()?;
        Ok(self.completed())
    }

    /// Completed-task count as reported by the device tail.
    pub fn completed(&self) -> u32 {
        self.worker
            .tail()
            .to_cpu_vec_f32()
            .ok()
            .and_then(|v| v.first().map(|x| x.to_bits()))
            .unwrap_or(0)
    }

    /// Ask a resident wave to exit and wait for a bounded drain to observe it.
    pub fn shutdown(&self) -> Result<()> {
        self.stop().write_u32(0, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_round_trip() {
        let exec = MetalRingExec::new(4).unwrap();
        let desc = ScytheTaskDescriptor::default(); // nop, pending
        assert_eq!(exec.enqueue(&desc).unwrap(), 0);
        assert_eq!(exec.run_batch(1).unwrap(), 1);
        assert_eq!(exec.completed(), 1);
        exec.shutdown().unwrap();
    }
}
