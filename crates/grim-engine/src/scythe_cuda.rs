//! CUDA-backed Scythe ring exec.
//!
//! The same neutral ring as the Metal one, driven by `CudaDevice`'s
//! persistent-loop launcher. Descriptor slots and head/tail/stop words are
//! device buffers written through `CudaStorage`'s `RingWrite`.
#![cfg(feature = "cuda")]

use grim_backend_cuda::{CudaDevice, CudaStorage};
use grim_tensor::dtype::{DType, Storage};
use grim_tensor::error::Result;
use grim_tensor::scythe::{RingWrite, ScytheRingWorker, ScytheTaskDescriptor};
use grim_tensor::{ArithType, CoreTensorOps, MemoryOps, Shape};

/// One CUDA-resident Scythe ring (descriptor slots + head/tail/stop words).
pub struct CudaRingExec {
    device: CudaDevice,
    worker: ScytheRingWorker,
}

impl CudaRingExec {
    pub fn new(capacity: u32) -> Result<Self> {
        let device = CudaDevice::new(0)?;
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

    fn slots(&self) -> &CudaStorage {
        self.worker.slots().as_any().downcast_ref().unwrap()
    }

    fn head(&self) -> &CudaStorage {
        self.worker.head().as_any().downcast_ref().unwrap()
    }

    fn stop(&self) -> &CudaStorage {
        self.worker.stop().as_any().downcast_ref().unwrap()
    }

    pub fn enqueue(&self, desc: &ScytheTaskDescriptor) -> Result<u32> {
        self.worker.enqueue(desc, self.slots(), self.head())
    }

    pub fn run_batch(&self, max_tasks: u32) -> Result<u32> {
        let handle = self.worker.launch_bounded(&self.device, max_tasks)?;
        handle.synchronize()?;
        Ok(self.completed())
    }

    pub fn completed(&self) -> u32 {
        self.worker
            .tail()
            .to_cpu_vec_f32()
            .ok()
            .and_then(|v| v.first().map(|x| x.to_bits()))
            .unwrap_or(0)
    }

    pub fn shutdown(&self) -> Result<()> {
        self.stop().write_u32(0, 1)
    }
}
