//! ROCm-side Scythe descriptor uploads. The descriptor types live in
//! `grim-tensor`; this module re-exports them and implements the device upload.

pub use grim_tensor::scythe::*;

use crate::RocmDevice;
use grim_tensor::MemoryOps;

impl UploadDescriptor<RocmDevice> for MoETaskDescriptor {
    fn upload(&self, device: &crate::RocmDevice) -> crate::Result<u64> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        };
        let storage = device.from_cpu_bytes(
            bytes,
            &grim_tensor::Shape::new(vec![std::mem::size_of::<Self>()]),
            grim_tensor::dtype::DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            },
        )?;
        let ptr = storage
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .and_then(|rs| rs.device_ptr_u64())
            .ok_or_else(|| crate::Error::Backend("MoE upload: no device ptr".into()))?;
        // Keep the storage alive for the process lifetime - the ring's opcode-6 arm dereferences this pointer whenever the wave runs, so it must outlive the enqueue.
        // Leaking a 96-byte device buffer per MoE layer is negligible against the expert weights it.
        std::mem::forget(storage);
        Ok(ptr)
    }
}

impl UploadDescriptor<RocmDevice> for KdaTaskDescriptor {
    fn upload(&self, device: &crate::RocmDevice) -> crate::Result<u64> {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                self as *const Self as *const u8,
                std::mem::size_of::<Self>(),
            )
        };
        let storage = device.from_cpu_bytes(
            bytes,
            &grim_tensor::Shape::new(vec![std::mem::size_of::<Self>()]),
            grim_tensor::dtype::DType {
                arith: grim_tensor::ArithType::U8,
                storage: grim_tensor::dtype::Storage::Native,
            },
        )?;
        let ptr = storage
            .as_any()
            .downcast_ref::<crate::RocmStorage>()
            .and_then(|rs| rs.device_ptr_u64())
            .ok_or_else(|| crate::Error::Backend("KDA upload: no device ptr".into()))?;
        std::mem::forget(storage);
        Ok(ptr)
    }
}
