//! Padded-replay unification 1/3: the device-index KV append must be BYTEWISE
//! equal to the eager append at the same destination row.
//!
//! The captured graph appends at a device-side row (`scalars[1]`), while eager
//! appends at a host row. If the two encodes differ by one ulp the looped stack
//! amplifies it, so the padded replay can never be bitwise. This gate pins the
//! Q8_1-K and Q4_1-V row quantizers: `launch_kv_quantize_rows_*_devidx` with
//! `scalars[1] = R` must equal `launch_kv_quantize_rows_*` at `dst_off = R*row`.
//!
//! RUN: GRIM_GPU_TEST=1 cargo test -p grim-backend-rocm --release \
//!      --test kv_append_devidx_parity -- --nocapture --test-threads=1
use grim_backend_rocm::device::roc_device::RocmDevice;
use grim_backend_rocm::kernels::qkv_attention::{
    launch_kv_quantize_rows_q41, launch_kv_quantize_rows_q41_devidx, launch_kv_quantize_rows_q81,
    launch_kv_quantize_rows_q81_devidx,
};
use grim_tensor::dtype::{ArithType, DType, Storage};
use grim_tensor::{CoreTensorOps, MemoryOps, Shape};

type TestResult<R = ()> = Result<R, Box<dyn std::error::Error + Send + Sync>>;

fn gpu_device() -> Option<RocmDevice> {
    if !grim_backend_rocm::gpu_test_enabled() {
        return None;
    }
    grim_backend_rocm::require_gpu_device()
}
fn f32ty() -> DType {
    DType {
        arith: ArithType::F32,
        storage: Storage::Native,
    }
}
fn u8ty() -> DType {
    DType {
        arith: ArithType::U8,
        storage: Storage::Native,
    }
}
fn u32ty() -> DType {
    DType {
        arith: ArithType::U32,
        storage: Storage::Native,
    }
}

struct Lcg(u64);
impl Lcg {
    fn f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 33) as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

#[test]
#[ignore = "needs a ROCm device; run with GRIM_GPU_TEST=1"]
fn devidx_kv_append_is_bytewise_equal_to_eager() -> TestResult {
    let dev = match gpu_device() {
        Some(d) => d,
        None => return Ok(()),
    };
    let _lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();

    let (nkv, hd, rows, dst_row) = (4usize, 128usize, 6usize, 5usize);
    let stride = nkv * hd;
    let nblk = hd / 32;
    let k_row = nkv * nblk * 36;
    let v_row = nkv * nblk * 20;

    let mut rng = Lcg(0xDE7D);
    let k_host: Vec<f32> = (0..rows * stride).map(|_| rng.f32()).collect();
    let v_host: Vec<f32> = (0..rows * stride).map(|_| rng.f32()).collect();
    let k_src = CoreTensorOps::from_cpu(&dev, &k_host, &Shape::new(vec![rows, stride]), f32ty())?;
    let v_src = CoreTensorOps::from_cpu(&dev, &v_host, &Shape::new(vec![rows, stride]), f32ty())?;

    // scalars: [0]=kv_len (unused by the quantizer), [1]=dst row.
    let scalars = MemoryOps::from_cpu_bytes(
        &dev,
        &[0u32, dst_row as u32]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
        &Shape::new(vec![2]),
        u32ty(),
    )?;
    let scalars_ptr =
        grim_tensor::BackendStorage::device_ptr(scalars.as_ref()).expect("scalars ptr");

    // Eager destination: start at dst_row so the offsets align.
    let k_dst_e = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; (dst_row + rows) * k_row],
        &Shape::new(vec![(dst_row + rows) * k_row]),
        u8ty(),
    )?;
    let v_dst_e = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; (dst_row + rows) * v_row],
        &Shape::new(vec![(dst_row + rows) * v_row]),
        u8ty(),
    )?;
    let k_dst_d = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; (dst_row + rows) * k_row],
        &Shape::new(vec![(dst_row + rows) * k_row]),
        u8ty(),
    )?;
    let v_dst_d = MemoryOps::from_cpu_bytes(
        &dev,
        &vec![0u8; (dst_row + rows) * v_row],
        &Shape::new(vec![(dst_row + rows) * v_row]),
        u8ty(),
    )?;

    launch_kv_quantize_rows_q81(
        &dev,
        k_src.as_ref(),
        0,
        k_dst_e.as_ref(),
        dst_row * k_row,
        rows,
        stride,
        nkv,
        hd,
    )?;
    launch_kv_quantize_rows_q41(
        &dev,
        v_src.as_ref(),
        0,
        v_dst_e.as_ref(),
        dst_row * v_row,
        rows,
        stride,
        nkv,
        hd,
    )?;
    launch_kv_quantize_rows_q81_devidx(
        &dev,
        k_src.as_ref(),
        k_dst_d.as_ref(),
        scalars_ptr,
        rows,
        stride,
        nkv,
        hd,
    )?;
    launch_kv_quantize_rows_q41_devidx(
        &dev,
        v_src.as_ref(),
        v_dst_d.as_ref(),
        scalars_ptr,
        rows,
        stride,
        nkv,
        hd,
    )?;
    dev.synchronize();

    let rd = |b: &dyn grim_tensor::BackendStorage| -> Vec<u8> {
        b.as_any()
            .downcast_ref::<grim_backend_rocm::RocmStorage>()
            .expect("rocm storage")
            .copy_to_host()
            .expect("copy_to_host")
    };
    let ke = rd(k_dst_e.as_ref());
    let kd = rd(k_dst_d.as_ref());
    let ve = rd(v_dst_e.as_ref());
    let vd = rd(v_dst_d.as_ref());

    let mut k_diff = 0usize;
    let mut v_diff = 0usize;
    for i in 0..ke.len() {
        if ke[i] != kd[i] {
            k_diff += 1;
        }
    }
    for i in 0..ve.len() {
        if ve[i] != vd[i] {
            v_diff += 1;
        }
    }
    eprintln!(
        "[kv-append] K byte diffs={k_diff}/{}  V byte diffs={v_diff}/{}",
        ke.len(),
        ve.len()
    );
    assert_eq!(
        k_diff, 0,
        "Q8_1 K devidx append is not bytewise equal to eager"
    );
    assert_eq!(
        v_diff, 0,
        "Q4_1 V devidx append is not bytewise equal to eager"
    );
    Ok(())
}
