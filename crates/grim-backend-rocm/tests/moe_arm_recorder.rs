//! T1 arm recorder: with `GRIM_TRACE_ARM=1`, a MoE launcher's recorded ring
//! entry is RED-checkable - pointing the launcher at another arm than the one
//! it dispatched must make the check fail.
//!
//! RUN (GPU):
//!   GRIM_GPU_TEST=1 GRIM_RUN_GPU_TEST=1 GRIM_TRACE_ARM=1 \
//!   cargo test --release -p grim-backend-rocm --test moe_arm_recorder \
//!     -- --include-ignored --nocapture

use grim_backend_rocm::device::routing::moe_arm;
use grim_backend_rocm::device::routing::moe_arm::{Arm, Launcher, MoePath};
use grim_backend_rocm::device::util::gpu_test_lock;
use grim_backend_rocm::{BackendStorage, MemoryOps, RocmDevice, RocmStorage};
use grim_tensor::Shape;
use grim_tensor::dtype::{ArithType, DType, Storage as DTypeStorage};

fn upload(
    dev: &RocmDevice,
    bytes: &[u8],
    arith: ArithType,
    shape: Shape,
) -> Box<dyn BackendStorage> {
    dev.from_cpu_bytes(
        bytes,
        &shape,
        DType {
            arith,
            storage: DTypeStorage::Native,
        },
    )
    .expect("upload")
}

fn upload_f32(dev: &RocmDevice, data: &[f32], shape: Shape) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    upload(dev, &bytes, ArithType::F32, shape)
}

fn upload_u32(dev: &RocmDevice, data: &[u32], shape: Shape) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    upload(dev, &bytes, ArithType::U32, shape)
}

/// Upload a device pointer table (`unsigned long long*` in the kernels).
/// `ArithType::I64` is the 8-byte native slot; the bit pattern is what matters.
fn upload_u64(dev: &RocmDevice, data: &[u64], shape: Shape) -> Box<dyn BackendStorage> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    upload(dev, &bytes, ArithType::I64, shape)
}

fn dev_ptr(s: &dyn BackendStorage) -> u64 {
    as_rocm(s).device_ptr_u64().expect("device ptr")
}

/// Shared GPU-test preamble: skip without the env, require the ring, take the
/// GPU lock and open device 0.
fn gpu_ring_setup() -> Option<(RocmDevice, std::sync::MutexGuard<'static, ()>)> {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return None;
    }
    assert!(
        moe_arm::enabled(),
        "this test must run with GRIM_TRACE_ARM=1 (the arm ring is otherwise inert)"
    );
    let lock = grim_backend_rocm::device::util::take_gpu_test_lock_logged();
    let dev = RocmDevice::try_new(0).expect("RocmDevice");
    Some((dev, lock))
}

fn as_rocm(s: &dyn BackendStorage) -> &RocmStorage {
    s.as_any()
        .downcast_ref::<RocmStorage>()
        .expect("RocmStorage")
}

#[test]
#[ignore = "GPU: needs a ROCm device and GRIM_TRACE_ARM=1"]
fn launcher_ring_entry_is_red_checkable() {
    if !grim_backend_rocm::gpu_test_enabled() {
        eprintln!("[SKIP] requires GRIM_RUN_GPU_TEST=1 + GPU");
        return;
    }
    assert!(
        moe_arm::enabled(),
        "this test must run with GRIM_TRACE_ARM=1 (the arm ring is otherwise inert)"
    );
    let _lock = gpu_test_lock();
    let dev = RocmDevice::try_new(0).expect("RocmDevice");

    const HIDDEN: usize = 64;
    const INTER: usize = 32;
    const BATCH: usize = 1;
    const PAIRS: usize = 1;

    let act = upload_f32(
        &dev,
        &[0.25f32; BATCH * HIDDEN],
        Shape::new(vec![BATCH, HIDDEN]),
    );
    let gate = upload_f32(
        &dev,
        &[0.01f32; INTER * HIDDEN],
        Shape::new(vec![INTER, HIDDEN]),
    );
    let up = upload_f32(
        &dev,
        &[0.02f32; INTER * HIDDEN],
        Shape::new(vec![INTER, HIDDEN]),
    );
    let down = upload_f32(
        &dev,
        &[0.03f32; HIDDEN * INTER],
        Shape::new(vec![HIDDEN, INTER]),
    );
    let tok = upload_u32(&dev, &[0u32; PAIRS], Shape::new(vec![PAIRS]));
    let exp = upload_u32(&dev, &[0u32; PAIRS], Shape::new(vec![PAIRS]));
    let wts = upload_f32(&dev, &[1.0f32; PAIRS], Shape::new(vec![PAIRS]));
    let out = upload_f32(
        &dev,
        &[0.0f32; BATCH * HIDDEN],
        Shape::new(vec![BATCH, HIDDEN]),
    );

    dev.moe_fused_dispatch_resident_routing_into(
        as_rocm(act.as_ref()),
        gate.as_ref(),
        up.as_ref(),
        down.as_ref(),
        as_rocm(tok.as_ref()),
        as_rocm(exp.as_ref()),
        as_rocm(wts.as_ref()),
        PAIRS,
        as_rocm(out.as_ref()),
        HIDDEN,
        INTER,
        1.0,
    )
    .expect("resident routing launch");

    // The launcher recorded its declared arm (path is Unspecified until the
    // T2 mode guard lands).
    let entry = moe_arm::check_last(Launcher::FusedDispatchResidentRoutingInto)
        .expect("launcher must record its declared arm");
    assert_eq!(entry.arm, Arm::FusedDispatch);
    assert_eq!(entry.path, MoePath::Unspecified);
    assert_eq!(entry.m, PAIRS as u32);
    assert!(entry.seq > 0, "ring entry must carry a launch sequence");

    // Point the same launcher at another arm: the ring must report RED.
    let mismatch = moe_arm::check_last_as(
        Launcher::FusedDispatchResidentRoutingInto,
        Arm::FusedDispatchCta,
    )
    .expect_err("pointing the launcher at another arm must be RED");
    assert_eq!(
        mismatch.launcher,
        Launcher::FusedDispatchResidentRoutingInto
    );
    assert_eq!(mismatch.expected, Arm::FusedDispatchCta);
    assert_eq!(mismatch.recorded, Arm::FusedDispatch);
    assert_eq!(mismatch.seq, entry.seq);
}

// -- W2 (lane A2b): the remaining MoE launchers -------------------------------

const HIDDEN: usize = 64;
const INTER: usize = 32;

/// `dot4` MoE GEMV: the grouped launchers record the chosen format in `fmt`
/// and the total routed slots in `m`; gate+up records its fused arm.
#[test]
#[ignore = "GPU: needs a ROCm device and GRIM_TRACE_ARM=1"]
fn dot4_moe_gemv_launchers_record_their_arms() {
    let Some((dev, _lock)) = gpu_ring_setup() else {
        return;
    };

    const K: usize = 256; // one IQ3_S / Q4K superblock
    const N: usize = 4; // one dot4 column group
    let act = upload(
        &dev,
        &[1u8; 8 * 36], // K/32 q8_1 blocks
        ArithType::U8,
        Shape::new(vec![8 * 36]),
    );
    // One expert bank, laid out [N, K]; big enough for the largest block size.
    let bank = upload(&dev, &[0u8; 1024], ArithType::U8, Shape::new(vec![1024]));
    let bank_ptr = dev_ptr(bank.as_ref());
    let b_ptrs = upload_u64(&dev, &[bank_ptr, 0, 0, 0, 0, 0, 0, 0], Shape::new(vec![8]));
    let experts = upload_u32(&dev, &[0u32], Shape::new(vec![1]));
    let out = upload_f32(&dev, &[0.0f32; N], Shape::new(vec![1, N]));

    // fmt 0 = IQ3_S.
    dev.launch_dot4_moe_grouped_batched(
        0,
        as_rocm(act.as_ref()),
        as_rocm(b_ptrs.as_ref()),
        as_rocm(experts.as_ref()),
        as_rocm(out.as_ref()),
        1,
        1,
        N,
        K,
        false,
    )
    .expect("dot4 MoE grouped launch");
    let entry = moe_arm::check_last(Launcher::Dot4MoeGroupedBatched)
        .expect("dot4 MoE grouped must record its arm");
    assert_eq!(entry.arm, Arm::Dot4MoeGrouped);
    assert_eq!(entry.fmt, moe_arm::fmt::kq(0, moe_arm::fmt::KQ_UNKNOWN));
    assert_eq!(entry.m, 1, "m is the total routed slots (rows * top_k)");
    assert_eq!(entry.path, MoePath::Unspecified);

    // fmt 1 = Q4K: the format id must reach the ring unchanged.
    dev.launch_dot4_moe_grouped_batched(
        1,
        as_rocm(act.as_ref()),
        as_rocm(b_ptrs.as_ref()),
        as_rocm(experts.as_ref()),
        as_rocm(out.as_ref()),
        1,
        1,
        N,
        K,
        false,
    )
    .expect("dot4 MoE grouped Q4K launch");
    let entry = moe_arm::check_last(Launcher::Dot4MoeGroupedBatched)
        .expect("dot4 MoE grouped must record its arm");
    assert_eq!(entry.fmt, moe_arm::fmt::kq(1, moe_arm::fmt::KQ_UNKNOWN));

    let out_gate = upload_f32(&dev, &[0.0f32; N], Shape::new(vec![1, N]));
    let out_up = upload_f32(&dev, &[0.0f32; N], Shape::new(vec![1, N]));
    dev.launch_dot4_moe_gate_up_grouped_batched(
        0,
        as_rocm(act.as_ref()),
        as_rocm(b_ptrs.as_ref()),
        as_rocm(b_ptrs.as_ref()),
        as_rocm(experts.as_ref()),
        as_rocm(out_gate.as_ref()),
        as_rocm(out_up.as_ref()),
        1,
        1,
        N,
        K,
    )
    .expect("dot4 MoE gate+up launch");
    let entry = moe_arm::check_last(Launcher::Dot4MoeGateUpGroupedBatched)
        .expect("dot4 MoE gate+up must record its arm");
    assert_eq!(entry.arm, Arm::Dot4MoeGateUp);
    assert_eq!(entry.fmt, moe_arm::fmt::kq(0, moe_arm::fmt::KQ_UNKNOWN));
    assert_eq!(entry.m, 1);
}

/// The ScytheRing on-device MoE enqueue records its launch (m = num_tokens).
#[test]
#[ignore = "GPU: needs a ROCm device and GRIM_TRACE_ARM=1"]
fn scythe_enqueue_dynamic_moe_records_its_arm() {
    let Some((dev, _lock)) = gpu_ring_setup() else {
        return;
    };

    const CAPACITY: u32 = 64;
    let slots = upload(
        &dev,
        &[0u8; CAPACITY as usize * 64],
        ArithType::U8,
        Shape::new(vec![CAPACITY as usize * 64]),
    );
    let head = upload_u32(&dev, &[0u32], Shape::new(vec![1]));
    let desc = upload(&dev, &[0u8; 96], ArithType::U8, Shape::new(vec![96]));
    let head_ptr = dev_ptr(head.as_ref());
    let desc_ptr = dev_ptr(desc.as_ref());

    grim_backend_rocm::kernels::qkv_attention::launch_scythe_enqueue_dynamic_moe(
        &dev,
        slots.as_ref(),
        CAPACITY,
        head_ptr,
        desc_ptr,
        HIDDEN as u32,
        INTER as u32,
        1, // num_tokens
        32,
        8,
        2,
        0,
        1.0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    .expect("scythe enqueue launch");

    let entry = moe_arm::check_last(Launcher::ScytheEnqueueDynamicMoe)
        .expect("scythe enqueue must record its arm");
    assert_eq!(entry.arm, Arm::ScytheDynamicMoe);
    assert_eq!(entry.fmt, moe_arm::fmt::UNSPECIFIED);
    assert_eq!(entry.m, 1, "m is the enqueued token count");
}

/// The inkling2 MoE expert helper kernels (SwiGLU/softcap, gather, scatter-add)
/// record their launches; they are fixed pipeline stages, so they share the
/// helper arm and are told apart by the launcher.
#[test]
#[ignore = "GPU: needs a ROCm device and GRIM_TRACE_ARM=1"]
fn inkling2_moe_helpers_record_their_arms() {
    let Some((dev, _lock)) = gpu_ring_setup() else {
        return;
    };

    let x_all = upload_f32(&dev, &[0.5f32; 2 * HIDDEN], Shape::new(vec![2, HIDDEN]));
    let tok = upload_f32(&dev, &[1.0f32], Shape::new(vec![1]));
    let weights = upload_f32(&dev, &[1.0f32], Shape::new(vec![1]));
    let acc = upload_f32(&dev, &[0.0f32; 2 * HIDDEN], Shape::new(vec![2, HIDDEN]));
    let gu = upload_f32(&dev, &[0.1f32; 2 * INTER], Shape::new(vec![1, 2 * INTER]));

    let (_g, _h) = dev
        .inkling2_moe_gather(x_all.as_ref(), tok.as_ref(), 0, 1, HIDDEN)
        .expect("moe gather");
    let entry = moe_arm::check_last(Launcher::Inkling2MoeGather)
        .expect("inkling2 gather must record its arm");
    assert_eq!(entry.arm, Arm::Inkling2MoeHelper);
    assert_eq!(entry.fmt, moe_arm::fmt::F32);
    assert_eq!(entry.m, 1);

    let (_h, _hh) = dev
        .inkling2_moe_swiglu_softcap(gu.as_ref(), 1, INTER, 1.0, 30.0, 30.0, false)
        .expect("moe swiglu");
    let entry = moe_arm::check_last(Launcher::Inkling2MoeSwigluSoftcap)
        .expect("inkling2 swiglu must record its arm");
    assert_eq!(entry.arm, Arm::Inkling2MoeHelper);
    assert_eq!(entry.fmt, moe_arm::fmt::F32);
    assert_eq!(entry.m, 1);

    let _q = dev
        .inkling2_moe_swiglu_softcap_q8_1(gu.as_ref(), 1, INTER, 1.0, 30.0, 30.0, false)
        .expect("moe swiglu q8_1");
    let entry = moe_arm::check_last(Launcher::Inkling2MoeSwigluSoftcapQ81)
        .expect("inkling2 swiglu q8_1 must record its arm");
    assert_eq!(entry.arm, Arm::Inkling2MoeHelper);
    assert_eq!(entry.fmt, moe_arm::fmt::F32);
    assert_eq!(entry.m, 1);

    dev.inkling2_moe_scatter_add_inplace(
        acc.as_ref(),
        tok.as_ref(),
        weights.as_ref(),
        acc.as_ref(),
        0,
        1,
        HIDDEN,
        1.0,
    )
    .expect("moe scatter add");
    let entry = moe_arm::check_last(Launcher::Inkling2MoeScatterAdd)
        .expect("inkling2 scatter-add must record its arm");
    assert_eq!(entry.arm, Arm::Inkling2MoeHelper);
    assert_eq!(entry.fmt, moe_arm::fmt::F32);
    assert_eq!(entry.m, 1);
}
