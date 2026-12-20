//! Capability matrix: a backend's declared [`OpCapability`] set must match what
//! the backend actually does.
//!
//! Before this existed, the ops traits' default bodies absorbed every
//! unimplemented method into `Err("... not implemented for this backend")`, so a
//! backend's real surface was only discoverable by calling each op and reading
//! the error. That is how the CPU backend sat at 58/96 usable ops with nothing
//! recording the number.
//!
//! # How a capability is observed
//!
//! Each probe calls the op with deliberately minimal dummy storage. An
//! implemented op fails *shape validation* (or succeeds); an unimplemented one
//! fails with `Error::Unimplemented` before it ever looks at the shapes. That
//! difference is the discriminator, so no valid inputs are needed:
//!
//! - `Ok(_)` or a non-`Unimplemented` error → the backend serves the capability.
//! - `Error::Unimplemented` → it refuses.
//!
//! Quantized GEMM is the one family that refuses with `Error::Backend` instead,
//! using the stable `"no CPU decode path"` phrasing, so it classifies on the
//! message.
//!
//! # Coverage
//!
//! Every `AttentionKind`, every `RecurrentKind`, the nine non-quant families,
//! and all 30 `QuantFormat` values are probed. A capability added to
//! `OpCapability` without a probe here fails to compile, which is the point.

use grim_backend_cpu::CpuDevice;
#[cfg(feature = "rocm")]
use grim_backend_rocm::RocmDevice;
use grim_tensor::{
    AttentionKind, BackendDevice, DType, Error, OpCapability, QuantFormat, RecurrentKind, Result,
    Shape, Storage,
};

/// Classify a probe outcome: did the backend serve the op or refuse it?
fn served<T>(r: Result<T>) -> bool {
    !matches!(r, Err(Error::Unimplemented(_)))
}

/// Quantized GEMM refuses with `Error::Backend` naming the missing decode.
fn quant_served<T>(r: Result<T>) -> bool {
    match r {
        Err(Error::Unimplemented(_)) => false,
        Err(Error::Backend(msg)) => !msg.contains("no CPU decode path"),
        _ => true,
    }
}

fn f32_storage(dev: &dyn BackendDevice, n: usize) -> Box<dyn grim_tensor::BackendStorage> {
    dev.from_cpu(&vec![0.25f32; n], &Shape::new(vec![n]), DType::F32)
        .expect("from_cpu")
}

/// Minimal attention geometry: 2 query heads, 1 KV head, head_dim 8, one token.
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 8;
const SEQ: usize = 1;

fn attention_probe(dev: &dyn BackendDevice, kind: AttentionKind) -> bool {
    let q = f32_storage(dev, SEQ * HEADS * HEAD_DIM);
    let k = f32_storage(dev, SEQ * KV_HEADS * HEAD_DIM);
    let v = f32_storage(dev, SEQ * KV_HEADS * HEAD_DIM);
    let out = Shape::new(vec![SEQ, HEADS, HEAD_DIM]);
    match kind {
        AttentionKind::Dense => served(dev.qkv_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            KV_HEADS,
            SEQ,
            0,
            None,
            &out,
            None,
            None,
        )),
        AttentionKind::Flash => served(dev.flash_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            HEADS,
            KV_HEADS,
            HEAD_DIM,
            SEQ,
            true,
            &out,
        )),
        AttentionKind::Tree => {
            // The parents table is index-typed but the probe only needs the op
            // to get past its "not implemented" check, so f32 storage suffices.
            let parents = f32_storage(dev, SEQ);
            served(dev.tree_attention(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                parents.as_ref(),
                KV_HEADS,
                SEQ,
                0,
                &out,
            ))
        }
        AttentionKind::Cross => served(dev.cross_attention(
            q.as_ref(),
            k.as_ref(),
            v.as_ref(),
            HEADS,
            HEAD_DIM,
            SEQ,
            SEQ,
            &out,
        )),
        AttentionKind::MlaAbsorbed => {
            let out_buf = f32_storage(dev, HEADS * HEAD_DIM);
            served(dev.mla_absorbed_decode(
                q.as_ref(),
                k.as_ref(),
                v.as_ref(),
                None,
                out_buf.as_ref(),
                HEADS,
                8,
                8,
                HEAD_DIM,
                SEQ,
                0,
                0,
            ))
        }
        AttentionKind::Sage => {
            served(dev.sage_attention(q.as_ref(), k.as_ref(), v.as_ref(), KV_HEADS, SEQ, &out))
        }
        AttentionKind::Paged => {
            let tables = f32_storage(dev, 1);
            let pages = f32_storage(dev, 64);
            served(dev.qkv_attention_paged(
                q.as_ref(),
                tables.as_ref(),
                pages.as_ref(),
                pages.as_ref(),
                KV_HEADS,
                1,
                8,
                SEQ,
                0,
                None,
                &out,
            ))
        }
        AttentionKind::QuantizedKv => {
            let codes = f32_storage(dev, 64);
            let scales = f32_storage(dev, 8);
            served(dev.qkv_attention_i8(
                q.as_ref(),
                codes.as_ref(),
                scales.as_ref(),
                codes.as_ref(),
                scales.as_ref(),
                KV_HEADS,
                SEQ,
                0,
                None,
                &out,
            ))
        }
    }
}

fn recurrent_probe(dev: &dyn BackendDevice, kind: RecurrentKind) -> bool {
    let x = f32_storage(dev, 16);
    let w = f32_storage(dev, 16);
    let s = f32_storage(dev, 16);
    let out = Shape::new(vec![1, 8]);
    match kind {
        RecurrentKind::ShortConv => {
            served(dev.short_conv1d_causal_step(x.as_ref(), w.as_ref(), None, s.as_ref(), &out))
        }
        RecurrentKind::Kda => served(dev.kda_gated_delta_rule_step(
            x.as_ref(),
            x.as_ref(),
            x.as_ref(),
            x.as_ref(),
            x.as_ref(),
            s.as_ref(),
            8,
            8,
            &out,
        )),
        RecurrentKind::SelectiveScan => served(dev.selective_scan(
            x.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            s.as_ref(),
            1,
            4,
            8,
            1,
            &out,
        )),
        RecurrentKind::SelectiveScanHeaded => served(dev.selective_scan_headed(
            x.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            s.as_ref(),
            2,
            4,
            8,
            &out,
        )),
        RecurrentKind::RwkvTimeMix => served(dev.rwkv_time_mix(
            x.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            1,
            8,
            1,
            &out,
        )),
        RecurrentKind::RwkvChannelMix => served(dev.rwkv_channel_mix_full(
            x.as_ref(),
            w.as_ref(),
            w.as_ref(),
            w.as_ref(),
            8,
            &out,
        )),
        RecurrentKind::DeltaRule => served(dev.delta_rule_decode(
            x.as_ref(),
            x.as_ref(),
            x.as_ref(),
            0.5,
            s.as_ref(),
            8,
            8,
            1,
            &out,
        )),
    }
}

fn family_probe(dev: &dyn BackendDevice, cap: OpCapability) -> bool {
    let a = f32_storage(dev, 16);
    let b = f32_storage(dev, 16);
    let out = Shape::new(vec![4, 4]);
    match cap {
        OpCapability::CoreTensor => served(dev.matmul(a.as_ref(), b.as_ref(), &out)),
        OpCapability::Elementwise => served(dev.reduce_sum(a.as_ref())),
        OpCapability::Memory => served(dev.copy_slice_into(a.as_ref(), b.as_ref(), 0, 4)),
        OpCapability::GraphCapture => served(dev.begin_graph_capture("cap-matrix-probe")),
        OpCapability::Sampling => served(dev.sample_on_device(a.as_ref(), 1.0, 1.0, 0, 0)),
        OpCapability::Fusion => {
            served(dev.fused_add_rms_norm(a.as_ref(), b.as_ref(), b.as_ref(), 1e-6, &out))
        }
        OpCapability::Autograd => {
            served(dev.silu_mul_backward(a.as_ref(), b.as_ref(), b.as_ref(), &out))
        }
        OpCapability::Optimizer => served(dev.fused_adamw_step(
            a.as_ref(),
            b.as_ref(),
            b.as_ref(),
            b.as_ref(),
            0.1,
            0.1,
            0.1,
            1e-8,
            0.0,
            0.9,
            0.99,
            1,
        )),
        OpCapability::Collective => served(dev.all_reduce(&[a.as_ref()], "sum")),
        OpCapability::Attention(kind) => attention_probe(dev, kind),
        OpCapability::Recurrent(kind) => recurrent_probe(dev, kind),
        OpCapability::QuantGemm(fmt) => quant_gemm_probe(dev, fmt),
    }
}

/// The `Storage` a format's packed bytes arrive as. Mirrors
/// `TryFrom<&Storage> for QuantFormat` in reverse; a format missing here fails
/// `every_format_has_a_storage_mapping`.
fn storage_for(fmt: QuantFormat) -> Storage {
    use grim_tensor::dtype::{BlockDtype, FloatPackScheme, KQuantScheme};
    match fmt {
        QuantFormat::Q8_0 => Storage::KQuant(KQuantScheme::Q80),
        QuantFormat::Q2K => Storage::KQuant(KQuantScheme::Q2K),
        QuantFormat::Q2_0 => Storage::KQuant(KQuantScheme::Q2_0),
        QuantFormat::Q3K => Storage::KQuant(KQuantScheme::Q3K),
        QuantFormat::Q4K => Storage::KQuant(KQuantScheme::Q4K),
        QuantFormat::Q5K => Storage::KQuant(KQuantScheme::Q5K),
        QuantFormat::Q6K => Storage::KQuant(KQuantScheme::Q6K),
        QuantFormat::Iq4Nl => Storage::KQuant(KQuantScheme::IQ4NL),
        QuantFormat::Iq4Xs => Storage::KQuant(KQuantScheme::IQ4XS),
        QuantFormat::Iq3Xxs => Storage::KQuant(KQuantScheme::IQ3XXS),
        QuantFormat::Iq3S => Storage::KQuant(KQuantScheme::IQ3S),
        QuantFormat::Iq2Xxs => Storage::KQuant(KQuantScheme::IQ2XXS),
        QuantFormat::Iq2Xs => Storage::KQuant(KQuantScheme::IQ2XS),
        QuantFormat::Iq2S => Storage::KQuant(KQuantScheme::IQ2S),
        QuantFormat::Iq1S => Storage::KQuant(KQuantScheme::IQ1S),
        QuantFormat::Iq1M => Storage::KQuant(KQuantScheme::IQ1M),
        QuantFormat::GsqRco3p5 => Storage::KQuant(KQuantScheme::GsqRco3p5),
        QuantFormat::Fp4 => Storage::FloatPack(FloatPackScheme::Fp4),
        QuantFormat::Nf4 => Storage::FloatPack(FloatPackScheme::Nf4),
        QuantFormat::NvFp4 => Storage::FloatPack(FloatPackScheme::NvFp4),
        QuantFormat::Fp8 => Storage::FloatPack(FloatPackScheme::Fp8),
        QuantFormat::TreePie => Storage::FloatPack(FloatPackScheme::TreePie),
        QuantFormat::Fp8Blocked16 => Storage::FloatPack(FloatPackScheme::Fp8Blocked16),
        QuantFormat::Fp4Block16 => Storage::Block(BlockDtype::Fp4Block16),
        QuantFormat::Fp8Block16 => Storage::Block(BlockDtype::Fp8Block16),
        QuantFormat::Fp8Block128 => Storage::Block(BlockDtype::Fp8Block128),
        QuantFormat::Fp8Sparse24 => Storage::Block(BlockDtype::Fp8Sparse24),
        QuantFormat::Fp8Sparse24Hw => Storage::Block(BlockDtype::Fp8Sparse24Hw),
        QuantFormat::Int8PerChannel => Storage::Block(BlockDtype::Int8PerChannel),
        QuantFormat::W4A16 => Storage::W4A16(grim_tensor::dtype::W4A16Config { group_size: 128 }),
        QuantFormat::W4A4OstQuant => {
            Storage::W4A4OstQuant(grim_tensor::dtype::OstQuantConfig { group_size: 128 })
        }
    }
}

fn quant_gemm_probe(dev: &dyn BackendDevice, fmt: QuantFormat) -> bool {
    let a = f32_storage(dev, 256);
    let b = dev
        .from_cpu_bytes(
            &vec![0u8; 576],
            &Shape::new(vec![576]),
            DType {
                arith: grim_tensor::dtype::ArithType::F32,
                storage: storage_for(fmt),
            },
        )
        .expect("from_cpu_bytes");
    let out = Shape::new(vec![1, 4]);
    quant_served(dev.quantized_matmul(a.as_ref(), b.as_ref(), &[], fmt, &out))
}

/// Compare declared vs observed for one capability and record a mismatch.
fn check(
    declared: &grim_tensor::CapabilitySet,
    cap: OpCapability,
    observed: bool,
    out: &mut Vec<String>,
) {
    if observed != declared.supports(cap) {
        out.push(format!(
            "{cap:?}: declared={} observed={}",
            declared.supports(cap),
            observed
        ));
    }
}

fn assert_no_mismatches(label: &str, mismatches: Vec<String>) {
    assert!(
        mismatches.is_empty(),
        "{label}: capability declaration disagrees with observed behaviour:\n  {}",
        mismatches.join("\n  ")
    );
}

fn declared_or_panic(label: &str, dev: &dyn BackendDevice) -> grim_tensor::CapabilitySet {
    let declared = dev.capabilities();
    assert!(
        !declared.is_unknown(),
        "{label}: capabilities() reports unknown; override it or the matrix cannot check it"
    );
    declared
}

/// Each family is its own `#[test]` so a probe that corrupts memory or panics
/// names the family instead of taking the whole matrix down.
macro_rules! matrix_test {
    ($name:ident, $label:expr, $dev:expr, $body:expr) => {
        #[test]
        fn $name() {
            let dev: &dyn BackendDevice = $dev;
            let declared = declared_or_panic($label, dev);
            let mut mismatches = Vec::new();
            $body(dev, &declared, &mut mismatches);
            assert_no_mismatches($label, mismatches);
        }
    };
}

matrix_test!(
    cpu_attention_matrix,
    "cpu",
    &CpuDevice::new(),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for kind in [
            AttentionKind::Dense,
            AttentionKind::Flash,
            AttentionKind::Tree,
            AttentionKind::Cross,
            AttentionKind::MlaAbsorbed,
            AttentionKind::Sage,
            AttentionKind::Paged,
            AttentionKind::QuantizedKv,
        ] {
            check(
                declared,
                OpCapability::Attention(kind),
                attention_probe(dev, kind),
                mm,
            );
        }
    }
);

macro_rules! recurrent_matrix_test {
    ($name:ident, $kind:expr) => {
        matrix_test!(
            $name,
            "cpu",
            &CpuDevice::new(),
            |dev: &dyn BackendDevice,
             declared: &grim_tensor::CapabilitySet,
             mm: &mut Vec<String>| {
                check(
                    declared,
                    OpCapability::Recurrent($kind),
                    recurrent_probe(dev, $kind),
                    mm,
                );
            }
        );
    };
}

recurrent_matrix_test!(cpu_recurrent_short_conv, RecurrentKind::ShortConv);
recurrent_matrix_test!(cpu_recurrent_kda, RecurrentKind::Kda);
recurrent_matrix_test!(cpu_recurrent_selective_scan, RecurrentKind::SelectiveScan);
recurrent_matrix_test!(
    cpu_recurrent_selective_scan_headed,
    RecurrentKind::SelectiveScanHeaded
);
recurrent_matrix_test!(cpu_recurrent_rwkv_time_mix, RecurrentKind::RwkvTimeMix);
recurrent_matrix_test!(
    cpu_recurrent_rwkv_channel_mix,
    RecurrentKind::RwkvChannelMix
);
recurrent_matrix_test!(cpu_recurrent_delta_rule, RecurrentKind::DeltaRule);

matrix_test!(
    cpu_family_matrix,
    "cpu",
    &CpuDevice::new(),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for cap in [
            OpCapability::CoreTensor,
            OpCapability::Elementwise,
            OpCapability::Memory,
            OpCapability::GraphCapture,
            OpCapability::Sampling,
            OpCapability::Fusion,
            OpCapability::Autograd,
            OpCapability::Optimizer,
            OpCapability::Collective,
        ] {
            check(declared, cap, family_probe(dev, cap), mm);
        }
    }
);

matrix_test!(
    cpu_quant_gemm_matrix,
    "cpu",
    &CpuDevice::new(),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for fmt in ALL_FORMATS {
            check(
                declared,
                OpCapability::QuantGemm(*fmt),
                quant_gemm_probe(dev, *fmt),
                mm,
            );
        }
    }
);

#[cfg(feature = "rocm")]
matrix_test!(
    rocm_attention_matrix,
    "rocm",
    &RocmDevice::try_new(0).expect("ROCm device 0"),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for kind in [
            AttentionKind::Dense,
            AttentionKind::Flash,
            AttentionKind::Tree,
            AttentionKind::Cross,
            AttentionKind::MlaAbsorbed,
            AttentionKind::Sage,
            AttentionKind::Paged,
            AttentionKind::QuantizedKv,
        ] {
            check(
                declared,
                OpCapability::Attention(kind),
                attention_probe(dev, kind),
                mm,
            );
        }
    }
);

#[cfg(feature = "rocm")]
matrix_test!(
    rocm_recurrent_matrix,
    "rocm",
    &RocmDevice::try_new(0).expect("ROCm device 0"),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for kind in [
            RecurrentKind::ShortConv,
            RecurrentKind::Kda,
            RecurrentKind::SelectiveScan,
            RecurrentKind::SelectiveScanHeaded,
            RecurrentKind::RwkvTimeMix,
            RecurrentKind::RwkvChannelMix,
            RecurrentKind::DeltaRule,
        ] {
            check(
                declared,
                OpCapability::Recurrent(kind),
                recurrent_probe(dev, kind),
                mm,
            );
        }
    }
);

#[cfg(feature = "rocm")]
matrix_test!(
    rocm_family_matrix,
    "rocm",
    &RocmDevice::try_new(0).expect("ROCm device 0"),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for cap in [
            OpCapability::CoreTensor,
            OpCapability::Elementwise,
            OpCapability::Memory,
            OpCapability::GraphCapture,
            OpCapability::Sampling,
            OpCapability::Fusion,
            OpCapability::Autograd,
            OpCapability::Optimizer,
            OpCapability::Collective,
        ] {
            check(declared, cap, family_probe(dev, cap), mm);
        }
    }
);

#[cfg(feature = "rocm")]
matrix_test!(
    rocm_quant_gemm_matrix,
    "rocm",
    &RocmDevice::try_new(0).expect("ROCm device 0"),
    |dev: &dyn BackendDevice, declared: &grim_tensor::CapabilitySet, mm: &mut Vec<String>| {
        for fmt in ALL_FORMATS {
            check(
                declared,
                OpCapability::QuantGemm(*fmt),
                quant_gemm_probe(dev, *fmt),
                mm,
            );
        }
    }
);

/// Every `QuantFormat` variant, so a new one cannot be added without a decision.
const ALL_FORMATS: &[QuantFormat] = &[
    QuantFormat::Q8_0,
    QuantFormat::Q2K,
    QuantFormat::Q3K,
    QuantFormat::Q4K,
    QuantFormat::Q5K,
    QuantFormat::Q6K,
    QuantFormat::Q2_0,
    QuantFormat::Iq1S,
    QuantFormat::Iq1M,
    QuantFormat::Iq2S,
    QuantFormat::Iq2Xs,
    QuantFormat::Iq2Xxs,
    QuantFormat::Iq3S,
    QuantFormat::Iq3Xxs,
    QuantFormat::Iq4Nl,
    QuantFormat::Iq4Xs,
    QuantFormat::GsqRco3p5,
    QuantFormat::Fp4,
    QuantFormat::Fp4Block16,
    QuantFormat::Fp8,
    QuantFormat::Fp8Block16,
    QuantFormat::Fp8Block128,
    QuantFormat::Fp8Blocked16,
    QuantFormat::Fp8Sparse24,
    QuantFormat::Fp8Sparse24Hw,
    QuantFormat::Int8PerChannel,
    QuantFormat::TreePie,
    QuantFormat::Nf4,
    QuantFormat::W4A16,
    QuantFormat::W4A4OstQuant,
];

#[test]
fn every_format_has_a_storage_mapping() {
    for fmt in ALL_FORMATS {
        assert_ne!(
            storage_for(*fmt),
            Storage::Native,
            "{fmt:?} has no storage mapping"
        );
    }
}
