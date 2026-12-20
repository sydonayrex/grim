//! Model checkpoint parsers, tokenizers, metadata headers, and format converters (.gguf, .safetensors, .grim).

pub mod awq;
pub mod bank;
pub mod bolt_on;
pub mod convert;
pub mod format;
/// `.grim` container v2: 128-byte header, tagged tensor descriptors, TLV
/// extensions and the four-kind sidecar directory.
pub mod format_v2;
pub mod ftw;
/// Fusion-pattern detection over checkpoint tensor names (folded in from
/// the former grim-tensor-graph crate; `GrimFusionOp` lives here).
pub mod fusion;
pub mod gguf;
pub mod graft_mtp;
pub mod imatrix;
pub mod gptq;
pub mod mmap_drop;
pub mod onnx;
pub mod ostquant;
pub mod prism_hadamard;
pub mod safetensors;
pub mod spec;
pub mod tokenizer;
pub mod torch;
pub mod tprov;
/// WI-R6: training-state `.grim.train` sidecar (adapters, optimizer, error matrix).
pub mod train;
pub mod weight_format;

pub use awq::{AwqConfig, AwqProvider, AwqTensorInfo, pack_awq_group_int};
pub use ftw::{FtwDirectLoader, FtwHeader, FtwHostBank, FtwQuantFormat};
pub use fusion::{FusionGroup, TensorGraphIr, build_transformer_ir};
pub use ostquant::{OstQuantMetadata, OstQuantProvider, OstQuantTensorInfo, pack_ostquant_native};
pub use torch::{PthProvider, TorchTensorEntry};

pub use convert::{
    GpuDequant, ToolkitProducer, ToolkitQuantFormat, classify_toolkit_tensor, convert_gguf_to_grim,
    convert_to_grim, convert_to_grim_with_dequant, detect_toolkit_producer,
    detect_toolkit_producer_from_gguf, reframe_toolkit_bytes, toolkit_to_provenance,
    toolkit_to_storage,
};
pub use format::normals_packed_size;
pub use format::{
    FUCKING_SORCERY, GrimFile, GrimHeader, GrimTensorEntry, WaveSize, normals_packed_size_for_wave,
    pack_row_bpw, pack_row_bpw_for_wave,
};
pub use gguf::{
    GGUF_MAGIC, GGUF_VERSION, GgufDType, GgufFile, GgufTensorInfo, GgufValue, GrimFusionOp,
    GrimLayoutHint, GrimMetadata, GrimQuantOverride, GrimRocmlProfile, GrimTrainQuantMode,
    read_gguf,
};
pub use onnx::OnnxProvider;
pub use spec::{BackupLayer, GrimTensorExt, LayoutHintTag, PayloadCompression};
pub use tokenizer::GgufTokenizer;
pub use tokenizer::{
    ChatMessage, FunctionDef, FunctionName, ToolCallMsg, ToolChoice, ToolDef, render_chat_template,
    render_messages_or_last, render_messages_or_last_with_tools, render_turn_boundaries,
    sanitize_jinja_template,
};
pub use tprov::GgufProvider;
pub use tprov::GrimProvider;
pub use train::{TrainFpFormat, TrainState};
pub use weight_format::{
    ModelFootprint, ParseWeightFormatError, QuantModeHint, WeightFormat, estimate_vram_bytes,
};
