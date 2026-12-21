# Purpose

`grim-models-audio` holds grim's audio architectures: Whisper ASR encoder-decoder,
Kokoro-82M TTS (StyleTTS2 + iSTFTNet + PLBert), MeanVC2 voice conversion (DiT +
conditional flow matching), and Vocos neural vocoder (ConvNeXt + iSTFT head). Each model
implements its own `grim-core` capability trait instead of pretending to be a text LLM.

# Ownership

- Maintained by the grim development team (Multica squad `Dev Team`; `Senior Dev`
  currently acts as reviewer and Git maintainer).
- Repository: `sydonayrex/grim`, default branch `main`; work lands via pull requests.
- No narrower owner is declared in this subtree.

# Skills

Inherit the root chain (`../../../TLDR.md`); keep the baseline.

- Baseline (always)
  - Source: `verification-before-completion`, `honesty`, `requirements-clarity`
  - Trigger: every task.
- Rust systems work
  - Source: `rust`
  - Trigger: any Rust change in this crate.
- ML architecture work
  - Source: `rust-ml-llm-architecture`
  - Trigger: changing model math, layer shapes, or capability traits.
- Tests
  - Source: `rust-testing`, `tdd`
  - Trigger: new behavior or a bug fix.
- GPU kernel work
  - Source: `rocm-kernels`
  - Trigger: the `rocm` feature path / cross-attention dispatch.

# Local Contracts

- Dependencies: `grim-tensor`, `grim-nn`, `grim-core`, `grim-backend-cpu`, optional
  `grim-backend-rocm`, `serde`, `serde_json`, `thiserror`. Feature
  `rocm = ["grim-backend-rocm"]`; `default = []`.
- Capability traits: `Whisper` -> `EncoderDecoderLm` (`ModalityHint::AudioEncoderDecoder`),
  `Kokoro` -> `TextToSpeechModel`, `MeanVC2` -> `VoiceConversionModel`, `Vocos` ->
  `AudioVocoder`. Only Whisper is an `EncoderDecoderLm`; the TTS, voice-conversion, and
  vocoder models are non-autoregressive and must not masquerade as `CausalLm`.
- `lib.rs` allows `clippy::too_many_arguments`, `clippy::type_complexity`, and
  `clippy::needless_range_loop` for the model code.
- `WhisperConfig` is serde-serializable. `from_hf` accepts both HuggingFace keys
  (`d_model`, `encoder_layers`, ...) and OpenAI keys (`n_audio_state`, `n_audio_layer`,
  ...); missing fields fall back to the whisper-tiny `Default`.
- Inputs are tensors, not audio files: no audio parsing or spectrogram generation here.
  Whisper expects mel spectrograms (`n_mels`) bounded by `max_audio_len`; `decode_step`
  enforces `max_text_len`.
- `.pth` / JIT-traced `.pt` weight loading is not implemented for Kokoro/MeanVC2/Vocos;
  safetensors flows through the standard provider path.
- ROCm is optional: Whisper's decoder cross-attention dispatches to
  `BackendDevice::cross_attention` under `rocm`, with a CPU path otherwise. The CPU
  backend is the default and reference path.

# Work Guidance

- Build: `cargo build -p grim-models-audio`.
- Test: `cargo test -p grim-models-audio --no-fail-fast`.
- `tests/golden_whisper_layout.rs` shells out to `cargo build --lib -p grim-models-audio`
  and fails on any "field ... is never read" warning: remove dead fields rather than
  `_`-prefixing them.
- Parse real configs with `WhisperConfig::from_hf(&serde_json::Value)`.
- `cargo test -p grim-models-audio --features rocm` selects the ROCm path (not run in
  this session).

# Verification

- Ran 2026-12-20 with rustc/cargo 1.98.0: `cargo test -p grim-models-audio --no-fail-fast`
  is green - 17 passed, 0 failed (11 lib, 3 `audio_models_test`, 2 `golden_load_shapes`,
  1 `golden_whisper_layout`).
- The `rocm` feature path was not built or run in this session.

# Child TLDR Index

No child TLDRs.
