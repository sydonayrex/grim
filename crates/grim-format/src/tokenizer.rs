use crate::gguf::GgufValue;
use grim_tensor::error::{Error, Result};
use std::collections::HashMap;

#[derive(Clone)]
pub struct GgufTokenizer {
    pub tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub scores: Option<Vec<f32>>,
    pub model_type: String,
    /// BPE merge ranks: maps a "tokenA tokenB" pair string to its rank
    /// (lower = higher priority). Populated from HF tokenizer.json merges.
    pub bpe_merges: Option<HashMap<String, u32>>,
    /// GPT-2 byte-to-unicode lookup table for byte-level BPE decode.
    /// Maps unicode char code → original byte value.
    pub byte_decoder: Option<HashMap<char, u8>>,
    /// EOS token ID if available from tokenizer metadata
    pub eos_token_id: Option<u32>,
    /// BOS token ID if available from tokenizer metadata (`tokenizer.ggml.bos_token_id`).
    pub bos_token_id: Option<u32>,
    /// Whether the tokenizer should prepend a BOS token (`tokenizer.ggml.add_bos_token`).
    pub add_bos_token: bool,
    /// UNK token ID if available from tokenizer metadata
    pub unk_token_id: Option<u32>,
    /// Jinja chat template extracted from GGUF `tokenizer.chat_template`, if present.
    /// Drives instruction-tuned prompt formatting in the CLI/server prompt path.
    pub chat_template: Option<String>,
    /// Model architecture name (e.g. "lfm2", "qwen2", "llama").
    pub architecture: Option<String>,
    /// The checkpoint's declared pre-tokenizer name (`tokenizer.ggml.pre`,
    /// e.g. "qwen35", "gpt-4o", "pixtral", "llama-bpe").
    ///
    /// This is the exact byte split the vocabulary was trained with, so it
    /// outranks [`Self::architecture`], which is only a family hint used when
    /// the file declares nothing. See [`PreTokenizer::resolve`].
    pub pre: Option<String>,
    /// Tokens the GGUF marks as added / control through `tokenizer.ggml.token_type`
    /// (llama.cpp `llama_token_type`: CONTROL, USER_DEFINED, UNKNOWN, BYTE).
    ///
    /// These must be matched as WHOLE tokens and never merged with their
    /// neighbours. Many GGUFs — Xing4.0 among them — carry neither a
    /// `tokenizer.ggml.added_tokens` array nor a `merges` array, so the token
    /// type is the ONLY place the control vocabulary is recorded. Without it
    /// `<_system>` shatters into `<` `_` `system` `>`, and the model is fed a
    /// structurally different prompt than the one it was trained on.
    pub added_tokens: Vec<String>,
}

impl Default for GgufTokenizer {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            token_to_id: HashMap::new(),
            scores: None,
            model_type: "bpe".into(),
            bpe_merges: None,
            byte_decoder: None,
            eos_token_id: None,
            bos_token_id: None,
            add_bos_token: false,
            unk_token_id: None,
            chat_template: None,
            architecture: None,
            pre: None,
            added_tokens: Vec::new(),
        }
    }
}

/// The BPE pre-tokenizer a vocabulary declares.
///
/// Resolution order is the checkpoint's own declaration
/// (`tokenizer.ggml.pre`) first, and the architecture name only as a fallback
/// when the file declares nothing: an architecture is a family hint, while
/// `pre` is the exact split the vocabulary was trained with. A family that
/// reuses an architecture name with a different tokenizer would otherwise get
/// wrong byte splits silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizer {
    /// GPT-2 pattern: `'s|'t|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    Gpt2,
    /// Qwen2/Qwen3 pattern: case-insensitive contractions, single digits, and
    /// a `[\r\n]*` punctuation tail.
    Qwen2,
    /// Qwen3.5 pattern: [`Self::Qwen2`] with `[\p{L}\p{M}]`, so combining marks
    /// stay attached to their base letter.
    Qwen35,
    /// GPT-4o/o200k pattern: upper/lower case runs with an optional
    /// contraction suffix, 1-3 digit groups and a `[\r\n/]*` punctuation tail.
    Gpt4o,
    /// Pixtral pattern: the GPT-4o case-run shape without contractions and
    /// with single digits.
    Pixtral,
}

impl PreTokenizer {
    /// Resolve from the declared `pre` name, falling back to the architecture
    /// only when `pre` is absent.
    ///
    /// Declared names without an exact implementation here keep the generic
    /// GPT-2 split rather than re-deriving from the architecture: the file said
    /// what it wants, and guessing something else would be the same silent
    /// wrong-split bug in a different direction.
    pub fn resolve(pre: Option<&str>, architecture: Option<&str>) -> Self {
        if let Some(pre) = pre {
            return match pre.to_ascii_lowercase().as_str() {
                "gpt-4o" => Self::Gpt4o,
                "pixtral" => Self::Pixtral,
                "qwen2" => Self::Qwen2,
                "qwen35" => Self::Qwen35,
                // Qwen4 declares its own name but keeps the Qwen single-digit
                // split; without this arm a declared "qwen4" would fall to the
                // GPT-2 default and regress the architecture fallback it had.
                "qwen4" => Self::Qwen2,
                _ => Self::Gpt2,
            };
        }
        match architecture {
            Some(a) if a.eq_ignore_ascii_case("qwen35") => Self::Qwen35,
            Some(a) if a.to_ascii_lowercase().starts_with("qwen") => Self::Qwen2,
            _ => Self::Gpt2,
        }
    }
}

impl GgufTokenizer {
    /// The pre-tokenizer this vocabulary declares, resolved from
    /// `tokenizer.ggml.pre` with the architecture as a fallback only when the
    /// file declares nothing (see [`PreTokenizer::resolve`]).
    pub fn pre_tokenizer(&self) -> PreTokenizer {
        PreTokenizer::resolve(self.pre.as_deref(), self.architecture.as_deref())
    }

    /// Collect the control / added vocabulary from `tokenizer.ggml.token_type`.
    ///
    /// llama.cpp's `llama_token_type` (llama.h):
    /// `UNDEFINED = 0, NORMAL = 1, UNKNOWN = 2, CONTROL = 3, USER_DEFINED = 4,
    /// UNUSED = 5, BYTE = 6`. Its `special_tokens_cache` — the set the
    /// tokenizer partitions text on before any BPE or SPM work — is built from
    /// everything that is not `NORMAL`/`UNDEFINED`/`UNUSED`. `BYTE` is excluded
    /// here because it names raw byte pieces, not a control surface, and
    /// admitting it would let a single byte swallow real text.
    fn added_tokens_from_types(
        metadata: &HashMap<String, GgufValue>,
        tokens: &[String],
    ) -> Vec<String> {
        let Some(types) = metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
        else {
            return Vec::new();
        };
        if types.len() != tokens.len() {
            // A length mismatch means the two arrays do not describe the same
            // vocabulary. Guessing here would silently mis-slice every id
            // after the divergence, so take nothing.
            return Vec::new();
        }
        tokens
            .iter()
            .zip(types)
            .filter(|(_, ty)| {
                let t = ty
                    .as_i32()
                    .or_else(|| ty.as_u32().map(|v| v as i32))
                    .unwrap_or(1);
                matches!(t, 2 | 3 | 4)
            })
            .map(|(tok, _)| tok.clone())
            .collect()
    }

    /// Return pad token ID if found, otherwise default to 0.
    pub fn pad_token_id(&self) -> u32 {
        self.token_to_id
            .get("<|pad|>")
            .or_else(|| self.token_to_id.get("<pad>"))
            .copied()
            .unwrap_or(0)
    }

    /// Return UNK token ID if configured or present in vocabulary, defaulting to 0.
    pub fn unk_token_id(&self) -> u32 {
        self.unk_token_id
            .or_else(|| self.token_to_id.get("<unk>").copied())
            .or_else(|| self.token_to_id.get("<|unk|>").copied())
            .or_else(|| self.token_to_id.get("<|unknown|>").copied())
            .unwrap_or(0)
    }

    /// Load a tokenizer from a HuggingFace `tokenizer.json` file.
    /// Supports BPE and WordLevel model types.
    pub fn from_hf_json(path: &str) -> Result<Self> {
        if std::env::var_os("GRIM_TOKENIZER_TRACE").is_some() {
            eprintln!("[tok-trace] from_hf_json path ({} bytes): {path}", path.len());
        }
        // Accept the JSON text itself as well as a path to it: some callers
        // already hold the file's content, and passing it here used to fail
        // with ENAMETOOLONG ("failed to read tokenizer.json").
        let content = if path.trim_start().starts_with('{') {
            path.to_string()
        } else {
            std::fs::read_to_string(path)
                .map_err(|e| Error::Backend(format!("failed to read tokenizer.json: {e}")))?
        };
        let root: serde_json::Value = serde_json::from_str(&content)
            .map_err(|e| Error::Backend(format!("failed to parse tokenizer.json: {e}")))?;

        let model = root
            .get("model")
            .ok_or_else(|| Error::Backend("tokenizer.json missing 'model' key".into()))?;
        let model_type = model
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("bpe")
            .to_lowercase();

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| Error::Backend("tokenizer.json missing model.vocab".into()))?;

        let vocab_size = vocab_obj.len();
        let mut id_to_token = vec![String::new(); vocab_size];
        let mut token_to_id = HashMap::with_capacity(vocab_size);

        for (token, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .ok_or_else(|| Error::Backend("vocab ID is not an integer".into()))?
                as usize;
            if id < vocab_size {
                id_to_token[id] = token.clone();
            }
            token_to_id.insert(token.clone(), id as u32);
        }

        // Merge added_tokens (special tokens) that may not be in model.vocab.
        // Their contents are ALSO the control surface this tokenizer must
        // partition text on before any BPE work — a HF container declares them
        // inline here, where a GGUF only records them via `token_type`.
        let mut hf_added: Vec<String> = Vec::new();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added {
                let content = entry.get("content").and_then(|v| v.as_str());
                let id = entry.get("id").and_then(|v| v.as_u64());
                if let (Some(t), Some(id)) = (content, id) {
                    let id = id as usize;
                    if id >= id_to_token.len() {
                        id_to_token.resize(id + 1, String::new());
                    }
                    id_to_token[id] = t.to_string();
                    token_to_id.insert(t.to_string(), id as u32);
                    hf_added.push(t.to_string());
                }
            }
        }

        // Trim trailing empty entries
        while id_to_token.last().is_some_and(|s| s.is_empty()) {
            id_to_token.pop();
        }

        // Parse BPE merges from HF tokenizer.json (for BPE model type).
        // Merges are stored as an array of [tokenA, tokenB] pairs.
        let bpe_merges = if model_type == "bpe" {
            model.get("merges").and_then(|v| v.as_array()).map(|arr| {
                let mut map = HashMap::with_capacity(arr.len());
                for (rank, entry) in arr.iter().enumerate() {
                    // Merges can be either ["tokenA", "tokenB"] arrays
                    // or "tokenA tokenB" strings.
                    let pair = if let Some(pair_arr) = entry.as_array() {
                        if pair_arr.len() == 2 {
                            format!(
                                "{} {}",
                                pair_arr[0].as_str().unwrap_or(""),
                                pair_arr[1].as_str().unwrap_or("")
                            )
                        } else {
                            continue;
                        }
                    } else if let Some(s) = entry.as_str() {
                        s.to_string()
                    } else {
                        continue;
                    };
                    map.insert(pair, rank as u32);
                }
                map
            })
        } else {
            None
        };

        let unk_token_id = token_to_id
            .get("<unk>")
            .or_else(|| token_to_id.get("<|unk|>"))
            .or_else(|| token_to_id.get("<|unknown|>"))
            .copied();

        let eos_token_id = token_to_id
            .get("</s>")
            .or_else(|| token_to_id.get("<|endoftext|>"))
            .or_else(|| token_to_id.get("<|im_end|>"))
            .or_else(|| token_to_id.get("<|eos|>"))
            .or_else(|| token_to_id.get("<eos>"))
            .or_else(|| token_to_id.get("<end_of_turn>"))
            .or_else(|| token_to_id.get("<|eot_id|>"))
            .copied();

        let bos_token_id = token_to_id
            .get("<s>")
            .or_else(|| token_to_id.get("<|startoftext|>"))
            .or_else(|| token_to_id.get("<|im_start|>"))
            .or_else(|| token_to_id.get("<|bos|>"))
            .or_else(|| token_to_id.get("<bos>"))
            .copied();

        // Sibling HF files refine the defaults above: `tokenizer_config.json`
        // carries the AUTHORITATIVE eos/bos tokens (the fallback chain can land on
        // a model's pad token — e.g. Inkling's `<|endoftext|>` is its pad while its
        // real EOS is `<|content_model_end_sampling|>`), and the chat template
        // lives in `chat_template.jinja` or `tokenizer_config.json.chat_template`.
        // Without it the caller skips templating entirely and feeds an
        // off-distribution raw prompt.
        let sibling = |name: &str| {
            let p = std::path::Path::new(path)
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .join(name);
            std::fs::read_to_string(&p).ok()
        };
        let config: Option<serde_json::Value> =
            sibling("tokenizer_config.json").and_then(|c| serde_json::from_str(&c).ok());
        // HF serializes special tokens either as strings or as
        // `{"content": "..."}` objects.
        let special_str = |v: Option<&serde_json::Value>| -> Option<String> {
            match v? {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Object(o) => o.get("content").and_then(|c| c.as_str()).map(String::from),
                _ => None,
            }
        };
        let eos_from_config = config
            .as_ref()
            .and_then(|c| special_str(c.get("eos_token")))
            .and_then(|t| token_to_id.get(&t).copied());
        let eos_token_id = eos_from_config.or(eos_token_id);
        let bos_from_config = config
            .as_ref()
            .and_then(|c| special_str(c.get("bos_token")))
            .and_then(|t| token_to_id.get(&t).copied());
        let bos_token_id = bos_from_config.or(bos_token_id);
        let chat_template = sibling("chat_template.jinja").or_else(|| {
            config
                .as_ref()
                .and_then(|c| c.get("chat_template"))
                .and_then(|t| t.as_str())
                .map(String::from)
        });

        Ok(Self {
            tokens: id_to_token,
            token_to_id,
            scores: None,
            model_type: model_type.clone(),
            bpe_merges,
            byte_decoder: if model_type == "bpe" {
                Some(gpt2_byte_decoder())
            } else {
                None
            },
            eos_token_id,
            bos_token_id,
            add_bos_token: false,
            unk_token_id,
            chat_template,
            architecture: None,
            pre: None,
            added_tokens: hf_added,
        })
    }

    pub fn from_metadata(metadata: &HashMap<String, GgufValue>) -> Result<Self> {
        let model_type = metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let tokens_val = metadata.get("tokenizer.ggml.tokens").ok_or_else(|| {
            Error::Backend("tokenizer.ggml.tokens not found in GGUF metadata".into())
        })?;

        let array_tokens = tokens_val
            .as_array()
            .ok_or_else(|| Error::Backend("tokenizer.ggml.tokens is not an array".into()))?;

        let mut tokens = Vec::with_capacity(array_tokens.len());
        let mut token_to_id = HashMap::with_capacity(array_tokens.len());

        for (id, val) in array_tokens.iter().enumerate() {
            let t = val
                .as_str()
                .ok_or_else(|| {
                    Error::Backend("tokenizer.ggml.tokens contains non-string element".into())
                })?
                .to_string();
            token_to_id.insert(t.clone(), id as u32);
            tokens.push(t);
        }

        let scores = metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_f32().unwrap_or(0.0))
                    .collect::<Vec<f32>>()
            });

        // Extract EOS token ID from metadata (typically tokenizer.ggml.eos_token_id)
        let eos_token_id = metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());

        // Extract BOS token ID and add_bos flag from metadata.
        let bos_token_id = metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let add_bos_token = match metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
        {
            Some(b) => b,
            None => {
                // Key absent: mirror llama.cpp's per-pre-type default
                // (llama-vocab.cpp:2177-2186) — the llama3-BPE family,
                // which includes `lfm2`, gets add_bos = true. The previous
                // hardcoded `false` silently starved every LFM2.5
                // checkpoint of its `<|startoftext|>`: the model then ran
                // off-distribution and answered "The capital of France
                // is" with a confident " is" (reference: " Paris.", PPL
                // 11.2 vs ours 3839). `qwen35` (llama-vocab.cpp:2266) has
                // no add_bos in its branch and stays false.
                matches!(
                    metadata.get("tokenizer.ggml.pre").and_then(|v| v.as_str()),
                    Some("llama3")
                        | Some("llama-v3")
                        | Some("llama-bpe")
                        | Some("falcon3")
                        | Some("falcon-h1")
                        | Some("pixtral")
                        | Some("midm-2.0")
                        | Some("lfm2")
                        | Some("jina-v5-nano")
                )
            }
        };

        // Extract UNK token ID from metadata (typically tokenizer.ggml.unknown_token_id)
        let unk_token_id = metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_u32());

        // Extract the Jinja chat template if the GGUF embeds one.
        let chat_template = metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // Load BPE merges from GGUF metadata if the model type is BPE.
        // HF tokenizer.json-style merges may be stored as tokenizer.ggml.merges (array of ["tokenA", "tokenB"] or "tokenA tokenB").
        // "gemma4" is a BPE tokenizer as well (llama.cpp: `type = LLAMA_VOCAB_TYPE_BPE`
        // at `src/llama-vocab.cpp:2113`), but with an SPM-style pre-tokenizer.
        let bpe_merges = if model_type == "bpe" || model_type == "gpt2" || model_type == "gemma4" {
            metadata
                .get("tokenizer.ggml.merges")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    let mut map = HashMap::with_capacity(arr.len());
                    for (rank, entry) in arr.iter().enumerate() {
                        let pair = if let Some(pair_arr) = entry.as_array() {
                            if pair_arr.len() == 2 {
                                format!(
                                    "{} {}",
                                    pair_arr[0].as_str().unwrap_or(""),
                                    pair_arr[1].as_str().unwrap_or("")
                                )
                            } else {
                                continue;
                            }
                        } else if let Some(s) = entry.as_str() {
                            s.to_string()
                        } else {
                            continue;
                        };
                        map.insert(pair, rank as u32);
                    }
                    map
                })
        } else {
            None
        };

        let architecture = metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let byte_decoder = if model_type == "bpe" || model_type == "gpt2" {
            Some(gpt2_byte_decoder())
        } else {
            None
        };

        let added_tokens = Self::added_tokens_from_types(metadata, &tokens);

        Ok(Self {
            tokens,
            token_to_id,
            scores,
            model_type,
            bpe_merges,
            byte_decoder,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            unk_token_id,
            chat_template,
            architecture,
            pre: metadata
                .get("tokenizer.ggml.pre")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            added_tokens,
        })
    }

    /// Model-aware default system prompt matching upstream / Ollama defaults.
    pub fn default_system_prompt(&self) -> Option<&'static str> {
        let arch = self.architecture.as_deref().unwrap_or("");
        if arch.eq_ignore_ascii_case("lfm2")
            || arch.eq_ignore_ascii_case("lfm")
            || arch.contains("lfm")
        {
            Some("You are a helpful assistant trained by Liquid AI.")
        } else {
            None
        }
    }

    /// Model-aware recommended default sampling parameters (temperature, repeat_penalty, top_k).
    pub fn default_sampling_params(&self) -> Option<(f32, f32, u32)> {
        let arch = self.architecture.as_deref().unwrap_or("");
        if arch.eq_ignore_ascii_case("lfm2")
            || arch.eq_ignore_ascii_case("lfm")
            || arch.contains("lfm")
        {
            // Matches Ollama Modelfile defaults for liquidai/lfm2.5-350m:q8_0
            Some((0.1, 1.05, 50))
        } else {
            None
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        // WI-E3: large inputs go through the rayon parallel chunked path.
        // Chunks split at '\n' - a hard pre-token boundary in both the GPT-2 and SentencePiece.
        if text.len() >= 8192 {
            use rayon::prelude::*;
            let bounds = chunk_bounds(text, 4096);
            let parts: Vec<Vec<u32>> = bounds
                .par_iter()
                .map(|(a, b)| self.encode(&text[*a..*b]))
                .collect();
            let total: usize = parts.iter().map(|p| p.len()).sum();
            let mut out = Vec::with_capacity(total);
            for p in parts {
                out.extend(p);
            }
            return out;
        }

        // Special tokens that should pass through directly.
        //
        // The GGUF's OWN control vocabulary comes first: `tokenizer.ggml.token_type`
        // is the only record of it for GGUFs that ship no `added_tokens` array
        // (Xing4.0 among them), and a hardcoded list alone silently shredded
        // `<_system>` / `<_user>` / `<_bot>` / `<think>` into sub-word pieces —
        // a structurally different prompt, which is what made the whole model
        // output gibberish while every math gate stayed green. The generic list
        // stays as a fallback for GGUFs that declare no token types at all.
        let mut special_tokens: Vec<&str> = self
            .added_tokens
            .iter()
            .map(|s| s.as_str())
            .filter(|s| self.token_to_id.contains_key(*s))
            .collect();
        special_tokens.extend([
            "<|startoftext|>",
            "<|endoftext|>",
            "<|pad|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<s>",
            "</s>",
        ]);

        // For byte-level BPE tokenizers (model_type == "bpe" or "gpt2"), use the GPT-2 byte encoder
        // to map text → byte-level unicode chars, then apply BPE merges rank-by-rank.
        if self.model_type == "bpe" || self.model_type == "gpt2" {
            return self.encode_bpe(text, &special_tokens);
        }

        // Gemma 4 is BPE with an SPM-style pre-tokenizer (see `encode_spm_bpe`).
        if self.model_type == "gemma4" {
            return self.encode_spm_bpe(text, &special_tokens);
        }

        // Legacy path: SentencePiece / llama-style tokenizers. Added tokens are
        // partitioned out FIRST (leftmost-longest), exactly as llama.cpp's
        // `tokenizer_st_partition` does, and each remaining segment goes
        // through the character + score-merge encoder below.
        //
        // Partitioning first is not optional: the merge loop rebuilds a merged
        // token by concatenating two ADJACENT ids and looking the result up.
        // Once `<_system>` has been split into `<`, `_`, `system`, `>` no
        // sequence of merges can get back to the single vocab entry — the id
        // only exists whole. That is why the control tokens used to reach the
        // model shredded.
        let mut out: Vec<u32> = Vec::new();
        let mut rest = text;
        loop {
            let mut found: Option<(&str, usize)> = None;
            for st in &special_tokens {
                if let Some(pos) = rest.find(st) {
                    match found {
                        None => found = Some((st, pos)),
                        Some((cur, cur_pos)) => {
                            if pos < cur_pos || (pos == cur_pos && st.len() > cur.len()) {
                                found = Some((st, pos));
                            }
                        }
                    }
                }
            }
            let Some((st, pos)) = found else {
                if !rest.is_empty() {
                    out.extend(self.encode_legacy_chunk(rest));
                }
                break;
            };
            let (before, after) = rest.split_at(pos);
            if !before.is_empty() {
                out.extend(self.encode_legacy_chunk(before));
            }
            out.push(self.token_to_id[st]);
            rest = &after[st.len()..];
        }
        return out;
    }

    /// SentencePiece / llama-style encoding of one segment that contains no
    /// added tokens: map to the `▁` space convention, emit per-character ids
    /// (with byte fallback), then greedily merge adjacent pairs by score.
    fn encode_legacy_chunk(&self, text: &str) -> Vec<u32> {
        let uses_gpt2_bpe = self.token_to_id.keys().any(|k| k.contains('\u{0120}'));
        let uses_sentencepiece = self.token_to_id.keys().any(|k| k.contains('\u{2581}'));

        let processed = if uses_gpt2_bpe {
            let mut p = text.replace(" ", "\u{0120}").replace("\n", "\u{010A}");
            if !p.starts_with('\u{0120}') && !p.starts_with('\u{010A}') && !p.starts_with('<') {
                p.insert(0, '\u{0120}');
            }
            p
        } else if uses_sentencepiece || self.model_type == "llama" {
            let mut p = text.replace(" ", "\u{2581}");
            if !p.starts_with('\u{2581}') {
                p.insert(0, '\u{2581}');
            }
            p
        } else {
            text.to_string()
        };

        let mut ids: Vec<u32> = Vec::new();
        let chars: Vec<char> = processed.chars().collect();
        // WI-E3: `rest` was rebuilt as a fresh String at EVERY char position - O(n^2) allocations dominating encode.
        // Special tokens all start with '<'; only run the starts_with checks when the current char.
        let mut i = 0;
        while i < chars.len() {
            let mut matched_special = false;
            if chars[i] == '<' {
                for special in ["<|im_start|>", "<|im_end|>", "<|startoftext|>"] {
                    let sc: Vec<char> = special.chars().collect();
                    if chars[i..].starts_with(&sc) {
                        if let Some(&id) = self.token_to_id.get(special) {
                            ids.push(id);
                            i += special.chars().count();
                            matched_special = true;
                            break;
                        }
                    }
                }
            }
            if matched_special {
                continue;
            }

            let c_str: String = chars[i].to_string();
            if let Some(&id) = self.token_to_id.get(&c_str) {
                ids.push(id);
                i += 1;
            } else {
                let byte_val = chars[i] as u32;
                let hex_str = format!("<0x{:02X}>", byte_val);
                if let Some(&id) = self.token_to_id.get(&hex_str) {
                    ids.push(id);
                    i += 1;
                } else {
                    ids.push(self.unk_token_id()); // unknown token fallback
                    i += 1;
                }
            }
        }

        // WI-E3: this merge loop was the encode bottleneck.
        // Per pass it built a `format!("{}{}")` String for EVERY adjacent pair (O(n * tok_len)) and.
        let mut pair_cache: std::collections::HashMap<(u32, u32), Option<u32>> =
            std::collections::HashMap::new();
        loop {
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_score: f32 = f32::MIN;
            let mut best_merged_id: Option<u32> = None;

            for pair in ids.windows(2) {
                let key = (pair[0], pair[1]);
                let merged_id = match pair_cache.get(&key) {
                    Some(cached) => *cached,
                    None => {
                        let t1_str = match self.tokens.get(key.0 as usize) {
                            Some(s) => s,
                            None => {
                                pair_cache.insert(key, None);
                                continue;
                            }
                        };
                        let t2_str = match self.tokens.get(key.1 as usize) {
                            Some(s) => s,
                            None => {
                                pair_cache.insert(key, None);
                                continue;
                            }
                        };
                        let merged_str = format!("{}{}", t1_str, t2_str);
                        let found = self.token_to_id.get(&merged_str).copied();
                        pair_cache.insert(key, found);
                        found
                    }
                };
                if let Some(merged_id) = merged_id {
                    let score = self
                        .scores
                        .as_ref()
                        .and_then(|s| s.get(merged_id as usize).copied())
                        .unwrap_or(-(merged_id as f32));
                    if score > best_score {
                        best_score = score;
                        best_pair = Some(key);
                        best_merged_id = Some(merged_id);
                    }
                }
            }

            if let (Some(pair), Some(merged_id)) = (best_pair, best_merged_id) {
                let mut next_ids = Vec::with_capacity(ids.len());
                let mut idx = 0;
                let mut merged_any = false;
                while idx < ids.len() {
                    if idx + 1 < ids.len() && ids[idx] == pair.0 && ids[idx + 1] == pair.1 {
                        next_ids.push(merged_id);
                        idx += 2;
                        merged_any = true;
                    } else {
                        next_ids.push(ids[idx]);
                        idx += 1;
                    }
                }
                if !merged_any {
                    break;
                }
                ids = next_ids;
            } else {
                break;
            }
        }

        ids
    }

    /// BPE encode using merge ranks. Handles special tokens, byte-level
    /// encoding, and applies merges greedily by rank priority.
    fn encode_bpe(&self, text: &str, special_tokens: &[&str]) -> Vec<u32> {
        let encoder = gpt2_byte_encoder();
        let mut result: Vec<u32> = Vec::new();
        let mut remaining = text;

        loop {
            // Leftmost-longest, matching llama.cpp's added-token partition: the
            // earliest match wins, and TIES at the same offset go to the longer
            // token. Earliest-only is wrong now that the real control vocabulary
            // is in play — `<s>` and `<|startoftext|>`-style families put a
            // short token at the same offset as a long one, and taking the
            // short one leaves a tail that no longer parses.
            let mut found_special: Option<(&str, usize)> = None;
            for st in special_tokens {
                if let Some(pos) = remaining.find(st) {
                    match found_special {
                        None => found_special = Some((st, pos)),
                        Some((cur, cur_pos)) => {
                            if pos < cur_pos || (pos == cur_pos && st.len() > cur.len()) {
                                found_special = Some((st, pos));
                            }
                        }
                    }
                }
            }

            let (chunk, rest) = match found_special {
                Some((st, pos)) => {
                    let (before, after) = remaining.split_at(pos);
                    let rest = &after[st.len()..];
                    (before, Some((st, rest)))
                }
                None => (remaining, None),
            };

            // Encode the non-special chunk via BPE
            if !chunk.is_empty() {
                result.extend(self.bpe_encode_chunk(chunk, &encoder));
            }

            match rest {
                Some((st, r)) => {
                    if let Some(&id) = self.token_to_id.get(st) {
                        result.push(id);
                    }
                    remaining = r;
                }
                None => break,
            }
        }
        result
    }

    /// Gemma-4 encoding: SPM-style BPE.
    ///
    /// llama.cpp's pre-tokenizer for `tokenizer.ggml.model = "gemma4"`
    /// (`src/llama-vocab.cpp:2228-2232` and `:527-535`):
    ///
    ///   * every space becomes U+2581 (`llama_escape_whitespace`,
    ///     `src/llama-vocab.cpp:3385`),
    ///   * the text splits on NEWLINES ONLY (`[^\n]+|[\n]+`),
    ///   * the BPE merges run over the WHOLE piece - no word-level pre-split,
    ///   * there is no GPT-2 byte encoding, so a symbol with no vocab entry
    ///     falls back to the `<0xXX>` byte form.
    ///
    /// The GPT-2 byte-level path would encode " capital" as "Ġ" + "capital"
    /// (ids 245237 + 41626 in the E4B vocabulary) where the reference emits
    /// the single "▁capital" (id 5279). That is a structurally different
    /// prompt, and the model answers it with well-formed garbage.
    fn encode_spm_bpe(&self, text: &str, special_tokens: &[&str]) -> Vec<u32> {
        let mut result: Vec<u32> = Vec::new();
        let mut remaining = text;

        loop {
            // Leftmost-longest special-token partition, the same rule the
            // byte-level path uses.
            let mut found: Option<(&str, usize)> = None;
            for st in special_tokens {
                if let Some(pos) = remaining.find(st) {
                    match found {
                        None => found = Some((st, pos)),
                        Some((cur, cur_pos)) => {
                            if pos < cur_pos || (pos == cur_pos && st.len() > cur.len()) {
                                found = Some((st, pos));
                            }
                        }
                    }
                }
            }

            let (chunk, rest) = match found {
                Some((st, pos)) => {
                    let (before, after) = remaining.split_at(pos);
                    (before, Some((st, &after[st.len()..])))
                }
                None => (remaining, None),
            };

            if !chunk.is_empty() {
                result.extend(self.encode_spm_bpe_chunk(chunk));
            }

            match rest {
                Some((st, r)) => {
                    if let Some(&id) = self.token_to_id.get(st) {
                        result.push(id);
                    }
                    remaining = r;
                }
                None => break,
            }
        }
        result
    }

    /// One raw chunk of Gemma-4 text: escape the spaces, split on newlines,
    /// then merge each piece.
    fn encode_spm_bpe_chunk(&self, text: &str) -> Vec<u32> {
        let escaped = text.replace(' ', "\u{2581}");
        let mut ids: Vec<u32> = Vec::new();
        for piece in split_newline_runs(&escaped) {
            if piece.is_empty() {
                continue;
            }
            // A run of newlines is one vocab entry when the vocabulary has it;
            // the BPE merge lookup cannot see a newline inside a token
            // (`src/llama-vocab.cpp:637-644`).
            if piece.chars().all(|c| c == '\n') {
                if let Some(&id) = self.token_to_id.get(piece) {
                    ids.push(id);
                    continue;
                }
            }
            ids.extend(self.bpe_merge_spm_piece(piece));
        }
        ids
    }

    /// Merge one Gemma-4 piece with the BPE ranks, lowest rank first, then
    /// look the merged symbols up.
    fn bpe_merge_spm_piece(&self, piece: &str) -> Vec<u32> {
        let Some(merges) = &self.bpe_merges else {
            return self.encode_fallback(piece);
        };

        let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best_rank: Option<u32> = None;
            let mut best_idx: Option<usize> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                let pair = format!("{} {}", symbols[i], symbols[i + 1]);
                if let Some(&rank) = merges.get(&pair) {
                    if best_rank.is_none_or(|br| rank < br) {
                        best_rank = Some(rank);
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        let mut ids: Vec<u32> = Vec::new();
        for sym in &symbols {
            if let Some(&id) = self.token_to_id.get(sym) {
                ids.push(id);
                continue;
            }
            // No byte encoding, so the byte fallback is the `<0xXX>` form
            // (`src/llama-vocab.cpp:722-733`).
            for b in sym.as_bytes() {
                let key = format!("<0x{b:02X}>");
                if let Some(&id) = self.token_to_id.get(&key) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Apply BPE merges to a single chunk of text (no special tokens).
    fn bpe_encode_chunk(&self, text: &str, encoder: &HashMap<u8, char>) -> Vec<u32> {
        let merges = match &self.bpe_merges {
            Some(m) => m,
            None => {
                // No merges — just look up whole words/substrings in vocab
                return self.encode_fallback(text);
            }
        };

        // Split into words, encode each via BPE. GPT-2 pretokenizer splits on
        // whitespace but keeps the space prefix attached to the following word.
        let mut ids: Vec<u32> = Vec::new();

        // Pretokenize the ORIGINAL text per the vocabulary's declared pattern
        // (words, digits, punctuation runs, whitespace - newlines split
        // correctly), then byte-encode each piece.
        // Byte-encoding the entire text first and splitting on Ġ glued newline-adjacent words together and produced.
        let pieces = match self.pre_tokenizer() {
            PreTokenizer::Gpt4o => split_on_gpt4o_pretokenize(text),
            PreTokenizer::Pixtral => split_on_pixtral_pretokenize(text),
            PreTokenizer::Qwen2 => split_on_qwen2_pretokenize(text),
            PreTokenizer::Qwen35 => split_on_qwen35_pretokenize(text),
            PreTokenizer::Gpt2 => split_on_gpt2_pretokenize(text),
        };

        for piece in pieces {
            if piece.is_empty() {
                continue;
            }

            // Byte-encode the piece: map each byte to its unicode char
            let word: String = piece
                .bytes()
                .map(|b| encoder.get(&b).copied().unwrap_or(b as char))
                .collect();

            // Check if the whole word is a single token
            if let Some(&id) = self.token_to_id.get(&word) {
                ids.push(id);
                continue;
            }

            // Apply BPE: start with individual chars, merge by rank
            let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();

            loop {
                // Find the best pair (lowest merge rank)
                let mut best_rank: Option<u32> = None;
                let mut best_idx: Option<usize> = None;

                for i in 0..symbols.len().saturating_sub(1) {
                    let pair = format!("{} {}", symbols[i], symbols[i + 1]);
                    if let Some(&rank) = merges.get(&pair) {
                        if best_rank.is_none_or(|br| rank < br) {
                            best_rank = Some(rank);
                            best_idx = Some(i);
                        }
                    }
                }

                match best_idx {
                    Some(idx) => {
                        // Merge the pair at idx
                        let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                        symbols[idx] = merged;
                        symbols.remove(idx + 1);
                    }
                    None => break,
                }
            }

            // Look up each symbol in vocab
            for sym in &symbols {
                if let Some(&id) = self.token_to_id.get(sym) {
                    ids.push(id);
                } else {
                    // Fallback: try individual chars
                    for c in sym.chars() {
                        let cs = c.to_string();
                        if let Some(&id) = self.token_to_id.get(&cs) {
                            ids.push(id);
                        } else {
                            ids.push(self.unk_token_id()); // unknown token fallback
                        }
                    }
                }
            }
        }

        ids
    }

    /// Fallback encoding for when no BPE merges are available.
    fn encode_fallback(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for c in text.chars() {
            let cs = c.to_string();
            if let Some(&id) = self.token_to_id.get(&cs) {
                ids.push(id);
            } else {
                ids.push(self.unk_token_id());
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        // For byte-level BPE tokenizers, we need to: 1.
        // Concatenate token strings (which contain byte-level unicode chars) 2.
        if let Some(ref decoder) = self.byte_decoder {
            let mut text = String::new();
            for &id in ids {
                if id < self.tokens.len() as u32 {
                    text.push_str(&self.tokens[id as usize]);
                }
            }
            let mut bytes: Vec<u8> = Vec::with_capacity(text.len());
            for c in text.chars() {
                if let Some(&b) = decoder.get(&c) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
            return String::from_utf8_lossy(&bytes).into_owned();
        }

        // Non-BPE path (GGUF/SentencePiece): concatenate and replace space markers
        let mut out = String::new();
        for &id in ids {
            if id < self.tokens.len() as u32 {
                let t = &self.tokens[id as usize];
                out.push_str(t);
            }
        }
        if self.model_type == "llama" || self.model_type == "lfm2" || self.model_type == "gemma4" {
            out = out.replace("\u{2581}", " ");
        }
        out = out.replace('\u{0120}', " ").replace('\u{010A}', "\n");
        out
    }

    /// Exact bytes a token id stands for in the text that produced it.
    ///
    /// This is the byte-exact inverse of [`Self::encode`]'s pre-tokenization,
    /// per model type:
    /// - byte-level BPE: the GPT-2 byte decoder applied to the token string,
    ///   keeping raw bytes instead of [`Self::decode`]'s lossy UTF-8
    ///   replacement;
    /// - SentencePiece / llama-style: the token string with the `▁` / `Ġ` /
    ///   `Ċ` markers mapped back to space / newline, and `<0xXX>` byte-fallback
    ///   pieces mapped back to the character (or byte, for gemma4) they stand
    ///   for;
    /// - added / control tokens: their literal UTF-8 bytes, markers included.
    ///
    /// Concatenating this over `encode(text)` reproduces `text` byte for byte
    /// whenever `encode` is lossless (see the `token_bytes_tests` module).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(token) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        // Added/control tokens are matched whole by encode; marker
        // substitution or byte-fallback parsing would corrupt them.
        if self.added_tokens.iter().any(|t| t == token) {
            return token.as_bytes().to_vec();
        }
        if let Some(decoder) = &self.byte_decoder {
            let mut bytes = Vec::with_capacity(token.len());
            for c in token.chars() {
                match decoder.get(&c) {
                    Some(&b) => bytes.push(b),
                    None => {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
            return bytes;
        }
        // `<0xXX>` byte fallback only exists on the non-byte-level paths.
        if self.model_type != "bpe" && self.model_type != "gpt2" {
            if let Some(code) = hex_piece(token) {
                if self.model_type == "gemma4" {
                    // gemma4 records one piece per BYTE of the merged symbol.
                    if let Ok(b) = u8::try_from(code) {
                        return vec![b];
                    }
                } else if let Some(c) = char::from_u32(code) {
                    // The llama-style fallback records the CHARACTER code of
                    // the pre-tokenized text (`char as u32`).
                    let mut buf = [0u8; 4];
                    return c.encode_utf8(&mut buf).as_bytes().to_vec();
                }
            }
        }
        let mut text = token.clone();
        if self.model_type == "llama" || self.model_type == "lfm2" || self.model_type == "gemma4" {
            text = text.replace('\u{2581}', " ");
        }
        text.replace('\u{0120}', " ")
            .replace('\u{010A}', "\n")
            .into_bytes()
    }

    /// Sequence-level inverse of [`Self::encode`]: [`Self::token_bytes`] for
    /// every id, with the SentencePiece dummy prefix removed from the first
    /// token.
    ///
    /// The legacy encoder prepends `▁` (or `Ġ`) when the text does not already
    /// start with a space, so the first token's bytes always start with a
    /// space even when the caller's text did not. That space is an artifact:
    /// `"Hello"` and `" Hello"` encode to the SAME ids, so the first token
    /// cannot tell them apart and this convention decides it was invented -
    /// text that really starts with a space loses it, exactly like
    /// llama.cpp's detokenizer with a space prefix. The byte-level BPE path
    /// maps every byte exactly and is left untouched.
    #[cfg(test)]
    pub fn token_bytes_seq(&self, ids: &[u32]) -> Vec<Vec<u8>> {
        let mut pieces: Vec<Vec<u8>> = ids.iter().map(|&id| self.token_bytes(id)).collect();
        if self.model_type != "bpe" && self.model_type != "gpt2" {
            if let Some(first) = pieces.first_mut() {
                if first.first() == Some(&b' ') {
                    first.remove(0);
                }
            }
        }
        pieces
    }
}

/// Parse a `<0xXX>` byte-fallback vocabulary entry into its hex value.
fn hex_piece(token: &str) -> Option<u32> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.is_empty() || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(hex, 16).ok()
}

fn deserialize_chat_content<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct ContentVisitor;

    impl<'de> serde::de::Visitor<'de> for ContentVisitor {
        type Value = String;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a string or an array of content parts")
        }

        fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(v.to_string())
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut text_parts = Vec::new();
            while let Some(elem) = seq.next_element::<serde_json::Value>()? {
                if let Some(s) = elem.as_str() {
                    text_parts.push(s.to_string());
                } else if let Some(obj) = elem.as_object() {
                    if let Some(t) = obj.get("text").and_then(|t| t.as_str()) {
                        text_parts.push(t.to_string());
                    }
                }
            }
            Ok(text_parts.join("\n"))
        }
    }

    deserializer.deserialize_any(ContentVisitor)
}

/// A single chat message in an OpenAI-style `messages` array.
/// `tool_calls` carries one or more tool invocations an assistant message produced (assistant-role only).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(deserialize_with = "deserialize_chat_content")]
    pub content: String,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallMsg>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

/// One tool call embedded in an assistant `ChatMessage`.
/// `arguments` is a JSON-encoded *string* matching OpenAI's wire format (the arguments are a string containing.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ToolCallMsg {
    pub id: String,
    pub name: String,
    /// JSON-encoded string of the tool's arguments, per OpenAI wire format.
    pub arguments: String,
}

/// A tool definition accepted in a `/v1/chat/completions` request body.
/// Serializes to the OpenAI tool-definition wire shape (`{"type":"function", "function": {...}}`) that tool-capable embedded chat templates.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct ToolDef {
    /// Always `"function"` today; OpenAI's schema carries the discriminator.
    #[serde(rename = "type")]
    pub r#type: String,
    pub function: FunctionDef,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct FunctionDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// A JSON Schema object describing the tool's parameters.
    /// Kept as an opaque `serde_json::Value` so we never have to model the full JSON-Schema surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

/// `tool_choice` controls whether tool calling happens at all for a request, matching OpenAI's semantics exactly.
/// The custom `Serialize` impl emits the OpenAI wire forms - `"auto"` / `"none"` / `"required"`.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoice {
    /// `"auto"` (the default): the model decides whether to call a tool.
    Auto,
    /// `"none"`: suppress tool-calling behavior entirely for this request.
    None,
    /// `"required"`: the model must call a tool.
    /// (Per the spec, grammar enforcement of this is WI-TOOLS-6; in the MVP we surface it.
    Required,
    /// A specific named tool is forced.
    Specific {
        r#type: String,
        function: FunctionName,
    },
}

impl serde::Serialize for ToolChoice {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;
        match self {
            ToolChoice::Auto => serializer.serialize_str("auto"),
            ToolChoice::None => serializer.serialize_str("none"),
            ToolChoice::Required => serializer.serialize_str("required"),
            ToolChoice::Specific { r#type, function } => {
                let mut m = serializer.serialize_map(Some(2))?;
                m.serialize_entry("type", r#type)?;
                m.serialize_entry("function", function)?;
                m.end()
            }
        }
    }
}

impl<'de> serde::Deserialize<'de> for ToolChoice {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let v = serde_json::Value::deserialize(deserializer)?;
        match v {
            serde_json::Value::String(s) => match s.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" => Ok(ToolChoice::Required),
                other => Err(serde::de::Error::unknown_variant(
                    other,
                    &["auto", "none", "required"],
                )),
            },
            serde_json::Value::Object(obj) => {
                let v = serde_json::Value::Object(obj);
                let r#type = v
                    .get("type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| serde::de::Error::missing_field("type"))?
                    .to_string();
                let name = v
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| serde::de::Error::missing_field("function.name"))?
                    .to_string();
                Ok(ToolChoice::Specific {
                    r#type,
                    function: FunctionName { name },
                })
            }
            other => Err(serde::de::Error::custom(format!(
                "expected string or object for tool_choice, got {}",
                other
            ))),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct FunctionName {
    pub name: String,
}

/// Strip unsupported Jinja block directives from a chat template string.
/// minijinja supports the standard block tags (`if`, `for`, `set`, `block`, `extends`, `macro`) but not arbitrary.
pub fn sanitize_jinja_template(template: &str) -> String {
    // Match `{% tag … %}` and `{% endtag %}`. We strip tags
    // whose outer name minijinja doesn't recognise, keeping the text between opening and closing.
    let recognised: &[&str] = &[
        "if",
        "elif",
        "else",
        "endif",
        "for",
        "endfor",
        "endcase",
        "case",
        "set",
        "block",
        "endblock",
        "extends",
        "macro",
        "endmacro",
        "call",
        "endcall",
        "filter",
        "endfilter",
        "raw",
        "endraw",
        "with",
        "endwith",
        "trans",
        "endtrans",
        "spaceless",
        "endspaceless",
        "autoescape",
        "endautoescape",
        "do",
        "recursive",
        "endif",
    ];

    // Simple line-by-line pass: collect tag names and strip unrecognised
    // opening/closing tags while preserving their inner text.
    let mut result = String::with_capacity(template.len());
    let mut buf = template.chars().peekable();
    while let Some(ch) = buf.next() {
        if ch == '{' && buf.peek() == Some(&'%') {
            // Capture the full tag `{% ... %}`.
            let mut tag = String::from("{%");
            let mut inner = String::new();
            if buf.next() == Some('%') {
                // Read until closing `%}`.
                while let Some(c) = buf.next() {
                    tag.push(c);
                    inner.push(c);
                    if c == '%' && buf.peek() == Some(&'}') {
                        if let Some(closing) = buf.next() {
                            tag.push(closing);
                        }
                        break;
                    }
                }
            }
            // Extract the directive name (first whitespace-delimited token after stripping whitespace and Jinja whitespace-control markers (`-`).
            // Without this, `{%- set ...
            let name = inner
                .trim()
                .trim_start_matches('-')
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_start_matches("end");
            if recognised.contains(&name) || name.is_empty() {
                result.push_str(&tag);
            }
            // Unrecognised tags are silently removed (content preserved).
            continue;
        }
        result.push(ch);
    }

    // ---- minijinja compatibility transforms ---- Many HuggingFace Jinja templates use Python-dict methods that minijinja does not implement.
    // These cause runtime render errors (`unknown method: map has no method named get/items`), which trigger.

    // Transform `.get('key')` and `.get("key")` → `["key"]`.
    while let Some(pos) = result.find(".get('") {
        if let Some(end) = result[pos..].find("')") {
            let key = result[pos + 6..pos + end].to_string();
            result.replace_range(pos..pos + end + 2, &format!("[\"{key}\"]"));
        } else {
            break;
        }
    }
    while let Some(pos) = result.find(".get(\"") {
        if let Some(end) = result[pos..].find("\")") {
            let key = result[pos + 6..pos + end].to_string();
            result.replace_range(pos..pos + end + 2, &format!("[\"{key}\"]"));
        } else {
            break;
        }
    }

    // Transform `.startswith('prefix')` and `.startswith("prefix")` → slice comparison
    while let Some(pos) = result.find(".startswith('") {
        if let Some(end) = result[pos..].find("')") {
            let prefix = result[pos + 13..pos + end].to_string();
            let len = prefix.len();
            result.replace_range(pos..pos + end + 2, &format!("[0:{len}] == '{prefix}'"));
        } else {
            break;
        }
    }
    while let Some(pos) = result.find(".startswith(\"") {
        if let Some(end) = result[pos..].find("\")") {
            let prefix = result[pos + 13..pos + end].to_string();
            let len = prefix.len();
            result.replace_range(pos..pos + end + 2, &format!("[0:{len}] == \"{prefix}\""));
        } else {
            break;
        }
    }

    // Transform `.endswith('suffix')` and `.endswith("suffix")` → slice comparison.
    // `.endswith('Y')` → `[-N:] == 'Y'` where N = len('Y').
    while let Some(pos) = result.find(".endswith('") {
        if let Some(end) = result[pos..].find("')") {
            let suffix = result[pos + 11..pos + end].to_string();
            let len = suffix.len();
            result.replace_range(pos..pos + end + 2, &format!("[-{len}:] == '{suffix}'"));
        } else {
            break;
        }
    }
    while let Some(pos) = result.find(".endswith(\"") {
        if let Some(end) = result[pos..].find("\")") {
            let suffix = result[pos + 11..pos + end].to_string();
            let len = suffix.len();
            result.replace_range(pos..pos + end + 2, &format!("[-{len}:] == \"{suffix}\""));
        } else {
            break;
        }
    }

    // Transform `.items()` → `| items`.
    let mut result = result.replace(".items()", " | items");

    // NOTE: We do NOT replace ` + ` with ` ~ ` because `+` is arithmetic in Jinja and `~` is string concatenation.
    // Replacing arithmetic `+` breaks expressions like `loop.index0 + 1`.

    // Transform `is string` → a permissive test for string values.
    result = result.replace("is string", "is matching(\".*\")");

    // Strip filter keyword arguments like `tojson(ensure_ascii=False)` or
    // `tojson(sort_keys=true, separators=(",", ":"))` using balanced-paren matching.
    while let Some(pos) = result.find("tojson(") {
        let bytes = result.as_bytes();
        let mut depth = 0usize;
        let mut in_quote: Option<u8> = None;
        let mut end_idx = None;
        for (offset, &b) in bytes[pos + "tojson".len()..].iter().enumerate() {
            if let Some(q) = in_quote {
                if b == q {
                    in_quote = None;
                }
                continue;
            }
            match b {
                b'"' | b'\'' => in_quote = Some(b),
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        end_idx = Some(pos + "tojson".len() + offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end) = end_idx {
            result.replace_range(pos..=end, "tojson");
        } else {
            break;
        }
    }

    // Transform Python string methods to minijinja filter equivalents.
    result = result.replace(".split(", " | split(");
    result = result.replace(".rstrip(", " | trim_end_matches(");
    result = result.replace(".lstrip(", " | trim_start_matches(");
    // `.strip('x')` with an argument -> trim both ends; minijinja `trim` takes no arg, but for the newline-only uses in MiniCPM5 `strip('\n')` the arg-free `trim` is equivalent for whitespace and avoids a parse error from an unknown filter.
    // Handle both single and double quoted forms.
    while let Some(pos) = result.find(".strip('") {
        if let Some(end) = result[pos..].find("')") {
            result.replace_range(pos..pos + end + 2, " | trim");
        } else {
            break;
        }
    }
    while let Some(pos) = result.find(".strip(\"") {
        if let Some(end) = result[pos..].find("\")") {
            result.replace_range(pos..pos + end + 2, " | trim");
        } else {
            break;
        }
    }
    // Bare `.strip()` -> trim
    result = result.replace(".strip()", " | trim");

    // ---- MiniCPM5 / advanced template compat ---- MiniCPM5 uses Python slice/split idioms that minijinja 2.x does not parse: messages[::-1]       -> messages | reverse x.split(d)[-1] / x.split(d)[0] -> x | split(d) | last / first Direct textual replaces for the concrete patterns seen in MiniCPM5.
    // These must run after the `.split(` -> `| split(` transform above.
    result = result.replace("[::-1]", " | reverse");
    result = result.replace(" | split('</think>')[-1]", " | split('</think>') | last");
    result = result.replace(" | split('<think>')[-1]", " | split('<think>') | last");
    result = result.replace(" | split('</think>')[0]", " | split('</think>') | first");
    result = result.replace(" | split('<think>')[0]", " | split('<think>') | first");
    // Generic fallback for any remaining ` | split('x')[-1]` / `[0]` that wasn't one of the above
    while let Some(pos) = result.find(" | split(") {
        if result[pos..].contains(")[-1]") {
            result = result.replacen(")[-1]", ") | last", 1);
            continue;
        }
        if let Some(idx) = result[pos..].find(")[0]") {
            let after = &result[pos..][idx + 4..];
            if !after.starts_with(':') {
                result = result.replacen(")[0]", ") | first", 1);
                continue;
            }
        }
        break;
    }
    // The two slice-equality checks on message.content are not reliably handled by the generic endswith/startswith loop below due to nested `not(...
    // and ...)` parens.
    result = result.replace(
        "message.content[0:15] == '<tool_response>'",
        "message.content is startingwith('<tool_response>')",
    );
    result = result.replace(
        "message.content[-16:] == '</tool_response>'",
        "message.content is endingwith('</tool_response>')",
    );
    result = result.replace(
        "message.content[0:15] == \"<tool_response>\"",
        "message.content is startingwith('<tool_response>')",
    );
    result = result.replace(
        "message.content[-16:] == \"</tool_response>\"",
        "message.content is endingwith('</tool_response>')",
    );
    // Tool arguments in grim are stored as a JSON-encoded string, but MiniCPM5 iterates `args_dict.items()` expecting a dict.
    // Insert a `fromjson` parse so the subsequent `| items` sees an object, not a string.
    result = result.replace(
        "{%- set args_dict = tool_call.arguments %}",
        "{%- set args_dict = tool_call.arguments | fromjson %}",
    );
    result = result.replace(
        "{% set args_dict = tool_call.arguments %}",
        "{% set args_dict = tool_call.arguments | fromjson %}",
    );

    result
}

/// Renders an OpenAI-style `messages` array through a model's Jinja chat template, producing the final prompt string ready for tokenization.
/// Covers the common HF/GGUF template variable subset (`messages`, `add_generation_prompt`, plus `bos_token`/`eos_token` when supplied).
pub fn render_chat_template(
    template: &str,
    messages: &[ChatMessage],
    add_generation_prompt: bool,
    bos_token: &str,
    eos_token: &str,
    tools: Option<&[ToolDef]>,
    tool_choice: Option<&ToolChoice>,
) -> Result<String> {
    let mut env = minijinja::Environment::new();
    // Most GGUF chat templates are self-contained; disable autoescaping and treat undefined variables gracefully.
    env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
    env.set_undefined_behavior(minijinja::UndefinedBehavior::Lenient);
    // HuggingFace templates call `raise_exception("msg")` (and sometimes with extra args).
    // Accept any number of arguments and return empty string so tool-aware templates that validate input.
    env.add_function(
        "raise_exception",
        |args: &[minijinja::Value]| -> std::result::Result<String, minijinja::Error> {
            let _ = args;
            Ok(String::new())
        },
    );
    // Add `matching` test for templates that use `is string` or regex matches.
    // Our sanitize rewrites `is string` -> `is matching(".*")`, so the test receives the value under.
    env.add_test("matching", |v: minijinja::Value, _pat: String| {
        v.as_str().is_some()
    });
    // MiniCPM5 uses `is startingwith('x')` / `is endingwith('x')` via our sanitize.
    env.add_test("startingwith", |v: String, prefix: String| {
        v.starts_with(&prefix)
    });
    env.add_test("endingwith", |v: String, suffix: String| {
        v.ends_with(&suffix)
    });
    // MiniCPM5 uses `messages | reverse` for the `messages[::-1]` reverse iteration.
    // minijinja 2.23 does not ship a `reverse` filter by default, so we provide one.
    env.add_filter("reverse", |v: Vec<minijinja::Value>| {
        let mut out = v;
        out.reverse();
        out
    });
    // Some templates pass extra args to `tojson` filter; accept and ignore them.
    env.add_filter(
        "tojson",
        |v: minijinja::Value,
         _args: &[minijinja::Value]|
         -> std::result::Result<String, minijinja::Error> {
            serde_json::to_string(&v).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })
        },
    );
    // Add `split` filter for Python `.split()` method compatibility.
    env.add_filter("split", |s: &str, sep: &str| -> Vec<String> {
        s.split(sep).map(String::from).collect()
    });
    // Add `trim_end_matches` / `trim_start_matches` filters for `.rstrip()` / `.lstrip()`.
    env.add_filter("trim_end_matches", |s: &str, pat: Option<&str>| -> String {
        match pat {
            Some(p) => s.trim_end_matches(p).to_string(),
            None => s.trim_end().to_string(),
        }
    });
    env.add_filter(
        "trim_start_matches",
        |s: &str, pat: Option<&str>| -> String {
            match pat {
                Some(p) => s.trim_start_matches(p).to_string(),
                None => s.trim_start().to_string(),
            }
        },
    );
    // MiniCPM5 tool calls store `arguments` as a JSON-encoded string (e.g.
    // '{"x":1}').
    env.add_filter("fromjson", |v: minijinja::Value| -> minijinja::Value {
        if let Some(s) = v.as_str() {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                return minijinja::Value::from_serialize(&parsed);
            }
        }
        v
    });
    // Add `items` filter for iterating over object key-value pairs (Python dict style).
    // MiniCPM5 uses `{% for k,v in dict | items %}`.
    env.add_filter("items", |v: minijinja::Value| -> minijinja::Value {
        // Serialize to JSON, extract key-value pairs, return as list of [k, v].
        match serde_json::to_value(&v) {
            Ok(serde_json::Value::Object(map)) => {
                let pairs: Vec<minijinja::Value> = map
                    .into_iter()
                    .map(|(k, val)| {
                        minijinja::Value::from(vec![
                            minijinja::Value::from(k),
                            minijinja::Value::from_serialize(&val),
                        ])
                    })
                    .collect();
                minijinja::Value::from(pairs)
            }
            _ => minijinja::Value::from(Vec::<minijinja::Value>::new()),
        }
    });
    // Add `first` / `last` filters for Python-style list indexing (`list[0]` / `list[-1]`).
    env.add_filter("first", |v: minijinja::Value| -> minijinja::Value {
        // Serialize to JSON array, get first element.
        if let Ok(json) = serde_json::to_value(&v) {
            if let Some(arr) = json.as_array() {
                if let Some(first) = arr.first() {
                    return minijinja::Value::from_serialize(first);
                }
            }
        }
        minijinja::Value::UNDEFINED
    });
    env.add_filter("last", |v: minijinja::Value| -> minijinja::Value {
        if let Ok(json) = serde_json::to_value(&v) {
            if let Some(arr) = json.as_array() {
                if let Some(last) = arr.last() {
                    return minijinja::Value::from_serialize(last);
                }
            }
        }
        minijinja::Value::UNDEFINED
    });
    // P1-3.3: Some GGUF-embedded Jinja templates use block directives that minijinja does not support (e.g.
    // `{% generation %}…{% endgeneration %}`).
    let sanitized = sanitize_jinja_template(template);
    let tmpl = env
        .template_from_str(&sanitized)
        .map_err(|e| Error::Backend(format!("chat template parse error: {e}")))?;
    // minijinja's `context!` macro requires every referenced variable to be named, so we build the context conditionally: `tools`/`tool_choice` are only emitted when provided.
    // A template that never references `tools` simply ignores them; a template that does reference them.
    let empty_str = "";
    let env_enable_thinking = std::env::var("GRIM_ENABLE_THINKING")
        .ok()
        .map(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"));
    let ctx = minijinja::context! {
        messages => messages,
        add_generation_prompt => add_generation_prompt,
        bos_token => bos_token,
        eos_token => eos_token,
        enable_thinking => env_enable_thinking,
        // A template that guards its tools block with `tools | length` fails on
        // an ABSENT variable under Lenient undefined ("cannot calculate length
        // of value of type none"), so a caller that passes no tools still
        // breaks Xing4.0's template. Default it to an empty list; a template
        // that never references tools is unaffected.
        tools => tools.map(minijinja::Value::from_serialize).unwrap_or_else(|| minijinja::Value::from_serialize(&Vec::<u8>::new())),
        tool_choice => tool_choice,
        system_prompt => empty_str,
        system_message => empty_str,
        system => empty_str,
        extra_context => empty_str,
    };
    let rendered = tmpl.render(ctx).map_err(|e| {
        // Include the sanitized template in the error so operators can see
        // which line caused the failure (minijinja reports "(in <string>:N)").
        Error::Backend(format!(
            "chat template render error: {e}\n--- sanitized template ---\n{sanitized}"
        ))
    })?;
    // If the caller supplied tools but the rendered output made no use of them (i.e.
    // the model's template isn't tool-capable), surface a loud diagnostic so operators understand why no tool.
    if let Some(ts) = tools {
        if !ts.is_empty() {
            // minijinja silently ignores unreferenced context variables, so we detect "tool-capable template"
            // structurally: a tool-aware template references `tools` somewhere in its source text.
            if !template.contains("tools") {
                eprintln!(
                    "[grim-format] WARNING: {n} tool(s) supplied but the model's chat \
                     template does not reference a `tools` variable — this model was \
                     not fine-tuned for tool calling; tool calls will not be produced.",
                    n = ts.len()
                );
            }
        }
    }
    Ok(rendered)
}

/// Convenience: render `messages` through a tokenizer's embedded template when present, otherwise return the last message's content (raw fallback).
/// No tools are exposed to the template.
pub fn render_messages_or_last(tokenizer: &GgufTokenizer, messages: &[ChatMessage]) -> String {
    render_messages_or_last_with_tools(tokenizer, messages, None, None)
}

/// WS-3b: Return sorted token offsets where `role == "user"` or `role == "tool"` turns begin
/// via template-agnostic prefix-render diffing (`messages[..i]` with `add_generation_prompt = false`).
pub fn render_turn_boundaries(
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[ToolDef]>,
    tool_choice: Option<&ToolChoice>,
) -> Vec<usize> {
    let mut offsets = Vec::new();
    let Some(tpl) = tokenizer.chat_template.as_deref() else {
        return offsets;
    };
    let bos = tokenizer
        .bos_token_id
        .and_then(|id| tokenizer.tokens.get(id as usize))
        .map(|s| s.as_str())
        .unwrap_or("");
    let eos = tokenizer
        .eos_token_id
        .and_then(|id| tokenizer.tokens.get(id as usize))
        .map(|s| s.as_str())
        .unwrap_or("");

    for (i, msg) in messages.iter().enumerate().skip(1) {
        if msg.role != "user" && msg.role != "tool" {
            continue;
        }
        if let Ok(prefix_text) =
            render_chat_template(tpl, &messages[..i], false, bos, eos, tools, tool_choice)
        {
            let tok_len = tokenizer.encode(&prefix_text).len();
            if tok_len > 0 {
                offsets.push(tok_len);
            }
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

/// Convenience: as [`render_messages_or_last`] but additionally exposes the provided `tools` / `tool_choice` to the template's own Jinja logic.
/// Use this path for tool-calling requests; the tool-less overload keeps existing call sites unchanged.
pub fn render_messages_or_last_with_tools(
    tokenizer: &GgufTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[ToolDef]>,
    tool_choice: Option<&ToolChoice>,
) -> String {
    match &tokenizer.chat_template {
        Some(tpl) => render_chat_template(
            tpl,
            messages,
            true,
            tokenizer
                .bos_token_id
                .and_then(|id| tokenizer.tokens.get(id as usize))
                .map(|s| s.as_str())
                .unwrap_or(""),
            tokenizer
                .eos_token_id
                .and_then(|id| tokenizer.tokens.get(id as usize))
                .map(|s| s.as_str())
                .unwrap_or(""),
            tools,
            tool_choice,
        )
        .unwrap_or_else(|e| {
            eprintln!(
                "[grim-format] chat template render failed, falling back to structured ChatML: {e}"
            );
            // Structured fallback: preserve role framing and BOS instead of returning raw last-message content.
            // This avoids the TUI feeding an unformatted prompt that confuses instruction-tuned models, and it avoids.
            let bos = tokenizer
                .bos_token_id
                .and_then(|id| tokenizer.tokens.get(id as usize))
                .map(|s| s.as_str())
                .unwrap_or("");
            let mut out = String::new();
            out.push_str(bos);
            for m in messages {
                // MiniCPM5 / ChatML style: <|im_start|>role\ncontent<|im_end|>\n Keep it model-agnostic: this framing
                // is understood by most instruction models and matches MiniCPM5's non-tool branch.
                let role = if m.role == "tool" { "user" } else { &m.role };
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&m.content);
                if !m.content.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if out == "<|im_start|>assistant\n" {
                // No messages at all — fall back to last message if empty somehow
                return messages
                    .last()
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
            }
            out
        }),
        None => messages
            .last()
            .map(|m| m.content.clone())
            .unwrap_or_default(),
    }
}

/// GPT-2 byte-to-unicode mapping. Maps each of 256 byte values to a specific unicode character.
fn gpt2_byte_encoder() -> HashMap<u8, char> {
    // WI-E3: built once, shared across calls (was rebuilt on every encode).
    use std::sync::OnceLock;
    static ENCODER: OnceLock<HashMap<u8, char>> = OnceLock::new();
    if let Some(m) = ENCODER.get() {
        return m.clone();
    }
    let mut bs: Vec<u8> = Vec::new();
    for b in 33..=126 {
        bs.push(b);
    }
    for b in 161..=172 {
        bs.push(b);
    }
    for b in 174..=255 {
        bs.push(b);
    }
    let mut map = HashMap::new();
    let mut c: u32 = 0;
    for b in 0..=255u8 {
        if bs.contains(&b) {
            map.insert(b, b as char);
        } else {
            if let Some(ch) = char::from_u32(256 + c) {
                map.insert(b, ch);
            }
            c += 1;
        }
    }
    let _ = ENCODER.set(map.clone());
    map
}

/// Reverse of `gpt2_byte_encoder`: maps unicode chars back to byte values.
fn gpt2_byte_decoder() -> HashMap<char, u8> {
    gpt2_byte_encoder()
        .into_iter()
        .map(|(k, v)| (v, k))
        .collect()
}

/// GPT-2-style pre-tokenization. Splits the byte-level encoded string into word
/// units where a space (Ġ) starts a new word.
fn chunk_bounds(text: &str, target: usize) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut bounds = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let mut end = (start + target).min(bytes.len());
        if end < bytes.len() {
            // Back up to the last '\n' within [start+target/2, end].
            let floor = start + target / 2;
            while end > floor && end > start && bytes[end - 1] != b'\n' {
                end -= 1;
            }
            // Char-boundary safety: if we landed mid-char, advance to one.
            while end < bytes.len() && !text.is_char_boundary(end) {
                end += 1;
            }
        }
        while end < bytes.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        if end <= start {
            end = (start + target).min(bytes.len());
            while end < bytes.len() && !text.is_char_boundary(end) {
                end += 1;
            }
        }
        bounds.push((start, end));
        start = end;
    }
    bounds
}

/// Qwen2 / Qwen3 BPE pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN2`):
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn split_on_qwen2_pretokenize(s: &str) -> Vec<String> {
    split_on_qwen_pretokenize(s, false)
}

/// Qwen3.5 BPE pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN35`): the Qwen2 pattern
/// with `[\p{L}\p{M}]` in place of `\p{L}`, so combining marks stay attached
/// to the letter they modify instead of splitting off as punctuation.
fn split_on_qwen35_pretokenize(s: &str) -> Vec<String> {
    split_on_qwen_pretokenize(s, true)
}

fn split_on_qwen_pretokenize(s: &str, marks_attach: bool) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let is_letter = |c: char| c.is_alphabetic() || (marks_attach && is_combining_mark(c));
    let is_num = |c: char| c.is_numeric();
    let is_ws = |c: char| c.is_whitespace();
    let is_crlf = |c: char| c == '\r' || c == '\n';

    let contraction = |i: usize| -> Option<usize> {
        if chars[i] != '\'' {
            return None;
        }
        for cand in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            let cl: Vec<char> = cand.chars().collect();
            if i + cl.len() <= n
                && chars[i..i + cl.len()]
                    .iter()
                    .zip(cl.iter())
                    .all(|(a, b)| a.to_ascii_lowercase() == *b)
            {
                return Some(i + cl.len());
            }
        }
        None
    };

    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];

        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(j) = contraction(i) {
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if !is_crlf(c) && !is_num(c) && i + 1 < n && is_letter(chars[i + 1]) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // 3. \p{N} (single digit)
        if is_num(c) {
            words.push(c.to_string());
            i += 1;
            continue;
        }

        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if (c == ' ' && i + 1 < n && !is_ws(chars[i + 1]) && !is_letter(chars[i + 1]) && !is_num(chars[i + 1]))
            || (!is_ws(c) && !is_letter(c) && !is_num(c))
        {
            let mut j = if c == ' ' { i + 1 } else { i };
            while j < n && !is_ws(chars[j]) && !is_letter(chars[j]) && !is_num(chars[j]) {
                j += 1;
            }
            while j < n && is_crlf(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // 5./6. \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_ws(c) {
            let end = whitespace_piece_end(&chars, i);
            words.push(chars[i..end].iter().collect());
            i = end;
            continue;
        }

        words.push(c.to_string());
        i += 1;
    }
    words
}

fn split_on_gpt2_pretokenize(s: &str) -> Vec<String> {
    // GPT-2 pretokenizer regex, implemented as a scanner (grim has no regex dep).
    // Pattern: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ The old version split ONLY on Ġ, so newline-adjacent words.
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let is_letter = |c: char| c.is_alphabetic();
    let is_num = |c: char| c.is_numeric();
    let is_ws = |c: char| c.is_whitespace();

    let contraction = |i: usize| -> Option<usize> {
        // Returns new index if a contraction matches at i.
        for cand in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            let cl: Vec<char> = cand.chars().collect();
            if i + cl.len() <= n && chars[i..i + cl.len()] == cl[..] {
                return Some(i + cl.len());
            }
        }
        None
    };

    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];

        if c == '\'' {
            if let Some(j) = contraction(i) {
                words.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }
        }

        // ` ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+` — the space prefix form.
        if c == ' ' && i + 1 < n && !is_ws(chars[i + 1]) {
            let j0 = i + 1;
            let j = if is_letter(chars[j0]) {
                let mut j = j0;
                while j < n && is_letter(chars[j]) {
                    j += 1;
                }
                j
            } else if is_num(chars[j0]) {
                let mut j = j0;
                while j < n && is_num(chars[j]) {
                    j += 1;
                }
                j
            } else {
                let mut j = j0;
                while j < n && !is_ws(chars[j]) && !is_letter(chars[j]) && !is_num(chars[j]) {
                    j += 1;
                }
                j
            };
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        if is_letter(c) {
            let mut j = i;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if is_num(c) {
            let mut j = i;
            while j < n && is_num(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if !is_ws(c) {
            let mut j = i;
            while j < n && !is_ws(chars[j]) && !is_letter(chars[j]) && !is_num(chars[j]) {
                j += 1;
            }
            words.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        // Whitespace run.
        let mut j = i;
        while j < n && is_ws(chars[j]) {
            j += 1;
        }
        if j == n {
            words.push(chars[i..j].iter().collect());
            i = j;
        } else if j - i > 1 {
            // `\s+(?!\S)`: all but the last whitespace char.
            words.push(chars[i..j - 1].iter().collect());
            i = j - 1;
        } else {
            // Single whitespace char that isn't a space prefix (e.g. "\nYou")
            // forms its own token via the final `\s+` alternative.
            words.push(chars[i..j].iter().collect());
            i = j;
        }
    }
    words
}

/// Approximation of `\p{M}` (combining marks) with `char` predicates.
///
/// `std` exposes no Unicode general category, so this is a range table over
/// the combining blocks. ASCII is exact (no ASCII char is a mark), which is
/// what tokenizer parity prompts exercise; for other scripts it is a
/// best-effort attachment of diacritics to their base letter.
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06DC
            | 0x06DF..=0x06E8
            | 0x06EA..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20F0
            | 0xFE20..=0xFE2F
    )
}

/// End of the first piece of a whitespace run under
/// `\s*[\r\n]+|\s+(?!\S)|\s+`.
///
/// `\s*` is greedy and may itself cross newlines, so when the run contains
/// one the piece ends after the LAST newline: for `"a\n \nb"` the regex takes
/// `"\n \n"` as one piece (`\s*` = `"\n "`, `[\r\n]+` = `"\n"`), not `"\n"`
/// followed by `" \n"`.
fn whitespace_piece_end(chars: &[char], i: usize) -> usize {
    let n = chars.len();
    let mut j = i;
    while j < n && chars[j].is_whitespace() {
        j += 1;
    }
    if let Some(last) = (i..j).rev().find(|&k| chars[k] == '\r' || chars[k] == '\n') {
        return last + 1;
    }
    if j < n && j > i + 1 {
        // `\s+(?!\S)`: leave the last whitespace char for the next piece.
        j - 1
    } else {
        j
    }
}

/// GPT-4o / pixtral BPE pre-tokenizer, implemented as a scanner.
///
/// GPT-4o (`max_digits = 3`, contractions):
/// `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
///
/// Pixtral is the same shape with a single `\p{N}` and no contraction suffix.
fn split_on_case_run_pretokenize(s: &str, max_digits: usize, contractions: bool) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let is_pre = |c: char| c != '\r' && c != '\n' && !c.is_alphabetic() && !c.is_numeric();
    let is_other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}] without a
    // Unicode category table: case where std knows it, other letters in both
    // classes (the real classes overlap on Lm/Lo), marks always.
    let is_upper = |c: char| {
        c.is_uppercase() || (c.is_alphabetic() && !c.is_lowercase()) || is_combining_mark(c)
    };
    let is_lower = |c: char| {
        c.is_lowercase() || (c.is_alphabetic() && !c.is_uppercase()) || is_combining_mark(c)
    };

    // First alternative: upper* lower+, backtracking over the greedy upper run.
    let alt1 = |j: usize| -> Option<usize> {
        let mut u = j;
        while u < n && is_upper(chars[u]) {
            u += 1;
        }
        for b in (j..=u).rev() {
            if b < n && is_lower(chars[b]) {
                let mut e = b + 1;
                while e < n && is_lower(chars[e]) {
                    e += 1;
                }
                return Some(e);
            }
        }
        None
    };
    // Second alternative: upper+ lower*.
    let alt2 = |j: usize| -> Option<usize> {
        let mut u = j;
        while u < n && is_upper(chars[u]) {
            u += 1;
        }
        if u == j {
            return None;
        }
        while u < n && is_lower(chars[u]) {
            u += 1;
        }
        Some(u)
    };

    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        // The optional `[^\r\n\p{L}\p{N}]?` prefix is tried first (greedy), then
        // dropped, for each alternative in turn.
        let starts: &[usize] = if is_pre(c) { &[i + 1, i] } else { &[i] };
        let mut end = None;
        for &j in starts {
            if let Some(e) = alt1(j) {
                end = Some(e);
                break;
            }
        }
        if end.is_none() {
            for &j in starts {
                if let Some(e) = alt2(j) {
                    end = Some(e);
                    break;
                }
            }
        }
        if let Some(mut e) = end {
            if contractions {
                for cand in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
                    let cl: Vec<char> = cand.chars().collect();
                    if e + cl.len() <= n
                        && chars[e..e + cl.len()]
                            .iter()
                            .zip(cl.iter())
                            .all(|(a, b)| a.to_ascii_lowercase() == *b)
                    {
                        e += cl.len();
                        break;
                    }
                }
            }
            words.push(chars[i..e].iter().collect());
            i = e;
            continue;
        }

        // \p{N}{1,max_digits}
        if c.is_numeric() {
            let mut k = i + 1;
            while k < n && k - i < max_digits && chars[k].is_numeric() {
                k += 1;
            }
            words.push(chars[i..k].iter().collect());
            i = k;
            continue;
        }

        // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        let j = if c == ' ' && i + 1 < n && is_other(chars[i + 1]) {
            i + 1
        } else {
            i
        };
        if j < n && is_other(chars[j]) {
            let mut k = j;
            while k < n && is_other(chars[k]) {
                k += 1;
            }
            while k < n && matches!(chars[k], '\r' | '\n' | '/') {
                k += 1;
            }
            words.push(chars[i..k].iter().collect());
            i = k;
            continue;
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let e = whitespace_piece_end(&chars, i);
            words.push(chars[i..e].iter().collect());
            i = e;
            continue;
        }

        words.push(c.to_string());
        i += 1;
    }
    words
}

/// GPT-4o/o200k pre-tokenizer: case runs, contraction suffix, 1-3 digit
/// groups, `/`-aware punctuation tail.
fn split_on_gpt4o_pretokenize(s: &str) -> Vec<String> {
    split_on_case_run_pretokenize(s, 3, true)
}

/// Pixtral pre-tokenizer: the GPT-4o case-run shape with single digits and no
/// contraction suffix.
fn split_on_pixtral_pretokenize(s: &str) -> Vec<String> {
    split_on_case_run_pretokenize(s, 1, false)
}

/// Calculate the byte offset of char index `idx` in the original string
/// described by `chars`.
#[allow(dead_code)]
fn char_byte_offset(chars: &[char], idx: usize) -> usize {
    chars[..idx].iter().map(|c| c.len_utf8()).sum()
}

#[cfg(test)]
mod chat_template_tests {
    use super::*;

    #[test]
    fn renders_chatml_template_with_messages() {
        let tpl = "{{ bos_token }}{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}{% endfor %}".to_string();
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are grim.".into(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi.".into(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("render must succeed");
        assert!(
            rendered.contains("<|im_start|>system"),
            "missing system role"
        );
        assert!(rendered.contains("You are grim."), "missing system content");
        assert!(rendered.contains("<|im_start|>user"), "missing user role");
        assert!(rendered.contains("Hi."), "missing user content");
        assert!(rendered.contains("<|im_end|>"), "missing im_end marker");
    }

    #[test]
    fn renders_single_user_turn() {
        let tpl = "{{'<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>'}}".to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "translate: hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("render must succeed");
        assert_eq!(rendered, "<|im_start|>user\ntranslate: hi<|im_end|>");
    }

    #[test]
    fn unparseable_template_errors() {
        // A syntactically broken template should surface a parse error, not panic.
        assert!(
            render_chat_template("{% if %}", &[], false, "", "", None, None).is_err(),
            "malformed template must error"
        );
    }

    /// A tool-aware template (Hermes-2-Pro style) must receive the `tools`
    /// array and render the function definitions into the prompt.
    #[test]
    fn renders_tools_for_hermes_style_template() {
        // Simplified Hermes-2-Pro tool section: emits an XML-ish block listing each tool's function name and reads the city property
        // from the parameters schema (minijinja has no `tojson` filter, so we drill into the nested value directly instead).
        let tpl = "{% if tools %}<tools>{% for t in tools %}<tool>{{ t['function']['name'] }} {{ t['function']['parameters']['properties']['city']['type'] }}</tool>{% endfor %}</tools>{% endif %}{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}".to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "What's the weather?".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let tools = vec![ToolDef {
            r#type: "function".into(),
            function: FunctionDef {
                name: "get_weather".into(),
                description: Some("Get the current weather".into()),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                })),
            },
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", Some(&tools), None)
            .expect("render must succeed");
        assert!(rendered.contains("<tools>"), "missing tools block");
        assert!(rendered.contains("get_weather"), "missing function name");
        assert!(
            rendered.contains("string"),
            "parameters schema not rendered"
        );
    }

    /// `tool_choice == "none"` must suppress tool definitions in the prompt. A
    /// template that honors the directive omits the tools block.
    #[test]
    fn tool_choice_none_suppresses_in_template() {
        let tpl = "{% if tool_choice and tool_choice != 'none' %}<tools>{% for t in tools %}{{ t['function']['name'] }}{% endfor %}</tools>{% endif %}{{ messages[0]['content'] }}".to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let tools = vec![ToolDef {
            r#type: "function".into(),
            function: FunctionDef {
                name: "f".into(),
                description: None,
                parameters: None,
            },
        }];
        let rendered = render_chat_template(
            &tpl,
            &msgs,
            false,
            "",
            "",
            Some(&tools),
            Some(&ToolChoice::None),
        )
        .expect("render must succeed");
        assert!(!rendered.contains("<tools>"), "tools should be suppressed");
        assert_eq!(rendered, "hi");
    }

    /// A message carrying an assistant tool call must serialize `tool_calls`
    /// so a tool-aware template can render prior tool invocations.
    #[test]
    fn renders_assistant_tool_calls_in_message() {
        let tpl = "{% for m in messages %}{% if m['tool_calls'] %}{% for tc in m['tool_calls'] %}<call>{{ tc['name'] }}({{ tc['arguments'] }})</call>{% endfor %}{% else %}{{ m['role'] }}: {{ m['content'] }}{% endif %}\n{% endfor %}".to_string();
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: "Get weather for Paris".into(),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: "".into(),
                tool_calls: Some(vec![ToolCallMsg {
                    id: "call_1".into(),
                    name: "get_weather".into(),
                    arguments: "{\"city\":\"Paris\"}".into(),
                }]),
                tool_call_id: None,
                name: None,
            },
        ];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("render must succeed");
        assert!(
            rendered.contains("<call>get_weather({\"city\":\"Paris\"})</call>"),
            "assistant tool call not rendered; got: {rendered}"
        );
    }

    /// A tool-role message carrying a `tool_call_id` and `name` must round-trip
    /// through the template's normal message-rendering path.
    #[test]
    fn renders_tool_role_message() {
        let tpl =
            "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}".to_string();
        let msgs = vec![ChatMessage {
            role: "tool".into(),
            content: "72°F".into(),
            tool_calls: None,
            tool_call_id: Some("call_1".into()),
            name: Some("get_weather".into()),
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("render must succeed");
        assert!(rendered.contains("tool: 72°F"), "tool message not rendered");
    }

    /// LFM2 / HuggingFace templates use Python-dict methods (`.get()`, `.items()`), whitespace-controlled tags (`{%- ...
    /// -%}`), and the `+` operator for string concatenation - all of which need sanitizer transforms.
    #[test]
    fn renders_lfm2_style_template_with_compat_transforms() {
        let tpl = r#"{{- bos_token -}}
{%- set ns = namespace(s="") -%}
{%- if messages[0]["role"] == "system" -%}
    {%- set ns.s = messages[0]["content"] -%}
{%- endif -%}
{%- if ns.s -%}
    {{- "<|im_start|>system\n" + ns.s + "<|im_end|>\n" -}}
{%- endif -%}
{%- for m in messages -%}
    {{- "<|im_start|>" + m["role"] + "\n" -}}
    {%- if m.get('tool_calls') -%}
        {{- m["tool_calls"] | tojson -}}
    {%- endif -%}
    {{- m["content"] + "<|im_end|>\n" -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- "<|im_start|>assistant\n" -}}
{%- endif -%}"#
            .to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "Hello!".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_chat_template(&tpl, &msgs, true, "<bos>", "<eos>", None, None)
            .expect("LFM2-style template must render without falling back");
        assert!(rendered.contains("<bos>"), "missing bos_token");
        assert!(
            rendered.contains("<|im_start|>user"),
            "missing user role marker"
        );
        assert!(rendered.contains("Hello!"), "missing user content");
        assert!(
            rendered.contains("<|im_start|>assistant"),
            "missing generation prompt"
        );
        // No system message was provided, so the system block should be absent.
        assert!(
            !rendered.contains("<|im_start|>system"),
            "system block should not appear without a system message"
        );
    }

    /// HuggingFace templates call `raise_exception` with varying arity (sometimes 1 arg, sometimes 2+).
    /// The function must accept any number of arguments without failing the render.
    #[test]
    fn renders_template_with_raise_exception_multi_arg() {
        let tpl = r#"{%- if messages | length > 100 -%}
    {{- raise_exception("too many messages", "truncate") -}}
{%- endif -%}
{%- for m in messages -%}
{{ m['role'] }}: {{ m['content'] }}
{%- endfor -%}"#
            .to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("raise_exception with multiple args must not fail");
        assert!(rendered.contains("user: hi"));
    }

    /// HuggingFace templates (e.g. MiniCPM5, Ternary-Bonsai) use Python string
    /// methods `.startswith()` and `.endswith()` which minijinja does not implement.
    #[test]
    fn renders_template_with_startswith_endswith() {
        let tpl = r#"{%- set s = "hello world" -%}
{%- if s.startswith("hello") -%}START{% endif -%}
{%- if s.endswith("world") -%}END{% endif -%}
{%- if not s.startswith("xyz") -%}NOTXYZ{% endif -%}"#
            .to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("startswith/endswith template must render");
        assert!(rendered.contains("START"), "startswith match failed");
        assert!(rendered.contains("END"), "endswith match failed");
        assert!(rendered.contains("NOTXYZ"), "startswith non-match failed");
    }

    /// MiniCPM5 and other HF templates use `messages[loop.index0 + 1]` for lookahead.
    /// Arithmetic addition `+` must not be converted to `~` string concatenation.
    #[test]
    fn renders_template_with_loop_index_arithmetic() {
        let tpl = r#"{%- for message in messages -%}
{%- if message.role == "user" -%}
<|im_start|>user
{{ message.content }}<|im_end|>
{%- if loop.last or (messages[loop.index0 + 1].role != "tool") -%}
<|im_start|>assistant
{%- endif -%}
{%- endif -%}
{%- endfor -%}"#
            .to_string();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hello".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rendered = render_chat_template(&tpl, &msgs, false, "", "", None, None)
            .expect("template with loop.index0 + 1 must render");
        assert!(rendered.contains("<|im_start|>user\nhello<|im_end|><|im_start|>assistant"));
    }
}

#[cfg(test)]
mod wi_e3_tests {
    use super::*;

    /// WI-E3: parallel chunked encode must produce byte-identical output to the serial path.
    /// The threshold is 8192 bytes, so build a >8 KiB sample and compare against forced-serial.
    #[test]
    fn parallel_encode_matches_serial_on_mixed_text() {
        let tok = GgufTokenizer::default();
        // Mixed-language multi-line sample crossing the 8192-byte gate.
        let mut text = String::new();
        for i in 0..400 {
            text.push_str(&format!(
                "The cathedral was built in {} and remains a symbol of the region.\n",
                1100 + i
            ));
            if i % 7 == 0 {
                text.push_str("Zusammenfassung der wichtigsten Ergebnisse der Untersuchung.\n");
            }
            if i % 11 == 0 {
                text.push_str("数字とテキストが混在する行。\n");
            }
        }
        assert!(text.len() >= 8192, "sample must exceed the parallel gate");

        let parallel = tok.encode(&text);
        // Serial reference: encode in <=4KB slices at newline boundaries.
        let mut serial = Vec::new();
        for line_group in split_lines_for_test(&text, 4096) {
            serial.extend(tok.encode(line_group));
        }
        assert_eq!(
            parallel, serial,
            "parallel chunked encode diverged from serial"
        );
    }

    fn split_lines_for_test(text: &str, target: usize) -> Vec<&str> {
        let mut out = Vec::new();
        let mut start = 0;
        for (end, _) in text
            .match_indices('\n')
            .scan((), |_, x| Some(x))
            .collect::<Vec<_>>()
        {
            if end - start >= target {
                out.push(&text[start..=end]);
                start = end + 1;
            }
        }
        if start < text.len() {
            out.push(&text[start..]);
        }
        out
    }

    #[test]
    fn chunk_bounds_covers_whole_text_at_char_boundaries() {
        let text = "line one\nline two\nline three\n".repeat(50);
        for target in [64usize, 128, 4096] {
            let bounds = super::chunk_bounds(&text, target);
            let mut covered = 0usize;
            for (i, &(a, b)) in bounds.iter().enumerate() {
                assert!(text.is_char_boundary(a) && text.is_char_boundary(b));
                assert_eq!(a, covered, "bounds must be contiguous (chunk {i})");
                covered = b;
            }
            assert_eq!(covered, text.len());
        }
    }

    #[test]
    fn test_parallel_encode_10_varied_samples_parity() {
        let tok = GgufTokenizer::default();
        let samples: Vec<String> = vec![
            // 1. English prose
            "The quick brown fox jumps over the lazy dog. A journey of a thousand miles begins with a single step.\n".repeat(200),
            // 2. German prose
            "Zusammenfassung der wichtigsten Ergebnisse der Untersuchung über künstliche Intelligenz und maschinelles Lernen.\n".repeat(200),
            // 3. Japanese CJK
            "自然言語処理におけるトークナイザーの並列化と性能最適化に関する研究報告書。\n".repeat(200),
            // 4. Source code
            "fn compute_kernel(a: &[f32], b: &[f32], c: &mut [f32]) { for i in 0..a.len() { c[i] = a[i] * b[i] + 1.0; } }\n".repeat(200),
            // 5. Numerical tables
            "Row 0: 1.2345, 6.7890, 0.0012, -4.5678, 9.8765\nRow 1: 3.1415, 2.7182, 1.4142, -0.5772, 0.6931\n".repeat(200),
            // 6. Math symbols & unicode punctuation
            "Theorem 1: ∀x ∈ ℝ, ∃y: x² + y² ≥ 0 ⇒ lim_{n→∞} (1 + 1/n)^n = e ≈ 2.71828.\n".repeat(200),
            // 7. JSON structural
            "{\"id\": 42, \"model\": \"grim-v1\", \"status\": \"active\", \"metrics\": {\"tps\": 128.5, \"p99\": 12.4}}\n".repeat(200),
            // 8. Repetitive tokens
            "word word word word word word word word word word word word word word word word\n".repeat(200),
            // 9. Whitespace & indentation
            "    indented line 1\n        nested line 2\n            deep line 3\n".repeat(200),
            // 10. Markdown document
            "# Section Title\n\nHere is a paragraph explaining tokenizer benchmarks.\n\n- item 1\n- item 2\n".repeat(200),
        ];

        for (idx, sample) in samples.iter().enumerate() {
            assert!(
                sample.len() >= 8192,
                "sample {idx} must cross 8192 byte parallel threshold"
            );
            let parallel = tok.encode(sample);
            let mut serial = Vec::new();
            for line_group in split_lines_for_test(sample, 4096) {
                serial.extend(tok.encode(line_group));
            }
            assert_eq!(
                parallel, serial,
                "sample {idx} parallel encode diverged from serial"
            );
        }
    }
}

#[cfg(test)]
mod leading_space_tests {
    use super::*;

    /// A minimal but faithful byte-level BPE tokenizer: the two words that a
    /// leading-space bug would collapse, plus the pieces a BPE pass would
    /// otherwise assemble, so the encode path is genuinely exercised.
    fn toy() -> GgufTokenizer {
        let tokens: Vec<String> = vec![
            // byte-level pieces, spelled the way a GPT-2 vocab spells them
            "H", "e", "l", "o", "Hello", "ĠH", "ĠHello", "Ġ", "<unk>",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let token_to_id: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        GgufTokenizer {
            tokens,
            token_to_id,
            scores: None,
            model_type: "bpe".into(),
            bpe_merges: Some(HashMap::new()),
            byte_decoder: None,
            eos_token_id: None,
            bos_token_id: None,
            add_bos_token: false,
            unk_token_id: None,
            chat_template: None,
            architecture: None,
            pre: None,
            added_tokens: Vec::new(),
        }
    }

    fn id(t: &GgufTokenizer, piece: &str) -> u32 {
        *t.token_to_id
            .get(piece)
            .unwrap_or_else(|| panic!("no id for {piece}"))
    }

    /// THE TEST. A raw prompt of "Hello" and one of " Hello" are different
    /// strings and must not collapse onto the same token.
    ///
    /// Observed on a real run: both encoded to a single token displayed as
    /// "ĠHello", so the leading space was being invented or discarded, and the
    /// model conditioned its very first logit on the wrong input. That is
    /// sufficient to produce gibberish at temperature 0.
    #[test]
    fn leading_space_is_not_invented_and_not_discarded() {
        let t = toy();
        let bare = t.encode("Hello");
        let spaced = t.encode(" Hello");
        assert_ne!(
            bare, spaced,
            "\"Hello\" and \" Hello\" must not encode to the same tokens"
        );
    }

    /// "Hello" with no leading space must select the unprefixed token, so the
    /// first token the model sees is the one the caller wrote.
    #[test]
    fn a_bare_prompt_encodes_without_a_space_prefix() {
        let t = toy();
        let ids = t.encode("Hello");
        assert_eq!(
            ids,
            vec![id(&t, "Hello")],
            "bare prompt must not gain a Ġ prefix"
        );
    }

    /// And the converse: a prompt that really does start with a space must
    /// select the space-prefixed token, not be trimmed to the bare one.
    #[test]
    fn a_spaced_prompt_keeps_its_space_prefix() {
        let t = toy();
        let ids = t.encode(" Hello");
        assert_eq!(
            ids,
            vec![id(&t, "ĠHello")],
            "a real leading space must survive"
        );
    }

    /// A space in the MIDDLE must also be preserved, which is the same rule
    /// applied where it is easier to get right.
    #[test]
    fn an_inner_space_is_preserved() {
        let t = toy();
        let ids = t.encode("Hello world");
        assert!(
            ids.len() >= 2,
            "inner space must split the words, got {ids:?}"
        );
        assert_ne!(
            ids[0], ids[1],
            "the two words must not collapse onto one token"
        );
    }
}

#[cfg(test)]
mod xing_added_token_tests {

    /// Xing4.0's control tokens must survive tokenization as SINGLE ids.
    ///
    /// The reference (llama.cpp `llama-tokenize`, same GGUF) turns the chat
    /// template's `<_system>`, `<_user>`, `<_bot>` and `<think>` into ids
    /// 6 / 4 / 5 / 9. A tokenizer that does not know those are added tokens
    /// runs them through ordinary BPE and shreds them into `<`, `_`,
    /// `system`, `>` — 4 tokens instead of 1, with a spurious `▁` prefix.
    ///
    /// This is not a cosmetic difference. The model is fed a structurally
    /// different prompt than it was trained on, which is why the whole
    /// Xing4.0 output was gibberish while every math gate stayed green: the
    /// gates compare device against host, and both were fed the same wrong
    /// token sequence.
    ///
    /// The full expected id list is the reference's, verbatim.
    #[test]
    fn xing40_control_tokens_encode_as_single_added_tokens() {
        let Ok(path) = std::env::var("XING_GGUF") else {
            eprintln!("skipped: XING_GGUF not set");
            return;
        };
        let system = "<_system>你是中国电信星辰语义大模型，英文名是Xing，你是由中电信人工智能科技有限公司研发的人工智能助手。";
        let text_suffix = "<_user>The capital of France is<_bot><think>";
        let text = format!("{system}\n{text_suffix}");
        let expected: Vec<u32> = vec![
            6, 4318, 14524, 20182, 45871, 83323, 124453, 10075, 124386, 11895, 124661, 124415,
            124621, 424, 124386, 8557, 124779, 124457, 20182, 15147, 21607, 6732, 108982, 31395,
            124395, 35, 4, 511, 5756, 435, 8062, 468, 5, 9,
        ];

        let prov = crate::tprov::GgufProvider::open(&path).expect("open gguf");
        let tok = prov.tokenizer().expect("build tokenizer");
        let got = tok.encode(&text);

        assert_eq!(
            got.len(),
            expected.len(),
            "token count {} != reference {} — added tokens are being split.\n  got:      {got:?}\n  expected: {expected:?}",
            got.len(),
            expected.len()
        );
        assert_eq!(got, expected, "token ids differ from the reference");

        // The FULL chat-template render, not just the hand-written string: the
        // template's trailing "\n" must survive the segment split intact. The
        // reference (llama-tokenize, same GGUF) gives 38 ids here, ending
        // `<think>`(9), `▁`(124361), `\n`(35) — the lone space token before the
        // newline is what the reference produces too, so the SentencePiece
        // dummy prefix on a trailing newline is NOT a bug and must not be
        // "cleaned up".
        let rendered = format!("{system}\n\n\n{text_suffix}\n");
        let want_tail: Vec<u32> = vec![
            6, 4318, 14524, 20182, 45871, 83323, 124453, 10075, 124386, 11895, 124661, 124415,
            124621, 424, 124386, 8557, 124779, 124457, 20182, 15147, 21607, 6732, 108982, 31395,
            124395, 35, 35, 35, 4, 511, 5756, 435, 8062, 468, 5, 9, 124361, 35,
        ];
        let got_tail = tok.encode(&rendered);
        assert_eq!(
            got_tail, want_tail,
            "the template-rendered prompt must encode to the reference's 38 ids"
        );
    }

    /// The added-token set must come from the GGUF's own
    /// `tokenizer.ggml.token_type`, not from a hardcoded list. This GGUF has NO
    /// `added_tokens` and NO `merges` array — the only place the control tokens
    /// are identified is their token type.
    #[test]
    fn xing40_added_tokens_come_from_token_type_metadata() {
        let Ok(path) = std::env::var("XING_GGUF") else {
            eprintln!("skipped: XING_GGUF not set");
            return;
        };
        let prov = crate::tprov::GgufProvider::open(&path).expect("open gguf");
        let added = prov.tokenizer().expect("build tokenizer").added_tokens;
        for want in ["<_system>", "<_user>", "<_bot>", "<think>"] {
            assert!(
                added.iter().any(|t| t == want),
                "`{want}` must be recognised as an added token; got {added:?}"
            );
        }
    }
}

/// Split a string into maximal runs of non-newline characters and maximal
/// runs of newline characters - the `[^\n]+|[\n]+` pre-tokenizer split.
fn split_newline_runs(text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let is_nl = bytes[i] == b'\n';
        let mut j = i + 1;
        while j < bytes.len() && (bytes[j] == b'\n') == is_nl {
            j += 1;
        }
        out.push(&text[start..j]);
        start = j;
        i = j;
    }
    out
}

#[cfg(test)]
mod gemma4_tokenizer_tests {
    use super::*;

    /// Add the character-level merges that assemble `word` from its characters,
    /// in the order a BPE trainer would emit them (the rank grows along the
    /// chain, so the merge sequence rebuilds the word).
    fn merges_for(word: &str, rank: &mut u32, merges: &mut HashMap<String, u32>) {
        let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        for i in 1..chars.len() {
            let left: String = chars[..i].concat();
            let right: String = chars[i].to_string();
            merges.insert(format!("{left} {right}"), *rank);
            *rank += 1;
        }
    }

    /// Build a Gemma-4-shaped tokenizer: SPM-style BPE over a small vocabulary.
    ///
    /// The vocabulary mirrors the real E4B layout - the space marker is
    /// U+2581 and the words carry it as a prefix - and the merges are the
    /// "first second" pairs llama.cpp reads from `tokenizer.ggml.merges`.
    fn gemma4_tokenizer() -> GgufTokenizer {
        let vocab = [
            "<pad>",
            "<bos>",
            "The",
            "▁capital",
            "▁of",
            "▁France",
            "▁is",
            "a",
            "b",
            "▁ab",
        ];
        let tokens: Vec<String> = vocab.iter().map(|s| s.to_string()).collect();
        let mut token_to_id = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut merges = HashMap::new();
        let mut rank = 0u32;
        for word in ["The", "▁capital", "▁of", "▁France", "▁is", "▁ab"] {
            merges_for(word, &mut rank, &mut merges);
        }
        GgufTokenizer {
            tokens,
            token_to_id,
            scores: None,
            model_type: "gemma4".into(),
            bpe_merges: Some(merges),
            byte_decoder: None,
            eos_token_id: Some(1),
            bos_token_id: Some(1),
            add_bos_token: true,
            unk_token_id: Some(0),
            chat_template: None,
            architecture: Some("gemma4".into()),
            pre: None,
            added_tokens: vec![],
        }
    }

    /// The Gemma-4 tokenizer escapes the spaces to U+2581 and merges over the
    /// WHOLE piece, so " capital" is ONE token.
    ///
    /// The GPT-2 byte-level path (what this tokenizer used to run) emits
    /// "Ġ" + "capital" instead - a structurally different prompt, and the
    /// model answers it with well-formed garbage.
    #[test]
    fn gemma4_escapes_spaces_and_merges_over_the_whole_piece() {
        let tok = gemma4_tokenizer();
        let ids = tok.encode("The capital of France is");
        assert_eq!(
            ids,
            vec![2, 3, 4, 5, 6],
            "expected the space-prefixed word tokens, got {ids:?}"
        );
    }

    /// The merge chain runs inside a word: "▁" + "a" + "b" is one token.
    #[test]
    fn gemma4_applies_the_merge_ranks() {
        let tok = gemma4_tokenizer();
        let ids = tok.encode(" ab");
        assert_eq!(ids, vec![9], "the merge must produce the single ▁ab token");
    }

    /// The pre-tokenizer splits on newlines only, so a newline between two
    /// words keeps them apart instead of gluing them into one merge chain.
    #[test]
    fn gemma4_splits_on_newlines_only() {
        let tok = gemma4_tokenizer();
        let ids = tok.encode("a\nb");
        assert_eq!(
            ids,
            vec![7, 8],
            "a newline must not glue the words together, got {ids:?}"
        );
    }

    #[test]
    fn qwen2_pretokenize_matches_llama_cpp_rules() {
        // Hyphenated names attach '-' to the following letter run (allows '-Y' BPE merge).
        assert_eq!(
            split_on_qwen2_pretokenize("Sung-Yub Kim"),
            vec!["Sung", "-Yub", " Kim"]
        );
        // Single-digit \p{N} splitting.
        assert_eq!(
            split_on_qwen2_pretokenize("2026-11-24"),
            vec!["2", "0", "2", "6", "-", "1", "1", "-", "2", "4"]
        );
        // En/em dashes, double dashes, math symbols, CJK.
        assert_eq!(
            split_on_qwen2_pretokenize("-- foo–bar—baz α+β"),
            vec!["--", " foo", "–bar", "—baz", " α", "+β"]
        );
        // Case-insensitive contractions.
        assert_eq!(
            split_on_qwen2_pretokenize("Don't DON'T"),
            vec!["Don", "'t", " DON", "'T"]
        );
        // Multi-space before word (\s+(?!\S)) and trailing whitespace at EOF (\s+).
        assert_eq!(
            split_on_qwen2_pretokenize("a   b   "),
            vec!["a", "  ", " b", "   "]
        );
        // Spaces before newline (\s*[\r\n]+).
        assert_eq!(
            split_on_qwen2_pretokenize("a  \nb"),
            vec!["a", "  \n", "b"]
        );
    }
}

#[cfg(test)]
mod hf_siblings_tests {
    use super::*;

    /// from_hf_json must refine eos/bos from sibling tokenizer_config.json and
    /// pick up the chat template from chat_template.jinja — the bare
    /// tokenizer.json fallback chain can land on a model's PAD token (Inkling:
    /// `<|endoftext|>` is pad, real EOS is `<|content_model_end_sampling|>`).
    #[test]
    fn from_hf_json_reads_sibling_config_and_template() {
        let dir = std::env::temp_dir().join(format!("grim_tok_sib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tj = dir.join("tokenizer.json");
        std::fs::write(
            &tj,
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {"<|endoftext|>": 0, "<|content_model_end_sampling|>": 1, "hello": 2, " world": 3},
                    "merges": []
                },
                "added_tokens": []
            }"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"eos_token": "<|content_model_end_sampling|>", "pad_token": "<|endoftext|>"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}<|message_{{m.role}}|>{{m['content']}}<|end_message|>{% endfor %}",
        )
        .unwrap();

        let tok = GgufTokenizer::from_hf_json(tj.to_str().unwrap()).unwrap();
        assert_eq!(tok.eos_token_id, Some(1), "EOS must come from tokenizer_config.json, not the <|endoftext|>-first fallback");
        assert_eq!(tok.chat_template.as_deref(), Some("{% for m in messages %}<|message_{{m.role}}|>{{m['content']}}<|end_message|>{% endfor %}"));

        // and the template renders through the standard path
        let out = render_chat_template(
            tok.chat_template.as_deref().unwrap(),
            &[ChatMessage { role: "user".into(), content: "hi".into(), name: None, tool_calls: None, tool_call_id: None }],
            false, "", "", None, None,
        )
        .unwrap();
        assert_eq!(out, "<|message_user|>hi<|end_message|>");

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod pretokenizer_dispatch_tests {
    use super::*;

    fn tok(pre: Option<&str>, arch: Option<&str>) -> GgufTokenizer {
        GgufTokenizer {
            pre: pre.map(String::from),
            architecture: arch.map(String::from),
            ..Default::default()
        }
    }

    /// The declared `tokenizer.ggml.pre` is the exact split the vocabulary was
    /// trained with, so it wins even when the architecture would pick another.
    #[test]
    fn declared_pre_wins_over_architecture() {
        assert_eq!(
            tok(Some("gpt-4o"), Some("llama")).pre_tokenizer(),
            PreTokenizer::Gpt4o
        );
        assert_eq!(
            tok(Some("pixtral"), Some("qwen2")).pre_tokenizer(),
            PreTokenizer::Pixtral
        );
        assert_eq!(
            tok(Some("qwen35"), Some("llama")).pre_tokenizer(),
            PreTokenizer::Qwen35
        );
    }

    /// The architecture is a fallback for files that declare no `pre` at all;
    /// an unhandled declared name keeps the generic GPT-2 split instead of
    /// silently re-deriving from the architecture.
    #[test]
    fn architecture_is_only_the_fallback() {
        assert_eq!(
            tok(None, Some("qwen2")).pre_tokenizer(),
            PreTokenizer::Qwen2
        );
        assert_eq!(
            tok(None, Some("qwen35")).pre_tokenizer(),
            PreTokenizer::Qwen35
        );
        assert_eq!(tok(None, Some("llama")).pre_tokenizer(), PreTokenizer::Gpt2);
        assert_eq!(
            tok(Some("llama-bpe"), Some("qwen2")).pre_tokenizer(),
            PreTokenizer::Gpt2
        );
    }

    /// The GPT-4o/o200k pattern: case runs, contraction suffix, 1-3 digit
    /// groups and a `/`-aware punctuation tail.
    #[test]
    fn gpt4o_case_runs_contractions_and_digit_groups() {
        assert_eq!(
            split_on_gpt4o_pretokenize("HelloWorld"),
            vec!["Hello", "World"]
        );
        assert_eq!(split_on_gpt4o_pretokenize("don't"), vec!["don't"]);
        assert_eq!(split_on_gpt4o_pretokenize("1234"), vec!["123", "4"]);
        assert_eq!(split_on_gpt4o_pretokenize("a/b"), vec!["a", "/b"]);
        // The greedy lower run after the first upper letter swallows the rest.
        assert_eq!(split_on_gpt4o_pretokenize("HTTPServer"), vec!["HTTPServer"]);
    }

    /// The pixtral pattern is the same case-run shape without contractions and
    /// with single digits.
    #[test]
    fn pixtral_has_single_digits_and_no_contractions() {
        assert_eq!(
            split_on_pixtral_pretokenize("1234"),
            vec!["1", "2", "3", "4"]
        );
        assert_eq!(split_on_pixtral_pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(
            split_on_pixtral_pretokenize("HelloWorld"),
            vec!["Hello", "World"]
        );
    }

    /// Qwen3.5's pattern is Qwen2's with `[\p{L}\p{M}]`: a combining mark stays
    /// attached to its base letter instead of becoming punctuation.
    #[test]
    fn qwen35_attaches_combining_marks_where_qwen2_splits_them() {
        let text = "e\u{301} x";
        assert_eq!(split_on_qwen2_pretokenize(text), vec!["e", "\u{301}", " x"]);
        assert_eq!(split_on_qwen35_pretokenize(text), vec!["e\u{301}", " x"]);
        // ASCII is unchanged between the two.
        for s in ["Sung-Yub Kim", "2026-11-24", "a  \nb", "-- foo–bar"] {
            assert_eq!(
                split_on_qwen2_pretokenize(s),
                split_on_qwen35_pretokenize(s)
            );
        }
    }

    /// `\s*` in `\s*[\r\n]+` is greedy and crosses newlines: a run with a
    /// newline on both sides of spaces is ONE piece ending at the last newline.
    #[test]
    fn whitespace_piece_ends_at_the_last_newline() {
        let chars: Vec<char> = "a\n \nb".chars().collect();
        assert_eq!(whitespace_piece_end(&chars, 1), 4);
        assert_eq!(
            split_on_gpt4o_pretokenize("a\n \nb"),
            vec!["a", "\n \n", "b"]
        );
        assert_eq!(
            split_on_qwen2_pretokenize("a\n \nb"),
            vec!["a", "\n \n", "b"]
        );
        // The pre-existing shapes keep their splits.
        assert_eq!(split_on_qwen2_pretokenize("a  \nb"), vec!["a", "  \n", "b"]);
        assert_eq!(split_on_qwen2_pretokenize("a   b"), vec!["a", "  ", " b"]);
        assert_eq!(split_on_qwen2_pretokenize("a   "), vec!["a", "   "]);
    }

    /// Qwen4 declares `qwen4`; it must keep the Qwen single-digit split the
    /// architecture fallback used to give it, not the GPT-2 default.
    #[test]
    fn qwen4_declared_pre_keeps_the_qwen_split() {
        assert_eq!(
            tok(Some("qwen4"), Some("qwen4exp")).pre_tokenizer(),
            PreTokenizer::Qwen2
        );
        assert_eq!(
            split_on_qwen2_pretokenize("1234"),
            vec!["1", "2", "3", "4"],
            "the Qwen family splits digits one at a time"
        );
    }

    /// Real-vocabulary check: the shipped Qwen4MoE GGUF declares `qwen4` and
    /// has no multi-digit tokens, so its digits must split one at a time.
    #[test]
    fn qwen4_real_vocab_declares_the_qwen_split() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4MoE/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf");
        if !path.exists() {
            eprintln!("[skipped: {} not present]", path.display());
            return;
        }
        let f = crate::gguf::read_gguf(std::fs::File::open(&path).unwrap()).unwrap();
        let t = GgufTokenizer::from_metadata(&f.metadata).unwrap();
        assert_eq!(t.pre.as_deref(), Some("qwen4"));
        assert_eq!(t.pre_tokenizer(), PreTokenizer::Qwen2);
        let digit_pieces = split_on_qwen2_pretokenize("1234");
        assert_eq!(digit_pieces.len(), 4);
        let digit_ids: Vec<u32> = digit_pieces.iter().flat_map(|p| t.encode(p)).collect();
        assert_eq!(digit_ids.len(), 4, "one token per digit");
        assert_eq!(digit_ids, t.encode("1234"));
    }

    /// `from_metadata` must carry the declared pre-tokenizer name.
    #[test]
    fn from_metadata_reads_the_declared_pre() {
        let mut metadata: HashMap<String, GgufValue> = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.model".into(),
            GgufValue::String("gpt2".into()),
        );
        metadata.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(vec![
                GgufValue::String("a".into()),
                GgufValue::String("b".into()),
            ]),
        );
        metadata.insert(
            "tokenizer.ggml.pre".into(),
            GgufValue::String("gpt-4o".into()),
        );
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("llama".into()),
        );
        let t = GgufTokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(t.pre.as_deref(), Some("gpt-4o"));
        assert_eq!(t.pre_tokenizer(), PreTokenizer::Gpt4o);
    }

    /// Token-id fixture for the GPT-4o/o200k split: a byte-level toy vocab
    /// where every expected piece is one whole token, so the ids pin the piece
    /// boundaries (a GPT-2 split would produce different pieces for
    /// "1234" / " world").
    #[test]
    fn gpt4o_token_id_fixture() {
        let pieces = [
            "Hello", "Ġworld", "Ġ", "123", "4", "Ġdon't", "don", "'", "t",
        ];
        let tokens: Vec<String> = pieces.iter().map(|s| s.to_string()).collect();
        let token_to_id: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let t = GgufTokenizer {
            tokens,
            token_to_id,
            model_type: "bpe".into(),
            bpe_merges: Some(HashMap::new()),
            byte_decoder: Some(gpt2_byte_decoder()),
            pre: Some("gpt-4o".into()),
            ..Default::default()
        };
        assert_eq!(
            t.encode("Hello world 1234 don't"),
            vec![0, 1, 2, 3, 4, 5],
            "pieces must be Hello | Ġworld | Ġ | 123 | 4 | Ġdon't"
        );
    }
}

/// T2.4 (A1): `token_bytes` is the byte-exact inverse of encode's
/// pre-tokenization. Round-tripping through it must reproduce the original
/// text byte for byte wherever encode is lossless, and must never inherit
/// `decode`'s lossy UTF-8 replacement.
#[cfg(test)]
mod token_bytes_tests {
    use super::*;

    /// Byte-level BPE vocabulary covering every byte plus a few merges, so
    /// encode exercises the GPT-2 byte encoder and the merge loop.
    fn byte_bpe() -> GgufTokenizer {
        let encoder = gpt2_byte_encoder();
        let mut tokens: Vec<String> = (0u16..=255)
            .map(|b| encoder[&(b as u8)].to_string())
            .collect();
        tokens.extend(
            ["Hello", "Ġw", "Ġworld"]
                .into_iter()
                .map(String::from),
        );
        let token_to_id: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut merges = HashMap::new();
        merges.insert("Ġ w".to_string(), 0u32);
        merges.insert("Ġw o".to_string(), 1);
        merges.insert("Ġwo rld".to_string(), 2);
        GgufTokenizer {
            tokens,
            token_to_id,
            scores: None,
            model_type: "bpe".into(),
            bpe_merges: Some(merges),
            byte_decoder: Some(gpt2_byte_decoder()),
            ..Default::default()
        }
    }

    /// SentencePiece-style vocabulary with the `▁` marker ladder for
    /// " Hello world", a char-fallback byte piece for `é`, and a control token.
    fn spm() -> GgufTokenizer {
        let pieces = [
            "▁", "▁H", "▁He", "▁Hel", "▁Hell", "▁Hello", "▁w", "▁wo", "▁wor",
            "▁worl", "▁world", "H", "e", "l", "o", "w", "r", "d", "<0xE9>",
            "<|im_start|>",
        ];
        let tokens: Vec<String> = pieces.iter().map(|s| s.to_string()).collect();
        let token_to_id: HashMap<String, u32> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        GgufTokenizer {
            tokens,
            token_to_id,
            model_type: "llama".into(),
            added_tokens: vec!["<|im_start|>".to_string()],
            ..Default::default()
        }
    }

    fn round_trip(t: &GgufTokenizer, text: &str) -> Vec<u8> {
        let ids = t.encode(text);
        ids.iter().flat_map(|&id| t.token_bytes(id)).collect()
    }

    /// Sequence-level round trip: the dummy SentencePiece prefix is removed.
    fn round_trip_seq(t: &GgufTokenizer, text: &str) -> Vec<u8> {
        let ids = t.encode(text);
        t.token_bytes_seq(&ids).concat()
    }

    /// Byte-level BPE: every token's bytes concatenate back to the input,
    /// including multi-byte unicode and newlines.
    #[test]
    fn byte_level_bpe_round_trips() {
        let t = byte_bpe();
        for text in [
            "Hello world",
            " Hello",
            "héllo\nworld",
            "a b c",
            "  double  spaces  ",
        ] {
            assert_eq!(
                round_trip(&t, text),
                text.as_bytes(),
                "round trip failed for {text:?}"
            );
        }
    }

    /// Where decode is lossless (the bytes are valid UTF-8), token_bytes must
    /// agree with it id by id.
    #[test]
    fn agrees_with_decode_where_decode_is_lossless() {
        let t = byte_bpe();
        for id in 0..t.tokens.len() as u32 {
            let bytes = t.token_bytes(id);
            if let Ok(s) = String::from_utf8(bytes.clone()) {
                assert_eq!(
                    s,
                    t.decode(&[id]),
                    "id {id} disagrees with decode although its bytes are valid UTF-8"
                );
            }
        }
    }

    /// Where decode is lossy (a lone continuation byte), token_bytes keeps
    /// the exact byte instead of decode's U+FFFD replacement.
    #[test]
    fn keeps_exact_bytes_where_decode_is_lossy() {
        let t = byte_bpe();
        let lone_char = gpt2_byte_encoder()[&0xC3].to_string();
        let lone = *t.token_to_id.get(&lone_char).unwrap();
        assert_eq!(t.token_bytes(lone), vec![0xC3]);
        assert!(
            t.decode(&[lone]).contains('\u{FFFD}'),
            "decode is expected to be lossy here"
        );
        // The pair still round-trips through encode as valid UTF-8 ("é").
        assert_eq!(round_trip(&t, "é"), "é".as_bytes());
    }

    /// SentencePiece: marker tokens map back to the spaces they stand for.
    #[test]
    fn sentencepiece_markers_map_back_to_spaces() {
        let t = spm();
        assert_eq!(round_trip(&t, " Hello world"), b" Hello world");
        assert_eq!(round_trip(&t, " Hello Hello"), b" Hello Hello");
    }

    /// The first token's leading space is encode's dummy prefix, not text:
    /// a space-less prompt must round-trip exactly through the sequence-level
    /// inverse.
    #[test]
    fn space_less_text_round_trips_at_sequence_level() {
        let t = spm();
        for text in ["Hello world", "Hello", "é"] {
            assert_eq!(
                round_trip_seq(&t, text),
                text.as_bytes(),
                "dummy prefix must be stripped for {text:?}"
            );
        }
        // A real leading space is indistinguishable from the dummy prefix in
        // the ids, so the documented convention drops it.
        assert_eq!(round_trip_seq(&t, " Hello"), b"Hello");
        // The id-level function still reports the raw marker byte.
        let first = t.encode("Hello")[0];
        assert_eq!(t.token_bytes(first).first(), Some(&b' '));
    }

    /// A `<0xXX>` byte-fallback piece stands for the decoded character, which
    /// `decode` does not understand (it emits the literal text). This is the
    /// "against encode's pre-tokenization where decode is not lossless" case.
    #[test]
    fn byte_fallback_piece_is_the_real_character_not_the_literal_text() {
        let t = spm();
        let ids = t.encode(" é");
        let fallback = *t.token_to_id.get("<0xE9>").unwrap();
        assert!(ids.contains(&fallback), "encode must use the byte fallback");
        assert_eq!(t.token_bytes(fallback), "é".as_bytes());
        assert_eq!(t.decode(&[fallback]), "<0xE9>");
        assert_eq!(round_trip(&t, " é"), " é".as_bytes());
    }

    /// Added/control tokens stand for their literal text, markers included.
    #[test]
    fn added_tokens_are_literal() {
        let t = spm();
        let id = *t.token_to_id.get("<|im_start|>").unwrap();
        assert_eq!(t.token_bytes(id), b"<|im_start|>");
        assert_eq!(round_trip(&t, "<|im_start|>"), b"<|im_start|>");
    }

    /// Out-of-range ids carry no bytes rather than panicking.
    #[test]
    fn out_of_range_id_is_empty() {
        let t = spm();
        assert_eq!(t.token_bytes(u32::MAX), Vec::<u8>::new());
    }
}
