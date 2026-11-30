use super::*;

/// Will the saved model run in llama.cpp, Ollama and LM Studio?
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LlamaCpp {
    pub runs: bool,
    /// One plain sentence saying why.
    pub reason: String,
}

/// What the corpus is, when it is a token file (`tokenize`): its ids stay on disk.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CorpusInfo {
    pub tokens: u64,
    pub documents: u64,
    pub vocab: usize,
    /// Always `false` for a token file: only the current minibatch's windows are in memory.
    pub ram_scales_with_corpus: bool,
    pub note: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Preflight {
    /// Trainable parameters of the net (`None` when the sizes are invalid or too large).
    pub params: Option<u64>,
    pub peak_ram_mb: Option<f64>,
    pub ram_available_mb: Option<f64>,
    /// What the engine allows a training run to use (3/4 of the free RAM, at most 16 GiB).
    pub ram_limit_mb: Option<f64>,
    /// `false` only when the peak is known to exceed the limit: the engine would refuse to start.
    pub fits_in_ram: bool,
    pub seconds: Option<f64>,
    pub llama_cpp: LlamaCpp,
    /// Set when the corpus is a token file.
    pub corpus: Option<CorpusInfo>,
    /// Why the run cannot start for a reason other than RAM.
    pub problems: Vec<String>,
}

/// The llama.cpp verdict from the vocabulary setting alone: 0 = character level (the generic
/// `ferrum` layout, which only Ferrum reads), 256 or more = byte-level BPE (`gpt2` GGUF).
pub(super) fn llama_cpp(vocab: usize) -> LlamaCpp {
    match vocab {
        0 => LlamaCpp {
            runs: false,
            reason: "Vocab 0 trains a character-level model, saved in Ferrum's own layout: only Ferrum can load it, not llama.cpp, Ollama or LM Studio. Use a vocab of 256 or more (for example 512) for a byte-level BPE model that they all run.".into(),
        },
        1..=255 => LlamaCpp {
            runs: false,
            reason: "A vocab between 1 and 255 is not valid: use 0 (character level) or 256 and up (byte-level BPE).".into(),
        },
        _ => LlamaCpp {
            runs: true,
            reason: "Byte-level BPE models are saved as a gpt2-architecture GGUF with the tokenizer inside, which llama.cpp, Ollama and LM Studio load as they are.".into(),
        },
    }
}

/// The checks the Train button runs before it starts, as readable sentences.
pub(super) fn problems(p: &JobParams) -> Vec<String> {
    let mut out = Vec::new();
    if p.context_len == 0 || p.embed_dim == 0 || p.num_blocks == 0 || p.hidden_dim == 0 {
        out.push("Context, embed dim, blocks and hidden must each be at least 1.".into());
    }
    if p.num_heads == 0 || !p.embed_dim.is_multiple_of(p.num_heads) {
        out.push(format!(
            "Embed dim ({}) must be divisible by heads ({}).",
            p.embed_dim, p.num_heads
        ));
    }
    if p.batch_size == 0 || (p.epochs == 0 && p.max_tokens == 0) {
        out.push("Set epochs (or a token budget) and a batch size of at least 1.".into());
    }
    if p.corpus_tokens.is_some() {
        // A token file is BPE-tokenized and its vocabulary is the tokenizer's.
        if p.vocab_size == 0 {
            out.push("A token file is BPE-tokenized: set Vocab to 256 or more (the model uses the token file's own vocabulary).".into());
        }
        if p.tokenizer_path.trim().is_empty() {
            out.push(
                "A token file needs the Tokenizer file field: the file Tokenize corpus used."
                    .into(),
            );
        }
    } else if (1..256).contains(&p.vocab_size) {
        out.push("Vocab must be 0 (character level) or at least 256 (byte-level BPE).".into());
    }
    out
}
