use super::*;

/// Everything the estimate reads. Missing fields mean "not filled in yet".
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase", default)]
pub struct JobParams {
    // Train tab
    pub context_len: usize,
    pub embed_dim: usize,
    pub num_heads: usize,
    pub num_blocks: usize,
    pub hidden_dim: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub vocab_size: usize,
    pub threads: usize,
    pub window_stride: usize,
    pub max_tokens: u64,
    pub val_fraction: f32,
    // Other tabs
    pub num_chars: usize,
    pub max_new: usize,
    pub prompt_chars: usize,
    pub seq_len: usize,
    pub quant: String,
    pub max_mb: f64,
    /// Characters of pasted/typed text (clean, evaluate).
    pub text_chars: usize,
    // Paths: only `estimate_cmd` reads these, to fill in the sizes and facts below.
    pub corpus_path: String,
    pub model_path: String,
    pub text_path: String,
    /// The Evaluate tab's optional second (test) file.
    pub test_path: String,
    pub resume_path: String,
    /// The Prepare tab's input files and folders, and its output folder.
    pub input_paths: Vec<String>,
    /// The Prepare tab's output folder; for Tokenize, the token file to write.
    pub out_dir: String,
    /// The Train tab's tokenizer file (a token-file corpus needs it).
    pub tokenizer_path: String,
    /// `ollama`, `lmstudio` or `modelfile` (the Export tab's run-it-in buttons).
    pub target: String,
    // Resolved by `estimate_cmd` (tests set them directly).
    pub corpus_bytes: Option<u64>,
    pub text_bytes: Option<u64>,
    pub test_bytes: Option<u64>,
    pub resume_bytes: Option<u64>,
    /// Bytes of every file under `input_paths`.
    pub input_bytes: Option<u64>,
    /// Set when `corpus_path` is a token file: its tokens, documents and vocabulary (read from
    /// its header; the ids stay on disk).
    pub corpus_tokens: Option<u64>,
    pub corpus_documents: Option<u64>,
    pub corpus_vocab: Option<usize>,
    pub slm: Option<SlmFacts>,
    pub gguf: Option<GgufFacts>,
}

/// A live benchmark (Capable tab) used to scale the reference rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Throughput {
    pub gemm_single_gflops: f64,
    pub mem_bw_gbps: f64,
}
