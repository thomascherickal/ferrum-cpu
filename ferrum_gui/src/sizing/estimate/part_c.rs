use super::*;

// ── Public types ─────────────────────────────────────────────────────────────

/// What a GUI button does, as far as the estimate is concerned.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// Tabs, refresh, clear, browse, close, save: no real work.
    Instant,
    Download,
    LoadFile,
    CleanText,
    Train,
    Generate,
    Evaluate,
    ModelInfo,
    GgufInfo,
    GgufRun,
    GgufFinetune,
    GgufExport,
    Capability,
    /// The Prepare tab: clean and split text files into train/val/test.
    Prepare,
    /// The Export tab's Ollama / LM Studio buttons (`JobParams::target` says which).
    RuntimeExport,
    /// The Train tab's "Tokenize corpus": text files to a `ferrum-tokens` file.
    Tokenize,
    /// The Serve tab's Start button: load the model and open the port.
    Serve,
}

/// Facts about a Ferrum SLM file (`generate`, `evaluate`), read from its GGUF header.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct SlmFacts {
    pub params: u64,
    /// Parameters that cost matmul FLOPs (everything but the embedding tables).
    pub matmul_params: u64,
    pub vocab: usize,
    pub file_bytes: u64,
}

/// Facts about an imported Llama/Qwen GGUF, read from its header.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct GgufFacts {
    pub params: u64,
    /// Elements of `token_embd.weight` (kept f32; a lookup, not a matmul).
    pub embed_params: u64,
    /// `false` when the head is tied to the embedding.
    pub has_output_head: bool,
    pub n_layers: usize,
    pub context_len: usize,
    pub file_bytes: u64,
}
