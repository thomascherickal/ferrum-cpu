use super::*;

#[derive(Deserialize, Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Ollama,
    Lmstudio,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeParams {
    /// A Ferrum `gpt2` GGUF.
    pub model_path: String,
    pub target: Target,
    /// Ollama: the model name for `ollama create`.
    #[serde(default)]
    pub name: String,
    /// LM Studio: `publisher/name`; empty means `ferrum/<file stem>`.
    #[serde(default)]
    pub repo: String,
    /// Path of the `ollama` / `lms` binary; empty means look it up.
    #[serde(default)]
    pub bin: String,
    /// Ollama only: write the Modelfile here and stop (the CLI's `--modelfile-only`).
    #[serde(default)]
    pub modelfile_out: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeResult {
    pub target: Target,
    /// `true` only when a tool was started and succeeded.
    pub ran: bool,
    /// The exact Modelfile (Ollama).
    pub modelfile: Option<String>,
    /// The commands that ran, or would run for a preview.
    pub commands: Vec<String>,
    /// The tool that was found (or `None`, see `tool_error`).
    pub tool: Option<String>,
    pub tool_error: Option<String>,
    /// Where the Modelfile was written (`modelfile_out`).
    pub written: Option<String>,
    /// The tool's own output (Ollama).
    pub output: String,
    /// LM Studio: the `modelKey` to `lms load`.
    pub key: Option<String>,
    /// What to tell the user, the line the CLI prints.
    pub summary: String,
}
