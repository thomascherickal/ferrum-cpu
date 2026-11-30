use super::*;

/// The message of an export ended by the caller's cancel check.
pub const CANCELLED: &str = "export cancelled; nothing was run";

/// What an export would do, without doing it (nothing is run or contacted).
#[derive(Debug)]
pub struct Preview {
    /// The Modelfile text (Ollama only).
    pub modelfile: Option<String>,
    /// The tool that would run, or why it cannot be found.
    pub tool: Result<PathBuf, String>,
    /// The commands that would run, in order.
    pub commands: Vec<String>,
}
