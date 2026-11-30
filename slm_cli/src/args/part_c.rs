/// The most positional arguments a command takes; `None` for the free-text commands
/// (`run`, `generate`, `run-gguf` join the extra words into the prompt).
pub(crate) fn max_positional(cmd: &str) -> Option<usize> {
    match cmd {
        "train" | "export-gguf" | "export" | "export-ollama" | "eval" | "eval-gguf" => Some(2),
        "finetune-gguf" | "finetune" => Some(3),
        "export-lmstudio" | "info" => Some(1),
        "prepare" => Some(0),
        "tokenize" => Some(1),
        _ => None,
    }
}

/// Parsed `positional --flag value` arguments for one subcommand.
pub(crate) struct Args {
    pub(crate) positional: Vec<String>,
    pub(crate) verbose: bool,
    pub(crate) flags: std::collections::HashMap<String, Vec<String>>,
    pub(crate) bools: std::collections::HashSet<String>,
}
