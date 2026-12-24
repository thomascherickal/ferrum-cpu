use super::*;

pub(super) const USAGE_OLLAMA: &str =
    "usage: train_transformer export-ollama <model.gguf> <name> [--bin P] [--modelfile-only out.Modelfile]";

/// The Modelfile text. The path is double-quoted (spaces are fine); callers
/// reject paths containing `"` or newlines first.
pub fn ollama_modelfile(abs_model: &Path, s: &GgufSummary) -> String {
    format!(
        "FROM \"{}\"\nTEMPLATE \"{{{{ .Prompt }}}}\"\nPARAMETER stop \"<|endoftext|>\"\n\
         PARAMETER temperature 0.8\nPARAMETER num_ctx {}\n",
        abs_model.display(),
        s.context_len
    )
}

pub(super) fn absolute_checked(model: &Path) -> Result<PathBuf, String> {
    let abs = path_err(std::path::absolute(model), model)?;
    let s = abs.to_string_lossy();
    if s.contains('"') || (!cfg!(windows) && s.contains('\\')) || s.chars().any(char::is_control) {
        return Err(format!(
            "{s}: path contains a quote, backslash or control character, which a Modelfile \
             cannot quote; rename the file"
        ));
    }
    Ok(abs)
}

/// Absolute path + summary + Modelfile text (shared by export and `--modelfile-only`).
pub fn modelfile_for(model: &Path) -> Result<String, String> {
    let abs = absolute_checked(model)?;
    let s = runnable_summary(&abs)?;
    Ok(ollama_modelfile(&abs, &s))
}

pub(super) fn ollama_tool(bin: Option<&str>) -> Result<PathBuf, String> {
    find_tool(
        bin,
        "FERRUM_OLLAMA",
        "ollama",
        home_fallback(".local/bin/ollama"),
    )
}

/// The Modelfile and the `ollama create` command for `model` (refused first when it is not
/// a runnable gpt2 GGUF). The Modelfile path in the command is a placeholder: a run writes it
/// to a temporary directory.
pub fn ollama_preview(model: &Path, name: &str, bin: Option<&str>) -> Result<Preview, String> {
    let modelfile = modelfile_for(model)?;
    let tool = ollama_tool(bin);
    let path = Path::new("<temporary Modelfile>");
    let shown = tool.as_deref().unwrap_or(Path::new("ollama"));
    let commands = vec![show_command(
        shown,
        &[
            "create".as_ref(),
            name.as_ref(),
            "-f".as_ref(),
            path.as_os_str(),
        ],
    )];
    Ok(Preview {
        modelfile: Some(modelfile),
        tool,
        commands,
    })
}

/// Write the Modelfile of `model` to `out` (the `--modelfile-only` mode) and return its text.
pub fn write_modelfile(model: &Path, out: &Path) -> Result<String, String> {
    let text = modelfile_for(model)?;
    std::fs::write(out, &text).map_err(|e| format!("{}: {e}", out.display()))?;
    Ok(text)
}

/// What a finished `ollama create` was given.
#[derive(Debug)]
pub struct OllamaRun {
    pub modelfile: String,
    /// The command that ran (its Modelfile was a temporary file, removed afterwards).
    pub command: String,
    /// The tool's own output.
    pub output: String,
}

pub fn export_ollama(model: &Path, name: &str, bin: Option<&str>) -> Result<(), String> {
    ollama_run(model, name, bin, &|| false).map(|_| ())
}
