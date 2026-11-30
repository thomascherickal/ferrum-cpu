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

pub(super) fn name_ok(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && !name.starts_with(['-', '/', '.'])
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._:/-".contains(c));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "'{name}' is not a usable model name: use letters, digits and . _ : / - only, not starting with - . or /"
        ))
    }
}

/// Validate the form: paths through the path guard, names as the tools accept them.
pub(super) fn checked(
    p: &RuntimeParams,
) -> Result<(std::path::PathBuf, Option<String>, String), String> {
    let model = checked_path("model path", &p.model_path, true)?;
    let bin = Some(p.bin.trim().to_string()).filter(|b| !b.is_empty());
    if let Some(b) = &bin {
        checked_path("tool path", b, true)?;
    }
    match p.target {
        Target::Ollama => {
            name_ok(p.name.trim())?;
            if !p.modelfile_out.trim().is_empty() {
                checked_path("Modelfile output path", p.modelfile_out.trim(), false)?;
            }
            Ok((model, bin, p.name.trim().to_string()))
        }
        Target::Lmstudio => {
            let repo = match p.repo.trim() {
                "" => rx::default_lmstudio_repo(&model),
                r => r.to_string(),
            };
            if repo.starts_with('-') {
                return Err(format!("'{repo}' is not a usable repo name"));
            }
            Ok((model, bin, repo))
        }
    }
}
