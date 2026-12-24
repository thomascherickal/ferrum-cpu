use super::*;

pub(super) const USAGE_LMSTUDIO: &str =
    "usage: train_transformer export-lmstudio <model.gguf> [--repo ferrum/<stem>] [--bin P]";

/// How long to wait for LM Studio to list a fresh import: a running desktop app indexes its
/// models directory asynchronously, so `lms ls --json` can lag the import by a few seconds.
pub(super) const LISTING_ATTEMPTS: u32 = 30;

pub(super) const LISTING_DELAY: std::time::Duration = std::time::Duration::from_millis(500);

pub(super) fn lms_tool(bin: Option<&str>) -> Result<PathBuf, String> {
    find_tool(bin, "FERRUM_LMS", "lms", home_fallback(".lmstudio/bin/lms"))
}

/// `path` ends with `suffix` on a `/` boundary (`xferrum/m` does not match `ferrum/m`).
pub(super) fn path_matches(path: &str, suffix: &str) -> bool {
    let norm = path.replace('\\', "/");
    norm.strip_suffix(suffix)
        .is_some_and(|head| head.is_empty() || head.ends_with('/'))
}

/// `modelKey` of the `lms ls --json` entry whose `path` ends with `suffix`. The JSON may be
/// preceded by a banner line ("Waking up LM Studio service..."), so parsing starts at the first
/// `[` or `{`; trailing text is ignored.
pub(super) fn model_key_for(json: &str, suffix: &str) -> Option<String> {
    let json = &json[json.find(['[', '{'])?..];
    let value: serde_json::Value = serde_json::Deserializer::from_str(json)
        .into_iter()
        .next()?
        .ok()?;
    let entries = match &value {
        serde_json::Value::Array(a) => a.as_slice(),
        one => std::slice::from_ref(one),
    };
    entries
        .iter()
        .find(|e| e["path"].as_str().is_some_and(|p| path_matches(p, suffix)))
        .and_then(|e| e["modelKey"].as_str())
        .map(String::from)
}

/// `ferrum/<file stem>`, the repo `export-lmstudio` uses when none is given.
pub fn default_lmstudio_repo(model: &Path) -> String {
    format!(
        "ferrum/{}",
        model.file_stem().unwrap_or_default().to_string_lossy()
    )
}

pub(super) fn check_repo(repo: &str) -> Result<(), String> {
    let (publisher, rest) = repo.split_once('/').unwrap_or(("", ""));
    if publisher.is_empty() || rest.is_empty() || rest.contains('/') {
        return Err(format!("--repo '{repo}' must look like <publisher>/<name>"));
    }
    Ok(())
}

/// The `lms import` and `lms ls --json` commands for `model` (refused first when it is not a
/// runnable gpt2 GGUF); nothing is run.
pub fn lmstudio_preview(model: &Path, repo: &str, bin: Option<&str>) -> Result<Preview, String> {
    check_repo(repo)?;
    let abs = path_err(std::path::absolute(model), model)?;
    runnable_summary(&abs)?;
    let tool = lms_tool(bin);
    let shown = tool.as_deref().unwrap_or(Path::new("lms"));
    let commands = lms_commands(shown, repo, &abs);
    Ok(Preview {
        modelfile: None,
        tool,
        commands,
    })
}

pub(super) fn lms_commands(tool: &Path, repo: &str, abs: &Path) -> Vec<String> {
    vec![
        show_command(
            tool,
            &[
                "import".as_ref(),
                "-y".as_ref(),
                "-l".as_ref(),
                "--user-repo".as_ref(),
                repo.as_ref(),
                abs.as_os_str(),
            ],
        ),
        show_command(tool, &["ls".as_ref(), "--json".as_ref()]),
    ]
}

/// What a finished LM Studio import found.
#[derive(Debug)]
pub struct LmsRun {
    /// The `modelKey` to `lms load`.
    pub key: String,
    /// The commands that ran.
    pub commands: Vec<String>,
}
