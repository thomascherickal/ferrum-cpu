use super::*;

pub fn export_lmstudio(model: &Path, repo: &str, bin: Option<&str>) -> Result<String, String> {
    export_lmstudio_with(model, repo, bin, LISTING_ATTEMPTS, LISTING_DELAY)
}

pub(super) fn export_lmstudio_with(
    model: &Path,
    repo: &str,
    bin: Option<&str>,
    attempts: u32,
    delay: std::time::Duration,
) -> Result<String, String> {
    lmstudio_core(model, repo, bin, attempts, delay, &|| false).map(|r| r.key)
}

/// `lms import` then `lms ls --json`, as `export-lmstudio`. `cancelled` is polled before each
/// tool starts and while the listing is awaited.
pub fn lmstudio_run(
    model: &Path,
    repo: &str,
    bin: Option<&str>,
    cancelled: &dyn Fn() -> bool,
) -> Result<LmsRun, String> {
    lmstudio_core(model, repo, bin, LISTING_ATTEMPTS, LISTING_DELAY, cancelled)
}

pub(super) fn lmstudio_core(
    model: &Path,
    repo: &str,
    bin: Option<&str>,
    attempts: u32,
    delay: std::time::Duration,
    cancelled: &dyn Fn() -> bool,
) -> Result<LmsRun, String> {
    check_repo(repo)?;
    let abs = path_err(std::path::absolute(model), model)?;
    runnable_summary(&abs)?;
    let tool = lms_tool(bin)?;
    let commands = lms_commands(&tool, repo, &abs);
    if cancelled() {
        return Err(CANCELLED.into());
    }
    let (ok, text) = run_tool(
        &tool,
        &[
            "import".as_ref(),
            "-y".as_ref(),
            "-l".as_ref(),
            "--user-repo".as_ref(),
            repo.as_ref(),
            abs.as_os_str(),
        ],
    )?;
    // Re-importing is not an error.
    if !ok && !text.to_lowercase().contains("already") {
        return Err(format!("`lms import` failed:\n{}", text.trim()));
    }
    let file = abs.file_name().unwrap_or_default().to_string_lossy();
    let suffix = format!("{repo}/{file}");
    for attempt in 0..attempts.max(1) {
        if attempt > 0 {
            std::thread::sleep(delay);
        }
        if cancelled() {
            return Err(format!(
                "{CANCELLED} after the import; the model is imported but no key was looked up"
            ));
        }
        let (ok, json) = run_tool(&tool, &["ls".as_ref(), "--json".as_ref()])?;
        if !ok {
            return Err(format!("`lms ls --json` failed:\n{}", json.trim()));
        }
        if let Some(key) = model_key_for(&json, &suffix) {
            return Ok(LmsRun { key, commands });
        }
    }
    Err(format!(
        "imported, but `lms ls --json` has no entry whose path ends with {suffix} \
         (if the LM Studio app is open, it may still be indexing; rerun in a moment)"
    ))
}
