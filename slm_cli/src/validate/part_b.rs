use super::*;

/// `--batch` must be at least 1 and `--threads` (0 = auto) at most [`MAX_THREADS`].
pub(crate) fn check_batch_threads(batch: usize, threads: usize) -> Result<(), String> {
    if batch == 0 {
        return Err("--batch must be at least 1 (got 0)".into());
    }
    if threads > MAX_THREADS {
        return Err(format!(
            "--threads must be at most {MAX_THREADS} (got {threads}); 0 = auto"
        ));
    }
    Ok(())
}

/// `--resume` must name an existing file; checked before any multi-GB model
/// load. Blank means "none" (as in `export-gguf`). `ext` names the checkpoint kind the command
/// resumes: `.fckp` for train/run, `.flck` for the llama fine-tune commands.
pub(crate) fn require_resume_file(resume: Option<&str>, ext: &str) -> Result<(), String> {
    match resume.map(str::trim).filter(|s| !s.is_empty()) {
        Some(p) if !std::path::Path::new(p).is_file() => Err(format!(
            "checkpoint {p} does not exist (--resume needs an existing {ext} file)"
        )),
        _ => Ok(()),
    }
}
