use super::*;

/// Hard ceiling for `max_bytes` in `download_text` and `read_text_file` (64 MiB).
pub const MAX_TEXT_BYTES: usize = 64 * 1024 * 1024;

/// Synchronous core of [`download_text`]: validate the URL, fetch with timeouts,
/// and return at most `cap` bytes decoded as UTF-8, reporting the bytes read to
/// `progress` (a final event only on success). Separated from the Tauri command so
/// it is unit-testable without an `AppHandle`.
pub(super) fn fetch_text(url: &str, cap: usize, progress: &mut Progress) -> Result<String, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("URL must start with http:// or https://".to_string());
    }
    let cap = cap.clamp(1, MAX_TEXT_BYTES);
    let resp = http_agent()
        .get(url)
        .call()
        .map_err(|e| format!("download failed: {e}"))?;
    // The announced size, but never more than the cap (the read stops there).
    let total = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok())
        .map(|t| t.min(cap as u64));
    let mut buf = Vec::new();
    let mut reader = Tap::new(resp.into_reader(), total, progress).take(cap as u64);
    crate::infra::fmt_err(reader.read_to_end(&mut buf), "read failed")?;
    if buf.is_empty() {
        return Err("downloaded resource was empty".to_string());
    }
    progress.finish(buf.len() as u64);
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Download a text resource (e.g. a Project Gutenberg `.txt`) and return it as a
/// UTF-8 string (lossily decoded), capped at `max_bytes` (default 8 MiB). Uses an
/// HTTP client with connect/read timeouts so a slow host cannot hang the task.
/// Progress goes out as `download-progress {id: url, bytes, total}`, like the
/// catalog downloads.
#[tauri::command]
pub async fn download_text<R: Runtime>(
    app: AppHandle<R>,
    url: String,
    max_bytes: Option<usize>,
) -> Result<String, CmdError> {
    crate::infra::error::blocking(move || {
        // Tests run against a local mock HTTP server on 127.0.0.1; SSRF rules are
        // enforced in production and unit-tested directly via `check_public_url`.
        #[cfg(not(test))]
        check_public_url(&url)?;
        let cap = max_bytes.unwrap_or(8 * 1024 * 1024).min(MAX_TEXT_BYTES);
        let mut progress = Progress::events(app, url.clone());
        fetch_text(&url, cap, &mut progress)
    })
    .await
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CleanOpts {
    pub strip_gutenberg: bool,
    pub lowercase: bool,
    pub collapse_whitespace: bool,
    pub normalize_punctuation: bool,
    pub strip_control_chars: bool,
    pub max_chars: Option<usize>,
}

#[derive(Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct CleanResult {
    pub cleaned: String,
    pub preview: String,
    pub chars: usize,
    pub bytes: usize,
    pub lines: usize,
    pub words: usize,
    pub unique_chars: usize,
}

/// Bytes of raw text cleaned between two progress checks.
pub(super) const CLEAN_CHUNK: usize = 256 * 1024;
