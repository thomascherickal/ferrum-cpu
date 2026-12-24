use super::*;

pub(super) fn clean_text_with(
    raw: &str,
    opts: CleanOpts,
    throttle: &mut Throttle,
    emit: &mut dyn FnMut(u64, u64),
) -> Result<CleanResult, String> {
    let options = CleanOptions {
        strip_gutenberg: opts.strip_gutenberg,
        lowercase: opts.lowercase,
        collapse_whitespace: opts.collapse_whitespace,
        normalize_punctuation: opts.normalize_punctuation,
        strip_control_chars: opts.strip_control_chars,
        max_chars: opts.max_chars.filter(|&n| n > 0),
    };
    let mut last = (0, 0);
    let cleaned = clean_with_progress(raw, &options, CLEAN_CHUNK, &mut |b, d| {
        last = (b, d);
        if throttle.ready() {
            emit(b, d);
        }
    });
    // The final event always goes out, with the totals.
    emit(last.0, last.1);
    if cleaned.trim().is_empty() {
        return Err("nothing left after cleaning — check the source and options".into());
    }
    let st = corpus_stats(&cleaned);
    let preview: String = cleaned.chars().take(4000).collect();
    Ok(CleanResult {
        preview,
        chars: st.chars,
        bytes: st.bytes,
        lines: st.lines,
        words: st.words,
        unique_chars: st.unique_chars,
        cleaned,
    })
}

/// Write a corpus to disk (creating parent directories), returning bytes written.
#[tauri::command]
pub fn save_corpus(text: String, path: String) -> Result<usize, CmdError> {
    checked_path("output file path", &path, false)?;
    if let Some(p) = Path::new(&path)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
    {
        crate::infra::fmt_err(std::fs::create_dir_all(p), &format!("cannot create {p:?}"))?;
    }
    crate::infra::fmt_err(
        std::fs::write(&path, text.as_bytes()),
        &format!("cannot write {path}"),
    )?;
    Ok(text.len())
}

/// Read a UTF-8 text file (lossy), capped at `max_bytes` (default 16 MiB).
#[tauri::command]
pub fn read_text_file(path: String, max_bytes: Option<usize>) -> Result<String, CmdError> {
    // Devices and FIFOs are refused up front; the cap still bounds huge regular files.
    checked_path("file path", &path, true)?;
    let cap = max_bytes.unwrap_or(16 * 1024 * 1024).min(MAX_TEXT_BYTES) as u64;
    let file = crate::infra::fmt_err(std::fs::File::open(&path), &format!("cannot read {path}"))?;
    let mut data = Vec::new();
    crate::infra::fmt_err(
        file.take(cap).read_to_end(&mut data),
        &format!("cannot read {path}"),
    )?;
    Ok(String::from_utf8_lossy(&data).into_owned())
}
