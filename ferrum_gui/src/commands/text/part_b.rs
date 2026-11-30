use super::*;

/// [`clean_corpus`] in line-aligned chunks, calling `progress(bytes, documents)` after each
/// (`bytes` = text consumed, counted after Gutenberg stripping; `documents` = non-empty lines). The result equals `clean_corpus(raw, options)`: Gutenberg
/// stripping runs first and whitespace collapsing and the length cap run last, both over the
/// whole text; the per-character steps in between are local, so chunks do not change them.
pub(super) fn clean_with_progress(
    raw: &str,
    options: &CleanOptions,
    chunk_bytes: usize,
    progress: &mut dyn FnMut(u64, u64),
) -> String {
    let flags = |gut, col, max| CleanOptions {
        strip_gutenberg: gut,
        lowercase: false,
        collapse_whitespace: col,
        normalize_punctuation: false,
        strip_control_chars: false,
        max_chars: max,
    };
    let stripped;
    let body = if options.strip_gutenberg {
        stripped = clean_corpus(raw, &flags(true, false, None));
        stripped.as_str()
    } else {
        raw
    };
    let per_char = CleanOptions {
        strip_gutenberg: false,
        collapse_whitespace: false,
        max_chars: None,
        ..options.clone()
    };
    let mut out = String::with_capacity(body.len());
    let (mut start, mut documents) = (0usize, 0u64);
    while start < body.len() {
        let mut end = (start + chunk_bytes).min(body.len());
        while !body.is_char_boundary(end) {
            end += 1;
        }
        // Cut after a newline (or at the end) so a chunk holds whole lines.
        end = body[end..].find('\n').map_or(body.len(), |i| end + i + 1);
        let chunk = &body[start..end];
        documents += chunk.lines().filter(|l| !l.trim().is_empty()).count() as u64;
        out.push_str(&clean_corpus(chunk, &per_char));
        start = end;
        progress(start as u64, documents);
    }
    if options.collapse_whitespace || options.max_chars.is_some() {
        out = clean_corpus(
            &out,
            &flags(false, options.collapse_whitespace, options.max_chars),
        );
    }
    out
}

/// Clean raw text into a training-ready corpus and report statistics. Does not touch
/// disk. Progress streams as `clean-progress {bytes, documents}` events, at most one per
/// 100 ms, and a final one with the totals.
#[tauri::command]
pub async fn clean_text<R: Runtime>(
    app: AppHandle<R>,
    raw: String,
    opts: CleanOpts,
) -> Result<CleanResult, CmdError> {
    crate::infra::error::blocking(move || {
        let mut th = Throttle::wall();
        clean_text_with(&raw, opts, &mut th, &mut |bytes, documents| {
            let _ = app.emit(
                "clean-progress",
                serde_json::json!({ "bytes": bytes, "documents": documents }),
            );
        })
    })
    .await
}
