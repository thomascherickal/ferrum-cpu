fn check_url_segment(label: &str, value: &str) -> Result<(), String> {
    if value.contains("..")
        || value
            .chars()
            .any(|c| matches!(c, '?' | '#' | '@' | '\\') || c.is_whitespace() || c.is_control())
    {
        return Err(format!("{label} contains invalid URL characters"));
    }
    Ok(())
}

/// Public HuggingFace dataset file URL (`resolve` endpoint).
pub fn hf_resolve_url(
    base: &str,
    repo: &str,
    file: &str,
    revision: &str,
) -> Result<String, String> {
    let rev = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    check_url_segment("repo", repo)?;
    check_url_segment("revision", rev)?;
    check_url_segment("file", file)?;
    Ok(format!("{base}/datasets/{repo}/resolve/{rev}/{file}"))
}

/// Kaggle single-file download URL (requires Basic auth).
pub fn kaggle_file_url(base: &str, owner_slug: &str, file: &str) -> Result<String, String> {
    check_url_segment("owner/slug", owner_slug)?;
    check_url_segment("file", file)?;
    Ok(format!(
        "{base}/api/v1/datasets/download/{owner_slug}/{file}"
    ))
}
