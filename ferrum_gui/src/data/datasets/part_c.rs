use super::*;

pub(super) fn download_dataset_from(
    hosts: &Hosts,
    kaggle: Option<KaggleCreds>,
    hf_token: Option<String>,
    id: &str,
    dest_dir: &str,
    progress: &mut Progress,
) -> Result<DownloadResult, String> {
    checked_dir("download folder", dest_dir)?;
    let entry = catalog()
        .into_iter()
        .find(|d| d.id == id)
        .ok_or_else(|| format!("unknown dataset id '{id}'"))?;
    let dest = dest_path(dest_dir, &entry.file, &entry.id);
    let (url, basic, bearer, source) = if entry.source == "kaggle" {
        (
            kaggle_file_url(hosts.kaggle, &entry.repo, &entry.file)?,
            Some(kaggle.ok_or(NEEDS_KAGGLE_CREDS)?),
            None,
            "kaggle",
        )
    } else {
        (
            hf_resolve_url(hosts.hf, &entry.repo, &entry.file, "main")?,
            None,
            hf_token,
            "huggingface",
        )
    };
    let bytes = download_to_file(&url, basic.as_ref(), bearer.as_deref(), &dest, progress)?;
    Ok(DownloadResult {
        path: dest.display().to_string(),
        bytes,
        source: source.into(),
    })
}

/// Download a curated catalog entry by `id` into `dest_dir`.
#[tauri::command]
pub async fn download_dataset<R: Runtime>(
    app: AppHandle<R>,
    id: String,
    dest_dir: String,
) -> Result<DownloadResult, CmdError> {
    crate::infra::error::blocking(move || {
        let hf_token = std::env::var("HF_TOKEN").ok();
        let mut progress = Progress::events(app, id.clone());
        download_dataset_from(
            &HOSTS,
            kaggle_creds(),
            hf_token,
            &id,
            &dest_dir,
            &mut progress,
        )
    })
    .await
}

pub(super) fn download_hf_from(
    hosts: &Hosts,
    env_token: Option<String>,
    (repo, file, revision, dest_dir, hf_token): (&str, &str, Option<&str>, &str, Option<String>),
    progress: &mut Progress,
) -> Result<DownloadResult, String> {
    checked_dir("download folder", dest_dir)?;
    if repo.trim().is_empty() || file.trim().is_empty() {
        return Err("provide a HuggingFace repo (owner/name) and file".into());
    }
    let url = hf_resolve_url(hosts.hf, repo, file, revision.unwrap_or("main"))?;
    let dest = dest_path(dest_dir, file, "dataset.bin");
    let token = hf_token.or(env_token);
    let bytes = download_to_file(&url, None, token.as_deref(), &dest, progress)?;
    Ok(DownloadResult {
        path: dest.display().to_string(),
        bytes,
        source: "huggingface".into(),
    })
}
