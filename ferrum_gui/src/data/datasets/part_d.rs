use super::*;

/// Download any HuggingFace dataset file (`repo` = `owner/name`), not just the
/// curated ones. `revision` defaults to `main`; `hf_token` is for gated repos.
#[tauri::command]
pub async fn download_hf_file<R: Runtime>(
    app: AppHandle<R>,
    repo: String,
    file: String,
    revision: Option<String>,
    dest_dir: String,
    hf_token: Option<String>,
) -> Result<DownloadResult, CmdError> {
    crate::infra::error::blocking(move || {
        let env_token = std::env::var("HF_TOKEN").ok();
        let args = (&*repo, &*file, revision.as_deref(), &*dest_dir, hf_token);
        let mut progress = Progress::events(app, format!("{repo}/{file}"));
        download_hf_from(&HOSTS, env_token, args, &mut progress)
    })
    .await
}

pub(super) fn download_kaggle_from(
    hosts: &Hosts,
    kaggle: Option<KaggleCreds>,
    owner_slug: &str,
    file: &str,
    dest_dir: &str,
    progress: &mut Progress,
) -> Result<DownloadResult, String> {
    checked_dir("download folder", dest_dir)?;
    if owner_slug.trim().is_empty() || file.trim().is_empty() {
        return Err("provide a Kaggle owner/slug and file".into());
    }
    let creds = kaggle.ok_or(NEEDS_KAGGLE_CREDS)?;
    let url = kaggle_file_url(hosts.kaggle, owner_slug, file)?;
    let dest = dest_path(dest_dir, file, "dataset.bin");
    let bytes = download_to_file(&url, Some(&creds), None, &dest, progress)?;
    Ok(DownloadResult {
        path: dest.display().to_string(),
        bytes,
        source: "kaggle".into(),
    })
}

/// Download any Kaggle dataset file (`owner_slug` = `owner/dataset`).
#[tauri::command]
pub async fn download_kaggle_file<R: Runtime>(
    app: AppHandle<R>,
    owner_slug: String,
    file: String,
    dest_dir: String,
) -> Result<DownloadResult, CmdError> {
    crate::infra::error::blocking(move || {
        let mut progress = Progress::events(app, format!("{owner_slug}/{file}"));
        download_kaggle_from(
            &HOSTS,
            kaggle_creds(),
            &owner_slug,
            &file,
            &dest_dir,
            &mut progress,
        )
    })
    .await
}
