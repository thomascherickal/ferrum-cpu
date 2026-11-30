use super::*;

/// Hard cap on a single download (bytes) so a mislabeled huge file cannot fill
/// the disk unbounded.
pub(in super::super) const DOWNLOAD_CAP: usize = 512 * 1024 * 1024;

/// Where the files come from. The commands use [`HOSTS`]; tests point it at a local server.
pub(in super::super) struct Hosts<'a> {
    pub hf: &'a str,
    pub kaggle: &'a str,
}

pub(in super::super) const HOSTS: Hosts = Hosts {
    hf: "https://huggingface.co",
    kaggle: "https://www.kaggle.com",
};

/// Public HuggingFace dataset file URL (`resolve` endpoint).
pub fn hf_resolve_url(base: &str, repo: &str, file: &str, revision: &str) -> String {
    let rev = if revision.is_empty() {
        "main"
    } else {
        revision
    };
    format!("{base}/datasets/{repo}/resolve/{rev}/{file}")
}

/// Kaggle single-file download URL (requires Basic auth).
pub fn kaggle_file_url(base: &str, owner_slug: &str, file: &str) -> String {
    format!("{base}/api/v1/datasets/download/{owner_slug}/{file}")
}

/// The leaf file name of a repo path, stripped of any directory components so a
/// crafted `file` cannot escape `dest_dir`. Falls back to `fallback`.
pub fn safe_basename(file: &str, fallback: &str) -> String {
    let name = file
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .unwrap_or(fallback);
    name.to_string()
}

/// Build the on-disk destination path inside `dest_dir` for `file`.
pub fn dest_path(dest_dir: &str, file: &str, fallback: &str) -> PathBuf {
    Path::new(dest_dir).join(safe_basename(file, fallback))
}

/// Where this download came from, returned to the UI.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DownloadResult {
    pub path: String,
    pub bytes: u64,
    pub source: String,
}

/// Stream `url` (with optional Basic / Bearer auth) to `dest`, capped at
/// [`DOWNLOAD_CAP`] (over-cap is an error). Goes through `<dest>.part`. Validates
/// the URL scheme and creates parent directories.
pub(in super::super) fn download_to_file(
    url: &str,
    basic: Option<&KaggleCreds>,
    bearer: Option<&str>,
    dest: &Path,
    progress: &mut Progress,
) -> Result<u64, String> {
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("URL must start with http:// or https://".to_string());
    }
    if let Some(p) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        crate::infra::fmt_err(std::fs::create_dir_all(p), &format!("cannot create {p:?}"))?;
    }
    let mut req = http_agent().get(url);
    if let Some(c) = basic {
        req = req.set("Authorization", &basic_auth_header(&c.username, &c.key));
    }
    if let Some(tok) = bearer {
        if !tok.is_empty() {
            req = req.set("Authorization", &format!("Bearer {tok}"));
        }
    }
    let resp = crate::infra::fmt_err(req.call(), "download failed")?;
    let total = resp.header("Content-Length").and_then(|v| v.parse().ok());
    stream_to_dest(
        resp.into_reader(),
        dest,
        DOWNLOAD_CAP as u64,
        total,
        progress,
    )
}
