use super::*;

/// Cleans up only what this test did: the import under `~/.lmstudio/models/<repo>`,
/// the identifier it loaded, and the server it started.
pub(in super::super) struct LmStudioImport<'a> {
    pub(in super::super) lms: &'a Path,
    pub(in super::super) repo: &'a str,
    pub(in super::super) loaded: Option<&'a str>,
    pub(in super::super) server_started: bool,
}

impl<'a> LmStudioImport<'a> {
    pub(in super::super) fn new(lms: &'a Path, repo: &'a str) -> Self {
        Self {
            lms,
            repo,
            loaded: None,
            server_started: false,
        }
    }
}

impl Drop for LmStudioImport<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.loaded {
            let _ = Command::new(self.lms).args(["unload", id]).output();
        }
        if self.server_started {
            let _ = Command::new(self.lms).args(["server", "stop"]).output();
        }
        let home = std::env::var("HOME").unwrap();
        let models = Path::new(&home).join(".lmstudio/models");
        let _ = std::fs::remove_dir_all(models.join(self.repo));
        if let Some((publisher, _)) = self.repo.split_once('/') {
            let _ = std::fs::remove_dir(models.join(publisher)); // only if now empty
        }
    }
}
