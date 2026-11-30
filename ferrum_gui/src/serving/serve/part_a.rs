use super::*;

/// How long `serve_stop` waits for in-flight requests before it cuts the server off.
#[cfg(not(test))]
pub(super) const STOP_WAIT: Duration = Duration::from_secs(10);

#[cfg(test)]
pub(super) const STOP_WAIT: Duration = Duration::from_millis(80);

/// The form of the Serve tab.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServeParams {
    pub model_path: String,
    pub host: String,
    /// `0` asks the system for a free port.
    pub port: u16,
    pub max_batch: usize,
    pub max_chars: usize,
    pub max_body: usize,
    pub max_tokens: usize,
    /// Bearer token; blank or absent means no authentication (loopback only).
    #[serde(default)]
    pub token: Option<String>,
    /// Imported-GGUF precision, `int4 | int8 | f32` (`ferrum-serve --quant`); blank = int8.
    #[serde(default)]
    pub quant: Option<String>,
    /// Skip the RAM guard for an imported GGUF (`--force`).
    #[serde(default)]
    pub force: bool,
    /// Default repetition penalty of `/v1/generate` (`--repetition-penalty`), finite and above 0.
    #[serde(default = "default_penalty")]
    pub repetition_penalty: f32,
}

pub(super) fn default_penalty() -> f32 {
    Limits::default().repetition_penalty
}

/// What the tab shows about the server.
#[derive(Serialize, Default, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ServeStatus {
    pub running: bool,
    /// Where to reach it from this machine, e.g. `http://127.0.0.1:8080`.
    pub url: Option<String>,
    /// Requests answered so far, rejected ones included.
    pub requests: u64,
    /// Does the server demand a bearer token? (The token itself is never reported.)
    pub auth: bool,
}

pub(super) struct Running {
    pub(super) url: String,
    pub(super) auth: bool,
    pub(super) requests: Arc<AtomicU64>,
    pub(super) stop: tokio::sync::oneshot::Sender<()>,
    pub(super) task: JoinHandle<()>,
}

impl Running {
    pub(super) fn alive(&self) -> bool {
        !self.task.inner().is_finished()
    }
    pub(super) fn status(&self) -> ServeStatus {
        ServeStatus {
            running: self.alive(),
            url: Some(self.url.clone()),
            requests: self.requests.load(Ordering::Relaxed),
            auth: self.auth,
        }
    }
}

/// The running server, if any (a finished one is dropped on the next look).
#[derive(Default)]
pub struct Serve(pub(super) Mutex<Option<Running>>);

impl Serve {
    pub(super) fn slot(&self) -> std::sync::MutexGuard<'_, Option<Running>> {
        crate::infra::lock(&self.0)
    }
}
