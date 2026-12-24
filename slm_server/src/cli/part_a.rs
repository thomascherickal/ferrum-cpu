use super::*;

pub const USAGE: &str =
    "usage: ferrum-serve --model <model.gguf> [--host 127.0.0.1] [--port 8080] \
[--max-batch 64] [--max-chars 65536] [--max-body 8388608] [--max-tokens 4096] \
[--repetition-penalty 1.0] [--quant int4|int8|f32] [--force] [--token <t>] \
[--allow-unauthenticated] [--help] [--version]

--quant and --force apply to imported llama/qwen2 GGUFs only (default int8; --force skips the \
RAM guard); Ferrum's own models load as saved

bearer token: env FERRUM_TOKEN (preferred; a --token value shows in `ps`) or --token; \
a non-loopback --host needs one unless --allow-unauthenticated is given";

pub(super) const KNOWN: &[&str] = &[
    "--model",
    "--host",
    "--port",
    "--max-batch",
    "--max-chars",
    "--max-body",
    "--max-tokens",
    "--repetition-penalty",
    "--quant",
    "--token",
    "--allow-unauthenticated",
    "--force",
];

/// Hosts that only accept connections from this machine.
pub fn is_loopback(host: &str) -> bool {
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
        || host.eq_ignore_ascii_case("localhost")
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub model: String,
    pub host: String,
    pub port: u16,
    pub limits: Limits,
    /// Bearer token (`--token`, else `$FERRUM_TOKEN`); `None` means no authentication.
    pub token: Option<String>,
    pub allow_unauthenticated: bool,
    /// In-memory precision of an imported GGUF (`--quant`, default int8; `None` = f32).
    /// Ferrum's own models ignore it.
    pub quant: Option<QKind>,
    /// Load an imported GGUF even when the RAM guard refuses it (`--force`).
    pub force: bool,
}

impl Default for Config {
    /// `ferrum-serve`'s defaults, with no model.
    fn default() -> Self {
        Self {
            model: String::new(),
            host: "127.0.0.1".into(),
            port: 8080,
            limits: Limits::default(),
            token: None,
            allow_unauthenticated: false,
            quant: Some(QKind::Int8),
            force: false,
        }
    }
}

pub(super) fn parse_value<T: FromStr>(name: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{name}: cannot parse '{v}'"))
}

/// What the command line asked for.
#[derive(Clone, Debug, PartialEq)]
pub enum Parsed {
    Help,
    Version,
    Run(Config),
}
