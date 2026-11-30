//! The Serve tab: run the `ferrum-serve` HTTP server for one model inside the app.
//!
//! The server is the `slm_server` library (the same code the `ferrum-serve` binary runs), spawned
//! on Tauri's async runtime, so no child process has to be found or bundled. One server at a time
//! (the [`Job::Serve`] slot). `serve_start` checks the form like the CLI does (limits of at least
//! 1, no non-loopback host without a token), loads the model, binds, and answers with the real
//! URL (port 0 picks a free one). The startup banner and one line per request reach the webview
//! as `serve-log` events; `serve_status` reports the request count. `serve_stop` shuts the server
//! down gracefully and waits for it, so the model's memory is free when it returns.
//!
//! The bearer token lives only in this process's memory for the life of the server: it is not in
//! any event, log line or status, and the page never stores it.

use crate::infra::error::{blocking, CmdError};
use crate::infra::jobs::Job;
use crate::infra::paths::checked_path;
use crate::AppState;
use serde::{Deserialize, Serialize};
use slm_server::cli::{is_loopback, Config};
use slm_server::{bind, Limits};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::async_runtime::JoinHandle;
use tauri::{AppHandle, Emitter, Runtime, State};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
use part_b::*;
pub use part_c::*;
