//! Shared test fixtures (compiled only for tests).
// The integration tests include this file by path and each uses only part of it.
#![allow(dead_code, unused_imports)]

mod http;
#[cfg(unix)]
mod perms;
mod scan;
mod tiny;
mod tiny_meta;
mod tiny_tensors;

pub use http::http_server;
#[cfg(unix)]
pub use perms::{restrict, running_as_root, Restore};
pub use scan::sources_using;
pub use tiny::{tiny_llama_gguf, Tiny};
