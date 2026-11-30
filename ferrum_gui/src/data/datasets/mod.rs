//! Dataset discovery + download from HuggingFace and Kaggle.
//!
//! Only datasets small enough to be practical for **CPU** training/inference are
//! surfaced ([`CPU_MAX_MB`]). Credential parsing and Base64 live in [`auth`];
//! URL construction, path sanitisation, and streamed `.part` writes live in
//! [`download`].

mod auth;
mod download;

pub use auth::{kaggle_creds, KaggleCreds};
pub use download::{dest_path, hf_resolve_url, kaggle_file_url, DownloadResult};

use crate::infra::error::CmdError;
use crate::infra::paths::checked_dir;
use crate::infra::progress::Progress;
use download::{download_to_file, Hosts, HOSTS};
use serde::Serialize;
use tauri::{AppHandle, Runtime};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;
mod part_d;

pub use part_a::*;
pub use part_b::*;
pub use part_c::*;
pub use part_d::*;
