//! URL builders, path sanitisation, and streamed HTTP download into `<dest>.part`.

use super::auth::{basic_auth_header, KaggleCreds};
use crate::infra::http::http_agent;
use crate::infra::progress::{Progress, Tap};
use serde::Serialize;
use std::io::Read;
use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod url;

pub use part_a::*;
pub(super) use part_b::*;
pub use url::*;
