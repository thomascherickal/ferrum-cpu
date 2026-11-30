//! The error every Tauri command returns: `{ code, message, hint }`.
//!
//! IPC contract: a failed command rejects the webview's `invoke()` with this JSON object
//! (`code` is one of [`CODES`], `message` is the text the commands always produced, `hint` says
//! what to try next). Inner functions keep returning plain `String` errors; the command wrapper
//! turns one into a `CmdError` with `?` / [`blocking`], and the code is derived from the
//! message by [`classify`]. The UI also accepts a plain string (a Tauri-level error such as a
//! malformed argument, or a page running outside Tauri), see `ui/core/errors.js`.

use serde::Serialize;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
pub use part_b::*;
