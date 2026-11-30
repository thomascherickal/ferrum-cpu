//! Throttled progress for the long commands that stream (downloads, Clean): at most one
//! event per [`INTERVAL_MS`], plus a final one that always goes out. The clock is a
//! closure so tests drive it by hand (no sleeping, no `Instant::now`). [`Progress`] and
//! [`Tap`] turn a download's byte stream into `download-progress` events.

use std::io::Read;
use tauri::{AppHandle, Emitter, Runtime};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
