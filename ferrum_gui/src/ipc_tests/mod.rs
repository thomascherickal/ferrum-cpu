//! Mock-runtime IPC tests: the real command registry driven through Tauri's
//! own invoke path (argument deserialization, camelCase names, result
//! serialization), with no window system. Complements the unit tests, which
//! call the Rust functions directly.

mod part_app_args;
mod part_basic;
mod part_cancel_finetune;
mod part_cancel_train;
mod part_download;
mod part_e2e;
mod part_e2e_evaluate;
mod part_e2e_generate;
mod part_error_shape;
mod part_imported;
mod part_imported_tune;
mod part_matrix;
mod part_prepare;
mod part_prepare_errors;
mod part_runtime_export;
mod part_runtime_export_more;
mod part_text;
mod part_tokens;
mod part_tokens_errors;
mod part_tokens_preflight;
mod support;

pub(crate) use part_matrix::handler_commands;
pub(crate) use support::{app, call, collect, msg, tmp, wait_for};

/// The helpers above are what every IPC test stands on; these pin their behaviour.
#[cfg(test)]
mod tests;
