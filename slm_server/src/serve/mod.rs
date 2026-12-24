//! Bind-then-serve: everything `ferrum-serve` does before it accepts a request (the exposure
//! guard, loading the model, binding the socket) separated from serving, so a front end such as
//! the GUI can learn the real address (port 0), show the banner and count requests before it
//! starts serving.

use crate::cli::{is_loopback, Config};
use crate::{app_from_file, with_bearer_token, Info};
use axum::extract::{Request, State};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::Response;
use axum::Router;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(test)]
mod tests;

mod guards;
mod part_a;

use guards::*;
pub use part_a::*;
