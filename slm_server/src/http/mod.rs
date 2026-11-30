//! HTTP layer: routing, request validation, limits and error mapping. Model
//! work is queued to the model thread (`model_thread`).

use crate::backend::{GenRequest, DEFAULT_MAX_TOKENS};
use crate::cancel::CancelOnDrop;
use crate::info::Info;
use crate::limits::{Limits, MAX_INFLIGHT, MAX_STOPS, MAX_STOP_BYTES};
use crate::load;
use crate::model_thread::{spawn, spawn_model_thread, Job, Reply, Spawned};
use axum::extract::{rejection::JsonRejection, DefaultBodyLimit, Request, State};
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ferrum_core::memory::available_memory_bytes;
use ferrum_core::QKind;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{mpsc, Arc, Weak};
use tokio::sync::{oneshot, Semaphore};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
mod part_c;

pub use part_a::*;
use part_b::*;
use part_c::*;
mod part_d;
use part_d::*;
mod part_e;
use part_e::*;
