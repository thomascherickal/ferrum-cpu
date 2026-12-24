//! The thread that owns the model (`GenerativeSLM` is not `Send`/`Sync`): jobs
//! come in over a channel, replies go out through oneshot channels, and a panic
//! while answering one job fails that job only. What the model is lives in
//! [`crate::backend`]; this module only runs it.

use crate::backend::{Backend, GenRequest};
use crate::info::Info;
use crate::load::{load, ModelFile};
use serde_json::Value;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Weak};
use tokio::sync::oneshot;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
pub(crate) use part_b::*;
