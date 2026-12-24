use super::*;

use crate::info::info_for;

use crate::test_util::model;

// ---- cancel on disconnect, against a stub model that is slow until cancelled ----
use crate::backend::{Backend, StubStats};

use std::io::{Read, Write};

use std::sync::atomic::{AtomicBool, Ordering};

use std::time::{Duration, Instant};

mod support;
use support::*;

fn no_cancel() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
