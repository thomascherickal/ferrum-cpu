//! A graceful-stop request for long runs: an optional deadline, an optional
//! stop file and a shared cancel flag. Trainers poll [`StopCondition::should_stop`]
//! once per optimizer step and, when it answers, finish the step, checkpoint and
//! return, so an interrupted run resumes instead of being lost.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub use part_a::*;
#[cfg(test)]
use part_b::*;
