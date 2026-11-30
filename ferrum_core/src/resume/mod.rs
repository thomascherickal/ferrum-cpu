//! What a resumable checkpoint records about its run, shared by `train` (`ferrum-checkpoint`)
//! and `finetune-gguf` (`ferrum-llama-checkpoint`): where the current epoch began (so a resume
//! replays its window order), the settings that must not change across a resume, and the
//! corpus identity check. All keys are optional: a checkpoint without them still loads.

use crate::ckpt;
use crate::error::{InferError, Result};

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;

pub(crate) use part_a::*;
