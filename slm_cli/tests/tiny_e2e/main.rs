//! The whole BPE pipeline through the real `train_transformer` binary with a tiny model
//! (about 14k parameters, a 3 KB generated corpus): prepare, train, info, eval, generate,
//! determinism, resume, quantized exports, character-level and model reuse.
//! Each test builds its own model in its own temp dir (training takes milliseconds).

use sha2::{Digest, Sha256};

use std::path::{Path, PathBuf};

use std::process::{Command, Output};

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
