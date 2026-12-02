use super::progress_line;

use crate::rng::Rng;

use crate::slm::config::{TransformerConfig, ValidationConfig};

use crate::slm::test_support::{
    epoch_ends, epoch_ends_threaded, resume_cfg, scratch_ckpt, RESUME_CORPUS,
};

use crate::slm::GenerativeSLM;

use crate::train_transformer::TransformerNet;

mod support;
use support::*;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
