use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::epoch::train_transformer_epoch;
use crate::train_transformer::test_support::{mangled, trained_net};
use crate::train_transformer::{EpochStart, TransformerNet};
use crate::{MetaValue, NumArray};

/// Written by Ferrum before `ferrum.ckpt.epoch_rng` existed (3 steps of a 3-token net).
const PRE_EPOCH_RNG: &[u8] = include_bytes!("../../testdata/pre_epoch_rng.ckpt.gguf");

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
mod part_h;
