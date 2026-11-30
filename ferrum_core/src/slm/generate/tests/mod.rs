use super::{drain_utf8, held_back, Generation, StopReason};
use crate::meta::TaskType;
use crate::rng::Rng;
use crate::slm::sampling::SamplingParams;

use crate::slm::test_support::{
    bias_only_slm, greedy, tiny_bpe_slm, tiny_char_slm, tiny_eos_slm, tiny_utf8_slm,
};

use crate::slm::GenerativeSLM;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
mod part_f;
mod part_g;
mod part_h;
mod part_i;
