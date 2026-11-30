use crate::rng::Rng;
use crate::slm::config::{TransformerConfig, ValidationConfig};
use crate::slm::corpus::{tokenize_for_lm, tokenize_for_lm_cfg};
use crate::slm::generate::StopReason;
use crate::slm::sampling::SamplingParams;
use crate::slm::test_support::{ignore_progress, ignore_validation, t5_cfg, tiny_bpe_slm};
use crate::slm::GenerativeSLM;
use crate::tokenizer::ByteBpeTokenizer;
use crate::InferError;

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
