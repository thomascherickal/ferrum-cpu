use super::LlamaTrainer;
use crate::llm::RopeType;
use crate::llm_train::kernels::cross_entropy;
use crate::llm_train::passes::{backward_into, forward_train};
use crate::llm_train::test_support::{base_clone, tiny};
use crate::optim::Adam;
use crate::optim::LrSchedule;
use crate::rng::Rng;

mod part_a;
mod part_b;
mod part_c;
