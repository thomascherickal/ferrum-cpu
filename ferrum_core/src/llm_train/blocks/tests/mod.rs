use super::*;
use crate::llm::LlamaModel;
use crate::llm_train::buffers::Buffers;
use crate::llm_train::params::param_data_mut;
use crate::llm_train::passes::forward_train;
use crate::llm_train::test_support::{det, tiny};

const TOKENS: [usize; 3] = [0, 1, 2];

mod part_a;
