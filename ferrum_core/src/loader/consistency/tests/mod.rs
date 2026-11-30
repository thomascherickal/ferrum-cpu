use super::check_slm_consistency;
use crate::layer::{Embedding, Layer, Linear, TransformerBlock};
use crate::loader::test_support::{make_bundle, make_embedding_bundle_big};
use crate::meta::{ModelMetadata, TaskType};
use crate::model::Sequential;
use crate::tokenizer::ByteBpeTokenizer;

mod part_a;
mod part_b;
