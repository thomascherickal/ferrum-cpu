//! Conversion of the trainable net into an inference Sequential.

use crate::error::Result;
use crate::layer::{ActivationLayer, Embedding, LayerNorm, Linear, TransformerBlock};
use crate::model::Sequential;
use crate::train_transformer::block::BlockT;
use crate::train_transformer::TransformerNet;

#[cfg(test)]
mod tests;

mod part_a;
mod part_b;
