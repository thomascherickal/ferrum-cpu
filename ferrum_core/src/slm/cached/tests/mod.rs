use super::CachedTransformer;
use crate::model::Sequential;
use crate::rng::Rng;
use crate::slm::test_support::tiny_transformer_model;
use crate::tensor::Tensor;
use crate::train_transformer::TransformerNet;

fn small_block() -> crate::layer::TransformerBlock {
    let (c, h) = (4usize, 8usize);
    crate::layer::TransformerBlock::new(
        2,
        1,
        c,
        vec![1.0; c],
        vec![0.0; c],
        vec![0.01; c * c],
        vec![0.0; c],
        vec![0.01; c * c],
        vec![0.0; c],
        vec![0.01; c * c],
        vec![0.0; c],
        vec![0.01; c * c],
        vec![0.0; c],
        vec![1.0; c],
        vec![0.0; c],
        vec![0.01; c * h],
        vec![0.0; h],
        vec![0.01; h * c],
        vec![0.0; c],
    )
    .unwrap()
}

mod part_a;
mod part_b;
