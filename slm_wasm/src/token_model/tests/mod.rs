use super::TokenModel;
use crate::test_support::{hand_made, hand_made_bytes, trained};
use ferrum_core::model::Sequential;
use ferrum_core::{from_bytes, to_bytes, Rng, SamplingParams, TaskType, Tensor};

fn ids_f32(ids: &[usize]) -> Vec<f32> {
    ids.iter().map(|&i| i as f32).collect()
}

/// A model, its first 16 token ids as f32, and the library's forward pass on them.
fn setup() -> (TokenModel, Vec<f32>, Vec<f32>) {
    let (lib, bytes) = trained(true);
    let mut ids = vec![lib.bos_id()];
    ids.extend(
        lib.encode_text("the cat sat on the mat. the dog sat on the log. the cat sat")
            .unwrap(),
    );
    let ctx = ids_f32(&ids[..16]);
    let out = lib
        .model
        .forward(&Tensor::matrix(1, 16, ctx.clone()).unwrap())
        .unwrap();
    let (rows, cols) = out.matrix_dims().unwrap();
    let want = out.data[(rows - 1) * cols..].to_vec();
    (TokenModel::new(&bytes).unwrap(), ctx, want)
}

mod part_a;
mod part_b;
mod part_c;
