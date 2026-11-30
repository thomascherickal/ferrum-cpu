use crate::ops;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::tensor::Tensor;
use crate::train_transformer::epoch::train_transformer_epoch;
use crate::train_transformer::kernels::{linear_bwd, linear_fwd, matmul_bwd};
use crate::train_transformer::TransformerNet;

mod part_a;
mod part_b;
