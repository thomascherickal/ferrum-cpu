use crate::layer::Linear;
use crate::loss::softmax_cross_entropy;
use crate::optim::Adam;
use crate::rng::Rng;
use crate::train_transformer::epoch::train_transformer_epoch;
use crate::train_transformer::TransformerNet;

mod part_a;
