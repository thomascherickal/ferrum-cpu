use super::*;
use crate::activation::Activation;
use crate::layer::{ActivationLayer, Linear};

fn two_layer_model() -> Sequential {
    // Linear(2→2): double each feature, bias shifts second to negative
    let lin = Linear::new(2, 2, vec![2.0, 0.0, 0.0, 2.0], vec![0.0, -10.0]).unwrap();
    Sequential::new()
        .with(Box::new(lin))
        .with(Box::new(ActivationLayer::new(Activation::ReLU)))
}

mod part_a;
