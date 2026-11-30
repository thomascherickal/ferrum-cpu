use super::Linear;
use crate::error::InferError;
use crate::layer::test_support::identity_linear;
use crate::layer::Layer;
use crate::tensor::Tensor;

#[test]
fn linear_identity_transform() {
    let l = identity_linear(3);
    let x = Tensor::row(vec![1.0, 2.0, 3.0]).unwrap();
    assert_eq!(l.forward(&x).unwrap().data, vec![1.0, 2.0, 3.0]);
}

#[test]
fn linear_applies_bias() {
    let l = Linear::new(2, 2, vec![1.0, 0.0, 0.0, 1.0], vec![10.0, 20.0]).unwrap();
    let x = Tensor::row(vec![0.0, 0.0]).unwrap();
    assert_eq!(l.forward(&x).unwrap().data, vec![10.0, 20.0]);
}

#[test]
fn linear_new_wrong_bias_len_errors() {
    let result = Linear::new(2, 3, vec![0.0; 6], vec![0.0; 2]); // bias should be 3
    assert!(matches!(result, Err(InferError::DimMismatch(_))));
}

#[test]
fn linear_forward_wrong_input_width_errors() {
    let l = identity_linear(3);
    let x = Tensor::row(vec![1.0, 2.0]).unwrap(); // width 2, expects 3
    assert!(matches!(l.forward(&x), Err(InferError::DimMismatch(_))));
}

#[test]
fn linear_accessors() {
    let l = Linear::new(4, 8, vec![0.0; 32], vec![0.0; 8]).unwrap();
    assert_eq!(l.in_features(), 4);
    assert_eq!(l.out_features(), 8);
}

#[test]
fn linear_name_contains_dims() {
    let l = Linear::new(4, 8, vec![0.0; 32], vec![0.0; 8]).unwrap();
    let name = l.name();
    assert!(name.contains("4") && name.contains("8"));
}

#[test]
fn linear_batch_forward_shape() {
    let l = Linear::new(3, 2, vec![1.0; 6], vec![0.0; 2]).unwrap();
    let x = Tensor::matrix(5, 3, vec![1.0; 15]).unwrap();
    let y = l.forward(&x).unwrap();
    assert_eq!(y.shape, vec![5, 2]);
}

#[test]
fn quantized_linear_validates_shapes_and_exposes_dequantized_weights() {
    use crate::quant::{QKind, QWeight};
    let w = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.125];
    let q = || QWeight::from_f32(&w, 3, 2, QKind::Int8);
    assert!(Linear::quantized(3, 2, q(), vec![0.0]).is_err()); // bias length
    assert!(Linear::quantized(2, 3, q(), vec![0.0; 3]).is_err()); // weight shape
    let lin = Linear::quantized(3, 2, q(), vec![0.0; 2]).unwrap();
    let back = lin.weight_f32();
    assert_eq!(back.len(), 6);
    for (a, b) in back.iter().zip(&w) {
        assert!((a - b).abs() < 0.01, "{a} vs {b}");
    }
}
