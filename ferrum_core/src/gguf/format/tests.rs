use super::{align_up, type_nbytes, GGML_I16, GGML_I32};

#[test]
fn integer_types_are_sized() {
    assert_eq!(type_nbytes(GGML_I16, 5).unwrap(), 10);
    assert_eq!(type_nbytes(GGML_I32, 5).unwrap(), 20);
    assert!(type_nbytes(GGML_I32, usize::MAX).is_err());
}

#[test]
fn align_up_rounds_up_and_treats_zero_alignment_as_identity() {
    assert_eq!(align_up(5, 0), 5);
    assert_eq!(align_up(0, 32), 0);
    assert_eq!(align_up(1, 32), 32);
    assert_eq!(align_up(32, 32), 32);
    assert_eq!(align_up(33, 32), 64);
}
