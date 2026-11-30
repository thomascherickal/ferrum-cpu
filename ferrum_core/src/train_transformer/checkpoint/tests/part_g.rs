use super::*;

/// `check_header` demands exactly `p{i}.{data,m,v}` F32 tensors of the
/// header-implied length, even when the extents are all valid.
#[test]
fn check_header_requires_exact_tensor_names_dims_and_types() {
    let mut r = Rng::new(1);
    let net = TransformerNet::new(6, 4, 8, 2, 16, 2, &mut r).unwrap();
    let bytes = net.save_checkpoint(&r);
    TransformerNet::load_checkpoint(&bytes).unwrap(); // control
    type Edit = Box<dyn Fn(&mut (String, Vec<u64>, u32))>;
    let cases: Vec<(&str, Edit)> = vec![
        (
            "renamed tensor",
            Box::new(|t| {
                if t.0 == "p3.m" {
                    t.0 = "q3.m".into();
                }
            }),
        ),
        (
            "wrong dims",
            Box::new(|t| {
                if t.0 == "p5.data" {
                    t.1 = vec![t.1[0] + 1];
                }
            }),
        ),
        (
            "wrong rank",
            Box::new(|t| {
                if t.0 == "p5.v" {
                    t.1 = vec![1, t.1[0]];
                }
            }),
        ),
        (
            "wrong type (extent changes)",
            Box::new(|t| {
                if t.0 == "p5.m" {
                    t.2 = crate::gguf::GGML_F16;
                }
            }),
        ),
    ];
    for (why, edit) in cases {
        let e = TransformerNet::load_checkpoint(&mangled(&bytes, &edit))
            .err()
            .expect("must be rejected");
        assert!(
            e.to_string().contains("does not match its tensors"),
            "{why}: {e}"
        );
    }
}
