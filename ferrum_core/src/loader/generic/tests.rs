use crate::gguf::{MetaValue, GGML_F32, GGML_Q4_0, GGML_Q8_0};
use crate::gguf_write::size_label;
use crate::layer::{Flatten, Linear};
use crate::loader::decode::from_gguf;
use crate::loader::encode::to_gguf;
use crate::loader::test_support::{
    make_bundle, make_embedding_bundle_big, max_abs_diff, parse, vals,
};
use crate::loader::QPrec;
use crate::model::Sequential;
use crate::tensor::Tensor;

#[test]
fn tabular_mlp_roundtrips_with_normalizer() {
    let (model, norm, meta) = make_bundle();
    let bytes = to_gguf(&model, &norm, &meta, QPrec::F32).unwrap();
    let g = parse(&bytes);
    assert_eq!(g.architecture(), Some("ferrum"));
    assert_eq!(g.meta("ferrum.layer_count"), Some(&MetaValue::U32(4)));
    assert_eq!(
        g.meta("ferrum.layer.0.type"),
        Some(&MetaValue::String("linear".into()))
    );
    assert_eq!(g.meta("ferrum.layer.1.kind"), Some(&MetaValue::U32(1)));
    assert_eq!(g.tensor("l0.weight").unwrap().dims, vec![4, 8]);
    let (m2, n2, meta2) = from_gguf(&bytes).unwrap();
    assert_eq!(n2.encode(), norm.encode());
    assert_eq!(meta2.to_json(), meta.to_json());
    let x = Tensor::row(vec![0.1, -0.2, 0.3, 0.9]).unwrap();
    assert_eq!(
        model.forward(&x).unwrap().data,
        m2.forward(&x).unwrap().data
    );
}

#[test]
fn generic_codec_covers_every_layer_kind() {
    // Flatten + Linear.
    let lin = Linear::new(8, 3, vals(24, 3), vals(3, 4)).unwrap();
    let model = Sequential::new()
        .with(Box::new(Flatten::new()))
        .with(Box::new(lin));
    let (_, norm, meta) = make_bundle();
    let bytes = to_gguf(&model, &norm, &meta, QPrec::F32).unwrap();
    let (m2, _, _) = from_gguf(&bytes).unwrap();
    assert_eq!(m2.layers()[0].name(), "Flatten");
    let x = Tensor::matrix(2, 4, vals(8, 5)).unwrap();
    assert_eq!(
        model.forward(&x).unwrap().data,
        m2.forward(&x).unwrap().data
    );

    // A char-level transformer (no tokenizer state) → generic codec with
    // Embedding / TransformerBlock / LayerNorm, at every precision.
    let (model, norm, meta) = make_embedding_bundle_big();
    let x = Tensor::matrix(1, 4, vec![0.0, 3.0, 9.0, 1.0]).unwrap();
    let want = model.forward(&x).unwrap().data;
    for (prec, ty, tol) in [
        (QPrec::F32, GGML_F32, 0.0),
        (QPrec::Int8, GGML_Q8_0, 0.05),
        (QPrec::Int4, GGML_Q4_0, 0.1),
    ] {
        let bytes = to_gguf(&model, &norm, &meta, prec).unwrap();
        let g = parse(&bytes);
        assert_eq!(g.architecture(), Some("ferrum"));
        assert_eq!(
            g.meta("general.size_label"),
            size_label(model.num_params() as u64)
                .map(MetaValue::String)
                .as_ref()
        );
        assert_eq!(g.tensor("l1.ffn1.weight").unwrap().dims, vec![64, 128]);
        assert_eq!(g.tensor("l1.ffn2.weight").unwrap().ggml_type, ty);
        assert_eq!(g.tensor("l0.token").unwrap().ggml_type, ty);
        assert_eq!(g.tensor("l0.pos").unwrap().ggml_type, GGML_F32);
        assert_eq!(g.tensor("l1.ln2.beta").unwrap().ggml_type, GGML_F32);
        let (m2, _, meta2) = from_gguf(&bytes).unwrap();
        assert_eq!(meta2.to_json(), meta.to_json());
        let err = max_abs_diff(&want, &m2.forward(&x).unwrap().data);
        assert!(err <= tol, "{prec:?}: {err}");
    }
}
