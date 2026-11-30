use super::to_gguf;
use crate::loader::test_support::{bpe_parts, gguf_corpus, make_bundle, parse, DummyLayer};
use crate::loader::QPrec;
use crate::model::Sequential;
use crate::tokenizer::ByteBpeTokenizer;

#[test]
fn parameterless_model_has_no_size_label() {
    let (_, norm, meta) = make_bundle();
    let bytes = to_gguf(&Sequential::new(), &norm, &meta, QPrec::F32).unwrap();
    assert!(parse(&bytes).meta("general.size_label").is_none());
}

#[test]
fn to_gguf_rejects_inconsistent_models() {
    let (m, n, meta) = bpe_parts(32, 64, true);
    let mut other = meta.clone();
    other.tokenizer_state = ByteBpeTokenizer::train(&gguf_corpus(), 280)
        .unwrap()
        .encode_state();
    assert!(to_gguf(&m, &n, &other, QPrec::F32)
        .unwrap_err()
        .to_string()
        .contains("tokenizer has"));
    let mut broken = meta.clone();
    broken.tokenizer_state = "x".into();
    assert!(to_gguf(&m, &n, &broken, QPrec::F32).is_err());

    let model = Sequential::new().with(Box::new(DummyLayer));
    let (_, n, meta) = make_bundle();
    assert!(to_gguf(&model, &n, &meta, QPrec::F32)
        .unwrap_err()
        .to_string()
        .contains("unknown layer type"));
}
