use super::from_gguf;
use crate::gguf::{MetaValue, NumArray};
use crate::gguf_write::GgufBuilder;
use crate::loader::encode::to_gguf;
use crate::loader::test_support::{
    arch, bpe_parts, load_err, load_err_of, make_bundle, make_embedding_bundle_big, rebuild,
    GgufEdit, Kv, Tensors, FINF_HINT,
};
use crate::loader::QPrec;

mod basics;
mod big_cases_a;
mod gpt2_cases_a;
mod gpt2_cases_b;
mod tab_cases_a;

use big_cases_a::big_cases_a;
use gpt2_cases_a::gpt2_cases_a;
use gpt2_cases_b::gpt2_cases_b;
use tab_cases_a::tab_cases_a;

fn s(x: &str) -> MetaValue {
    MetaValue::String(x.into())
}

/// Apply `f` to the token table (a missing key leaves the file valid, and `check` then fails on
/// "expected an error").
fn set_tokens(kv: &mut Kv, f: &dyn Fn(&mut Vec<MetaValue>)) {
    if let Some(MetaValue::Array(t)) = kv.get_mut("tokenizer.ggml.tokens") {
        f(t)
    }
}

/// `bytes` with `edit` applied must fail to load with an error containing `want`.
fn check(bytes: &[u8], why: &str, want: &str, edit: &dyn Fn(&mut Kv, &mut Tensors)) {
    let bad = rebuild(bytes, |kv, ts| edit(kv, ts));
    let e = load_err(&bad);
    assert!(e.contains(want), "{why}: {e:?} lacks {want:?}");
}

type Cases = Vec<(&'static str, &'static str, GgufEdit)>;

fn run(bytes: &[u8], tables: &[fn() -> Cases]) {
    for table in tables {
        for (why, want, edit) in table() {
            check(bytes, why, want, edit.as_ref());
        }
    }
}

#[test]
fn from_gguf_reports_bad_gpt2_fields() {
    // Without a token table the edit is a no-op.
    set_tokens(&mut Kv::new(), &Vec::clear);
    let (m, n, meta) = bpe_parts(32, 64, true);
    run(
        &to_gguf(&m, &n, &meta, QPrec::F32).unwrap(),
        &[gpt2_cases_a, gpt2_cases_b],
    );
}

#[test]
fn from_gguf_reports_bad_generic_fields() {
    let (model, norm, cmeta) = make_bundle();
    run(
        &to_gguf(&model, &norm, &cmeta, QPrec::F32).unwrap(),
        &[tab_cases_a],
    );
    let (model, norm, emeta) = make_embedding_bundle_big();
    run(
        &to_gguf(&model, &norm, &emeta, QPrec::F32).unwrap(),
        &[big_cases_a],
    );
}
