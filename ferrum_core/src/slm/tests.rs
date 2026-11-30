use crate::meta::TaskType;
use crate::slm::test_support::{tiny_bpe_slm, tiny_char_slm};
use crate::tokenizer::ByteBpeTokenizer;
use std::sync::Arc;

#[test]
fn char_level_encode_drops_cr_and_bos_is_zero() {
    let slm = tiny_char_slm();
    assert_eq!(slm.bos_id(), 0);
    assert_eq!(
        slm.encode_text("ab\r\nc").unwrap(),
        slm.encode_text("ab\nc").unwrap()
    );
    assert!(slm.encode_text("").unwrap().is_empty());
    assert_eq!(slm.score_rolling("abc").unwrap().n_tokens, 3);
}

#[test]
fn bpe_bos_is_eos_and_encode_text_matches_tokenizer() {
    let slm = tiny_bpe_slm();
    let tok = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state).unwrap();
    assert_eq!(slm.bos_id(), tok.eos_id().unwrap());
    assert_eq!(slm.encode_text("the cat").unwrap(), tok.encode("the cat"));
    assert!(slm.encode_text("").unwrap().is_empty());
}

#[test]
fn bos_id_is_zero_when_tokenizer_state_is_unusable() {
    let mut slm = tiny_bpe_slm();
    slm.meta.tokenizer_state = "not,a,state".into();
    assert_eq!(slm.bos_id(), 0);
}

/// Regression (deferred minor): `bos_id`/`encode_text`/`generate_tokens`
/// rebuilt the BPE tokenizer on every call. It is now built once, rebuilt
/// only when `meta.tokenizer_state` changes, and errors are not cached.
#[test]
fn bpe_tokenizer_is_built_once_and_tracks_state_edits() {
    let mut slm = tiny_bpe_slm();
    let a = slm.bpe().unwrap().unwrap();
    let b = slm.bpe().unwrap().unwrap();
    assert!(
        Arc::ptr_eq(&a, &b),
        "second call must reuse the cached tokenizer"
    );
    // Bit-identical to a freshly parsed tokenizer.
    let fresh = ByteBpeTokenizer::from_state(&slm.meta.tokenizer_state).unwrap();
    assert_eq!(
        slm.encode_text("the cat sat").unwrap(),
        fresh.encode_docs("the cat sat")
    );
    assert_eq!(slm.bos_id(), fresh.eos_id().unwrap_or(0));
    // An edited state invalidates the cache; a broken one errors, and the
    // good entry is not poisoned by it.
    let good = slm.meta.tokenizer_state.clone();
    slm.meta.tokenizer_state = "not,a,state".into();
    assert!(slm.bpe().is_err());
    assert!(slm.encode_text("x").is_err());
    slm.meta.tokenizer_state = good;
    let c = slm.bpe().unwrap().unwrap();
    assert_eq!(
        slm.encode_text("the cat sat").unwrap(),
        c.encode_docs("the cat sat")
    );
}

#[test]
fn char_level_models_have_no_bpe_tokenizer() {
    assert!(tiny_char_slm().bpe().unwrap().is_none());
}

#[test]
fn bpe_cache_survives_a_poisoned_lock() {
    let slm = tiny_bpe_slm();
    let _ = slm.bpe().unwrap();
    std::thread::scope(|sc| {
        let r = sc.spawn(|| {
            let _g = slm.tokenizer.0.lock().unwrap();
            panic!("poison the cache lock");
        });
        assert!(r.join().is_err());
    });
    assert!(slm.tokenizer.0.is_poisoned());
    assert!(slm.bpe().unwrap().is_some());
}

#[test]
fn encode_text_rejects_legacy_non_token_models() {
    let mut slm = tiny_char_slm();
    slm.meta.task = TaskType::Classification;
    let err = slm.encode_text("abc").unwrap_err().to_string();
    assert!(err.contains("not a token-ID SLM"), "{err}");
}
