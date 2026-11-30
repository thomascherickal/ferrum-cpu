use super::*;
use crate::test_util::{imported, llama, model};

#[test]
fn default_helpers() {
    assert_eq!((DEFAULT_MAX_TOKENS, default_top_p()), (64, 1.0));
}

#[test]
fn both_kinds_answer_with_the_same_shapes() {
    let req: GenRequest = serde_json::from_value(json!({"prompt": "ab", "max_tokens": 2})).unwrap();
    for b in [
        Backend::Ferrum(model(0)),
        Backend::Imported(imported(&llama::tiny_llama_bos_eos())),
        Backend::Stub(Arc::new(StubStats::default())),
    ] {
        let s = b.score("ab", "c").unwrap();
        let keys: Vec<_> = s.as_object().unwrap().keys().cloned().collect();
        assert_eq!(keys, ["greedy", "logprob", "n_tokens"]);
        let r = b.score_rolling("abc").unwrap();
        assert!(r["logprob"].as_f64().is_some() && r["n_tokens"].as_u64().is_some());
        let g = b.generate(&req).unwrap();
        assert!(g["text"].is_string() && g["n_tokens"].as_u64() <= Some(2));
    }
}

#[test]
fn chat_is_refused_on_a_ferrum_model_and_parsed_off_by_default() {
    let off: GenRequest = serde_json::from_value(json!({"prompt": "ab"})).unwrap();
    assert!(!off.chat);
    let on: GenRequest =
        serde_json::from_value(json!({"prompt": "ab", "max_tokens": 2, "chat": true})).unwrap();
    let e = Backend::Ferrum(model(0)).generate(&on).unwrap_err();
    assert!(e.to_string().contains("no chat template"), "{e}");
    assert!(serde_json::from_value::<GenRequest>(json!({"prompt": "a", "chat": "yes"})).is_err());
}

#[test]
fn a_request_cancelled_before_it_starts_is_skipped_on_both_kinds() {
    let mut req: GenRequest =
        serde_json::from_value(json!({"prompt": "ab", "max_tokens": 4})).unwrap();
    req.cancel = Some(Arc::new(AtomicBool::new(true)));
    for b in [
        Backend::Ferrum(model(0)),
        Backend::Imported(imported(&llama::tiny_llama_bos_eos())),
    ] {
        assert_eq!(b.generate(&req).unwrap(), Value::Null);
    }
}

#[test]
fn stub_backend_honours_cancellation() {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_clone = cancel.clone();
    let req = GenRequest {
        prompt: "a".into(),
        max_tokens: Some(100),
        stop: vec![],
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        repetition_penalty: None,
        chat: false,
        cancel: Some(cancel),
    };
    let b = Backend::Stub(Arc::new(StubStats::default()));
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(10));
        cancel_clone.store(true, Ordering::SeqCst);
    });
    let g = b.generate(&req).unwrap();
    assert_eq!(g["n_tokens"], 0);
}
