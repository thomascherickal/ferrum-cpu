use super::support::*;
use slm_wasm::Slm;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn streaming_adds_up_to_generate_and_cancel_stops() {
    let (bytes, _) = model();
    let mut slm = Slm::new(&bytes).unwrap();
    let whole = slm
        .generate("the cat", 24, 0.8, 5, 0.9, 1.0, 7, vec![])
        .unwrap();
    slm.start("the cat", 24, 0.8, 5, 0.9, 1.0, 7, vec![])
        .unwrap();
    let mut streamed = String::new();
    while let Some(c) = slm.next_chunk().unwrap() {
        assert!(!c.is_empty());
        streamed.push_str(&c);
    }
    assert_eq!(streamed, whole);
    assert_eq!(slm.next_chunk().unwrap(), None);

    slm.start("the cat", 24, 0.8, 5, 0.9, 1.0, 7, vec![])
        .unwrap();
    assert!(slm.next_chunk().unwrap().is_some());
    slm.cancel();
    assert_eq!(slm.next_chunk().unwrap(), None);
    assert!(slm.tokens_generated() < 24);
}

#[wasm_bindgen_test]
fn score_matches_the_library() {
    let (bytes, lib) = model();
    let slm = Slm::new(&bytes).unwrap();
    let got = slm.score("the cat sat").unwrap();
    assert!((got - lib.score_rolling("the cat sat").unwrap().logprob).abs() < 1e-9);
    assert!((got - -16.791895464384503).abs() < 1e-3, "{got}");
}

#[wasm_bindgen_test]
fn bad_input_is_a_js_error_not_a_trap() {
    let (bytes, _) = model();
    assert!(Slm::new(b"not a model").is_err());
    assert!(Slm::new(&[]).is_err());
    let slm = Slm::new(&bytes).unwrap();
    assert!(slm
        .generate("the", 5, -1.0, 0, 1.0, 1.0, 1, vec![])
        .is_err());
    assert!(slm.generate("the", 5, 0.8, 0, 2.0, 1.0, 1, vec![]).is_err());
}
