use super::support::*;
use ferrum_core::Rng;
use slm_wasm::Slm;
use wasm_bindgen_test::*;

#[wasm_bindgen_test]
fn loads_and_describes_the_model() {
    let (bytes, lib) = model();
    let slm = Slm::new(&bytes).unwrap();
    let info = slm.info();
    assert!(info.contains("\"tokenizer\":\"bpe\""), "{info}");
    assert!(info.contains("\"quant\":\"int8\""), "{info}");
    assert!(
        info.contains(&format!("\"vocab\":{}", lib.meta.output_dim)),
        "{info}"
    );
    assert!(info.contains("\"context\":16"), "{info}");
}

#[wasm_bindgen_test]
fn encode_and_decode_match_the_native_values() {
    let (bytes, _) = model();
    let slm = Slm::new(&bytes).unwrap();
    let ids = slm.encode("the cat sat on the mat.").unwrap();
    assert_eq!(ids, [258, 269, 264, 263, 259, 272, 46]);
    assert_eq!(slm.decode(&ids).unwrap(), "the cat sat on the mat.");
}

#[wasm_bindgen_test]
fn generate_matches_the_native_text_and_the_library() {
    let (bytes, lib) = model();
    let slm = Slm::new(&bytes).unwrap();
    let cases = [
        (0.0, 0, 1.0, 1, "���ƐM���\u{18}�"),
        (0.8, 5, 0.9, 7, "\u{12}�f c{ c��\u{5}���A����"),
    ];
    for (t, k, p, seed, native) in cases {
        let got = slm
            .generate("the cat", 24, t, k, p, 1.0, seed, vec![])
            .unwrap();
        let want = lib
            .generate_tokens(
                "the cat",
                24,
                &[],
                &sampling(t, k, p),
                &mut Rng::new(seed as u64),
            )
            .unwrap()
            .text;
        assert_eq!(got, want, "wasm Slm vs the library inside wasm");
        assert_eq!(got, native, "wasm vs the text a native run gave");
    }
}
