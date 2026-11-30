use super::*;

#[test]
fn f32_int8_and_int4_exports_load_and_agree() {
    let e = Env::new("quant");
    let mut ppl = Vec::new();
    let mut size = Vec::new();
    for q in ["f32", "int8", "int4"] {
        let name = format!("{q}.gguf");
        e.train(&name, &["--vocab", "300", "--quant", q]);
        let m = e.s(&name);
        assert_eq!(info_field(&m, "Format"), format!("GGUF v3 (gpt2, {q})"));
        ppl.push(perplexity(&e.eval_json(&m, &[])));
        size.push(std::fs::metadata(&m).unwrap().len());
        assert!(!generate(&m, &["--temp", "0", "--max-tokens", "5"]).is_empty());
    }
    assert!(size[2] < size[1] && size[1] < size[0], "{size:?}");
    for p in &ppl[1..] {
        assert!((p / ppl[0] - 1.0).abs() < 0.10, "perplexities {ppl:?}");
    }
}

#[test]
fn character_level_model_trains_and_generates() {
    let e = Env::new("chars");
    e.train("c.gguf", &["--vocab", "0"]);
    let m = e.s("c.gguf");
    assert_eq!(info_field(&m, "Format"), "GGUF v3 (ferrum, int8)");
    assert!(info_field(&m, "Tokenizer").starts_with("character-level"));
    let ppl = perplexity(&e.eval_json(&m, &[]));
    assert!(ppl.is_finite() && ppl > 1.0 && ppl < 24.0, "{ppl}"); // 24 characters
    let args = ["--temp", "0", "--chars", "20"];
    let g = generate(&m, &args);
    assert!(
        g.starts_with("the cat") && g.len() > "the cat".len(),
        "{g:?}"
    );
    assert_eq!(g, generate(&m, &args));
}

#[test]
fn existing_model_is_reused_and_force_retrains() {
    let e = Env::new("reuse");
    let m = e.bpe("m.gguf");
    let before = sha(Path::new(&m));
    // A different config would give a different model; reuse ignores it and leaves the file alone.
    let out = e.train("m.gguf", &["--vocab", "280", "--epochs", "1"]);
    assert!(out.contains("already exists"), "{out}");
    assert!(!out.contains("epoch "), "{out}");
    assert_eq!(sha(Path::new(&m)), before);
    let out = e.train("m.gguf", &["--vocab", "280", "--epochs", "1", "--force"]);
    assert!(out.contains("epoch     1/1"), "{out}");
    assert_ne!(sha(Path::new(&m)), before);
}
