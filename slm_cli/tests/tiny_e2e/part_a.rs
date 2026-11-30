use super::*;

#[test]
fn prepare_train_info_eval_generate() {
    let e = Env::new("pipeline");
    for f in ["train.txt", "val.txt", "test.txt", "manifest.json"] {
        let len = std::fs::metadata(e.p("prep").join(f)).unwrap().len();
        assert!(len > 0, "{f} is empty");
    }
    let out = e.train("m.gguf", &["--vocab", "300"]);
    assert!(out.contains("Reload check: OK"), "{out}");
    let m = e.s("m.gguf");

    assert_eq!(info_field(&m, "Params"), "14336");
    assert_eq!(info_field(&m, "Format"), "GGUF v3 (gpt2, int8)");
    assert!(info_field(&m, "Tokenizer").contains("300 tokens"));

    // Better than guessing uniformly over the vocabulary, and the JSON is self-consistent.
    let j = e.eval_json(&m, &[]);
    let ppl = perplexity(&j);
    assert!(ppl.is_finite() && ppl > 1.0 && ppl < VOCAB, "{j}");
    let ce = j["cross_entropy_nats"].as_f64().unwrap();
    assert!((ce.exp() - ppl).abs() < 1e-3 * ppl, "{j}");
    assert!(j["tokens"].as_u64().unwrap() > 50);

    // Greedy and seeded sampling repeat exactly.
    let greedy = ["--temp", "0", "--max-tokens", "20"];
    let g = generate(&m, &greedy);
    assert!(g.starts_with("the cat"), "{g:?}");
    assert_eq!(g, generate(&m, &greedy));
    let sampled = ["--temp", "0.9", "--gen-seed", "5", "--max-tokens", "20"];
    assert_eq!(generate(&m, &sampled), generate(&m, &sampled));

    // A stop string is excluded and cuts the output where it first appears.
    let free = generate(&m, &["--temp", "0", "--max-tokens", "30"]);
    let cont = free.trim_end().strip_prefix("the cat").unwrap().to_string();
    let stop: String = cont.chars().skip(2).take(3).collect();
    assert_eq!(stop.chars().count(), 3, "{free:?}");
    let cut = generate(&m, &["--temp", "0", "--max-tokens", "30", "--stop", &stop]);
    let at = cont.find(&stop).unwrap();
    assert_eq!(cut.trim_end(), format!("the cat{}", &cont[..at]), "{cut:?}");

    // --chars bounds the length.
    let short = generate(&m, &["--temp", "0", "--chars", "3"]);
    let long = generate(&m, &["--temp", "0", "--chars", "30"]);
    assert!(short.len() < long.len(), "{short:?} vs {long:?}");
}

#[test]
fn training_twice_is_byte_identical() {
    let e = Env::new("determinism");
    e.bpe("a.gguf");
    e.bpe("b.gguf");
    assert_eq!(sha(&e.p("a.gguf")), sha(&e.p("b.gguf")));
    // A different seed really changes the weights, so the equality above means something.
    e.train("c.gguf", &["--vocab", "300", "--seed", "8"]);
    assert_ne!(sha(&e.p("a.gguf")), sha(&e.p("c.gguf")));
}

#[test]
fn output_is_identical_across_matmul_thread_counts() {
    let e = Env::new("threads");
    let m = e.bpe("m.gguf");
    let gen = |t: &str| {
        run_env(
            &[("FERRUM_NUM_THREADS", t)],
            &[
                "generate",
                &m,
                "the cat",
                "--temp",
                "0.8",
                "--gen-seed",
                "3",
                "--max-tokens",
                "25",
            ],
        )
        .stdout
    };
    assert_eq!(gen("1"), gen("3"));
    let strip = |mut j: serde_json::Value| {
        j.as_object_mut().unwrap().remove("seconds");
        j
    };
    assert_eq!(
        strip(e.eval_json(&m, &[("FERRUM_NUM_THREADS", "1")])),
        strip(e.eval_json(&m, &[("FERRUM_NUM_THREADS", "3")]))
    );
}
