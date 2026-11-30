use super::*;

#[test]
fn tiny_gguf_run_finetune_export_estimates_match() {
    let d = dir("llama");
    let src = d.0.join("base.gguf").to_string_lossy().into_owned();
    // ~0.3M parameters: big enough to take measurable time, still instant to build.
    std::fs::write(&src, test_support::tiny_llama_gguf(64, 4, 4, 128, 64)).unwrap();
    let g = Gguf::open(&src).unwrap();

    // Run: load + a short generation.
    let t = Instant::now();
    let model = g.load_llama_prec(Some(ferrum_core::QKind::Int8)).unwrap();
    model
        .generate(
            &[0, 1, 2, 3],
            16,
            &SamplingParams::with_temperature(0.8),
            &[],
            &mut Rng::new(1),
        )
        .unwrap();
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::GgufRun,
        JobParams {
            model_path: src.clone(),
            quant: "int8".into(),
            max_new: 16,
            prompt_chars: 4,
            ..JobParams::default()
        },
        None,
    );
    assert_in_band("gguf run", secs(&est), measured);

    // Fine-tune: one epoch over ~250 windows.
    let text = "hi abc hi abc ".repeat(20);
    let corpus = d.0.join("c.txt");
    std::fs::write(&corpus, &text).unwrap();
    let tokens: Vec<usize> = (0..text.len() / 4 + 1).map(|i| i % 10).collect();
    let mut tr = LlamaTrainer::new(g.load_llama_prec(None).unwrap()).unwrap();
    tr.set_optimizer(Adam::new(1e-3));
    let t = Instant::now();
    tr.finetune_epoch_threaded(&tokens, 16, 4, &mut Rng::new(1), 1)
        .unwrap();
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::GgufFinetune,
        JobParams {
            model_path: src.clone(),
            corpus_path: corpus.to_string_lossy().into_owned(),
            epochs: 1,
            batch_size: 4,
            seq_len: 16,
            threads: 1,
            ..JobParams::default()
        },
        None,
    );
    // The estimate counts a token for every 4 bytes; the test's token count is the same.
    assert_in_band("gguf finetune 1 epoch", secs(&est), measured);

    // Export.
    let out = d.0.join("out.gguf").to_string_lossy().into_owned();
    let t = Instant::now();
    ferrum_core::write_llama_gguf(
        &g.load_llama_prec(None).unwrap(),
        &g,
        ferrum_core::GgufQuant::from_str("q8_0").unwrap(),
        &out,
    )
    .unwrap();
    let measured = t.elapsed().as_secs_f64();
    let est = estimate_now(
        JobKind::GgufExport,
        JobParams {
            model_path: src,
            quant: "q8_0".into(),
            ..JobParams::default()
        },
        None,
    );
    assert_in_band("gguf export", secs(&est), measured);
}
