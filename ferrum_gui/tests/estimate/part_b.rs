use super::*;

#[test]
fn every_tab_gets_an_estimate_from_real_files() {
    let dir = Dir::new("tabs");
    let model = tiny_slm(&dir);
    let corpus = dir.path("corpus.txt");
    std::fs::write(&corpus, TEXT.repeat(40)).unwrap();
    let llama = dir.path("llama.gguf");
    std::fs::write(&llama, test_support::tiny_llama_gguf(16, 2, 2, 32, 64)).unwrap();

    let train = JobParams {
        corpus_path: corpus.clone(),
        context_len: 16,
        embed_dim: 16,
        num_heads: 2,
        num_blocks: 1,
        hidden_dim: 32,
        epochs: 1,
        batch_size: 8,
        vocab_size: 300,
        ..JobParams::default()
    };
    let t = run(JobKind::Train, train.clone());
    assert!(
        t.seconds.unwrap() > 0.0 && t.seconds.unwrap() < 60.0,
        "{t:?}"
    );
    assert!(t.fits_in_ram && t.peak_ram_mb.unwrap() > 0.0 && !t.uses_gpu);
    // The same job with a missing corpus says so and still estimates.
    let missing = run(
        JobKind::Train,
        JobParams {
            corpus_path: dir.path("nope.txt"),
            ..train
        },
    );
    assert!(missing.notes.iter().any(|n| n.contains("Corpus not found")));

    let g = run(
        JobKind::Generate,
        JobParams {
            model_path: model.clone(),
            num_chars: 100,
            ..JobParams::default()
        },
    );
    assert!(g.seconds.unwrap() < 5.0 && g.peak_ram_mb.unwrap() > 0.0);
    let e = run(
        JobKind::Evaluate,
        JobParams {
            model_path: model.clone(),
            text_path: corpus.clone(),
            ..JobParams::default()
        },
    );
    assert!(e.seconds.unwrap() > 0.0);
    let mi = run(
        JobKind::ModelInfo,
        JobParams {
            model_path: model,
            ..JobParams::default()
        },
    );
    assert!(mi.seconds.unwrap() < 1.0);

    let gp = JobParams {
        model_path: llama.clone(),
        prompt_chars: 40,
        max_new: 8,
        quant: "int8".into(),
        ..JobParams::default()
    };
    assert!(run(JobKind::GgufRun, gp.clone()).seconds.unwrap() > 0.0);
    let ft = JobParams {
        corpus_path: corpus,
        epochs: 1,
        batch_size: 4,
        seq_len: 16,
        ..gp.clone()
    };
    let f = run(JobKind::GgufFinetune, ft);
    assert!(f.seconds.is_some_and(|s| s > 0.0), "{f:?}");
    let ex = run(
        JobKind::GgufExport,
        JobParams {
            quant: "q8_0".into(),
            ..gp.clone()
        },
    );
    assert!(ex.peak_ram_mb.unwrap() > 0.0);
    assert!(run(JobKind::GgufInfo, gp).seconds.unwrap() < 1.0);

    // A model that was not chosen yet is a note, not a crash.
    assert!(run(JobKind::GgufRun, JobParams::default())
        .seconds
        .is_none());
}
