use super::*;

#[test]
fn changed_learning_rate_settings_are_only_noted() {
    let mut t = resumed();
    let mut now = t.run.settings.unwrap();
    now.lr = 0.01;
    now.warmup = 0;
    now.cosine = false;
    now.dropout = 0.0;
    let note = t.resume_check(&now, 6, Some("sha256:aa")).unwrap().unwrap();
    for part in [
        "lr 0.02 -> 0.01",
        "warmup 3 -> 0",
        "dropout 0.1 -> 0",
        "will not match",
    ] {
        assert!(note.contains(part), "{part}: {note}");
    }
    let base = t
        .begin_run(
            &FinetuneRun {
                lr: 0.01,
                warmup: 0,
                dropout: 0.0,
                ..run()
            },
            corpus().len(),
        )
        .unwrap();
    assert_eq!(
        base, 0,
        "the interrupted first epoch is replayed from its start"
    );
}

/// A run that never resumes trains exactly as before the run keys: the old build's
/// checkpoint of this run holds bit-identical weights, Adam moments, step and RNG.
/// (`ckpt::rewrite` does not re-emit a file byte for byte, so the state is compared.)
// Linux only: PRE_RUN_KEYS holds f32 bits recorded on Linux, and libm (exp, tanh, ...) differs in
// the last bit between operating systems (CI: macOS and Windows differ, Linux x86_64 and
// aarch64 agree). Bit-identity is guaranteed across thread counts on one platform, not across OSes.
#[cfg(target_os = "linux")]
#[test]
fn a_run_that_never_resumes_is_bit_identical_to_the_old_build() {
    let mut t = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    t.set_lr(0.02);
    let tokens: Vec<usize> = (0..40).map(|i| (i * 7) % 6).collect();
    let mut rng = Rng::new(5);
    t.finetune_epoch_until(&tokens, 6, 4, &mut rng, 1, &mut |s| s >= 3)
        .unwrap();
    let bytes = t.save_checkpoint(&rng);
    let g = crate::gguf::Gguf::parse(bytes.clone()).unwrap();
    assert!(
        g.meta("ferrum.ckpt.epoch_rng").is_some(),
        "the one key it adds"
    );
    let parse = |b: &[u8]| {
        let mut u = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
        let rng = u.load_checkpoint_into(b).unwrap();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        (
            rng.state(),
            u.step_count(),
            bits(u.model_flat()),
            bits(u.m.to_flat()),
            bits(u.v.to_flat()),
        )
    };
    assert!(
        parse(&bytes) == parse(PRE_RUN_KEYS),
        "weights, moments, step or RNG changed"
    );
}
