use super::*;

#[test]
fn serial_training_is_bit_identical() {
    let f = Fixture::new("serial");
    let (a, b) = f.both(&f.cfg(3), 1);
    assert!(a == b, "model bytes differ ({} vs {})", a.len(), b.len());
}

#[test]
fn threaded_training_is_bit_identical_at_every_shard_count() {
    let f = Fixture::new("threads");
    for threads in [2, 3] {
        let (a, b) = f.both(&f.cfg(2), threads);
        assert!(a == b, "threads {threads}");
    }
}

#[test]
fn strides_budgets_and_per_step_rng_use_stay_identical() {
    let f = Fixture::new("knobs");
    // Stride 5 draws a random phase per epoch; dropout draws a seed per step; a budget ends mid-epoch.
    let mut cfg = f.cfg(3);
    cfg.window_stride = 5;
    cfg.batch_size = 4;
    cfg.dropout = 0.1;
    cfg.weight_tying = true;
    cfg.cosine_lr = true;
    cfg.warmup_steps = 3;
    cfg.grad_clip = 1.0;
    for threads in [1, 2] {
        let (a, b) = f.both(&cfg, threads);
        assert!(a == b, "stride 5, threads {threads}");
    }
    cfg.window_stride = 1;
    cfg.max_tokens = 37 * 4 * 16;
    let (a, b) = f.both(&cfg, 2);
    assert!(a == b, "token budget");
}

#[test]
fn resuming_from_a_checkpoint_gives_the_same_model_both_ways() {
    let f = Fixture::new("resume");
    let run = |from_file: bool, tag: &str| -> (Vec<u8>, Vec<u8>) {
        let ck = f.dir.s(&format!("{tag}.fckp"));
        for (epochs, resume) in [(2, false), (4, true)] {
            let mut cfg = f.cfg(epochs);
            cfg.checkpoint_path = ck.clone();
            cfg.resume = resume;
            let mut rng = Rng::new(5);
            let m = if from_file {
                let mut file = f.open("t.tok.gguf");
                GenerativeSLM::train_transformer_tokens(
                    &mut file,
                    &f.tok,
                    &cfg,
                    2,
                    &mut rng,
                    |_, _| {},
                )
            } else {
                GenerativeSLM::train_transformer_config_threaded(
                    &corpus(),
                    &cfg,
                    2,
                    &mut rng,
                    |_, _| {},
                )
            }
            .unwrap();
            if epochs == 4 {
                m.save(&f.dir.s(&format!("{tag}.gguf"))).unwrap();
            }
        }
        (
            std::fs::read(f.dir.s(&format!("{tag}.gguf"))).unwrap(),
            std::fs::read(&ck).unwrap(),
        )
    };
    let (model_mem, ck_mem) = run(false, "mem");
    let (model_file, ck_file) = run(true, "file");
    assert!(model_mem == model_file, "resumed models differ");
    assert!(ck_mem == ck_file, "final checkpoints differ");
}
