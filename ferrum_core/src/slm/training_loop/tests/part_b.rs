use super::*;

#[test]
fn a_checkpoint_without_recorded_settings_resumes_unchanged() {
    let ckpt = short_run("settings_old", None);
    let strip = |b: &[u8]| {
        crate::ckpt::rewrite(
            b,
            |m| {
                for k in ["batch_size", "window_stride", "lr_settings"] {
                    assert!(m.remove(&format!("ferrum.ckpt.{k}")).is_some());
                }
            },
            None,
        )
    };
    let old = strip(&std::fs::read(&ckpt).unwrap());
    let (net, _) = TransformerNet::load_checkpoint(&old).unwrap();
    assert!(net.run_settings.is_none());
    std::fs::write(&ckpt, &old).unwrap();
    // Any batch/stride resumes (nothing to compare), and the run records them again.
    resume_edited(&ckpt, |c| c.batch_size += 1).unwrap();
    let (net, _) = TransformerNet::load_checkpoint(&std::fs::read(&ckpt).unwrap()).unwrap();
    assert!(net.run_settings.is_some());
}

#[test]
fn resume_refuses_a_different_corpus() {
    let ckpt = short_run("corpus_refuse", Some("sha256:aaaa"));
    assert_eq!(saved_id(&ckpt).as_deref(), Some("sha256:aaaa"));
    let before = std::fs::read(&ckpt).unwrap();
    let err = resume_with(&ckpt, Some("sha256:bbbb"))
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("corpus") && err.contains("sha256:aaaa") && err.contains("sha256:bbbb"),
        "{err}"
    );
    assert_eq!(
        std::fs::read(&ckpt).unwrap(),
        before,
        "a refusal writes nothing"
    );
    // The same corpus resumes.
    resume_with(&ckpt, Some("sha256:aaaa")).unwrap();
}

#[test]
fn resume_refuses_different_vocab_or_context() {
    let ckpt = short_run("vocab_ctx_refuse", None);
    let mut cfg = resume_cfg(&ckpt);
    cfg.resume = true;
    let mut rng = Rng::new(1);
    let err = super::super::prepare_net(&cfg, 999, &mut rng)
        .err()
        .expect("err")
        .to_string();
    assert!(err.contains("checkpoint has vocab"), "{err}");

    let mut cfg = resume_cfg(&ckpt);
    cfg.resume = true;
    cfg.context_len += 2;
    let err = super::super::prepare_net(&cfg, 290, &mut rng)
        .err()
        .expect("err")
        .to_string();
    assert!(err.contains("context"), "{err}");

    // Also test prepare_net on fresh net with invalid config (dim mismatch in TransformerNet::new):
    let bad_cfg = TransformerConfig {
        context_len: 0,
        ..TransformerConfig::default()
    };
    assert!(super::super::prepare_net(&bad_cfg, 10, &mut rng).is_err());
}

#[test]
fn resume_without_corpus_id_on_either_side_proceeds() {
    // Checkpoint has one, the resuming run gives none: proceeds and keeps the id.
    let ckpt = short_run("corpus_ck_only", Some("sha256:aaaa"));
    resume_with(&ckpt, None).unwrap();
    assert_eq!(saved_id(&ckpt).as_deref(), Some("sha256:aaaa"));
    // Checkpoint has none, the resuming run gives one: proceeds and records it.
    let ckpt = short_run("corpus_run_only", None);
    assert_eq!(saved_id(&ckpt), None);
    resume_with(&ckpt, Some("sha256:bbbb")).unwrap();
    assert_eq!(saved_id(&ckpt).as_deref(), Some("sha256:bbbb"));
    // Neither has one.
    let ckpt = short_run("corpus_none", None);
    resume_with(&ckpt, None).unwrap();
    assert_eq!(saved_id(&ckpt), None);
}
