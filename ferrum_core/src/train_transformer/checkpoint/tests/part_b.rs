use super::*;

#[test]
fn checkpoint_roundtrips_run_settings() {
    use super::super::RunSettings;
    let (mut net, rng) = trained_net(false, false);
    let (plain, _) = TransformerNet::load_checkpoint(&net.save_checkpoint(&rng)).unwrap();
    assert_eq!(plain.run_settings, None);
    let s = RunSettings {
        batch: 4,
        stride: 16,
        lr: 0.003,
        cosine: true,
        warmup: 20,
        clip: 1.0,
        weight_decay: 0.01,
        dropout: 0.1,
    };
    net.run_settings = Some(s);
    let (back, _) = TransformerNet::load_checkpoint(&net.save_checkpoint(&rng)).unwrap();
    assert_eq!(back.run_settings, Some(s));
    // A key of the wrong shape is an error, not a silent skip.
    let bad = crate::ckpt::rewrite(
        &net.save_checkpoint(&rng),
        |m| {
            m.insert(
                "ferrum.ckpt.batch_size".into(),
                MetaValue::Nums(NumArray::U64(vec![1, 2])),
            );
        },
        None,
    );
    let err = TransformerNet::load_checkpoint(&bad)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("batch_size"), "{err}");
}

#[test]
fn run_settings_compare_words_and_orders_the_findings() {
    use super::super::RunSettings;
    let s = RunSettings {
        batch: 4,
        stride: 16,
        lr: 0.01,
        cosine: false,
        warmup: 0,
        clip: 0.0,
        weight_decay: 0.0,
        dropout: 0.0,
    };
    assert_eq!(s.compare(&s).unwrap(), None);
    let err = |n: RunSettings| s.compare(&n).unwrap_err().to_string();
    let e = err(RunSettings { batch: 8, ..s });
    assert!(e.contains("--batch is 8") && e.contains("batch 4"), "{e}");
    let e = err(RunSettings { stride: 1, ..s });
    assert!(
        e.contains("--stride is 1") && e.contains("stride 16"),
        "{e}"
    );
    let note = s
        .compare(&RunSettings {
            lr: 0.02,
            cosine: true,
            warmup: 5,
            clip: 1.0,
            weight_decay: 0.1,
            dropout: 0.2,
            ..s
        })
        .unwrap()
        .unwrap();
    for part in [
        "lr 0.01 -> 0.02",
        "cosine false -> true",
        "warmup 0 -> 5",
        "clip 0 -> 1",
        "weight_decay 0 -> 0.1",
        "dropout 0 -> 0.2",
    ] {
        assert!(note.contains(part), "{part} in {note}");
    }
    assert!(note.starts_with("note:"), "{note}");
}
