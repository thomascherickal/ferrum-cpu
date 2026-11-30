use super::*;

#[test]
fn validation_holds_out_the_token_tail_and_trains_on_the_head() {
    let f = Fixture::new("val");
    let n = f.ids.len();
    let val = ValidationConfig {
        val_fraction: 0.2,
        patience: 0,
    };
    let held = (n as f32 * 0.2).round() as usize;
    // One epoch: the best (only) model is the one trained on the head alone.
    f.write_tokens("head.tok.gguf", &f.ids[..n - held]);
    let cfg = f.cfg(1);
    let mut seen = Vec::new();
    let mut file = f.open("t.tok.gguf");
    let validated = GenerativeSLM::train_transformer_tokens_validated(
        &mut file,
        &f.tok,
        &cfg,
        1,
        &val,
        &mut Rng::new(3),
        |p| seen.push((p.epoch, p.is_best, p.val.perplexity)),
    )
    .unwrap();
    let mut head = f.open("head.tok.gguf");
    let plain = GenerativeSLM::train_transformer_tokens(
        &mut head,
        &f.tok,
        &cfg,
        1,
        &mut Rng::new(3),
        |_, _| {},
    )
    .unwrap();
    validated.save(&f.dir.s("v.gguf")).unwrap();
    plain.save(&f.dir.s("p.gguf")).unwrap();
    assert!(std::fs::read(f.dir.s("v.gguf")).unwrap() == std::fs::read(f.dir.s("p.gguf")).unwrap());
    assert_eq!(seen.len(), 1);
    assert!(
        seen[0].1 && seen[0].2.is_finite() && seen[0].2 > 1.0,
        "{seen:?}"
    );

    // Several epochs: epochs are reported in order, the first is the best so far, and the
    // perplexity equals evaluating the held-out ids directly.
    let mut seen = Vec::new();
    let mut file = f.open("t.tok.gguf");
    let best = GenerativeSLM::train_transformer_tokens_validated(
        &mut file,
        &f.tok,
        &f.cfg(4),
        2,
        &val,
        &mut Rng::new(3),
        |p| seen.push((p.epoch, p.is_best, p.val.cross_entropy)),
    )
    .unwrap();
    assert_eq!(seen.iter().map(|s| s.0).collect::<Vec<_>>(), [1, 2, 3, 4]);
    assert!(seen[0].1);
    let lowest = seen.iter().map(|s| s.2).fold(f32::INFINITY, f32::min);
    let tail: Vec<usize> = f.ids[n - held..].iter().map(|&i| i as usize).collect();
    assert_eq!(best.evaluate_ids(&tail).unwrap().cross_entropy, lowest);
}
