use super::*;

/// D1: a bias the source model lacks is not a parameter: it has no slot data,
/// no gradient, no moments, and stays exactly zero through training, so the
/// trained model is exactly representable by the original architecture.
#[test]
fn placeholder_biases_are_not_trained_or_counted() {
    let real = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
    let mut t = LlamaTrainer::new(bias_free_tiny()).unwrap();
    // 2 layers x (3x8 + 8 + 2x16 + 8) biases + 6 for the head.
    assert_eq!(
        real.num_params() - t.num_params(),
        2 * (24 + 8 + 32 + 8) + 6
    );
    t.set_lr(0.02);
    let tokens: Vec<usize> = (0..100).map(|i| (i * 7) % 6).collect();
    let mut rng = Rng::new(3);
    let before = t.model_flat();
    t.finetune_epoch(&tokens, 6, 16, &mut rng).unwrap();
    assert_ne!(before, t.model_flat(), "weights trained");
    for b in &t.model.blocks {
        for l in [&b.attn.wq, &b.attn.wk, &b.attn.wv, &b.attn.wo, &b.ffn.gate] {
            assert!(l.bias.data.iter().all(|&x| x == 0.0), "placeholder moved");
        }
    }
    assert!(t.model.lm_head.bias.data.iter().all(|&x| x == 0.0));
}

/// A bias-free fine-tune checkpoint round-trips; one written for a model
/// that trained placeholder biases (an older Ferrum) is refused by name.
#[test]
fn checkpoints_carry_no_placeholder_biases_and_old_ones_are_refused_clearly() {
    let mut t = LlamaTrainer::new(bias_free_tiny()).unwrap();
    t.set_lr(0.02);
    let tokens: Vec<usize> = (0..100).map(|i| (i * 7) % 6).collect();
    let mut rng = Rng::new(3);
    t.finetune_epoch(&tokens, 6, 16, &mut rng).unwrap();
    let bytes = t.save_checkpoint(&rng);
    let mut u = LlamaTrainer::new(bias_free_tiny()).unwrap();
    u.load_checkpoint_into(&bytes).unwrap();
    assert_eq!(t.model_flat(), u.model_flat());
    let mut m = bias_free_tiny();
    apply_checkpoint_weights(&mut m, bytes).unwrap();

    // Older layout: every bias was a trained slot.
    let (old, _) = trained_trainer(false);
    let old_bytes = old.save_checkpoint(&Rng::new(1));
    let mut fresh = LlamaTrainer::new(bias_free_tiny()).unwrap();
    for e in [
        fresh.load_checkpoint_into(&old_bytes).err().unwrap(),
        apply_checkpoint_weights(&mut bias_free_tiny(), old_bytes)
            .err()
            .unwrap(),
    ] {
        let e = e.to_string();
        assert!(
            e.contains("older Ferrum") && e.contains("placeholder biases"),
            "{e}"
        );
    }
}

/// A tied head is one shared parameter: its slot is empty, the embedding
/// gradient includes the head's (finite difference), training keeps the head
/// equal to the embedding's transpose, and the checkpoint round-trips.
#[test]
fn tied_head_is_one_shared_parameter() {
    let untied = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
    let mut t = LlamaTrainer::new(tied_tiny()).unwrap();
    assert_eq!(untied.num_params() - t.num_params(), 6 * 8);

    let tokens = [1usize, 3, 0, 5, 2];
    t.loss_and_backward(&tokens).unwrap();
    let (i, eps) = (3 * 8 + 2, 1e-3f32);
    let g = t.grads.tok_emb[i];
    let mut loss_at = |d: f32| {
        t.model.tok_emb[i] += d;
        t.model.sync_tied_head();
        t.loss(&tokens).unwrap()
    };
    let (lp, lm) = (loss_at(eps), loss_at(-2.0 * eps));
    loss_at(eps);
    assert!(((lp - lm) / (2.0 * eps) - g).abs() < 3e-2, "fd vs {g}");

    t.set_lr(0.02);
    let toks: Vec<usize> = (0..100).map(|i| (i * 7) % 6).collect();
    let mut rng = Rng::new(3);
    t.finetune_epoch(&toks, 6, 16, &mut rng).unwrap();
    let want = crate::gguf::transpose_2d(&t.model.tok_emb, 6, 8);
    assert_eq!(t.model.lm_head.weight.data, want, "head stays tied");

    let bytes = t.save_checkpoint(&rng);
    let mut u = LlamaTrainer::new(tied_tiny()).unwrap();
    u.load_checkpoint_into(&bytes).unwrap();
    assert_eq!(t.model_flat(), u.model_flat());
    assert_eq!(t.model.lm_head.weight.data, u.model.lm_head.weight.data);
    let mut m = tied_tiny();
    apply_checkpoint_weights(&mut m, bytes).unwrap();
    assert_eq!(m.lm_head.weight.data, want);
}
