use super::*;

/// A checkpoint with an independently trained head (older Ferrum) is refused
/// for a tied model, naming the cause.
#[test]
fn old_checkpoints_with_a_separate_head_are_refused_for_tied_models() {
    let (old, _) = trained_trainer(false);
    let old_bytes = old.save_checkpoint(&Rng::new(1));
    let mut fresh = LlamaTrainer::new(tied_tiny()).unwrap();
    for e in [
        fresh.load_checkpoint_into(&old_bytes).err().unwrap(),
        apply_checkpoint_weights(&mut tied_tiny(), old_bytes)
            .err()
            .unwrap(),
    ] {
        let e = e.to_string();
        assert!(
            e.contains("older Ferrum") && e.contains("separately trained LM head"),
            "{e}"
        );
    }
}

/// Both entry points refuse a quantized model, naming the tensor.
#[test]
fn f32_weights_are_required_to_train_or_apply_a_checkpoint() {
    use crate::quant::QKind;
    let (t, rng) = trained_trainer(false);
    let bytes = t.save_checkpoint(&rng);
    let mut block = tiny(6, 8, 2, 2, 16, 2);
    let wq = std::mem::replace(&mut block.blocks[1].attn.wq, lin(8, 8, 1));
    block.blocks[1].attn.wq = wq.quantize(QKind::Int8);
    let e = apply_checkpoint_weights(&mut block, bytes.clone())
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("block 1 attn_q is quantized"), "{e}");
    assert!(LlamaTrainer::new(block).is_err());
    let mut head = tiny(6, 8, 2, 2, 16, 2);
    let h = std::mem::replace(&mut head.lm_head, lin(8, 6, 1));
    head.lm_head = h.quantize(QKind::Int4);
    let e = apply_checkpoint_weights(&mut head, bytes)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("lm_head is quantized"), "{e}");
    assert!(LlamaTrainer::new(head).is_err());
}
