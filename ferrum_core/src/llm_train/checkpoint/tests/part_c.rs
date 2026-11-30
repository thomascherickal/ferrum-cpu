use super::*;

/// Nothing allocated or read is sized by the header: shape keys are
/// compared with the existing model, and tensor sizes come from the model
/// and the directory (a tensor claiming 4e9 elements in a tiny file is
/// rejected before it is read).
#[test]
fn crafted_checkpoint_sizes_do_not_drive_allocation() {
    let mut fresh = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    let mut b = ckpt::begin("ferrum-llama-checkpoint");
    for (k, v) in fresh.shape_keys() {
        ckpt::put_u32(&mut b, k, v);
    }
    ckpt::put_bool(&mut b, "qat", false);
    ckpt::put_u64(&mut b, "step", 0);
    ckpt::put_u64(&mut b, "rng", 1);
    for suffix in ["data", "m", "v"] {
        b.tensor(&format!("p0.{suffix}"), &[4_000_000_000], 0, vec![0u8; 16]);
    }
    assert!(fresh.load_checkpoint_into(&b.into_bytes()).is_err());
    assert_eq!(fresh.step_count(), 0);
}

/// The weights-only apply (no trainer, no flat vectors, no optimizer-state
/// copies) must give the model exactly the weights a full restore does.
#[test]
fn apply_checkpoint_weights_equals_a_full_restore_bit_for_bit() {
    for qat in [false, true] {
        let (t, rng) = trained_trainer(qat);
        let bytes = t.save_checkpoint(&rng);
        let mut via_trainer = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
        via_trainer.load_checkpoint_from_vec(bytes.clone()).unwrap();
        let mut model = tiny(6, 8, 2, 2, 16, 2);
        let fresh = bits_of(&model);
        apply_checkpoint_weights(&mut model, bytes).unwrap();
        assert_eq!(bits_of(&model), bits_of(&via_trainer.model));
        assert_eq!(bits_of(&model), bits_of(&t.model));
        assert_ne!(bits_of(&model), fresh, "training moved the weights");
    }
}

/// Regression (deferred minor): `--resume` built a LlamaTrainer (4x the
/// model) just to copy weights. The weights-only path must reject what the
/// trainer rejects and leave the model untouched on every failure.
#[test]
fn apply_checkpoint_weights_rejects_bad_input_and_leaves_the_model_untouched() {
    use crate::gguf::MetaValue;
    let (t, rng) = trained_trainer(false);
    let bytes = t.save_checkpoint(&rng);
    let mut model = tiny(6, 8, 2, 2, 16, 2);
    let before = bits_of(&model);
    let mut fails = |b: Vec<u8>, want: &str| {
        let e = apply_checkpoint_weights(&mut model, b)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains(want), "{want}: {e}");
        assert_eq!(bits_of(&model), before, "model modified on failure");
    };
    fails(Vec::new(), "");
    fails(b"XXXXjunk".to_vec(), "");
    fails(bytes[..bytes.len() / 2].to_vec(), "");
    let key = |k: &str| format!("ferrum.ckpt.{k}");
    for k in ["vocab", "ffn", "step", "rng", "qat"] {
        let kk = key(k);
        let b = crate::ckpt::rewrite(&bytes, |m| drop(m.remove(&kk)), None);
        fails(b, &kk);
    }
    let b = crate::ckpt::rewrite(
        &bytes,
        |m| {
            m.insert(key("model_dim"), MetaValue::U32(99));
        },
        None,
    );
    fails(b, "does not match this model");
    // Even a missing *last* weight tensor changes nothing: all are checked first.
    let last = param_data_ref(&tiny(6, 8, 2, 2, 16, 2)).len() - 1;
    let b = crate::ckpt::rewrite(&bytes, |_| {}, Some(&format!("p{last}.data")));
    fails(b, &format!("missing tensor 'p{last}.data'"));
    // A checkpoint from another architecture family.
    let mut r = Rng::new(1);
    let net = crate::train_transformer::TransformerNet::new(6, 4, 8, 2, 16, 1, &mut r).unwrap();
    fails(net.save_checkpoint(&r), "not a ferrum-llama-checkpoint");
}

#[test]
fn checkpoint_rejects_corrupt_and_mismatched() {
    let mut tr = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    assert!(tr.load_checkpoint_into(b"").is_err());
    assert!(tr.load_checkpoint_into(b"XXXXjunk").is_err());
    // Shape mismatch: checkpoint from a different model.
    let other = LlamaTrainer::new(tiny(7, 8, 2, 2, 16, 1)).unwrap();
    let bytes = other.save_checkpoint(&Rng::new(1));
    assert!(tr.load_checkpoint_into(&bytes).is_err());
}
