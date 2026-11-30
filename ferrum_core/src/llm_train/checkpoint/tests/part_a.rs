use super::*;

#[test]
fn checkpoint_resume_matches_uninterrupted() {
    let base = tiny(6, 8, 2, 2, 16, 2);
    let tokens: Vec<usize> = (0..100).map(|i| (i * 7) % 6).collect();

    // Uninterrupted: 6 epochs.
    let mut a = LlamaTrainer::new(base_clone(&base)).unwrap();
    a.set_lr(0.02);
    let mut ra = Rng::new(123);
    for _ in 0..6 {
        a.finetune_epoch(&tokens, 6, 16, &mut ra).unwrap();
    }

    // Interrupted: 3 epochs, checkpoint, reload into a fresh base, 3 more.
    let mut b = LlamaTrainer::new(base_clone(&base)).unwrap();
    b.set_lr(0.02);
    let mut rb = Rng::new(123);
    for _ in 0..3 {
        b.finetune_epoch(&tokens, 6, 16, &mut rb).unwrap();
    }
    let bytes = b.save_checkpoint(&rb);
    let mut c = LlamaTrainer::new(base_clone(&base)).unwrap();
    c.set_lr(0.02);
    let mut rc = c.load_checkpoint_into(&bytes).unwrap();
    for _ in 0..3 {
        c.finetune_epoch(&tokens, 6, 16, &mut rc).unwrap();
    }

    assert_eq!(a.step_count(), c.step_count());
    for (x, y) in a.model_flat().iter().zip(&c.model_flat()) {
        assert!((x - y).abs() < 1e-5, "resumed run diverged: {x} vs {y}");
    }
}

#[test]
fn checkpoint_is_gguf_and_roundtrips_every_field_bit_exactly() {
    for qat in [false, true] {
        let (t, rng) = trained_trainer(qat);
        let bytes = t.save_checkpoint(&rng);
        assert_eq!(&bytes[..4], b"GGUF");
        let g = crate::gguf::Gguf::parse(bytes.clone()).unwrap();
        assert_eq!(g.architecture(), Some("ferrum-llama-checkpoint"));
        let mut u = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
        let rng2 = u.load_checkpoint_into(&bytes).unwrap();
        assert_eq!(rng2.state(), rng.state());
        assert_eq!(u.qat_enabled(), qat);
        assert_eq!(u.step_count(), t.step_count());
        assert!(u.step_count() > 0);
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(u.model_flat()), bits(t.model_flat()));
        assert_eq!(bits(u.m.to_flat()), bits(t.m.to_flat()));
        assert_eq!(bits(u.v.to_flat()), bits(t.v.to_flat()));
        assert!(t.m.to_flat().iter().any(|&x| x != 0.0), "moments exercised");
        assert_eq!(u.save_checkpoint(&rng2), bytes);
        // The owning variant (no copy of the file) restores the same state.
        let mut w = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 2)).unwrap();
        let rng3 = w.load_checkpoint_from_vec(bytes.clone()).unwrap();
        assert_eq!(w.save_checkpoint(&rng3), bytes);
        assert!(w.load_checkpoint_from_vec(Vec::new()).is_err());
    }
}

#[test]
fn old_checkpoint_magic_is_a_clear_error() {
    let mut tr = LlamaTrainer::new(tiny(6, 8, 2, 2, 16, 1)).unwrap();
    let err = tr
        .load_checkpoint_into(b"FLCK\x01\x00\x00\x00")
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("pre-GGUF checkpoint (FLCK)"), "{err}");
    assert!(err.contains("retrain or start a new checkpoint"), "{err}");
}
