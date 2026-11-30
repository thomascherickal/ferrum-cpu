use super::*;

#[test]
fn training_reduces_loss_on_a_memorizable_sequence() {
    let model = tiny(6, 16, 4, 2, 32, 2);
    let mut tr = LlamaTrainer::new(model).unwrap();
    tr.set_lr(0.01);
    let tokens = [1usize, 2, 3, 4, 5, 0, 1, 2];
    let l0 = tr.loss(&tokens).unwrap();
    let mut last = l0;
    for _ in 0..200 {
        last = tr.train_step(&tokens).unwrap();
    }
    let lf = tr.loss(&tokens).unwrap();
    assert!(
        lf < l0 * 0.5,
        "loss did not fall enough: {l0} → {lf} (last step {last})"
    );
    assert!(lf.is_finite());
}

#[test]
fn rejects_quantized_model() {
    let mut model = tiny(6, 8, 2, 2, 16, 1);
    model.lm_head = model.lm_head.quantize(crate::quant::QKind::Int8);
    assert!(LlamaTrainer::new(model).is_err());
}

#[test]
fn lr_schedule_changes_trajectory() {
    let base = tiny(5, 16, 4, 2, 32, 1);
    let tokens: Vec<usize> = (0..100).map(|i| i % 5).collect();

    let mut fixed = LlamaTrainer::new(base_clone(&base)).unwrap();
    fixed.set_lr(0.02);
    let mut rf = Rng::new(5);
    for _ in 0..5 {
        fixed.finetune_epoch(&tokens, 8, 8, &mut rf).unwrap();
    }

    let mut sched = LlamaTrainer::new(base_clone(&base)).unwrap();
    sched.set_lr(0.02);
    let steps_per_epoch = (tokens.len() - 8 + 1).div_ceil(8) as u64;
    sched.set_lr_schedule(Some(LrSchedule::warmup_cosine(
        0.02,
        steps_per_epoch,
        steps_per_epoch * 5,
    )));
    let mut rsc = Rng::new(5);
    for _ in 0..5 {
        sched.finetune_epoch(&tokens, 8, 8, &mut rsc).unwrap();
    }
    assert_eq!(sched.step_count(), steps_per_epoch * 5);
    let differ = fixed
        .model_flat()
        .iter()
        .zip(&sched.model_flat())
        .any(|(a, b)| (a - b).abs() > 1e-6);
    assert!(differ, "schedule had no effect");
}
