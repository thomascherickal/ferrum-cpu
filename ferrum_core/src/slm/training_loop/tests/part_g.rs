//! Unit tests of the named loop steps in `plan.rs` and `step.rs`.
use super::*;
use crate::stop::StopCondition;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn net_for(cfg: &TransformerConfig) -> (TransformerNet, Vec<u32>) {
    let tc = crate::slm::corpus::tokenize_for_lm_cfg(RESUME_CORPUS, cfg).unwrap();
    let net = super::super::prepare_net(cfg, tc.vocab_size, &mut Rng::new(1)).unwrap();
    (net, tc.tokens)
}

#[test]
fn plan_counts_steps_by_epochs_or_by_token_budget() {
    let cfg = resume_cfg("");
    let (mut net, tokens) = net_for(&cfg);
    let p = super::super::plan::plan(&mut net, &tokens.as_slice(), &cfg, 1).unwrap();
    assert!(!p.budgeted);
    assert_eq!(p.batch, cfg.batch_size.max(1));
    assert_eq!(p.step_tokens, p.batch * net.context_len());
    assert_eq!(p.total_steps, cfg.epochs as u64 * p.steps_per_epoch);
    assert!(
        net.lr_schedule().is_none(),
        "no cosine schedule unless asked"
    );

    let cfg = TransformerConfig {
        max_tokens: 3 * p.step_tokens as u64 - 1,
        cosine_lr: true,
        ..cfg
    };
    let p = super::super::plan::plan(&mut net, &tokens.as_slice(), &cfg, 1).unwrap();
    assert!(p.budgeted);
    assert_eq!(p.total_steps, 3, "a partial step's tokens round up");
    assert!(net.lr_schedule().is_some());
}

#[test]
fn step_ctx_opens_without_a_log_and_halts_on_a_stop_request() {
    let flag = Arc::new(AtomicBool::new(false));
    let cfg = TransformerConfig {
        stop: StopCondition::none().with_cancel(flag.clone()),
        ..resume_cfg("")
    };
    let (mut net, _) = net_for(&cfg);
    let mut ctx = super::super::StepCtx::open(&mut net, &cfg, 5, 32, |_, _| {
        unreachable!("no metrics_csv, no log opened")
    })
    .unwrap();
    assert!(ctx.csv.is_none() && !ctx.halted);
    assert_eq!((ctx.start_step, ctx.total_steps, ctx.epoch), (0, 5, 0));
    assert_eq!(ctx.tokens_per_step, 32.0);
    let rng = Rng::new(2);
    assert!(ctx.on_step(&net, &rng).unwrap(), "no stop requested");
    flag.store(true, Ordering::SeqCst);
    assert!(!ctx.on_step(&net, &rng).unwrap());
    assert!(ctx.halted);
    assert_eq!(cfg.stop.stopped().map(|s| s.1), Some(0));
}
