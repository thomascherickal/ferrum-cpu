//! Unit-test copy of the verbose-tracing walk in `tests/tests/test_verbose_logging.rs`.
//! `ferrum_core` is compiled once for its own tests and once as a dependency of the other
//! crates' tests; the diagnostic branches (behind the process-global switch) must be reached
//! by the build that sees the whole function, so they are walked here too. The trace is
//! captured through the log sink and asserted on.
use crate::activation::Activation;
use crate::layer::{
    ActivationLayer, Embedding, Flatten, Layer, LayerNorm, Linear, TransformerBlock,
};
use crate::model::Sequential;
use crate::optim::{Adam, Sgd};
use crate::quant::{QKind, QWeight};
use crate::slm::ValidationConfig;
use crate::{
    clear_log_sink, mse, set_log_sink, set_verbose, softmax_cross_entropy, GenerativeSLM, Rng,
    Tensor, TransformerConfig,
};
use std::sync::{Arc, Mutex};

fn block(c: usize, h: usize, heads: usize, ctx: usize) -> TransformerBlock {
    TransformerBlock::new(
        ctx,
        heads,
        c,
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![0.1; c * c],
        vec![0.0; c],
        vec![1.0; c],
        vec![0.0; c],
        vec![0.1; c * h],
        vec![0.0; h],
        vec![0.1; h * c],
        vec![0.0; c],
    )
    .unwrap()
}

#[test]
fn verbose_tracing_covers_every_layer_loss_and_optimizer() {
    let _guard = crate::verbose::TEST_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let lines: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = Arc::clone(&lines);
    set_log_sink(move |l| sink.lock().unwrap().push(l.to_string()));
    set_verbose(true);
    assert!(crate::is_verbose());
    let count = |needle: &str| {
        lines
            .lock()
            .unwrap()
            .iter()
            .filter(|l| l.contains(needle))
            .count()
    };

    trace_layers(&count);
    trace_losses_optimizers_and_ops(&count);
    let cfg = trace_end_to_end(&count);
    trace_char_generation(&count, &cfg);
}

mod support;
use support::*;

/// The walk above relies on its `block` fixture; these pin what the fixture builds.
#[cfg(test)]
mod tests;
