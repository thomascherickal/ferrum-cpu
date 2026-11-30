//! Verbose tracing is a process-global switch, so the diagnostic branches of the
//! layers, losses, optimizers and ops are exercised here, in a dedicated test
//! process, in one sequential test. The trace is captured through the public log
//! sink and asserted on, so this is a behavioural check and not just coverage.

use ferrum_core::activation::Activation;

use ferrum_core::layer::{
    ActivationLayer, Embedding, Flatten, Layer, LayerNorm, Linear, TransformerBlock,
};

use ferrum_core::model::Sequential;

use ferrum_core::optim::{Adam, Sgd};

use ferrum_core::quant::{QKind, QWeight};

use ferrum_core::slm::ValidationConfig;

use ferrum_core::{
    clear_log_sink, mse, set_log_sink, set_verbose, softmax_cross_entropy, GenerativeSLM, Rng,
    Tensor, TransformerConfig,
};

use std::sync::{Arc, Mutex};

mod support;
use support::*;

mod part_a;
