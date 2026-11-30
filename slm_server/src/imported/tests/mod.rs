use super::*;
use crate::test_util::{imported, llama};
use ferrum_core::MetaValue;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn req(prompt: &str, max: usize, stop: &[&str]) -> GenRequest {
    GenRequest {
        prompt: prompt.into(),
        max_tokens: Some(max),
        stop: stop.iter().map(|s| s.to_string()).collect(),
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        repetition_penalty: None,
        chat: false,
        cancel: None,
    }
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
