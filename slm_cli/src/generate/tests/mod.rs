use super::*;
use crate::test_util::{args, err, micro_model, Tmp};

fn text(slm: &GenerativeSLM, raw: &[&str]) -> String {
    generate_text(slm, "ab", &args("generate", raw)).unwrap()
}

mod part_a;
mod part_b;
