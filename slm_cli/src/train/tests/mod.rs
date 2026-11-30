use super::*;
use crate::test_util::{args, err, micro_model, Tmp, MICRO};

fn train(raw: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    cmd_train(&args("train", raw))
}

mod part_a;
mod part_b;
mod part_c;
