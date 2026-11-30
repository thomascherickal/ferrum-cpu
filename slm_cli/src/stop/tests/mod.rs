use super::*;
use crate::args::{spec_for, Args};
use std::sync::atomic::Ordering;

fn args(extra: &[&str]) -> Args {
    let raw: Vec<String> = extra.iter().map(|s| s.to_string()).collect();
    Args::parse(&raw, spec_for("train").unwrap()).unwrap()
}

mod part_a;
