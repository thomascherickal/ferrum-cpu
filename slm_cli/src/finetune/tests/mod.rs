use super::*;
use crate::test_fixtures::{letter_vocab, tiny_llama_gguf};
use crate::test_util::{args, err, Tmp};

fn finetune(raw: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    cmd_finetune_gguf(&args("finetune-gguf", raw))
}

mod part_a;
mod part_b;
