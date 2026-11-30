use super::{byte_to_unicode, pretokenize};
use crate::tokenizer::ByteBpeTokenizer;

fn pt(text: &str) -> Vec<&str> {
    let got = pretokenize(text);
    assert_eq!(got.concat(), text, "chunks must partition {text:?}");
    assert!(got.iter().all(|c| !c.is_empty()), "empty chunk in {got:?}");
    got
}

mod part_a;
mod part_b;
