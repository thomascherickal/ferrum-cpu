use super::*;
use crate::test_util::{llama, model, TempFile};
use ferrum_core::{GgufBuilder, MetaValue};

fn kind(f: &ModelFile) -> &'static str {
    match f {
        ModelFile::Ferrum(_) => "ferrum",
        ModelFile::Imported { .. } => "imported",
    }
}

mod part_a;
