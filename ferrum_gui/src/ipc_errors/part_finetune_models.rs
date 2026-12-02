//! Fine-tune refusals, step: model files that cannot be opened, tokenized, loaded or trained.

use super::fixtures::ft_params;
use crate::test_support::Tiny;
use serde_json::Value;

pub(super) fn refuses_bad_models(
    dir: &std::path::Path,
    write: &dyn Fn(&str, &[u8]),
    fails: &dyn Fn(Value, &str),
) {
    write("junk.gguf", b"not a gguf");
    fails(
        ft_params(dir, "junk.gguf", "corpus.txt", "out.flck"),
        "cannot open",
    );
    write("bare.gguf", &{
        let mut b = ferrum_core::GgufBuilder::new();
        b.meta(
            "general.architecture",
            ferrum_core::MetaValue::String("llama".into()),
        );
        b.into_bytes()
    });
    fails(
        ft_params(dir, "bare.gguf", "corpus.txt", "out.flck"),
        "no tokenizer",
    );
    write(
        "empty.gguf",
        &Tiny {
            with_tensors: false,
            ..Tiny::default()
        }
        .build(),
    );
    fails(
        ft_params(dir, "empty.gguf", "corpus.txt", "out.flck"),
        "cannot load model",
    );
    write(
        "wide.gguf",
        &Tiny {
            vocab: 4,
            tok_count: Some(10),
            ..Tiny::default()
        }
        .build(),
    );
    fails(
        ft_params(dir, "wide.gguf", "corpus.txt", "out.flck"),
        "fine-tuning failed",
    );
}
