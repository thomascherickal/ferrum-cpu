//! The arguments app.js sends, deserialized into the command types.

use super::{app, call};
use serde_json::Value;

/// The arguments app.js really sends (captured by ui/tests/app_flows.test.js) must
/// deserialize into the Rust parameter types; a renamed or mistyped required
/// field fails here rather than in a window.
#[test]
fn arguments_captured_from_app_js_deserialize_into_the_command_types() {
    use crate::commands::{
        CleanOpts, ExportParams, FinetuneParams, GenParams, GgufRunParams, TrainParams,
    };
    use crate::data::prepare::PrepareParams;
    use crate::data::tokenize::TokenizeParams;
    use crate::evaluate::EvalParams;
    use crate::serving::runtime_export::{RuntimeParams, Target};
    let fixture: Value =
        serde_json::from_str(include_str!("../../ui/tests/command_params.fixture.json")).unwrap();
    macro_rules! parses {
        ($key:literal, $ty:ty) => {
            serde_json::from_value::<$ty>(fixture[$key].clone()).unwrap()
        };
    }
    let t = parses!("train_slm", TrainParams);
    assert_eq!(
        (t.context_len, t.embed_dim, t.max_tokens, t.cosine_lr),
        (16, 32, 50_000_000, true)
    );
    assert!(!t.force, "the RAM override is off unless ticked");
    assert_eq!(parses!("generate_slm", GenParams).gen_seed, Some(7));
    let e = parses!("evaluate_slm", EvalParams);
    assert_eq!(e.text.as_deref(), Some("held out"));
    assert_eq!(
        (e.quant.as_str(), e.ctx, e.lossy, e.force),
        ("f32", 0, false, false)
    );
    let g = parses!("run_gguf", GgufRunParams);
    assert_eq!((g.quant.as_str(), g.top_k, g.raw), ("int4", 40, true));
    assert_eq!(parses!("finetune_gguf", FinetuneParams).epochs, 3);
    assert_eq!(parses!("export_gguf", ExportParams).quant, "q8_0");
    let p = parses!("prepare_dataset", PrepareParams);
    assert_eq!(
        (
            p.inputs.len(),
            p.seed,
            p.min_chars,
            p.max_chars,
            p.dedup,
            p.lossy
        ),
        (2, 7, 50, 20_000, true, true)
    );
    assert_eq!(p.doc_sep, ferrum_core::DOC_SEP);
    let sv = parses!("serve_start", crate::serving::serve::ServeParams);
    assert_eq!(
        (sv.host.as_str(), sv.port, sv.max_batch, sv.max_tokens),
        ("127.0.0.1", 0, 64, 4096)
    );
    assert_eq!(sv.token.as_deref().map(str::len), Some(48));
    let k = parses!("tokenize_corpus", TokenizeParams);
    assert_eq!(
        (k.input.as_str(), k.doc_sep.as_str()),
        ("/d/corpus", ferrum_core::DOC_SEP)
    );
    let r = parses!("export_to_runtime", RuntimeParams);
    assert_eq!(
        (r.target, r.name.as_str()),
        (Target::Ollama, "ferrum-model")
    );
    assert!(r.modelfile_out.is_empty() && r.repo.is_empty());
    assert_eq!(
        parses!("preview_runtime_export", RuntimeParams).target,
        Target::Ollama
    );
    assert!(
        serde_json::from_value::<CleanOpts>(fixture["clean_text"]["opts"].clone())
            .unwrap()
            .lowercase
    );

    // clean_text runs end to end with exactly those arguments.
    let (_app, w) = app();
    let r = call(&w, "clean_text", fixture["clean_text"].clone()).unwrap();
    assert_eq!(r["cleaned"].as_str().unwrap().trim_end(), "hello  there"); // lowercased; inner spaces are kept
}
