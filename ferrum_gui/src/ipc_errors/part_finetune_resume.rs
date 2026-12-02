//! Fine-tune refusals, step: a good run, its resume, and checkpoints that cannot be resumed from.

use super::fixtures::ft_params;
use crate::ipc_tests::call;
use serde_json::{json, Value};
use tauri::test::MockRuntime;
use tauri::WebviewWindow;

pub(super) fn resumes_from_its_own_checkpoint(
    w: &WebviewWindow<MockRuntime>,
    dir: &std::path::Path,
    write: &dyn Fn(&str, &[u8]),
    fails: &dyn Fn(Value, &str),
) {
    // A good run, then a resume with a warmup schedule and the automatic thread count.
    let first = call(
        w,
        "finetune_gguf",
        ft_params(dir, "base.gguf", "corpus.txt", "a.flck"),
    )
    .unwrap();
    assert_eq!(first["stopped"], false);
    let mut again = ft_params(dir, "base.gguf", "corpus.txt", "b.flck");
    again["params"]["resume"] = json!(dir.join("a.flck"));
    again["params"]["warmup"] = json!(2);
    again["params"]["threads"] = json!(0);
    let second = call(w, "finetune_gguf", again).unwrap();
    assert!(
        second["steps"].as_u64() > first["steps"].as_u64(),
        "{first} {second}"
    );
    // A checkpoint that is not one cannot be resumed from; an unreadable one says so.
    let mut bad = ft_params(dir, "base.gguf", "corpus.txt", "c.flck");
    bad["params"]["resume"] = json!(dir.join("junk.gguf"));
    fails(bad, "cannot resume from");
    #[cfg(unix)]
    {
        let locked = dir.join("locked.flck");
        write("locked.flck", b"x");
        if let Some(_restore) = crate::test_support::restrict(&locked, 0o000, 0o600) {
            let mut p = ft_params(dir, "base.gguf", "corpus.txt", "d.flck");
            p["params"]["resume"] = json!(locked);
            fails(p, "cannot read checkpoint");
        }
    }
}
