//! The argument table: every command and its arguments, for the bad-argument sweep.

use serde_json::{json, Value};

/// A command and its arguments in call order, each with a valid value. Every command with
/// arguments is listed (a test checks the list against the registry), so each argument's
/// "cannot be decoded" arm runs.
pub(super) fn arg_table() -> Vec<(&'static str, Vec<(&'static str, Value)>)> {
    let p = |name: &'static str| (name, vec![("params", json!({}))]);
    vec![
        (
            "download_text",
            vec![("url", json!("http://x")), ("maxBytes", json!(1))],
        ),
        ("clean_text", vec![("raw", json!("x")), ("opts", json!({}))]),
        (
            "save_corpus",
            vec![("text", json!("x")), ("path", json!("p"))],
        ),
        (
            "read_text_file",
            vec![("path", json!("p")), ("maxBytes", json!(1))],
        ),
        p("train_slm"),
        p("generate_slm"),
        p("evaluate_slm"),
        p("prepare_dataset"),
        p("preview_runtime_export"),
        p("export_to_runtime"),
        p("tokenize_corpus"),
        p("serve_start"),
        ("model_info", vec![("path", json!("p"))]),
        ("gguf_info", vec![("path", json!("p"))]),
        p("run_gguf"),
        p("finetune_gguf"),
        p("export_gguf"),
        ("cancel_job", vec![("kind", json!("train"))]),
        (
            "estimate_job",
            vec![("kind", json!("train")), ("params", json!({}))],
        ),
        p("preflight_train"),
        (
            "download_dataset",
            vec![("id", json!("x")), ("destDir", json!("d"))],
        ),
        (
            "download_hf_file",
            vec![
                ("repo", json!("o/n")),
                ("file", json!("f")),
                ("revision", json!("main")),
                ("destDir", json!("d")),
                ("hfToken", json!("t")),
            ],
        ),
        (
            "download_kaggle_file",
            vec![
                ("ownerSlug", json!("o/n")),
                ("file", json!("f")),
                ("destDir", json!("d")),
            ],
        ),
    ]
}

/// Commands that take nothing from the webview.
pub(super) const NO_ARGS: [&str; 6] = [
    "serve_stop",
    "serve_status",
    "system_stats",
    "hardware_info",
    "capability_report",
    "list_datasets",
];
