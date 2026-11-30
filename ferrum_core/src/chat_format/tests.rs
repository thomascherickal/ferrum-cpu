use super::*;

fn flat(segs: &[Segment]) -> String {
    segs.iter()
        .map(|s| match s {
            Segment::Text(t) => t.as_str(),
            Segment::Special(p) => p,
        })
        .collect()
}

#[test]
fn detect_fingerprints_template_string() {
    let t = |s: &str| detect(Some(s), None, |_| false);
    assert_eq!(t("{% if %}<|im_start|>…"), Some(ChatFormat::ChatMl));
    assert_eq!(t("…<|start_header_id|>…"), Some(ChatFormat::Llama3));
    assert_eq!(t("…[INST]…"), Some(ChatFormat::Llama2Inst));
    assert_eq!(t("…<|user|>…"), Some(ChatFormat::Zephyr));
    assert_eq!(t("unrecognized"), None);
}

#[test]
fn detect_falls_back_by_arch_only_with_vocab_evidence() {
    assert_eq!(
        detect(None, Some("qwen2"), |p| p == "<|im_start|>"),
        Some(ChatFormat::ChatMl)
    );
    assert_eq!(
        detect(None, Some("qwen3"), |p| p == "<|im_start|>"),
        Some(ChatFormat::ChatMl)
    );
    assert_eq!(detect(None, Some("qwen2"), |_| false), None); // base model: never wrap
    assert_eq!(detect(None, Some("qwen3"), |_| false), None);
    assert_eq!(
        detect(None, Some("llama"), |p| p == "<|start_header_id|>"),
        Some(ChatFormat::Llama3)
    );
    assert_eq!(detect(None, Some("llama"), |_| false), None);
    assert_eq!(detect(None, None, |_| true), None);
}

#[test]
fn render_golden_strings() {
    assert_eq!(
        flat(&render(ChatFormat::ChatMl, "hi")),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        flat(&render(ChatFormat::Llama3, "hi")),
        "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    assert_eq!(
        flat(&render(ChatFormat::Llama2Inst, "hi")),
        "[INST] hi [/INST]"
    );
    assert_eq!(
        flat(&render(ChatFormat::Zephyr, "hi")),
        "<|user|>\nhi</s>\n<|assistant|>\n"
    );
}

#[test]
fn stop_tokens_per_format() {
    assert_eq!(stop_token(ChatFormat::ChatMl), "<|im_end|>");
    assert_eq!(stop_token(ChatFormat::Llama3), "<|eot_id|>");
    assert_eq!(stop_token(ChatFormat::Llama2Inst), "</s>");
    assert_eq!(stop_token(ChatFormat::Zephyr), "</s>");
}
