use super::*;

#[test]
fn run_gguf_wraps_chat_templates_unless_raw_and_applies_a_resume_checkpoint() {
    let d = tmp("chat");
    let mut vocab = letter_vocab();
    vocab[28] = "<|im_start|>".into();
    vocab[29] = "<|im_end|>".into();
    let extra = [
        (
            "tokenizer.chat_template",
            MetaValue::String("{{ '<|im_start|>' }}".into()),
        ),
        ("llama.context_length", MetaValue::U32(64)),
        ("tokenizer.ggml.bos_token_id", MetaValue::U32(30)),
        ("tokenizer.ggml.add_bos_token", MetaValue::Bool(true)),
    ];
    let model = llama_file(&d, "chatml.gguf", tiny_llama_gguf(Some(&vocab), &extra));
    let (ok, out) = tt(&["run-gguf", s(&model), "abc", "--max", "4", "--temp", "0"]);
    assert!(ok, "{out}");
    assert!(out.contains("chat format = ChatMl"), "{out}");
    let (ok, out) = tt(&[
        "run-gguf",
        s(&model),
        "abc",
        "--raw",
        "--max",
        "4",
        "--temp",
        "0",
    ]);
    assert!(ok && !out.contains("chat format"), "{out}");
    // A fine-tune checkpoint forces f32 and says --quant is ignored (unless it is f32/int4).
    let corpus = d.join("c.txt");
    std::fs::write(&corpus, "abc abc abc abc abc abc abc abc").unwrap();
    let ck = d.join("o.flck");
    let (ok, out) = tt(&[
        "finetune-gguf",
        s(&model),
        s(&corpus),
        s(&ck),
        "--epochs",
        "1",
        "--batch",
        "2",
        "--seq",
        "8",
        "--threads",
        "1",
        "--sample",
        "--max",
        "3",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("── sample ──"), "{out}");
    let (ok, out) = tt(&[
        "run-gguf",
        s(&model),
        "abc",
        "--raw",
        "--max",
        "2",
        "--resume",
        s(&ck),
        "--quant",
        "int8",
    ]);
    assert!(ok, "{out}");
    assert!(
        out.contains("ignoring --quant int8") && out.contains("applied fine-tuned"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn export_gguf_every_quant_and_unknown_quant() {
    let d = tmp("export");
    let model = llama_file(&d, "m.gguf", tiny_llama_gguf(Some(&letter_vocab()), &[]));
    for q in ["f16", "f32", "q8_0", "q4_0"] {
        let out = d.join(format!("{q}.gguf"));
        let (ok, text) = tt(&["export-gguf", s(&model), s(&out), "--quant", q]);
        assert!(ok && text.contains("tensors: "), "{q}: {text}");
        assert!(text.contains("estimated peak"), "{q}: {text}");
    }
    let (ok, text) = tt(&[
        "export-gguf",
        s(&model),
        s(&d.join("x.gguf")),
        "--quant",
        "q9",
    ]);
    assert!(!ok && text.contains("unknown --quant 'q9'"), "{text}");
    let (ok, text) = tt(&["export-gguf", s(&d.join("nope.gguf")), s(&d.join("y.gguf"))]);
    assert!(!ok && text.contains("cannot open GGUF"), "{text}");
    let _ = std::fs::remove_dir_all(&d);
}
