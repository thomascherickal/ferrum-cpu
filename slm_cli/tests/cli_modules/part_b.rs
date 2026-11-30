use super::*;

#[test]
fn eval_and_generate_name_a_missing_model_or_empty_corpus() {
    let d = tmp("eval_err");
    let empty = d.join("empty.txt");
    std::fs::write(&empty, "  \n").unwrap();
    let (ok, out) = tt(&["eval", s(&d.join("nope.gguf")), s(&empty)]);
    assert!(!ok && out.contains("cannot load model"), "{out}");
    let (ok, out) = tt(&["generate", s(&d.join("nope.gguf")), "hi"]);
    assert!(!ok && out.contains("cannot load model"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn run_gguf_quant_choices_and_prompt_ids() {
    let d = tmp("rungguf");
    let model = llama_file(&d, "m.gguf", tiny_llama_gguf(Some(&letter_vocab()), &[]));
    // Every accepted --quant spelling loads and generates (raw text, no chat wrapping).
    for q in ["int4", "q4", "int8", "q8", "f32", "none"] {
        let (ok, out) = tt(&[
            "run-gguf",
            s(&model),
            "abc",
            "--raw",
            "--max",
            "3",
            "--temp",
            "0",
            "--quant",
            q,
        ]);
        assert!(ok && out.contains("tok/s]"), "{q}: {out}");
        assert!(out.contains(&format!("--quant {q}")), "{q}: {out}");
    }
    // An unknown one is refused before anything loads.
    let (ok, out) = tt(&["run-gguf", s(&model), "abc", "--quant", "int3"]);
    assert!(
        !ok && out.contains("--quant must be int4|int8|f32 (got 'int3')"),
        "{out}"
    );
    // Text with a tokenizer but no characters of it: the prompt encodes to nothing.
    let (ok, out) = tt(&["run-gguf", s(&model), "--raw"]);
    assert!(!ok && out.contains("empty prompt"), "{out}");
    // --ids wins over text and prints token ids back when there is no tokenizer.
    let bare = llama_file(&d, "bare.gguf", tiny_llama_gguf(None, &[]));
    let (ok, out) = tt(&[
        "run-gguf",
        s(&bare),
        "--ids",
        "1 2 3",
        "--max",
        "3",
        "--temp",
        "0",
    ]);
    assert!(ok, "{out}");
    assert!(
        out.contains("tokenizer = none in file") && out.contains("token ids: "),
        "{out}"
    );
    // No tokenizer and no ids: a clear error. A token that is not a number is named.
    let (ok, out) = tt(&["run-gguf", s(&bare), "hello"]);
    assert!(!ok && out.contains("has no tokenizer; pass --ids"), "{out}");
    let (ok, out) = tt(&["run-gguf", s(&bare), "--ids", "1 2 junk"]);
    assert!(
        !ok && out.contains("--ids: 'junk' is not a token id"),
        "{out}"
    );
    let (ok, out) = tt(&["run-gguf", s(&bare), "--ids", ""]);
    assert!(!ok && out.contains("empty prompt"), "{out}");
    // Not a GGUF at all.
    let junk = d.join("junk.gguf");
    std::fs::write(&junk, b"not gguf").unwrap();
    let (ok, out) = tt(&["run-gguf", s(&junk), "hi"]);
    assert!(!ok && out.contains("cannot open GGUF"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}
