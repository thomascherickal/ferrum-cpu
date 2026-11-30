use super::*;
/// 26 letters, then `Ġ` (byte-level space) and 5 filler tokens.
#[test]
fn finetune_gguf_cli_trains_resumes_and_exports() {
    let d = tmp("pipeline");
    let model = d.join("m.gguf");
    std::fs::write(&model, tiny_llama_gguf_with_tokens(&letter_vocab())).unwrap();
    let corpus = d.join("c.txt");
    std::fs::write(&corpus, "abc abc abc abc abc abc abc abc").unwrap();
    let (m, c) = (model.to_str().unwrap(), corpus.to_str().unwrap());
    let ck = d.join("o.flck");
    let ck_s = ck.to_str().unwrap();

    let o = tt(&[
        "finetune-gguf",
        m,
        c,
        ck_s,
        "--epochs",
        "2",
        "--batch",
        "2",
        "--seq",
        "8",
        "--warmup",
        "2",
        "--lr",
        "1e-2",
        "--threads",
        "2",
        "--sample",
        "--max",
        "4",
    ]);
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(
        out.contains("epoch   2/2") && out.contains("Saved fine-tune checkpoint"),
        "{out}"
    );
    assert!(out.contains("── sample ──"), "{out}");
    assert!(ck.exists());

    // Continue from the checkpoint (resume path, no warmup).
    let ck2 = d.join("o2.flck");
    let o = tt(&[
        "finetune-gguf",
        m,
        c,
        ck2.to_str().unwrap(),
        "--epochs",
        "1",
        "--batch",
        "2",
        "--seq",
        "8",
        "--resume",
        ck_s,
        "--threads",
        "1",
        "--qat",
    ]);
    let out = text(&o);
    assert!(o.status.success(), "{out}");
    assert!(
        out.contains("resumed from") && out.contains("QAT int8"),
        "{out}"
    );

    // Apply it for generation and for export.
    let o = tt(&[
        "run-gguf", m, "abc", "--raw", "--max", "4", "--temp", "0", "--resume", ck_s,
    ]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(
        text(&o).contains("applied fine-tuned checkpoint"),
        "{}",
        text(&o)
    );
    let out_gguf = d.join("ft.gguf");
    let o = tt(&[
        "export-gguf",
        m,
        out_gguf.to_str().unwrap(),
        "--resume",
        ck_s,
        "--quant",
        "f32",
    ]);
    assert!(o.status.success(), "{}", text(&o));
    assert!(
        text(&o).contains("Applying fine-tune checkpoint"),
        "{}",
        text(&o)
    );
    Gguf::open(out_gguf.to_str().unwrap())
        .unwrap()
        .load_llama_prec(None)
        .unwrap();
}
