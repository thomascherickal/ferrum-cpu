use super::*;

#[test]
fn finetune_and_export_check_their_output_up_front_and_create_parents() {
    let d = tmp("ft");
    let model = d.join("m.gguf");
    std::fs::write(&model, tiny_llama_gguf_with_tokens(&letter_vocab())).unwrap();
    let c = d.join("c.txt");
    std::fs::write(&c, "abc abc abc abc abc abc abc abc").unwrap();
    let (m, c) = (model.to_str().unwrap(), c.to_str().unwrap());
    let bad = blocked(&d, "o.flck");
    let (ok, out, _) = tt(&["finetune-gguf", m, c, &bad, "--epochs", "1"]);
    assert!(
        !ok && out.contains(&format!("cannot write {bad}: ")),
        "{out}"
    );
    assert!(
        !out.contains("Opening"),
        "checked before opening the model: {out}"
    );
    let bad = blocked(&d, "o.gguf");
    let (ok, out, _) = tt(&["export-gguf", m, &bad]);
    assert!(
        !ok && out.contains(&format!("cannot write {bad}: ")),
        "{out}"
    );
    assert!(!out.contains("Opening"), "{out}");
    // Missing parents are created, like `train` does.
    let ck = d.join("n/e/w/o.flck");
    let (ok, out, _) = tt(&[
        "finetune-gguf",
        m,
        c,
        ck.to_str().unwrap(),
        "--epochs",
        "1",
        "--batch",
        "2",
        "--seq",
        "8",
    ]);
    assert!(ok && ck.exists(), "{out}");
    let ex = d.join("x/y/o.gguf");
    let (ok, out, _) = tt(&["export-gguf", m, ex.to_str().unwrap()]);
    assert!(ok && ex.exists(), "{out}");
}

#[test]
fn eval_json_path_is_checked_before_evaluating() {
    let d = tmp("eval");
    let c = corpus(&d);
    let model = d.join("m.gguf");
    let mut a = vec!["train", &c, model.to_str().unwrap()];
    let mut tiny: Vec<&str> = TINY.to_vec();
    tiny[1] = "1";
    a.extend(tiny);
    a.extend(["--vocab", "300"]);
    assert!(tt(&a).0);
    let bad = blocked(&d, "x.json");
    let (ok, out, _) = tt(&["eval", model.to_str().unwrap(), &c, "--json", &bad]);
    assert!(
        !ok && out.contains(&format!("cannot write {bad}: ")),
        "{out}"
    );
    assert!(!out.contains("Perplexity"), "evaluated first: {out}");
}
