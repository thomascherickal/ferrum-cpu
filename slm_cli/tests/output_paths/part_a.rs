use super::*;

#[test]
fn train_checks_model_checkpoint_and_tokenizer_paths_before_training() {
    let d = tmp("train");
    let c = corpus(&d);
    for flag in ["model", "--checkpoint", "--tokenizer"] {
        let bad = blocked(&d, "x.out");
        let good = d.join("good.gguf");
        let mut a = vec!["train", &c];
        let mut extra: Vec<&str> = TINY.to_vec();
        extra.extend(["--vocab", "300"]);
        if flag == "model" {
            a.push(&bad);
        } else {
            a.push(good.to_str().unwrap());
            extra.extend([flag, &bad]);
        }
        a.extend(extra);
        let (ok, out, took) = tt(&a);
        assert!(!ok, "{flag}: {out}");
        assert!(
            out.contains(&format!("cannot write {bad}: ")),
            "{flag}: {out}"
        );
        assert!(!out.contains("Trained in"), "{flag}: trained first: {out}");
        assert!(took.as_secs_f32() < 5.0, "{flag}: slow failure {took:?}");
        assert!(!good.exists(), "{flag}: left a model behind");
    }
}

#[test]
fn train_creates_missing_checkpoint_and_tokenizer_parents() {
    let d = tmp("parents");
    let c = corpus(&d);
    let (m, ck, tk) = (
        d.join("m/a.gguf"),
        d.join("ck/dir/c.fckp"),
        d.join("tk/dir/t.gguf"),
    );
    let mut a = vec!["train", &c, m.to_str().unwrap()];
    let mut tiny: Vec<&str> = TINY.to_vec();
    tiny[1] = "1";
    a.extend(tiny);
    a.extend([
        "--vocab",
        "300",
        "--checkpoint",
        ck.to_str().unwrap(),
        "--checkpoint-every",
        "1",
        "--tokenizer",
        tk.to_str().unwrap(),
    ]);
    let (ok, out, _) = tt(&a);
    assert!(ok, "{out}");
    assert!(m.exists() && ck.exists() && tk.exists());
}
