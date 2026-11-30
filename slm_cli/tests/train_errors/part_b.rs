use super::*;

#[test]
fn resume_reports_the_values_actually_used() {
    let d = tmp("resume");
    let c = corpus(&d);
    let (m1, m2) = (d.join("m1.gguf"), d.join("m2.gguf"));
    let ck = d.join("ck.fckp");
    let mut a = vec![
        "train",
        &c,
        m1.to_str().unwrap(),
        "--epochs",
        "1",
        "--checkpoint",
        ck.to_str().unwrap(),
        "--checkpoint-every",
        "1",
    ];
    a.extend(arch("16"));
    let (ok, out) = tt(&a);
    assert!(ok && ck.exists(), "{out}");
    // Resume with a conflicting --embed and an explicit --seed.
    let mut a = vec![
        "train",
        &c,
        m2.to_str().unwrap(),
        "--epochs",
        "2",
        "--resume",
        ck.to_str().unwrap(),
        "--seed",
        "5",
    ];
    a.extend(arch("64"));
    let (ok, out) = tt(&a);
    assert!(ok, "{out}");
    assert!(
        out.contains("note: --embed 64 ignored, using 16 from the checkpoint"),
        "{out}"
    );
    assert!(
        out.contains("Embed: 16") && !out.contains("Embed: 64"),
        "{out}"
    );
    assert!(
        out.contains("note: --seed 5 ignored") && out.contains("Seed: from checkpoint"),
        "{out}"
    );
    assert!(!out.contains("note: the corpus"), "{out}"); // the old "not checked" note is gone
                                                         // Flags that agree with the checkpoint get no note.
    let m3 = d.join("m3.gguf");
    let mut a = vec![
        "train",
        &c,
        m3.to_str().unwrap(),
        "--epochs",
        "3",
        "--resume",
        ck.to_str().unwrap(),
    ];
    a.extend(arch("16"));
    let (ok, out) = tt(&a);
    assert!(ok && !out.contains("ignored"), "{out}");
}
