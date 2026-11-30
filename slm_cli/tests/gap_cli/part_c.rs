use super::*;

#[test]
fn runtime_exports_refuse_char_level_models_naming_the_fix() {
    let d = tmp("refuse_char");
    assert!(tiny_train(&d, &["--vocab", "0"]).status.success());
    let m = d.join("m.bin");
    let m = m.to_str().unwrap();
    let mf = d.join("out.Modelfile");
    for args in [
        vec!["export-ollama", m, "x"],
        vec![
            "export-ollama",
            m,
            "x",
            "--modelfile-only",
            mf.to_str().unwrap(),
        ],
        vec!["export-lmstudio", m, "--repo", "ferrum/x"],
    ] {
        let out = tt(&args);
        assert!(!out.status.success(), "{args:?}");
        let e = stderr(&out);
        assert!(
            e.contains("'ferrum'") && e.contains("retrain with a BPE vocabulary"),
            "{e}"
        );
    }
    assert!(!mf.exists());
}
