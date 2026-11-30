use super::*;

#[test]
fn info_counts_a_tied_head_once() {
    // Same tiny config as `info_reports_params_and_int4`, trained with --tie:
    // the file omits output.weight, so `info` must not count the head again.
    let block = 4 * (16 * 16 + 16) + 4 * 16 + (16 * 32 + 32) + (32 * 16 + 16);
    for q in ["f32", "int8", "int4"] {
        let (m, o) = train_quant(&format!("tied_{q}"), &["--quant", q], &["--tie"]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let text = info(&m);
        let v: usize = line(&text, "Output dim").parse().unwrap();
        let untied = v * 16 + 8 * 16 + block + 2 * 16 + 16 * v;
        assert_eq!(
            line(&text, "Params    "),
            (untied - v * 16).to_string(),
            "{q}: {text}"
        );
    }
}

#[test]
fn train_quant_selects_the_on_disk_precision() {
    let mut sizes = Vec::new();
    for q in ["int8", "int4", "f32"] {
        let (m, o) = train_quant(&format!("sz_{q}"), &["--quant", q], &[]);
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        assert!(info(&m).contains(&format!("(gpt2, {q})")));
        sizes.push(std::fs::metadata(&m).unwrap().len());
    }
    assert!(sizes[1] < sizes[0] && sizes[0] < sizes[2], "{sizes:?}");
    // The default is int8.
    let (m, o) = train_quant("sz_default", &[], &[]);
    assert!(o.status.success());
    assert!(info(&m).contains("(gpt2, int8)"));
}

#[test]
fn train_rejects_an_unknown_quant_before_training() {
    let (m, o) = train_quant("badq", &["--quant", "int3"], &[]);
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("--quant must be int8|int4|f32 (got 'int3')"),
        "{err}"
    );
    assert!(!m.exists(), "a model was written despite the bad flag");
    assert!(
        !String::from_utf8_lossy(&o.stdout).contains("Corpus"),
        "trained first"
    );
}

#[test]
fn train_banner_says_budget_instead_of_a_misleading_epoch_count() {
    let (_, o) = train_with("banner_budget", &["--tokens", "2000"]);
    let text = stdout_of(&o);
    assert!(text.contains("Epochs  : budget"), "{text}");
    assert!(!text.contains("Epochs  : 100"), "{text}");
    let (_, o) = train_with("banner_epochs", &["--epochs", "3"]);
    assert!(stdout_of(&o).contains("Epochs  : 3 "), "{}", stdout_of(&o));
}

#[test]
fn verbose_train_prints_progress_and_debug_prints_engine_internals() {
    let (_, o) = train_with("verbose", &["--epochs", "3", "-v"]);
    let text = stdout_of(&o);
    assert!(text.contains("[train] step 10/"), "{text}");
    assert!(text.contains("tokens/s"), "{text}");
    // -v alone no longer dumps engine internals.
    let all = text + &String::from_utf8_lossy(&o.stderr);
    assert!(!all.contains("[slm::"), "{all}");
    let (_, quiet) = train_with("quiet", &["--epochs", "3"]);
    assert!(!stdout_of(&quiet).contains("[train] step"));
    let (_, o) = train_with("debug", &["--epochs", "1", "--debug"]);
    let all = stdout_of(&o) + &String::from_utf8_lossy(&o.stderr);
    assert!(all.contains("[slm::"), "{all}");
}
