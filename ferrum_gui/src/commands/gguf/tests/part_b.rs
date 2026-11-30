use super::*;

#[test]
fn gguf_run_params_sampling_defaults_off() {
    let p: GgufRunParams = serde_json::from_str(
        r#"{"modelPath":"m","prompt":"p","quant":"int4","maxNew":8,"temp":0.8,"force":false}"#,
    )
    .unwrap();
    assert_eq!((p.top_k, p.top_p, p.rep_penalty), (0, 1.0, 1.0));
}

#[test]
fn a_gguf_run_cancelled_before_it_starts_says_so() {
    let dir = std::env::temp_dir().join(format!("ferrum_gui_runcancel_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("m.gguf");
    std::fs::write(&src, crate::test_support::tiny_llama_gguf(8, 2, 2, 16, 32)).unwrap();
    let p = |max_new: usize| -> GgufRunParams {
        serde_json::from_value(serde_json::json!({
            "modelPath": src, "prompt": "hi", "quant": "int8", "maxNew": max_new, "temp": 0.0,
            "genSeed": 1, "ids": null, "force": false, "resume": null, "raw": false
        }))
        .unwrap()
    };
    let (app, _w) = crate::ipc_tests::app();
    let h = || app.handle().clone();
    let jobs = crate::infra::jobs::Jobs::default();
    let job = jobs.start(Job::Run).unwrap();
    assert!(jobs.cancel(Job::Run));
    assert_eq!(
        gguf_run_inner(h(), p(6), job).err().unwrap(),
        CANCELLED_EARLY
    );
    let r = gguf_run_inner(h(), p(6), jobs.start(Job::Run).unwrap()).unwrap();
    assert!(!r.stopped && r.generated > 0);
    let _ = std::fs::remove_dir_all(&dir);
}
