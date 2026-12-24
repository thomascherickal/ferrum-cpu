use super::*;

#[test]
fn spawn_model_thread_rejects_bad_bytes_and_serves_good() {
    assert!(spawn_model_thread(b"nope".to_vec()).is_err());
    let m = model(0);
    let (tx, info, _alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    assert_eq!(info.tokenizer, "char");
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Score(
        vec![("abc".into(), " abc".into())],
        no_cancel(),
        rtx,
    ))
    .unwrap();
    let r = rrx.blocking_recv().unwrap().unwrap();
    assert!(r[0]["logprob"].as_f64().unwrap() < 0.0);
}

/// A loader that panics (corrupt weights tripping an assertion) must surface as a
/// startup error, not hang `app()` or abort the process.
#[test]
fn panicking_loader_is_a_startup_error() {
    let e = spawn_with(vec![], |_| panic!("corrupt weights")).unwrap_err();
    assert_eq!(e, "model thread died while loading");
}

#[test]
fn failing_loader_reports_its_error() {
    let e = spawn_with(vec![], |_| {
        Err(ferrum_core::InferError::Format("no".into()))
    })
    .unwrap_err();
    assert!(e.contains("no"), "{e}");
}

#[test]
fn collect_stops_at_first_error() {
    let ok = collect(&[1, 2], None, |n| Ok(json!(n))).unwrap();
    assert_eq!(ok, vec![json!(1), json!(2)]);
    let err = collect(&[1, 2], None, |n| {
        if *n == 2 {
            Err(ferrum_core::InferError::Format("bad".into()))
        } else {
            Ok(json!(n))
        }
    })
    .unwrap_err();
    assert!(matches!(err, JobError::Model(ref s) if !s.is_empty()));
}

#[test]
fn collect_stops_early_when_cancelled() {
    let flag = AtomicBool::new(false);
    let seen = std::cell::Cell::new(0usize);
    let out = collect(&[1, 2, 3], Some(&flag), |n| {
        seen.set(seen.get() + 1);
        if *n == 1 {
            flag.store(true, Ordering::Relaxed);
        }
        Ok(json!(n))
    })
    .unwrap();
    assert_eq!(seen.get(), 1);
    assert_eq!(out, vec![json!(1)]);
}
