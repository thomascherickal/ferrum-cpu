use super::*;
use crate::test_util::model;
use serde_json::json;

#[test]
fn spawn_model_thread_rejects_bad_bytes_and_serves_good() {
    assert!(spawn_model_thread(b"nope".to_vec()).is_err());
    let m = model(0);
    let (tx, info, _alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    assert_eq!(info.tokenizer, "char");
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Score(vec![("abc".into(), " abc".into())], rtx))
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
    let ok = collect(&[1, 2], |n| Ok(json!(n))).unwrap();
    assert_eq!(ok, vec![json!(1), json!(2)]);
    let err = collect(&[1, 2], |n| {
        if *n == 2 {
            Err(ferrum_core::InferError::Format("bad".into()))
        } else {
            Ok(json!(n))
        }
    })
    .unwrap_err();
    assert!(!err.is_empty());
}

#[test]
fn panic_message_variants() {
    assert_eq!(panic_message(&"lit"), "lit");
    assert_eq!(panic_message(&String::from("owned")), "owned");
    assert_eq!(panic_message(&42u8), "unknown panic");
}

#[test]
fn guarded_passes_through_and_catches() {
    assert_eq!(guarded(|| Ok(vec![json!(1)])).unwrap(), vec![json!(1)]);
    assert_eq!(guarded(|| Err("e".into())).unwrap_err(), "e");
    let e = guarded(|| panic!("kaboom")).unwrap_err();
    assert_eq!(e, "internal error: model panicked: kaboom");
    let e = guarded(|| std::panic::panic_any(7u8)).unwrap_err();
    assert!(e.ends_with("unknown panic"));
}

#[test]
fn server_model_thread_survives_two_panics() {
    let m = model(0);
    let (tx, _info, alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    for _ in 0..2 {
        let (rtx, rrx) = oneshot::channel();
        tx.send(Job::Panic(rtx)).unwrap();
        let e = rrx.blocking_recv().unwrap().unwrap_err();
        assert_eq!(e, "internal error: model panicked: boom");
    }
    // The thread is still alive and still answers.
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Score(vec![("abc".into(), " abc".into())], rtx))
        .unwrap();
    // One result per request, and the liveness flag is still held by the thread.
    assert_eq!(rrx.blocking_recv().unwrap().unwrap().len(), 1);
    assert_eq!(alive.strong_count(), 1);
}

#[test]
fn health_alive_flag_drops_with_thread() {
    let m = model(0);
    let (tx, _info, alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    assert!(alive.strong_count() > 0);
    drop(tx);
    while alive.strong_count() > 0 {
        std::thread::yield_now();
    }
}
