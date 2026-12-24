use super::*;

#[test]
fn panic_message_variants() {
    assert_eq!(panic_message(&"lit"), "lit");
    assert_eq!(panic_message(&String::from("owned")), "owned");
    assert_eq!(panic_message(&42u8), "unknown panic");
}

#[test]
fn guarded_passes_through_and_catches() {
    assert_eq!(guarded(|| Ok(vec![json!(1)])).unwrap(), vec![json!(1)]);
    assert_eq!(
        guarded(|| Err(JobError::Model("e".into()))).unwrap_err(),
        JobError::Model("e".into())
    );
    assert_eq!(guarded(|| panic!("kaboom")).unwrap_err(), JobError::Panic);
    assert_eq!(
        guarded(|| std::panic::panic_any(7u8)).unwrap_err(),
        JobError::Panic
    );
}

#[test]
fn server_model_thread_survives_two_panics() {
    let m = model(0);
    let (tx, _info, alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    for _ in 0..2 {
        let (rtx, rrx) = oneshot::channel();
        tx.send(Job::Panic(rtx)).unwrap();
        let e = rrx.blocking_recv().unwrap().unwrap_err();
        assert_eq!(e, JobError::Panic);
    }
    // The thread is still alive and still answers.
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Score(
        vec![("abc".into(), " abc".into())],
        no_cancel(),
        rtx,
    ))
    .unwrap();
    // One result per request, and the liveness flag is still held by the thread.
    assert_eq!(rrx.blocking_recv().unwrap().unwrap().len(), 1);
    assert_eq!(alive.strong_count(), 1);
}

#[test]
fn score_and_rolling_jobs_skip_items_when_cancelled() {
    let m = model(0);
    let (tx, _info, _alive) = spawn_model_thread(m.to_bytes_quantized().unwrap()).unwrap();
    let flag = Arc::new(AtomicBool::new(true));
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Score(
        vec![("abc".into(), " abc".into())],
        flag.clone(),
        rtx,
    ))
    .unwrap();
    assert!(rrx.blocking_recv().unwrap().unwrap().is_empty());
    let (rtx, rrx) = oneshot::channel();
    tx.send(Job::Rolling(vec!["abc".into()], flag, rtx))
        .unwrap();
    assert!(rrx.blocking_recv().unwrap().unwrap().is_empty());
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
