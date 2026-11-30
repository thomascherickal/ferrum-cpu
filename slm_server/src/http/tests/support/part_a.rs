use super::*;

pub(in super::super) fn state(jobs: mpsc::Sender<Job>) -> AppState {
    AppState {
        jobs,
        info: Arc::new(info_for(&model(0), b"")),
        alive: Weak::new(),
        max_batch: 2,
        max_chars: 3,
        max_tokens: 5,
        repetition_penalty: 1.0,
        inflight: Arc::new(Semaphore::new(MAX_INFLIGHT)),
    }
}

pub(in super::super) fn gen_req(max_tokens: usize, temperature: f32, top_p: f32) -> GenRequest {
    GenRequest {
        prompt: String::new(),
        max_tokens: Some(max_tokens),
        stop: vec![],
        temperature,
        top_k: 0,
        top_p,
        seed: 0,
        repetition_penalty: None,
        chat: false,
        cancel: None,
    }
}

pub(in super::super) fn stub_router() -> (Router, Arc<StubStats>) {
    let stats = Arc::new(StubStats::default());
    let st = stats.clone();
    let spawned = spawn(move || Ok((Backend::Stub(st), info_for(&model(0), b"")))).unwrap();
    (router(spawned, Limits::default()).0, stats)
}

pub(in super::super) fn wait_for(what: &str, cond: impl Fn() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

pub(in super::super) fn post_gen(
    addr: std::net::SocketAddr,
    max_tokens: usize,
) -> std::net::TcpStream {
    let body = json!({"requests": [{"prompt": "a", "max_tokens": max_tokens}]}).to_string();
    let mut c = std::net::TcpStream::connect(addr).unwrap();
    write!(
        c,
        "POST /v1/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    c
}

#[tokio::test(flavor = "multi_thread")]
pub(in super::super) async fn a_dropped_connection_ends_the_generation_and_the_next_request_runs() {
    let (r, stats) = stub_router();
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(l, r)
            .with_graceful_shutdown(async {
                let _ = rx.await;
            })
            .await;
    });
    let long = 400; // 400 ticks of 5 ms = 2 s if nothing cancels it
    let c = post_gen(addr, long);
    wait_for("generation started", || {
        stats.ticks.load(Ordering::SeqCst) > 0
    });
    drop(c);
    // The model thread frees up: a one-token request is answered, long before 2 s.
    let t = Instant::now();
    let mut c2 = post_gen(addr, 1);
    let mut buf = [0u8; 12];
    c2.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"HTTP/1.1 200");
    assert!(t.elapsed() < Duration::from_millis(1500));
    assert!(
        stats.ticks.load(Ordering::SeqCst) < long,
        "ran to completion"
    );
    assert_eq!(stats.started.load(Ordering::SeqCst), 2);
    let _ = tx.send(());
    let _ = srv.await;
}
