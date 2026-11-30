use super::*;

#[tokio::test(flavor = "multi_thread")]
pub(in super::super) async fn a_completed_request_is_not_cancelled() {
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
    let mut c = post_gen(addr, 5);
    let mut buf = [0u8; 12];
    c.read_exact(&mut buf).unwrap();
    assert_eq!(&buf, b"HTTP/1.1 200");
    assert_eq!(stats.ticks.load(Ordering::SeqCst), 5);
    let _ = tx.send(());
    let _ = srv.await;
}
