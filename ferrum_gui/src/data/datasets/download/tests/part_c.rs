use super::*;

#[test]
fn download_emits_monotonic_progress_and_handles_failures() {
    use crate::test_support::http_server;
    let d = scratch("prog");
    let dest = d.join("a.txt");
    let mut ms = 0u64;
    let mut seen: Vec<(u64, Option<u64>)> = Vec::new();
    let n = {
        let throttle = Throttle::new(|| {
            ms += 40;
            ms
        });
        let mut p = Progress::new(throttle, |b, t| seen.push((b, t)));
        stream_to_dest(
            Chunks {
                chunk: 1000,
                reads: 20,
            },
            &dest,
            1 << 20,
            Some(20_000),
            &mut p,
        )
        .unwrap()
    };
    assert_eq!(n, 20_000);
    assert!(seen.len() < 20 / 2 + 2, "{seen:?}");
    assert!(seen.windows(2).all(|w| w[0].0 < w[1].0), "{seen:?}");
    assert_eq!(*seen.last().unwrap(), (20_000, Some(20_000)));

    let mut fail_seen: Vec<(u64, Option<u64>)> = Vec::new();
    let mut p = Progress::new(Throttle::new(|| 0), |b, t| fail_seen.push((b, t)));
    let r = stream_to_dest(
        Chunks {
            chunk: 10,
            reads: 3,
        },
        &d.join("x"),
        5,
        None,
        &mut p,
    );
    assert!(r.unwrap_err().contains("exceeds"));
    drop(p);
    assert_eq!(fail_seen, [(6, None)]);

    let (url, _rx) = http_server("200 OK", b"corpus".to_vec(), 1);
    let mut http_seen: Vec<(u64, Option<u64>)> = Vec::new();
    let mut p = Progress::new(Throttle::new(|| 0), |b, t| http_seen.push((b, t)));
    download_to_file(&url, None, None, &d.join("h.txt"), &mut p).unwrap();
    drop(p);
    assert_eq!(http_seen.first(), Some(&(6, Some(6))));
    assert_eq!(http_seen.last(), Some(&(6, Some(6))));

    let (url404, _rx) = http_server("404 Not Found", b"gone".to_vec(), 1);
    let e = download_to_file(
        &url404,
        None,
        None,
        &d.join("nf.txt"),
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(e.starts_with("download failed:"), "{e}");

    std::fs::write(d.join("file"), "x").unwrap();
    let e = download_to_file(
        &url404,
        None,
        None,
        &d.join("file/sub/y.txt"),
        &mut Progress::silent(),
    )
    .unwrap_err();
    assert!(e.starts_with("cannot create"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}
