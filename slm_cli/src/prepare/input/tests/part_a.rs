use super::*;

#[test]
fn separator_straddling_the_chunk_boundary_is_found_once() {
    let sep = "<|endoftext|>";
    let d = tmpdir("straddle");
    // The separator starts 5 bytes before the end of the first chunk.
    let mut data = vec![b'a'; CHUNK - 5];
    data.extend_from_slice(sep.as_bytes());
    data.extend_from_slice(b"tail");
    let p = d.join("f.txt");
    std::fs::write(&p, &data).unwrap();
    let (docs, offs, hash, total) = split(&p, sep);
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].len(), CHUNK - 5);
    assert_eq!(docs[1], b"tail");
    assert_eq!(offs, vec![0, (CHUNK - 5 + sep.len()) as u64]);
    assert_eq!(total, data.len() as u64);
    assert_eq!(hash, hex(&Sha256::digest(&data)));
    // A separator split across *every* possible chunk-edge offset still counts once.
    for back in 1..sep.len() {
        let mut data = vec![b'b'; CHUNK - back];
        data.extend_from_slice(sep.as_bytes());
        std::fs::write(&p, &data).unwrap();
        let (docs, _, _, _) = split(&p, sep);
        assert_eq!(docs.len(), 2, "back={back}");
        assert_eq!(docs[0].len(), CHUNK - back);
        assert!(docs[1].is_empty());
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_single_huge_line_with_many_separators_splits_in_linear_time() {
    // 60k documents on one 800 KB line: draining the line per separator was quadratic.
    let sep = "<|endoftext|>";
    let d = tmpdir("manysep");
    let data = format!("doc{sep}").repeat(60_000);
    let p = d.join("f.txt");
    std::fs::write(&p, &data).unwrap();
    let t = std::time::Instant::now();
    let (docs, offs, _, _) = split(&p, sep);
    assert!(t.elapsed().as_secs() < 5, "took {:?}", t.elapsed());
    assert_eq!(docs.len(), 60_001); // 60k separators -> 60k docs + the empty tail
    assert!(docs[..60_000].iter().all(|x| x == b"doc"));
    assert_eq!(offs[1], (3 + sep.len()) as u64);
    assert_eq!(offs[60_000], data.len() as u64);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn newline_free_file_is_one_document_and_empty_file_is_one_empty_document() {
    let d = tmpdir("nonl");
    let data = vec![b'x'; 2 * CHUNK + 17];
    let p = d.join("f.txt");
    std::fs::write(&p, &data).unwrap();
    let (docs, offs, hash, total) = split(&p, "");
    assert_eq!((docs.len(), docs[0].len(), offs[0]), (1, data.len(), 0));
    assert_eq!(
        (total, hash),
        (data.len() as u64, hex(&Sha256::digest(&data)))
    );
    std::fs::write(&p, b"").unwrap();
    let (docs, _, _, total) = split(&p, "<|endoftext|>");
    assert_eq!((docs, total), (vec![Vec::<u8>::new()], 0));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn callback_errors_and_missing_files_propagate() {
    assert!(noop_doc(&[], 0).is_ok());
    let d = tmpdir("err");
    let p = d.join("f.txt");
    std::fs::write(&p, b"a<|endoftext|>b").unwrap();
    let (mut h, mut t) = (Sha256::new(), 0);
    let e = for_each_raw_doc(&p, "<|endoftext|>", &mut h, &mut t, |_, _| {
        Err("stop".into())
    })
    .unwrap_err();
    assert_eq!(e, "stop");
    let e = for_each_raw_doc(&d.join("nope"), "", &mut h, &mut t, noop_doc).unwrap_err();
    assert!(e.contains("cannot open"), "{e}");
    // A directory opens on Linux but cannot be read: a clean error, not a hang.
    let e = for_each_raw_doc(&d, "", &mut h, &mut t, noop_doc);
    assert!(e.is_err());
    let _ = std::fs::remove_dir_all(&d);
}
