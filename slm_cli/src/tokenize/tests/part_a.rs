use super::*;

#[test]
fn the_ids_are_those_of_encode_docs_over_the_joined_documents() {
    let d = tmp("ids");
    let docs = docs(6);
    let joined = docs.join(DOC_SEP);
    let (_, tok) = tokenizer(&d, &joined);
    // Two files: the document boundary between them is an EOS like any other.
    std::fs::write(d.join("a.txt"), docs[..3].join(DOC_SEP)).unwrap();
    std::fs::write(d.join("b.txt"), docs[3..].join(DOC_SEP)).unwrap();
    let corpus = d.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::rename(d.join("a.txt"), corpus.join("a.txt")).unwrap();
    std::fs::rename(d.join("b.txt"), corpus.join("b.txt")).unwrap();
    let mut seen = Vec::new();
    let r = tokenize(&options(&d, &corpus), &mut |p| seen.push(p)).unwrap();
    let want: Vec<usize> = tok.encode_docs(&joined);
    assert_eq!(
        (r.tokens as usize, r.files, r.vocab_size),
        (want.len(), 2, tok.vocab_size())
    );
    assert_eq!(r.documents, 6);
    let mut file = TokenFile::open(&options(&d, &corpus).out).unwrap();
    let mut got = Vec::new();
    file.read_window(0, file.len(), &mut got).unwrap();
    assert_eq!(got.iter().map(|&i| i as usize).collect::<Vec<_>>(), want);
    // One progress report at the start of each file, the second after the first file's bytes.
    assert_eq!(seen.len(), 2);
    assert_eq!((seen[0].file, seen[0].bytes_done), (1, 0));
    assert!(seen[1].bytes_done > 0 && seen[1].bytes_done < seen[1].bytes_total);
    let _ = std::fs::remove_dir_all(d);
}

#[test]
fn a_failing_write_ends_the_run_with_its_error() {
    let d = tmp("failwrite");
    let docs = docs(2);
    let text = d.join("c.txt");
    std::fs::write(&text, docs.join(DOC_SEP)).unwrap();
    let (_, tok) = tokenizer(&d, &docs.join(DOC_SEP));
    let eos = tok.eos_id().unwrap();
    let stop = StopCondition::none();
    let mut full = |_: &[u32]| Err(InferError::Io("disk full".into()));
    let r = encode_files(&[text], &tok, eos, DOC_SEP, &stop, &mut |_| {}, &mut full);
    let err = r.unwrap_err().to_string();
    assert_eq!(err, "model format error: i/o error: disk full");
    let _ = std::fs::remove_dir_all(d);
}
