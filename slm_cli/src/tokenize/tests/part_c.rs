use super::*;

#[test]
fn a_progress_report_comes_every_progress_every_documents() {
    let d = tmp("every");
    let n = PROGRESS_EVERY as usize + 1;
    let text = (0..n)
        .map(|i| format!("doc {i}"))
        .collect::<Vec<_>>()
        .join(DOC_SEP);
    let text_path = d.join("c.txt");
    std::fs::write(&text_path, &text).unwrap();
    tokenizer(&d, &text);
    let mut seen = Vec::new();
    let r = tokenize(&options(&d, &text_path), &mut |p| seen.push(p)).unwrap();
    assert_eq!(r.documents, n as u64);
    // The start of the file and the report at document PROGRESS_EVERY.
    assert_eq!(seen.len(), 2);
    assert!(seen[1].tokens > 0 && seen[1].bytes_done > 0);
    let _ = std::fs::remove_dir_all(d);
}
