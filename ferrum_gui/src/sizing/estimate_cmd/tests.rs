use super::*;

#[test]
fn prepare_input_size_sums_files_and_folders_and_skips_hidden_files_and_the_output() {
    let d = std::env::temp_dir().join(format!("ferrum_gui_estcmd_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("sub/out")).unwrap();
    std::fs::write(d.join("a.txt"), vec![b'a'; 100]).unwrap();
    std::fs::write(d.join("sub/b.txt"), vec![b'b'; 50]).unwrap();
    std::fs::write(d.join("sub/.hidden"), vec![b'h'; 1000]).unwrap();
    std::fs::write(d.join("sub/out/train.txt"), vec![b't'; 1000]).unwrap();
    let p = |inputs: &[String]| JobParams {
        input_paths: inputs.to_vec(),
        out_dir: d.join("sub/out").to_string_lossy().into(),
        ..JobParams::default()
    };
    let a = d.join("a.txt").to_string_lossy().into_owned();
    let sub = d.join("sub").to_string_lossy().into_owned();
    assert_eq!(input_bytes(&p(&[a.clone(), sub.clone()])), Some(150));
    // Unusable entries (blank, missing, a device) are ignored; nothing usable gives no size.
    let junk = [
        "".to_string(),
        "/dev/null".to_string(),
        "/nope/x".to_string(),
    ];
    assert_eq!(input_bytes(&p(&junk)), None);
    assert_eq!(input_bytes(&p(&[a, junk[1].clone()])), Some(100));
    // Through `resolve`, which is what `estimate_job` calls.
    let mut jp = p(&[sub]);
    resolve(JobKind::Prepare, &mut jp);
    assert_eq!(jp.input_bytes, Some(50));
    let mut ev = JobParams::default();
    resolve(JobKind::Evaluate, &mut ev);
    assert!(ev.slm.is_none() && ev.gguf.is_none());
    let _ = std::fs::remove_dir_all(&d);
}
