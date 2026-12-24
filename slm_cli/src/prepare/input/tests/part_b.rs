use super::*;

#[cfg(unix)]
#[test]
fn non_regular_inputs_are_rejected_or_skipped_not_read_forever() {
    // Named directly: refused (reading /dev/zero would never end).
    let e = expand_inputs(&["/dev/zero".to_string()], Path::new("/nonexistent-out")).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    assert!(e.to_string().contains("/dev/zero"), "{e}");
    // Inside a walked directory: skipped silently, regular files kept, hidden ignored.
    let d = tmpdir("walk");
    std::fs::write(d.join("a.txt"), b"a").unwrap();
    std::fs::write(d.join(".hidden"), b"h").unwrap();
    // A unix socket is another non-regular file; std can make one without any tool.
    let _socket = std::os::unix::net::UnixListener::bind(d.join("sock")).unwrap();
    let got = expand_inputs(&[d.to_string_lossy().into()], Path::new("/nonexistent-out")).unwrap();
    assert_eq!(got, vec![d.join("a.txt")]);
    // A dangling symlink is not a regular file: skipped inside a directory.
    std::os::unix::fs::symlink(d.join("missing"), d.join("dangling")).unwrap();
    assert_eq!(
        expand_inputs(&[d.to_string_lossy().into()], Path::new("/nonexistent-out")).unwrap(),
        vec![d.join("a.txt")]
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn an_unreadable_directory_is_reported_with_its_path() {
    use std::os::unix::fs::PermissionsExt;
    let d = tmpdir("noread");
    let locked = d.join("locked");
    std::fs::create_dir_all(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
    let r = expand_inputs(
        &[locked.to_string_lossy().into()],
        Path::new("/nonexistent-out"),
    );
    // Restore first so the cleanup works even if the assertion fails.
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_dir_all(&d);
    // ponytail: a process that bypasses permissions (root) reads the directory anyway.
    if let Err(e) = r {
        assert!(e.to_string().contains("cannot read ") && e.to_string().contains("locked"));
    }
}

#[test]
fn expand_inputs_skips_the_output_dir_and_refuses_files_inside_it() {
    let d = tmpdir("outskip");
    let out = d.join("out");
    std::fs::create_dir_all(out.join("nested")).unwrap();
    std::fs::write(d.join("a.txt"), b"a").unwrap();
    std::fs::write(out.join("train.txt"), b"t").unwrap();
    std::fs::write(out.join("nested/x.txt"), b"x").unwrap();
    let dir = d.to_string_lossy().to_string();
    // Walking the parent finds only the real input.
    assert_eq!(
        expand_inputs(std::slice::from_ref(&dir), &out).unwrap(),
        vec![d.join("a.txt")]
    );
    // The output dir itself as the input: everything in it is an output, so nothing remains.
    assert!(expand_inputs(&[out.to_string_lossy().into()], &out)
        .unwrap()
        .is_empty());
    // Naming an output file directly is an error that names the problem.
    let e = expand_inputs(&[out.join("train.txt").to_string_lossy().into()], &out).unwrap_err();
    assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    assert!(e.to_string().contains("inside --out"), "{e}");
    // A missing out dir (cannot canonicalize) filters nothing.
    let got = expand_inputs(&[dir], &d.join("not-yet")).unwrap();
    assert_eq!(got.len(), 3);
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(unix)]
#[test]
fn expand_inputs_skips_symlink_cycles_without_recursing_forever() {
    let d = tmpdir("cycle");
    let sub = d.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::write(sub.join("a.txt"), b"a").unwrap();
    std::os::unix::fs::symlink(&d, sub.join("loop")).unwrap();
    let got = expand_inputs(&[d.to_string_lossy().into()], Path::new("/nonexistent-out")).unwrap();
    assert_eq!(got, vec![sub.join("a.txt")]);
    let _ = std::fs::remove_dir_all(&d);
}
