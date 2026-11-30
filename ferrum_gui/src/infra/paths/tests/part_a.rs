use super::*;

#[test]
fn rejects_empty_nul_and_too_long() {
    assert!(checked_path("p", "", false)
        .unwrap_err()
        .contains("provide a path"));
    assert!(checked_path("p", "   ", true).is_err());
    assert!(checked_path("p", "a\0b", false)
        .unwrap_err()
        .contains("NUL"));
    let long = format!("/tmp/{}", "a".repeat(MAX_PATH_BYTES));
    assert!(checked_path("p", &long, false)
        .unwrap_err()
        .contains("longer"));
    assert!(checked_dir("p", &long).is_err());
}

#[test]
fn rejects_device_and_system_files() {
    for p in [
        "/dev/null",
        "/dev/zero",
        "/proc/self/mem",
        "/sys/kernel",
        "/dev/shm/x",
    ] {
        for must_exist in [true, false] {
            let e = checked_path("p", p, must_exist).unwrap_err();
            let ok = e.contains("not allowed") || e.contains("does not exist");
            assert!(ok, "{p}: {e}");
        }
    }
    // `..` and symlinks cannot launder a forbidden root.
    assert!(checked_path("p", "/tmp/../dev/null", true)
        .unwrap_err()
        .contains("not allowed"));
    assert!(checked_dir("p", "/proc/new_dir")
        .unwrap_err()
        .contains("not allowed"));
    #[cfg(unix)]
    {
        let d = tmp("symlink");
        let link = d.join("zero");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        let e = checked_path("p", link.to_str().unwrap(), true).unwrap_err();
        assert!(e.contains("not allowed"), "{e}");
    }
}

#[cfg(unix)]
#[test]
fn rejects_sockets_and_names_an_unreachable_path() {
    // A listening Unix socket is a file that is neither regular nor a directory.
    let d = tmp("socket");
    let sock = d.join("s");
    let _listener = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    let e = checked_path("p", sock.to_str().unwrap(), true).unwrap_err();
    assert!(e.contains("not a regular file"), "{e}");
    // A path below a regular file cannot be looked at: "not a directory" is not NotFound.
    let file = d.join("f");
    std::fs::write(&file, "x").unwrap();
    let below = file.join("child");
    let e = checked_path("p", below.to_str().unwrap(), true).unwrap_err();
    assert!(e.contains("cannot access"), "{e}");
}

#[test]
fn directory_vs_file() {
    let d = tmp("dirfile");
    let ds = d.to_str().unwrap();
    assert!(checked_path("p", ds, true)
        .unwrap_err()
        .contains("is a directory"));
    assert!(checked_path("p", ds, false)
        .unwrap_err()
        .contains("is a directory"));
    assert!(checked_dir("p", ds).is_ok());
    let f = d.join("f.txt");
    std::fs::write(&f, "x").unwrap();
    assert!(checked_dir("p", f.to_str().unwrap())
        .unwrap_err()
        .contains("not a directory"));
}
