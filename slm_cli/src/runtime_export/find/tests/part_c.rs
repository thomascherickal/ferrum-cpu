use super::*;

#[cfg(unix)] // needs a /bin/sh fake tool; skipped on Windows
#[test]
fn run_tool_retries_while_the_script_is_still_open_for_writing() {
    let d = tmp("txtbsy");
    let t = fake(&d, "slowtool", "echo hi");
    let hold = std::fs::OpenOptions::new().append(true).open(&t).unwrap();
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(150));
        drop(hold);
    });
    let (ok, text) = run_tool(&t, &[]).unwrap();
    release.join().unwrap();
    assert!(ok && text.trim() == "hi", "{text}");
}

#[test]
fn show_command_quotes_only_what_needs_it() {
    assert_eq!(path_err(Ok(1), Path::new("p")), Ok(1));
    assert_eq!(
        path_err::<i32>(Err(std::io::Error::other("x")), Path::new("p")),
        Err("p: x".into())
    );
    let c = show_command(
        Path::new("/bin/ollama"),
        &[
            "create".as_ref(),
            "my name".as_ref(),
            "a\"b".as_ref(),
            "".as_ref(),
        ],
    );
    assert_eq!(c, r#"/bin/ollama create "my name" "a\"b" """#);
}
