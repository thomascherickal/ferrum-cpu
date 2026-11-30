use super::*;

/// Spawn `train` (many one-step epochs, so it is still running when the signal lands), wait
/// for its first output, send each of `sigs` to it, and return its output once it exits.
#[cfg(unix)]
pub(in super::super) fn train_and_signal(
    e: &Env,
    model: &str,
    extra: &[&str],
    sigs: &[&str],
) -> Output {
    use std::process::Stdio;
    let (train, model) = (e.s("prep/train.txt"), e.s(model));
    let mut a = vec!["train", &train, &model];
    a.extend(ARCH);
    a.extend(["--seed", "7", "--vocab", "300", "--batch", "1"]);
    a.extend(extra);
    let out_file = e.p("live.out");
    let child = Command::new(BIN)
        .args(&a)
        .stdout(std::fs::File::create(&out_file).unwrap())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::fs::metadata(&out_file).unwrap().len() == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::thread::sleep(std::time::Duration::from_millis(15));
    for s in sigs {
        let _ = Command::new("kill")
            .args([&format!("-{s}"), &child.id().to_string()])
            .status();
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    let mut o = child.wait_with_output().unwrap();
    o.stdout = std::fs::read(&out_file).unwrap();
    o
}
