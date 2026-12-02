//! The binary's entry point: the closed-stdout panic hook, then `run` and the exit status.

use crate::interrupt;

mod run;

pub(crate) use run::run;

/// Whether a panic message is `println!` failing on a reader that went away: "Broken pipe"
/// on Unix, "The pipe is being closed. (os error 232)" (or error 109/233) on Windows.
fn is_closed_stdout(msg: &str) -> bool {
    msg.starts_with("failed printing to stdout")
        && [
            "Broken pipe",
            "(os error 232)",
            "(os error 109)",
            "(os error 233)",
        ]
        .iter()
        .any(|m| msg.contains(m))
}

fn stdout_panic_hook(
    info: &std::panic::PanicHookInfo<'_>,
    fallback: &dyn Fn(&std::panic::PanicHookInfo<'_>),
) {
    let msg = info
        .payload()
        .downcast_ref::<String>()
        .map_or("", |s| s.as_str());
    if is_closed_stdout(msg) {
        std::process::exit(0);
    }
    fallback(info);
}

pub(crate) fn main() {
    // `train_transformer info m.gguf | head -1`: `println!` panics on a closed pipe. The
    // lazy fix for every print site at once: a panic whose message is that failure exits 0.
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| stdout_panic_hook(info, &default_hook)));
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    // A run stopped by Ctrl-C has written its checkpoint; say so with the shell's status.
    if interrupt::is_set() {
        std::process::exit(interrupt::EXIT_STATUS);
    }
}

#[cfg(test)]
mod tests;
