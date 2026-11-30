//! Graceful stop for `train` and `finetune-gguf`: `--max-seconds N`, the stop file
//! `<output>.stop` and the interrupt flag ([`crate::interrupt`]), all folded into one
//! [`StopCondition`]; [`report`] is the one place a stopped run is reported.

use crate::args::Args;
use ferrum_core::{StopCause, StopCondition};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

/// `--max-seconds` as a budget: a finite number > 0 that fits a `Duration` (fractions allowed).
fn max_seconds(args: &Args) -> Result<Option<Duration>, String> {
    if args.value("max-seconds").is_none() {
        return Ok(None);
    }
    let s: f64 = args.get("max-seconds", 0.0);
    if s.is_finite() && s > 0.0 {
        if let Ok(d) = Duration::try_from_secs_f64(s) {
            return Ok(Some(d));
        }
    }
    Err(format!(
        "--max-seconds must be a positive, finite number of seconds (got {s})"
    ))
}

/// The run's stop condition: the `--max-seconds` deadline (started now), the stop file
/// `<anchor>.stop`, where `anchor` is the output path the run writes, and the installed
/// interrupt flag, if any.
pub(crate) fn condition(args: &Args, anchor: &str) -> Result<StopCondition, String> {
    condition_with(args, anchor, crate::interrupt::installed())
}

/// [`condition`] with the interrupt flag given (`None`: no interrupt source).
fn condition_with(
    args: &Args,
    anchor: &str,
    interrupt: Option<Arc<AtomicBool>>,
) -> Result<StopCondition, String> {
    let mut c = StopCondition::none().with_stop_file(format!("{anchor}.stop"));
    if let Some(d) = max_seconds(args)? {
        c = c.with_deadline(d);
    }
    if let Some(f) = interrupt {
        c = c.with_cancel(f);
    }
    Ok(c)
}

/// The one-line stop report; `ckpt` is the checkpoint to resume from, if one was written.
/// In the CLI the only cancel source is the interrupt flag, so `Cancelled` means Ctrl-C.
fn announcement(cause: StopCause, step: u64, ckpt: Option<&str>) -> String {
    match (cause, ckpt) {
        (StopCause::Cancelled, Some(p)) => format!(
            "interrupted at step {step}: checkpoint written to {p}; resume with --resume {p}"
        ),
        (StopCause::Cancelled, None) => format!(
            "interrupted at step {step}: no checkpoint was configured; nothing saved to resume \
             from (pass --checkpoint to make an interrupted run resumable)"
        ),
        (_, Some(p)) => {
            format!("stopped early at step {step}: {cause}; resume with --resume {p}")
        }
        (_, None) => format!(
            "stopped early at step {step}: {cause}; no checkpoint was configured \
             (pass --checkpoint to make a stopped run resumable)"
        ),
    }
}

/// After a run: if it `stopped` early, remove the stop file and print the one-line stop
/// report. Returns the cause, `None` for a run that completed.
pub(crate) fn report(
    cond: &StopCondition,
    stopped: Option<(StopCause, u64)>,
    ckpt: Option<&str>,
) -> Option<StopCause> {
    let (cause, step) = stopped?;
    cond.clear_stop_file();
    println!("{}", announcement(cause, step, ckpt));
    Some(cause)
}

#[cfg(test)]
mod tests;
