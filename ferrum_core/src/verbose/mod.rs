//! Global verbose-tracing flag for ferrum_core diagnostics.
//!
//! Call `set_verbose(true)` once at program start to enable detailed
//! `println!` output throughout every module. When verbose is **off**
//! (the default) the only overhead is a single `AtomicBool` load per
//! call-site — branch-predicted away to nothing.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

mod float_stats;

pub use float_stats::{check_nan_inf, stats};

static VERBOSE: AtomicBool = AtomicBool::new(false);

/// Optional consumer of every diagnostic line. When set (e.g. by a GUI), each
/// line produced by [`vprintln!`] / [`log_line`] is forwarded here *in addition*
/// to being printed to stdout, so an embedding application can mirror the engine
/// trace into its own console without scraping the process's stdout.
type Sink = Arc<dyn Fn(&str) + Send + Sync>;
static SINK: Mutex<Option<Sink>> = Mutex::new(None);

/// Lock the sink slot, recovering from poison: the slot is a plain
/// `Option<Arc<..>>` that a panic cannot leave half-updated, so one panicking
/// writer must not make every later log line panic.
fn sink_slot() -> std::sync::MutexGuard<'static, Option<Sink>> {
    SINK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Enable or disable verbose diagnostic output for all ferrum_core operations.
pub fn set_verbose(on: bool) {
    VERBOSE.store(on, Ordering::Relaxed);
    if on {
        log_line("[ferrum_core::verbose] Verbose tracing ENABLED");
    }
}

/// Returns `true` if verbose tracing is currently enabled.
#[inline(always)]
pub fn is_verbose() -> bool {
    VERBOSE.load(Ordering::Relaxed)
}

/// Install a sink that receives every diagnostic line (see `Sink`). Replaces
/// any previously installed sink. Pass the result of [`clear_log_sink`] usage,
/// or call [`clear_log_sink`] to remove it.
pub fn set_log_sink<F>(f: F)
where
    F: Fn(&str) + Send + Sync + 'static,
{
    *sink_slot() = Some(Arc::new(f));
}

/// Remove any installed diagnostic sink.
pub fn clear_log_sink() {
    *sink_slot() = None;
}

/// Print one diagnostic line to stdout and forward it to the installed sink (if
/// any). This is the single choke-point behind `vprintln!`; callers that want
/// a line captured by an embedding GUI should route it through here (or the
/// macro) rather than calling [`println!`] directly.
pub fn log_line(line: &str) {
    println!("{line}");
    // Clone the Arc out under the lock, then release it before invoking the
    // sink so the callback can never deadlock against this mutex.
    let sink = sink_slot().clone();
    if let Some(sink) = sink {
        sink(line);
    }
}

/// Convenience macro — prints (and forwards to any sink) only when verbose mode
/// is active.
///
/// Usage: `vprintln!("message {}", value);`
#[macro_export]
macro_rules! vprintln {
    ($($arg:tt)*) => {
        if $crate::verbose::is_verbose() {
            $crate::verbose::log_line(&format!($($arg)*));
        }
    };
}

/// Serializes the tests (here and in other modules) that mutate the process-global
/// VERBOSE/SINK state so they cannot observe each other's writes when the harness runs in parallel.
#[cfg(test)]
pub(crate) static TEST_GUARD: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests;
