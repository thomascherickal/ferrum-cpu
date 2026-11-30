use super::*;

/// Why a run was asked to stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopCause {
    /// The deadline passed (a `--max-seconds` budget).
    TimeBudget,
    /// The stop file exists.
    StopFile,
    /// The cancel flag was set (for example by a GUI button).
    Cancelled,
}

impl fmt::Display for StopCause {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            StopCause::TimeBudget => "time budget reached",
            StopCause::StopFile => "stop file found",
            StopCause::Cancelled => "cancelled",
        })
    }
}

/// When to stop. `Default` never stops. Cloning shares the cancel flag and the
/// record of where the run stopped.
#[derive(Clone, Debug, Default)]
pub struct StopCondition {
    pub(super) deadline: Option<Instant>,
    pub(super) stop_file: Option<PathBuf>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) stopped: Arc<Mutex<Option<(StopCause, u64)>>>,
}

impl PartialEq for StopCondition {
    fn eq(&self, o: &Self) -> bool {
        self.deadline == o.deadline
            && self.stop_file == o.stop_file
            && Arc::ptr_eq(&self.cancel, &o.cancel)
    }
}
