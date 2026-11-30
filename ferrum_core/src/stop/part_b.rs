use super::*;

impl StopCondition {
    /// Never stops (same as `Default`).
    pub fn none() -> Self {
        Self::default()
    }

    /// Stop once `budget` has passed from now.
    pub fn with_deadline(mut self, budget: Duration) -> Self {
        self.deadline = Some(Instant::now() + budget);
        self
    }

    /// Stop while `path` exists.
    pub fn with_stop_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.stop_file = Some(path.into());
        self
    }

    /// Stop when `flag` becomes `true`.
    pub fn with_cancel(mut self, flag: Arc<AtomicBool>) -> Self {
        self.cancel = flag;
        self
    }

    /// The shared cancel flag; set it to `true` from any thread to stop.
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        self.cancel.clone()
    }

    /// The stop file, if one is watched.
    pub fn stop_file(&self) -> Option<&Path> {
        self.stop_file.as_deref()
    }

    /// The first stop request that applies right now: cancel flag, then stop
    /// file, then deadline. Cheap (an atomic load, a `stat`, a clock read).
    pub fn should_stop(&self) -> Option<StopCause> {
        if self.cancel.load(Ordering::Relaxed) {
            Some(StopCause::Cancelled)
        } else if self.stop_file.as_deref().is_some_and(Path::exists) {
            Some(StopCause::StopFile)
        } else if self.deadline.is_some_and(|d| Instant::now() >= d) {
            Some(StopCause::TimeBudget)
        } else {
            None
        }
    }

    /// Remove the stop file (a missing file is fine).
    pub fn clear_stop_file(&self) {
        if let Some(p) = &self.stop_file {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Record that a run stopped after `step` optimizer steps.
    pub(crate) fn note_stop(&self, cause: StopCause, step: u64) {
        *lock_mutex(&self.stopped) = Some((cause, step));
    }

    /// Forget a previous stop (a run does this when it starts).
    pub(crate) fn clear_record(&self) {
        *lock_mutex(&self.stopped) = None;
    }

    /// Why and at which step the last run using this condition stopped early,
    /// or `None` if it ran to completion.
    pub fn stopped(&self) -> Option<(StopCause, u64)> {
        *lock_mutex(&self.stopped)
    }
}

pub(super) fn lock_mutex<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    }
}
