use super::*;

/// The kinds of job that can run, one at a time each.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Job {
    Train,
    Finetune,
    Export,
    Generate,
    Evaluate,
    Run,
    Prepare,
    RuntimeExport,
    Tokenize,
    /// The Serve tab's HTTP server. Stopped by `serve_stop`, which waits for it to end, not by
    /// `cancel_job`; the slot only makes a second start fail at once.
    Serve,
}

impl Job {
    /// "a training job" in "a training job is already running".
    pub(super) fn noun(self) -> &'static str {
        match self {
            Job::Train => "a training job",
            Job::Finetune => "a fine-tuning job",
            Job::Export => "an export job",
            Job::Generate => "a generation job",
            Job::Evaluate => "an evaluation job",
            Job::Run => "a GGUF run",
            Job::Prepare => "a dataset preparation",
            Job::RuntimeExport => "an Ollama / LM Studio export",
            Job::Tokenize => "a tokenizing job",
            Job::Serve => "a model server",
        }
    }
}

/// The slots. Cloning shares them (the state holds one, each running task another).
#[derive(Clone, Default)]
pub struct Jobs(pub(super) Arc<Mutex<HashMap<Job, StopCondition>>>);

impl Jobs {
    /// Take the slot of `kind`, or fail if a job of that kind is already running.
    pub fn start(&self, kind: Job) -> Result<JobGuard, String> {
        let mut slots = crate::infra::lock(&self.0);
        if slots.contains_key(&kind) {
            return Err(format!("{} is already running", kind.noun()));
        }
        let stop = StopCondition::none();
        slots.insert(kind, stop.clone());
        Ok(JobGuard {
            jobs: self.clone(),
            kind,
            stop,
        })
    }

    /// Ask the running job of `kind` to stop. `false` when none is running.
    pub fn cancel(&self, kind: Job) -> bool {
        let slots = crate::infra::lock(&self.0);
        slots.get(&kind).is_some_and(|stop| {
            stop.cancel_flag()
                .store(true, std::sync::atomic::Ordering::Relaxed);
            true
        })
    }
}

/// A taken slot. Dropping it frees the slot.
pub struct JobGuard {
    pub(super) jobs: Jobs,
    pub(super) kind: Job,
    pub(super) stop: StopCondition,
}

impl JobGuard {
    /// The condition the engine polls (shares the cancel flag with `cancel_job`).
    pub fn stop(&self) -> &StopCondition {
        &self.stop
    }

    /// Has a cancel been requested?
    pub fn cancelled(&self) -> bool {
        self.stop.should_stop().is_some()
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        crate::infra::lock(&self.jobs.0).remove(&self.kind);
    }
}

/// Stop the running job of `kind` (`"train"`, `"finetune"`, `"export"`,
/// `"generate"`, `"evaluate"`, `"run"`, `"prepare"`, `"runtime_export"` or `"tokenize"`). Returns whether one was running.
#[tauri::command]
pub fn cancel_job(state: State<'_, AppState>, kind: Job) -> Result<bool, CmdError> {
    Ok(state.jobs.cancel(kind))
}
