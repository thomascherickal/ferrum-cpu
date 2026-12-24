use super::*;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum JobError {
    /// Expected model/input error (maps to HTTP 422).
    Model(String),
    /// Caught panic on the model thread or worker pool (maps to HTTP 500).
    Panic,
}

pub(crate) type Reply = oneshot::Sender<Result<Vec<Value>, JobError>>;

pub(crate) enum Job {
    Score(Vec<(String, String)>, Arc<AtomicBool>, Reply),
    Rolling(Vec<String>, Arc<AtomicBool>, Reply),
    Generate(Vec<GenRequest>, Reply),
    /// Test hook: panics on the model thread.
    #[cfg(test)]
    Panic(Reply),
    /// Test hook: a parallel-pool kernel (panics on the pool workers if `true`).
    #[cfg(test)]
    Pool(bool, Reply),
}

/// Apply `f` to every item, stopping at the first model error or when `cancel` is set.
pub(super) fn collect<T>(
    items: &[T],
    cancel: Option<&AtomicBool>,
    f: impl Fn(&T) -> ferrum_core::Result<Value>,
) -> Result<Vec<Value>, JobError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        out.push(f(item).map_err(|e| JobError::Model(e.to_string()))?);
    }
    Ok(out)
}

/// Turn a panic payload into a message (`&str`/`String` payloads only).
pub(super) fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Run `f`, converting a panic into [`JobError::Panic`] so the model thread survives.
pub(super) fn guarded(
    f: impl FnOnce() -> Result<Vec<Value>, JobError>,
) -> Result<Vec<Value>, JobError> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        eprintln!("ferrum-serve: model panicked: {}", panic_message(&*p));
        Err(JobError::Panic)
    })
}

/// Answer one job on the model thread.
pub(super) fn handle(model: &Backend, job: Job) {
    let (reply, result) = match job {
        Job::Score(reqs, cancel, reply) => (
            reply,
            guarded(|| collect(&reqs, Some(&cancel), |(c, k)| model.score(c, k))),
        ),
        Job::Rolling(texts, cancel, reply) => (
            reply,
            guarded(|| collect(&texts, Some(&cancel), |t| model.score_rolling(t))),
        ),
        Job::Generate(reqs, reply) => (
            reply,
            guarded(|| collect(&reqs, None, |g| model.generate(g))),
        ),
        #[cfg(test)]
        Job::Panic(reply) => (reply, guarded(|| panic!("boom"))),
        #[cfg(test)]
        Job::Pool(fail, reply) => (
            reply,
            guarded(|| {
                let out = ferrum_core::parallel::run(512, 4, move |r0, r1, b| {
                    assert!(!fail, "kernel boom");
                    b[..(r1 - r0) * 4].fill(1.0);
                });
                Ok(vec![serde_json::json!(out.iter().sum::<f32>())])
            }),
        ),
    };
    let _ = reply.send(result);
}
