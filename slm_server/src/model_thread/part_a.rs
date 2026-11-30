use super::*;

pub(crate) type Reply = oneshot::Sender<Result<Vec<Value>, String>>;

pub(crate) enum Job {
    Score(Vec<(String, String)>, Reply),
    Rolling(Vec<String>, Reply),
    Generate(Vec<GenRequest>, Reply),
    /// Test hook: panics on the model thread.
    #[cfg(test)]
    Panic(Reply),
    /// Test hook: a parallel-pool kernel (panics on the pool workers if `true`).
    #[cfg(test)]
    Pool(bool, Reply),
}

/// Apply `f` to every item, stopping at the first model error.
pub(super) fn collect<T>(
    items: &[T],
    f: impl Fn(&T) -> ferrum_core::Result<Value>,
) -> Result<Vec<Value>, String> {
    items
        .iter()
        .map(f)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())
}

/// Turn a panic payload into a message (`&str`/`String` payloads only).
pub(super) fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

/// Run `f`, converting a panic into an error so the model thread survives.
pub(super) fn guarded(
    f: impl FnOnce() -> Result<Vec<Value>, String>,
) -> Result<Vec<Value>, String> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        Err(format!(
            "internal error: model panicked: {}",
            panic_message(&*p)
        ))
    })
}

/// Answer one job on the model thread.
pub(super) fn handle(model: &Backend, job: Job) {
    let (reply, result) = match job {
        Job::Score(reqs, reply) => (
            reply,
            guarded(|| collect(&reqs, |(c, k)| model.score(c, k))),
        ),
        Job::Rolling(texts, reply) => (
            reply,
            guarded(|| collect(&texts, |t| model.score_rolling(t))),
        ),
        Job::Generate(reqs, reply) => (reply, guarded(|| collect(&reqs, |g| model.generate(g)))),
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

/// The job channel, the model's info, and a liveness flag (dead once the thread exits).
pub(crate) type Spawned = (mpsc::Sender<Job>, Info, Weak<()>);

/// Load Ferrum model-file `bytes` on a dedicated thread (see [`spawn`]).
pub(crate) fn spawn_model_thread(bytes: Vec<u8>) -> Result<Spawned, String> {
    spawn(move || load(ModelFile::Ferrum(bytes)))
}

/// [`spawn_model_thread`] with the loader injected (a test seam for load failures and panics).
#[cfg(test)]
pub(super) fn spawn_with(
    bytes: Vec<u8>,
    load: impl FnOnce(&[u8]) -> ferrum_core::Result<ferrum_core::GenerativeSLM> + Send + 'static,
) -> Result<Spawned, String> {
    spawn(move || {
        let m = load(&bytes).map_err(|e| e.to_string())?;
        let info = crate::info::info_for(&m, &bytes);
        Ok((Backend::Ferrum(m), info))
    })
}
