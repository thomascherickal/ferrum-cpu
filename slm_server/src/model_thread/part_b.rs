use super::*;

/// Run `load` on a dedicated thread and answer jobs there until every sender is dropped.
/// The thread must build the model itself: `GenerativeSLM` is not `Send`. A loader that
/// fails or panics is a startup error.
pub(crate) fn spawn(
    load: impl FnOnce() -> Result<(Backend, Info), String> + Send + 'static,
) -> Result<Spawned, String> {
    // ponytail: unbounded job queue; fine for a loopback server with one serial
    // client (LightEval). Use a bounded channel + 503 if exposed to many clients.
    let (tx, rx) = mpsc::channel::<Job>();
    let alive = Arc::new(());
    let weak = Arc::downgrade(&alive);
    let (ready_tx, ready_rx) = mpsc::channel::<Result<Info, String>>();
    let spawn_res = std::thread::Builder::new()
        .name("ferrum-model".into())
        .spawn(move || {
            let _alive = alive;
            let model = match load() {
                Ok((m, info)) => {
                    let _ = ready_tx.send(Ok(info));
                    m
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            for job in rx {
                handle(&model, job);
            }
        });
    crate::fmt_err(spawn_res, "cannot spawn model thread")?;
    let info = ready_rx
        .recv()
        .map_err(|_| "model thread died while loading".to_string())??;
    Ok((tx, info, weak))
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
