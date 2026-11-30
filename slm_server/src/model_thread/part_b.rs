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
