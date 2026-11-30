use super::*;

/// Smallest gap between two throttled events, in milliseconds.
pub const INTERVAL_MS: u64 = 100;

/// Lets an event through when none went out yet or `INTERVAL_MS` has passed since the last.
pub struct Throttle<'a> {
    pub(super) clock: Box<dyn FnMut() -> u64 + 'a>,
    pub(super) last: Option<u64>,
}

impl<'a> Throttle<'a> {
    /// `clock` returns the elapsed milliseconds (any monotonic source).
    pub fn new(clock: impl FnMut() -> u64 + 'a) -> Self {
        Throttle {
            clock: Box::new(clock),
            last: None,
        }
    }

    /// A throttle on the real clock, counting from now.
    pub fn wall() -> Throttle<'static> {
        let t0 = std::time::Instant::now();
        Throttle::new(move || t0.elapsed().as_millis() as u64)
    }

    /// True when an event may go out now (and records that it did).
    pub fn ready(&mut self) -> bool {
        let now = (self.clock)();
        if self
            .last
            .is_some_and(|l| now.saturating_sub(l) < INTERVAL_MS)
        {
            return false;
        }
        self.last = Some(now);
        true
    }
}

/// Download progress: `update` is throttled to one event per 100 ms, `finish` always goes
/// out. The sink receives `(bytes so far, total if the server said)`.
pub(crate) struct Progress<'a> {
    pub(super) throttle: Throttle<'a>,
    pub(super) sink: Box<dyn FnMut(u64, Option<u64>) + 'a>,
}

impl<'a> Progress<'a> {
    pub(crate) fn new(throttle: Throttle<'a>, sink: impl FnMut(u64, Option<u64>) + 'a) -> Self {
        Progress {
            throttle,
            sink: Box::new(sink),
        }
    }

    /// Reports nothing.
    #[cfg(test)]
    pub(crate) fn silent() -> Progress<'static> {
        Progress::new(Throttle::wall(), |_, _| {})
    }

    /// Emits `download-progress {id, bytes, total}` for `id` on the real clock.
    pub(crate) fn events<R: Runtime>(app: AppHandle<R>, id: String) -> Progress<'static> {
        Progress::new(Throttle::wall(), move |bytes, total| {
            let _ = app.emit(
                "download-progress",
                serde_json::json!({ "id": id, "bytes": bytes, "total": total }),
            );
        })
    }

    pub(crate) fn update(&mut self, bytes: u64, total: Option<u64>) {
        if self.throttle.ready() {
            (self.sink)(bytes, total);
        }
    }

    pub(crate) fn finish(&mut self, bytes: u64) {
        (self.sink)(bytes, Some(bytes));
    }
}

/// A reader that reports the running byte count after every read.
pub(crate) struct Tap<'p, 'a, R> {
    pub(super) inner: R,
    pub(super) bytes: u64,
    pub(super) total: Option<u64>,
    pub(super) progress: &'p mut Progress<'a>,
}
