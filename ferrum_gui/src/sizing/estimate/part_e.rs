use super::*;

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Estimate {
    pub kind: JobKind,
    /// Expected wall time; `None` when it cannot be estimated (see `notes`).
    pub seconds: Option<f64>,
    pub low_seconds: Option<f64>,
    pub high_seconds: Option<f64>,
    pub peak_ram_mb: Option<f64>,
    /// The RAM the app allows this job to use (its own guard), if known.
    pub ram_limit_mb: Option<f64>,
    pub ram_available_mb: Option<f64>,
    /// `false` only when the peak is known to exceed the limit.
    pub fits_in_ram: bool,
    /// Threads the estimate assumed.
    pub threads_used: usize,
    /// Always `false`: Ferrum does not use a GPU.
    pub uses_gpu: bool,
    pub notes: Vec<String>,
}

/// Builder for the result envelope.
pub(super) struct Draft<'a> {
    pub(super) kind: JobKind,
    pub(super) hw: &'a HardwareInfo,
    pub(super) threads: usize,
    pub(super) notes: Vec<String>,
}

impl<'a> Draft<'a> {
    pub(super) fn new(kind: JobKind, hw: &'a HardwareInfo, bench: Option<&Throughput>) -> Self {
        let mut notes = Vec::new();
        notes.push(match bench {
            Some(b) => {
                let (s, _) = machine_speed(Some(b));
                format!("Scaled by your Capable benchmark ({s:.2}x the reference CPU).")
            }
            None => "Rates measured on a 4-core Core i5-1135G7; run the Capable check to scale them to this machine.".into(),
        });
        Draft {
            kind,
            hw,
            threads: 1,
            notes,
        }
    }

    pub(super) fn note(&mut self, s: impl Into<String>) {
        self.notes.push(s.into());
    }

    /// Finish with a time (`ratio` = (low, high) multipliers) and optional RAM figures.
    pub(super) fn done(
        self,
        seconds: Option<f64>,
        ratio: (f64, f64),
        peak_bytes: Option<f64>,
        limit_mb: Option<f64>,
    ) -> Estimate {
        let mut notes = self.notes;
        let avail = self.hw.ram_available_mb.map(|m| m as f64);
        let peak_ram_mb = peak_bytes.map(mb);
        let limit = limit_mb.or(avail);
        let fits = match (peak_ram_mb, limit) {
            (Some(p), Some(l)) => p <= l,
            _ => true,
        };
        if avail.is_none() && peak_ram_mb.is_some() {
            notes.push(
                "Available RAM is unknown on this system, so the RAM check is skipped.".into(),
            );
        }
        notes.push("GPU: not used by Ferrum (CPU only).".into());
        Estimate {
            kind: self.kind,
            seconds,
            low_seconds: seconds.map(|s| s * ratio.0),
            high_seconds: seconds.map(|s| s * ratio.1),
            peak_ram_mb,
            ram_limit_mb: limit,
            ram_available_mb: avail,
            fits_in_ram: fits,
            threads_used: self.threads,
            uses_gpu: false,
            notes,
        }
    }
}
