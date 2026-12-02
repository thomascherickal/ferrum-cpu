use super::*;

// ── The estimate ─────────────────────────────────────────────────────────────

/// Estimate time and RAM for one job. Pure; see the module docs for the model.
pub fn estimate(
    kind: JobKind,
    p: &JobParams,
    hw: &HardwareInfo,
    bench: Option<&Throughput>,
) -> Estimate {
    let mut d = Draft::new(kind, hw, bench);
    let (speed, bw_speed) = machine_speed(bench);
    d.threads = effective_threads(p.threads, hw);
    match kind {
        JobKind::Instant => {
            let mut e = d.done(Some(0.0), (1.0, 1.0), None, None);
            e.notes.clear();
            e
        }
        JobKind::Capability => {
            d.note("A fixed micro-benchmark of about 1 to 2 seconds (Manual 10.3); one core, then a short matmul.");
            d.done(Some(1.5), (0.7, 2.0), None, None)
        }
        JobKind::GgufInfo => {
            d.note("Reads only the file header.");
            d.done(Some(0.05), (0.5, 20.0), None, None)
        }
        JobKind::ModelInfo | JobKind::LoadFile => {
            let bytes = match kind {
                JobKind::ModelInfo => p.slm.as_ref().map(|s| s.file_bytes),
                _ => p.text_bytes,
            };
            d.note(format!(
                "Reading the file at an assumed {:.0} MB/s.",
                DISK_BYTES_PER_S / 1e6
            ));
            let secs = 0.02 + bytes.unwrap_or(0) as f64 / DISK_BYTES_PER_S;
            d.done(Some(secs), (0.5, 5.0), None, None)
        }
        JobKind::CleanText => {
            let n = if p.text_chars > 0 {
                p.text_chars as f64
            } else {
                0.0
            };
            d.note(format!(
                "Cleaning at about {:.0} MB/s of text.",
                CLEAN_BYTES_PER_S / 1e6
            ));
            d.done(
                Some(0.01 + n / CLEAN_BYTES_PER_S / speed),
                (0.5, 5.0),
                None,
                None,
            )
        }
        JobKind::Download => {
            let size = if p.max_mb > 0.0 {
                d.note("Stops at the Max MB cap; a smaller file finishes sooner.");
                p.max_mb * 1e6
            } else {
                d.note("File size unknown: assuming 50 MB.");
                50e6
            };
            d.note(format!(
                "Depends on your connection: assumes {:.0} MB/s (40 Mbit/s); a slow link can be 5x slower.",
                NET_BYTES_PER_S / 1e6
            ));
            d.done(Some(size / NET_BYTES_PER_S), (0.25, 5.0), None, None)
        }
        JobKind::Train => train(d, p, speed),
        JobKind::Generate => generate(d, p, speed),
        JobKind::Evaluate => evaluate(d, p, speed),
        JobKind::GgufRun => gguf_run(d, p, speed, bw_speed),
        JobKind::GgufFinetune => finetune(d, p, speed),
        JobKind::GgufExport => export(d, p),
        JobKind::Prepare => prepare(d, p, speed),
        JobKind::RuntimeExport => runtime_export(d, p),
        JobKind::Tokenize => tokenize(d, p, speed),
        JobKind::Serve => serve(d, p),
    }
}
