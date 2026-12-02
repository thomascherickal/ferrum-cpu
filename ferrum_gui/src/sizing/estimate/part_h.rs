use super::*;

pub(super) fn serve(mut d: Draft, p: &JobParams) -> Estimate {
    let Some(file) = p.slm.as_ref().map(|s| s.file_bytes as f64) else {
        d.note("Pick a model file to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    d.note(format!(
        "Starting reads the file at an assumed {:.0} MB/s and hashes it (SHA-256, about {:.0} MB/s assumed) for /v1/info, then opens the port. Nothing is estimated for the requests themselves: each one costs what Generate or Evaluate costs for the same text.",
        DISK_BYTES_PER_S / 1e6,
        SHA256_BYTES_PER_S / 1e6
    ));
    d.note("The model stays in RAM until you press Stop; the file bytes are held while it loads, so the peak is assumed to be about twice the file size.");
    let secs = 0.05 + file / DISK_BYTES_PER_S + file / SHA256_BYTES_PER_S;
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(Some(secs), (0.5, 5.0), Some(2.0 * file), limit)
}

pub(super) fn tokenize(mut d: Draft, p: &JobParams, speed: f64) -> Estimate {
    let Some(bytes) = p.input_bytes else {
        d.note("Add an input file or folder to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    d.threads = 1;
    let secs = 0.05 + bytes as f64 / (TOKENIZE_BYTES_PER_S * speed);
    d.note(format!(
        "{:.1} MB of text at about {:.0} MB/s on one thread (a 1,024-token vocabulary measured; a larger one is a little slower).",
        bytes as f64 / 1e6,
        TOKENIZE_BYTES_PER_S / 1e6 * speed
    ));
    d.note("Streams in 1 MiB chunks and writes the ids as it goes, so RAM does not grow with the corpus; the token file is about 2 bytes per token (4 above 32,768 tokens in the vocabulary), roughly 0.6 times the text.");
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(Some(secs), (0.5, 2.5), Some(16e6), limit)
}

pub(super) fn runtime_export(mut d: Draft, p: &JobParams) -> Estimate {
    let bytes = p.slm.as_ref().map_or(0, |s| s.file_bytes) as f64;
    match p.target.as_str() {
        "modelfile" => {
            d.note("Reads the model header and writes a few lines of text; no tool is started.");
            d.done(Some(0.05), (0.5, 20.0), None, None)
        }
        "lmstudio" => {
            d.note("`lms import -l` links the file (nothing is copied), then `lms ls --json` is polled for up to 15 s while LM Studio indexes it; it needs the `lms` tool, found by the field, FERRUM_LMS, PATH, then the default install location.");
            d.done(Some(1.0), (0.5, LMS_LISTING_WAIT_S + 1.0), None, None)
        }
        _ => {
            d.note(format!(
                "`ollama create` reads and hashes the file at an assumed {:.0} MB/s (not measured) and needs the Ollama server running (`ollama serve`); it cannot be stopped once it has started.",
                OLLAMA_CREATE_BYTES_PER_S / 1e6
            ));
            d.done(
                Some(1.0 + bytes / OLLAMA_CREATE_BYTES_PER_S),
                (0.5, 5.0),
                None,
                None,
            )
        }
    }
}

pub(super) fn prepare(mut d: Draft, p: &JobParams, speed: f64) -> Estimate {
    let Some(bytes) = p.input_bytes else {
        d.note("Add an input file or folder to get an estimate.");
        return d.done(None, (1.0, 1.0), None, None);
    };
    d.threads = 1;
    let secs = 0.05 + bytes as f64 / (PREPARE_BYTES_PER_S * speed);
    d.note(format!(
        "{:.1} MB of input at about {:.0} MB/s on one thread (cleaning, hashing and splitting are serial); NFKC, lowercase and dedup make it slower.",
        bytes as f64 / 1e6,
        PREPARE_BYTES_PER_S / 1e6 * speed
    ));
    d.note("Streams in 1 MiB chunks, so RAM does not grow with the corpus; a file without the document separator is one document and is held whole (a few times over while cleaning).");
    // 7 MB measured on 22.5 MB; the dedup set holds 16 bytes per kept document.
    let peak = 16e6 + bytes as f64 / 30.0;
    let limit = d.hw.ram_available_mb.map(|a| a as f64 * GGUF_RAM_FRACTION);
    d.done(Some(secs), (0.5, 2.5), Some(peak), limit)
}
