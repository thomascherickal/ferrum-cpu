use super::*;

/// Validate the tensor directory against the data section (`avail` bytes),
/// so every tensor dim is bounded by the file:
/// - an empty tensor must be exactly 1-D `[0]` (how Ferrum writes an empty
///   parameter); a zero in a multi-dim shape would let the other dims claim
///   any size while costing no bytes;
/// - no tensor, even one of a type we cannot size, may claim more elements
///   than [`MAX_ELEMS_PER_BYTE`] · `avail`;
/// - sized tensors must lie inside the section and must not overlap. Valid
///   GGUF files never overlap (only alignment padding separates tensors), and
///   a hostile one that points many tensors at the same bytes would otherwise
///   make summed element counts quadratic in the file size.
///
/// Tensors whose byte size cannot be computed (unsupported type, ragged block
/// count) skip the extent check; their element count is still bounded above
/// and they fail cleanly when read.
pub(in super::super) fn check_extents(tensors: &[TensorInfo], avail: usize) -> Result<()> {
    let max_elems = avail.saturating_mul(MAX_ELEMS_PER_BYTE);
    let avail = avail as u64;
    let mut spans: Vec<(u64, u64, &str)> = Vec::new();
    for t in tensors {
        let n = t.num_elements();
        if n == 0 && t.dims != [0] {
            return Err(fmt(&format!(
                "tensor '{}' has empty shape {:?}; only a 1-D [0] tensor may be empty",
                t.name, t.dims
            )));
        }
        bounded(n, max_elems, &format!("tensor '{}' element count", t.name))?;
        let Ok(len) = type_nbytes(t.ggml_type, n) else {
            continue;
        };
        if len == 0 {
            continue;
        }
        let end = t
            .offset
            .checked_add(len as u64)
            .filter(|&e| e <= avail)
            .ok_or_else(|| fmt(&format!("tensor '{}' data runs past EOF", t.name)))?;
        spans.push((t.offset, end, &t.name));
    }
    spans.sort_unstable_by_key(|s| s.0);
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(fmt(&format!(
                "tensors '{}' and '{}' overlap",
                w[0].2, w[1].2
            )));
        }
    }
    Ok(())
}

/// Whether an error is the "ran off the end of the buffer" kind (vs. a real
/// format error). Used by [`Gguf::open`] to know when to read a larger prefix.
pub(in super::super) fn is_truncation(e: &InferError) -> bool {
    matches!(e, InferError::Format(m) if m.starts_with("GGUF EOF"))
}

/// Read into `buf` until it is full or EOF (handling short/interrupted reads).
/// Returns the number of bytes actually read.
pub(in super::super) fn read_fully<R: Read>(f: &mut R, buf: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match f.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(filled)
}
