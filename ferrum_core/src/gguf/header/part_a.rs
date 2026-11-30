use super::*;

/// `(version, metadata, tensor directory, absolute tensor-data offset)`.
pub(super) type ParsedHeader = (u32, BTreeMap<String, MetaValue>, Vec<TensorInfo>, usize);

/// Parse the header, metadata table, and tensor directory from a buffer that
/// contains at least the whole header region (it may be a prefix of a larger
/// file of `total` bytes — tensor data after `data_offset` is not required).
pub(in super::super) fn parse_header(b: &[u8], total: usize) -> Result<ParsedHeader> {
    let mut c = Cur::with_total(b, total);
    if c.u32()? != GGUF_MAGIC {
        return Err(fmt("not a GGUF file (bad magic)"));
    }
    let version = c.u32()?;
    if version != 2 && version != 3 {
        return Err(fmt(&format!(
            "unsupported GGUF version {version} (need 2 or 3)"
        )));
    }
    let tensor_count = to_usize(c.u64()?);
    let kv_count = to_usize(c.u64()?);

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = c.string()?;
        let vtype = c.u32()?;
        let value = read_value(&mut c, vtype)?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(tensor_count.min(4096));
    for _ in 0..tensor_count {
        let name = c.string()?;
        let n_dims = c.u32()? as usize;
        if n_dims > 8 {
            return Err(fmt(&format!(
                "tensor '{name}' has implausible {n_dims} dims"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_usize())
        .unwrap_or(to_usize(DEFAULT_ALIGNMENT));
    let data_offset = align_up(c.pos, alignment);
    Ok((version, metadata, tensors, data_offset))
}

/// The one bound every count read from a GGUF (a metadata int, a tensor dim,
/// an array length) must pass before it sizes an allocation or a loop: `n` may
/// not exceed `max`, what the file actually holds (its bytes, tensors or
/// metadata entries), so a few hostile bytes can never request more memory or
/// work than the file itself justifies.
pub(crate) fn bounded(n: usize, max: usize, what: &str) -> Result<usize> {
    if n > max {
        return Err(fmt(&format!(
            "GGUF {what} = {n} exceeds what the file can hold ({max})"
        )));
    }
    Ok(n)
}

/// Every GGML type spends at least one bit per element (the smallest, the
/// IQ1 formats, ~1.56), so `avail` bytes can hold at most `8 · avail` elements.
pub(super) const MAX_ELEMS_PER_BYTE: usize = 8;
