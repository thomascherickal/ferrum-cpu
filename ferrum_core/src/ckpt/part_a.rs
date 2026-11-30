use super::*;

/// Checkpoint layout version written under `ferrum.ckpt.version`.
pub(super) const VERSION: u32 = 1;

pub(super) fn bad(msg: String) -> InferError {
    InferError::Format(msg)
}

/// A builder primed with the architecture and layout version.
pub(crate) fn begin(arch: &str) -> GgufBuilder {
    let mut b = GgufBuilder::new();
    b.meta("general.architecture", MetaValue::String(arch.into()));
    b.meta("ferrum.ckpt.version", MetaValue::U32(VERSION));
    b
}

pub(crate) fn put_u32(b: &mut GgufBuilder, name: &str, v: usize) {
    b.meta(&format!("ferrum.ckpt.{name}"), MetaValue::U32(v as u32));
}

pub(crate) fn put_u64(b: &mut GgufBuilder, name: &str, v: u64) {
    b.meta(&format!("ferrum.ckpt.{name}"), MetaValue::U64(v));
}

pub(crate) fn put_u64s(b: &mut GgufBuilder, name: &str, v: &[u64]) {
    b.meta(
        &format!("ferrum.ckpt.{name}"),
        NumArray::U64(v.to_vec()).into_meta(),
    );
}

pub(crate) fn put_str(b: &mut GgufBuilder, name: &str, v: &str) {
    b.meta(&format!("ferrum.ckpt.{name}"), MetaValue::String(v.into()));
}

pub(crate) fn put_bool(b: &mut GgufBuilder, name: &str, v: bool) {
    b.meta(&format!("ferrum.ckpt.{name}"), MetaValue::Bool(v));
}

/// One parameter's weights and both Adam moments as three F32 tensors.
pub(crate) fn put_param(b: &mut GgufBuilder, i: usize, data: &[f32], m: &[f32], v: &[f32]) {
    for (suffix, xs) in [("data", data), ("m", m), ("v", v)] {
        let bytes = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.tensor(
            &format!("p{i}.{suffix}"),
            &[xs.len() as u64],
            GGML_F32,
            bytes,
        );
    }
}

/// Parse checkpoint bytes and validate the container: old-format magic ->
/// pointed error, GGUF parse, architecture, layout version. Copies `bytes`;
/// callers that own the buffer use [`open_owned`] and skip the copy.
pub(crate) fn open(bytes: &[u8], old_magic: &[u8; 4], arch: &str) -> Result<Gguf> {
    open_owned(bytes.to_vec(), old_magic, arch)
}

/// [`open`] taking ownership of the checkpoint bytes, so a multi-GB `.flck`
/// that was just read from disk is parsed in place (no second copy).
pub(crate) fn open_owned(bytes: Vec<u8>, old_magic: &[u8; 4], arch: &str) -> Result<Gguf> {
    if bytes.starts_with(old_magic) {
        return Err(bad(format!(
            "pre-GGUF checkpoint ({}); it cannot be resumed — retrain or start a new checkpoint",
            String::from_utf8_lossy(old_magic)
        )));
    }
    let g = Gguf::parse(bytes)?;
    match g.architecture() {
        Some(a) if a == arch => {}
        other => {
            return Err(bad(format!(
                "not a {arch} checkpoint (general.architecture = {other:?})"
            )))
        }
    }
    let version = get_usize(&g, "version")?;
    if version != VERSION as usize {
        return Err(bad(format!("unsupported checkpoint version {version}")));
    }
    // Every tensor must lie inside the file, so file size bounds all later
    // sizing (checked arithmetic inside `tensor_bytes`).
    for t in &g.tensors {
        g.tensor_bytes(t)?;
    }
    Ok(g)
}

pub(super) fn missing(key: &str) -> InferError {
    bad(format!(
        "checkpoint key 'ferrum.ckpt.{key}' missing or of the wrong type"
    ))
}
