use super::*;

/// The error for an optional key that is present with another type.
pub(super) fn wrong_type(key: &str) -> InferError {
    bad(format!(
        "checkpoint key 'ferrum.ckpt.{key}' has the wrong type"
    ))
}

pub(crate) fn get_usize(g: &Gguf, name: &str) -> Result<usize> {
    g.meta(&format!("ferrum.ckpt.{name}"))
        .and_then(MetaValue::as_usize)
        .ok_or_else(|| missing(name))
}

pub(crate) fn get_u64(g: &Gguf, name: &str) -> Result<u64> {
    match g.meta(&format!("ferrum.ckpt.{name}")) {
        Some(MetaValue::U64(v)) => Ok(*v),
        _ => Err(missing(name)),
    }
}

/// An optional `u64` array: `None` when the key is absent (an older checkpoint), an error
/// when it is there with another type.
pub(crate) fn get_u64s<'a>(g: &'a Gguf, name: &str) -> Result<Option<&'a [u64]>> {
    match g.meta(&format!("ferrum.ckpt.{name}")) {
        None => Ok(None),
        Some(MetaValue::Nums(NumArray::U64(v))) => Ok(Some(v)),
        Some(_) => Err(wrong_type(name)),
    }
}

/// An optional string: `None` when the key is absent, an error when it has another type.
pub(crate) fn get_str(g: &Gguf, name: &str) -> Result<Option<String>> {
    match g.meta(&format!("ferrum.ckpt.{name}")) {
        None => Ok(None),
        Some(MetaValue::String(v)) => Ok(Some(v.clone())),
        Some(_) => Err(wrong_type(name)),
    }
}

pub(crate) fn get_bool(g: &Gguf, name: &str) -> Result<bool> {
    match g.meta(&format!("ferrum.ckpt.{name}")) {
        Some(MetaValue::Bool(v)) => Ok(*v),
        _ => Err(missing(name)),
    }
}

/// Tensor `name`, checked to be exactly `n` F32 values (type and shape).
pub(crate) fn f32_tensor<'a>(g: &'a Gguf, name: &str, n: usize) -> Result<&'a TensorInfo> {
    let t = g
        .tensor(name)
        .ok_or_else(|| bad(format!("checkpoint is missing tensor '{name}'")))?;
    if t.ggml_type != GGML_F32 || t.dims != [n as u64] {
        return Err(bad(format!(
            "checkpoint tensor '{name}' has dims {:?} (type {}), expected {n} F32 values",
            t.dims, t.ggml_type
        )));
    }
    Ok(t)
}

/// Tensor `name` as exactly `n` F32 values (checks type and shape).
pub(crate) fn get_f32(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    g.dequantize(f32_tensor(g, name, n)?)
}

/// Test helper: re-emit a GGUF container after `edit` has mutated its
/// metadata, optionally dropping one tensor. Tensors are copied as F32.
#[cfg(test)]
pub(crate) fn rewrite(
    bytes: &[u8],
    edit: impl FnOnce(&mut std::collections::BTreeMap<String, MetaValue>),
    drop_tensor: Option<&str>,
) -> Vec<u8> {
    let mut g = Gguf::parse(bytes.to_vec()).unwrap();
    edit(&mut g.metadata);
    let mut b = GgufBuilder::new();
    for (k, v) in &g.metadata {
        b.meta(k, v.clone());
    }
    for t in g
        .tensors
        .iter()
        .filter(|t| Some(t.name.as_str()) != drop_tensor)
    {
        let data = g.dequantize(t).unwrap();
        let raw = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.tensor(&t.name, &t.dims, GGML_F32, raw);
    }
    b.into_bytes()
}
