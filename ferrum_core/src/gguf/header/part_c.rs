#[cfg(test)]
use super::*;
/// Test helper: overwrite tensor `idx`'s directory offset inside a GGUF byte
/// buffer, to craft overlapping / reordered / out-of-range extents.
#[cfg(test)]
pub(crate) fn patch_tensor_offset(bytes: &mut [u8], idx: usize, off: u64) {
    let pos = {
        let mut c = Cur::new(bytes);
        c.u32().unwrap();
        c.u32().unwrap();
        let (n_tensors, n_kv) = (c.u64().unwrap(), c.u64().unwrap());
        for _ in 0..n_kv {
            c.string().unwrap();
            let vtype = c.u32().unwrap();
            read_value(&mut c, vtype).unwrap();
        }
        assert!((idx as u64) < n_tensors, "tensor index out of range");
        let mut pos = 0;
        for _ in 0..=idx {
            c.string().unwrap();
            for _ in 0..c.u32().unwrap() {
                c.u64().unwrap();
            }
            c.u32().unwrap();
            pos = c.pos;
            c.u64().unwrap();
        }
        pos
    };
    bytes[pos..pos + 8].copy_from_slice(&off.to_le_bytes());
}
