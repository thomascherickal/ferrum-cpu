use super::*;

impl GgufBuilder {
    /// An empty builder with no metadata or tensors and the default GGUF alignment.
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: DEFAULT_ALIGNMENT as usize,
        }
    }

    /// Append a metadata key/value pair; written in call order.
    pub fn meta(&mut self, key: &str, val: MetaValue) -> &mut Self {
        self.metadata.push((key.to_string(), val));
        self
    }

    /// Append a tensor of the given dims, GGML type id and raw encoded bytes.
    /// Panics if a tensor with the same name was already added.
    pub fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, data: Vec<u8>) -> &mut Self {
        // Duplicate names would parse (readers resolve first-match) but the
        // file would be malformed; this is a caller bug, so refuse it (a real assert: it
        // must hold in release builds too, and the test below pins it).
        assert!(
            self.tensors.iter().all(|t| t.name != name),
            "GgufBuilder: duplicate tensor name '{name}'"
        );
        self.tensors.push(TensorOut {
            name: name.to_string(),
            dims: dims.to_vec(),
            ggml_type,
            data,
        });
        self
    }

    /// Serialize the header, metadata, tensor infos and aligned data into a GGUF v3 file.
    pub fn into_bytes(self) -> Vec<u8> {
        let mut o = Vec::new();
        // Header.
        put_u32(&mut o, GGUF_MAGIC);
        put_u32(&mut o, 3); // version
        put_u64(&mut o, self.tensors.len() as u64);
        put_u64(&mut o, self.metadata.len() as u64);

        // Metadata KV table, in insertion order.
        for (k, v) in &self.metadata {
            put_str(&mut o, k);
            put_value(&mut o, v);
        }

        // Tensor directory. Offsets are relative to the (aligned) data section
        // and each is aligned to `self.alignment`.
        let mut running = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let off = align_up(running, self.alignment);
            offsets.push(off);
            running = off + t.data.len();
        }
        for (t, &off) in self.tensors.iter().zip(&offsets) {
            put_str(&mut o, &t.name);
            put_u32(&mut o, t.dims.len() as u32);
            for &d in &t.dims {
                put_u64(&mut o, d);
            }
            put_u32(&mut o, t.ggml_type);
            put_u64(&mut o, off as u64);
        }

        // Pad to the data-section start, then write each tensor at its offset.
        let data_start = align_up(o.len(), self.alignment);
        o.resize(data_start, 0);
        for (t, &off) in self.tensors.iter().zip(&offsets) {
            let abs = data_start + off;
            if o.len() < abs {
                o.resize(abs, 0); // inter-tensor alignment padding
            }
            o.extend_from_slice(&t.data);
        }
        o
    }

    /// Emit to a file (atomically — see `atomic_write`).
    pub fn write(self, path: &str) -> crate::error::Result<()> {
        let bytes = self.into_bytes();
        atomic_write(path, &bytes)
    }
}

pub(super) fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}
