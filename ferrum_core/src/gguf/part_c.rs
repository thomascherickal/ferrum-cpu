use super::*;

impl TensorInfo {
    /// Total element count (product of dimensions). Saturates at `usize::MAX`
    /// instead of overflowing, so a malicious dims table cannot panic a debug
    /// build (or truncate on 32-bit); the impossible size then fails the
    /// checked sizing in `type_nbytes` with a clean error rather than wrapping.
    pub fn num_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| {
            acc.saturating_mul(usize::try_from(d).unwrap_or(usize::MAX))
        })
    }
}

/// Where a [`Gguf`]'s tensor data lives. `Memory` holds the whole file (the
/// `from_path`/`parse` path); `Streamed` keeps only an open file handle and
/// reads each tensor's bytes on demand (the `open` path — see [`Gguf::open`]),
/// so peak RAM during import is one tensor at a time, not the whole multi-GB
/// file. No `mmap` (that needs `unsafe`); a plain `File` + `seek` + `read`,
/// guarded by a `Mutex` so reads work through a shared `&self`.
pub(super) enum Source {
    Memory(Vec<u8>),
    Streamed { file: Mutex<File>, len: usize },
}

/// A parsed GGUF file: metadata, tensor directory, and a handle to the tensor
/// data (in memory or streamed from disk — see `Source`).
pub struct Gguf {
    /// GGUF format version from the header.
    pub version: u32,
    /// Metadata key/value table, sorted by key.
    pub metadata: BTreeMap<String, MetaValue>,
    /// Tensor directory entries.
    pub tensors: Vec<TensorInfo>,
    /// Absolute byte offset where the (aligned) tensor-data section begins.
    pub(super) data_offset: usize,
    pub(super) source: Source,
}
