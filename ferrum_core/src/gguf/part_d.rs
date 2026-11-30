use super::*;

impl Gguf {
    /// Read and parse a GGUF file from disk **fully into memory**. Convenient for
    /// small files and tests; for large checkpoints prefer [`Gguf::open`], which
    /// streams tensor data from disk instead of holding the whole file resident.
    pub fn from_path(path: &str) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::parse(bytes)
    }

    /// Open a GGUF file in **streamed** mode (G-mmap): parse only the header
    /// prefix into memory and keep the file open, reading each tensor's bytes on
    /// demand during [`Self::dequantize`] / [`Self::load_llama`]. Peak resident
    /// memory for the parse step is the header (typically a few MB), not the
    /// whole multi-GB file. The prefix is grown geometrically until the header
    /// fits, so tensor *data* is never read here.
    pub fn open(path: &str) -> Result<Self> {
        let mut file = File::open(path)?;
        let len = to_usize(file.metadata()?.len());
        let mut cap = (1usize << 20).min(len.max(1)); // start at 1 MiB
        loop {
            file.seek(SeekFrom::Start(0))?;
            let mut prefix = vec![0u8; cap];
            let got = read_fully(&mut file, &mut prefix)?;
            prefix.truncate(got);
            match parse_header(&prefix, len) {
                Ok((version, metadata, tensors, data_offset)) => {
                    if data_offset > len {
                        return Err(fmt("GGUF tensor-data section begins past EOF"));
                    }
                    check_extents(&tensors, len - data_offset)?;
                    return Ok(Self {
                        version,
                        metadata,
                        tensors,
                        data_offset,
                        source: Source::Streamed {
                            file: Mutex::new(file),
                            len,
                        },
                    });
                }
                // The header didn't fit in the prefix yet: read a bigger one.
                Err(ref e) if cap < len && is_truncation(e) => {
                    cap = cap.saturating_mul(2).min(len);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Parse GGUF from an owned byte buffer (held resident; see [`Self::open`]
    /// for the streamed alternative).
    pub fn parse(bytes: Vec<u8>) -> Result<Self> {
        let (version, metadata, tensors, data_offset) = parse_header(&bytes, bytes.len())?;
        if data_offset > bytes.len() {
            return Err(fmt("GGUF tensor-data section begins past EOF"));
        }
        check_extents(&tensors, bytes.len() - data_offset)?;
        Ok(Self {
            version,
            metadata,
            tensors,
            data_offset,
            source: Source::Memory(bytes),
        })
    }

    /// The model architecture string (`general.architecture`), e.g. `"llama"`.
    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
    }

    /// Look up a metadata value by exact key.
    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    /// Absolute byte offset of the (aligned) tensor-data section; a tensor's
    /// `offset` is relative to it. Lets a streaming reader seek into the data.
    pub(crate) fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Size of the whole file in bytes: the bound for metadata-sized
    /// allocations that no single tensor accounts for.
    pub(crate) fn file_len(&self) -> usize {
        match &self.source {
            Source::Memory(b) => b.len(),
            Source::Streamed { len, .. } => *len,
        }
    }
}
