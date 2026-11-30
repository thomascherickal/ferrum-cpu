use super::*;

impl TokenFile {
    /// The EOS id that ends each document, if the tokenizer has one.
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// sha256 of the tokenizer file the ids were made with.
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    /// Bytes of scratch the reader currently holds (one window's worth at most so far).
    pub fn buffered_bytes(&self) -> usize {
        self.scratch.capacity()
    }

    /// Replace `out` with ids `start..start + len`. One seek and one read of `len * width`
    /// bytes; an id outside the vocabulary (a corrupt file) is an error.
    pub fn read_window(&mut self, start: usize, len: usize, out: &mut Vec<u32>) -> Result<()> {
        if start.checked_add(len).is_none_or(|e| e > self.tokens) {
            return Err(InferError::DimMismatch(format!(
                "token window {start}+{len} is past the {} tokens in the file",
                self.tokens
            )));
        }
        self.scratch.resize(len * self.width, 0);
        self.file.seek(SeekFrom::Start(
            self.data_start + (start * self.width) as u64,
        ))?;
        self.file.read_exact(&mut self.scratch)?;
        out.clear();
        if self.width == 2 {
            out.extend(
                self.scratch
                    .chunks_exact(2)
                    .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]]))),
            );
        } else {
            out.extend(
                self.scratch
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
        if let Some(pos) = out.iter().position(|&id| id as usize >= self.vocab_size) {
            return Err(bad(format!(
                "token {} is id {}, outside the vocabulary of {}",
                start + pos,
                out[pos],
                self.vocab_size
            )));
        }
        Ok(())
    }
}
