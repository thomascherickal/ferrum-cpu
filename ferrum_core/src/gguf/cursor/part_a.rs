use super::*;

/// Little-endian cursor over the GGUF byte stream.
pub(in super::super) struct Cur<'a> {
    pub(in super::super) b: &'a [u8],
    pub(in super::super) pos: usize,
    /// Size of the whole file `b` is (a prefix of). A read past it is final
    /// ("truncated"); a read past `b` but within it means "need a longer prefix".
    pub(in super::super) total: usize,
}

impl<'a> Cur<'a> {
    pub(in super::super) fn new(b: &'a [u8]) -> Self {
        Self::with_total(b, b.len())
    }
    pub(in super::super) fn with_total(b: &'a [u8], total: usize) -> Self {
        Self { b, pos: 0, total }
    }
    pub(in super::super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| fmt("offset overflow"))?;
        if end > self.total {
            return Err(fmt(&format!(
                "GGUF truncated at +{}: need {n} bytes, file has {}",
                self.pos, self.total
            )));
        }
        if end > self.b.len() {
            return Err(fmt(&format!("GGUF EOF at +{}: need {n}", self.pos)));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    pub(in super::super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub(in super::super) fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    pub(in super::super) fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub(in super::super) fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    pub(in super::super) fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    pub(in super::super) fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    pub(in super::super) fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    pub(in super::super) fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    pub(in super::super) fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub(in super::super) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// A GGUF string: `u64` byte length followed by UTF-8 bytes.
    pub(in super::super) fn string(&mut self) -> Result<String> {
        let n = to_usize(self.u64()?);
        let s = self.take(n)?;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
}

/// A file-supplied `u64` as a `usize`, saturating: on a 32-bit target (wasm32) `as usize` would
/// wrap a hostile 2^32 + 5 into 5 and parse garbage instead of failing as "too large".
pub(in super::super) fn to_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

pub(in super::super) fn fmt(msg: &str) -> InferError {
    InferError::Format(msg.to_string())
}
