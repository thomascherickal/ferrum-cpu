use super::*;

impl<'p, 'a, R> Tap<'p, 'a, R> {
    /// Wraps `inner`; `total` is the size the server announced, if any.
    pub(crate) fn new(inner: R, total: Option<u64>, progress: &'p mut Progress<'a>) -> Self {
        Tap {
            inner,
            bytes: 0,
            total,
            progress,
        }
    }
}

impl<R: Read> Read for Tap<'_, '_, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes += n as u64;
        self.progress.update(self.bytes, self.total);
        Ok(n)
    }
}
