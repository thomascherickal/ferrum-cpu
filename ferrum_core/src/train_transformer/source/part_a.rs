use super::*;

/// A stored token id that widens to `usize` at the window boundary, so a corpus
/// can be held as `u32` (half the RAM) while the model code keeps using `usize`.
pub(crate) trait TokenId: Copy + Send + Sync {
    fn widen(self) -> usize;
}

impl TokenId for usize {
    fn widen(self) -> usize {
        self
    }
}

impl TokenId for u32 {
    fn widen(self) -> usize {
        self as usize
    }
}

/// A token stream the trainer cuts `(input, target)` windows from.
pub(crate) trait TokenSource {
    /// Number of tokens.
    fn len(&self) -> usize;

    /// Append to `input` the `t` ids at `start..start + t` and to `targets` the `t` ids at
    /// `start + 1..start + t + 1` (`start + t < len()`).
    fn cut(
        &mut self,
        start: usize,
        t: usize,
        input: &mut Vec<usize>,
        targets: &mut Vec<usize>,
    ) -> Result<()>;
}

impl<T: TokenId> TokenSource for &[T] {
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    fn cut(
        &mut self,
        start: usize,
        t: usize,
        input: &mut Vec<usize>,
        targets: &mut Vec<usize>,
    ) -> Result<()> {
        input.extend(self[start..start + t].iter().map(|&x| x.widen()));
        targets.extend(self[start + 1..start + t + 1].iter().map(|&x| x.widen()));
        Ok(())
    }
}

impl TokenSource for TokenFile {
    fn len(&self) -> usize {
        TokenFile::len(self)
    }

    /// One seek and one read of `t + 1` ids; memory is that window, not the corpus.
    fn cut(
        &mut self,
        start: usize,
        t: usize,
        input: &mut Vec<usize>,
        targets: &mut Vec<usize>,
    ) -> Result<()> {
        let mut w = Vec::with_capacity(t + 1);
        self.read_window(start, t + 1, &mut w)?;
        input.extend(w[..t].iter().map(|&x| x as usize));
        targets.extend(w[1..].iter().map(|&x| x as usize));
        Ok(())
    }
}

/// The first `len` tokens of another source: the training part of a train/validation split.
pub(crate) struct Prefix<'a, S: TokenSource> {
    pub(crate) inner: &'a mut S,
    pub(crate) len: usize,
}

impl<S: TokenSource> TokenSource for Prefix<'_, S> {
    fn len(&self) -> usize {
        self.len
    }

    fn cut(
        &mut self,
        start: usize,
        t: usize,
        input: &mut Vec<usize>,
        targets: &mut Vec<usize>,
    ) -> Result<()> {
        debug_assert!(start + t < self.len);
        self.inner.cut(start, t, input, targets)
    }
}
