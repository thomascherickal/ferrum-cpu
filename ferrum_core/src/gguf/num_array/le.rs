//! Little-endian byte-array helper for the element decoders.

/// The first `N` bytes of `b` as an array (`b` has exactly `N` bytes: a `chunks_exact` chunk).
pub(super) fn le<const N: usize>(b: &[u8]) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(b);
    a
}
