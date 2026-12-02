/// Values that stress counts, sizes and offsets.
pub(crate) const U64S: [u64; 14] = [
    0,
    1,
    2,
    7,
    0xFF,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    1 << 32,
    (1 << 32) + 5,
    1 << 40,
    1 << 62,
    1 << 63,
    u64::MAX,
];

pub(crate) struct Xs(pub(crate) u64);

impl Xs {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}
