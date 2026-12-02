use super::*;

/// The open splits and everything counted while documents stream through [`build`](super::build).
pub(super) struct Tally {
    pub(super) splits: [Split; 3],
    pub(super) val_cut: u64,
    pub(super) test_cut: u64,
    pub(super) clean_opts: CleanOptions,
    pub(super) rejected: BTreeMap<&'static str, u64>,
    pub(super) lossy_repaired: u64,
    pub(super) seen: HashSet<[u8; 16]>,
    pub(super) uniq: HashSet<char>,
    pub(super) lines: u64,
    pub(super) words: u64,
}

impl Tally {
    /// Create the three `*.part` split files and the empty counters.
    pub(super) fn new(o: &PrepareOptions, out: &Path) -> Result<Self, String> {
        let splits = [
            Split::create(out, "train")?,
            Split::create(out, "val")?,
            Split::create(out, "test")?,
        ];
        let val_cut = (o.val_frac * 10_000.0).round() as u64;
        let test_cut = val_cut + (o.test_frac * 10_000.0).round() as u64;
        let clean_opts = CleanOptions {
            strip_gutenberg: false,
            lowercase: o.lowercase,
            collapse_whitespace: true,
            normalize_punctuation: true,
            strip_control_chars: true,
            max_chars: None,
        };
        let rejected: BTreeMap<&str, u64> = [
            "duplicate",
            "empty",
            "invalid_utf8",
            "too_long",
            "too_short",
        ]
        .map(|k| (k, 0))
        .into();
        let lossy_repaired = 0u64; // kept documents that had bytes replaced (--lossy)
        let seen: HashSet<[u8; 16]> = HashSet::new();
        let uniq: HashSet<char> = HashSet::new();
        let (lines, words) = (0u64, 0u64);
        Ok(Self {
            splits,
            val_cut,
            test_cut,
            clean_opts,
            rejected,
            lossy_repaired,
            seen,
            uniq,
            lines,
            words,
        })
    }
}
