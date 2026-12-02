//! Applying one merge: to a token sequence, and to the training pair index.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`,
/// scanning left to right.
pub(in crate::tokenizer) fn merge_pair(ids: &[u32], pair: (u32, u32), new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Merge `pair` into `new_id` in every word that holds it, updating the pair
/// counts, the pair-to-word index and the heap incrementally.
pub(super) fn apply_merge(
    words: &mut [(Vec<u32>, i64)],
    where_: &mut HashMap<(u32, u32), Vec<usize>>,
    counts: &mut HashMap<(u32, u32), i64>,
    heap: &mut BinaryHeap<(i64, Reverse<(u32, u32)>)>,
    pair: (u32, u32),
    new_id: u32,
) {
    let mut touched: HashMap<(u32, u32), i64> = HashMap::new();
    let mut wis = where_.remove(&pair).unwrap_or_default();
    wis.sort_unstable();
    wis.dedup();
    for wi in wis {
        let (ids, f) = &mut words[wi];
        if !ids.windows(2).any(|w| (w[0], w[1]) == pair) {
            continue; // stale index entry
        }
        for w in ids.windows(2) {
            *touched.entry((w[0], w[1])).or_insert(0) -= *f;
        }
        *ids = merge_pair(ids, pair, new_id);
        for w in ids.windows(2) {
            *touched.entry((w[0], w[1])).or_insert(0) += *f;
            // Only pairs involving the new token are new to this word.
            if w[0] == new_id || w[1] == new_id {
                where_.entry((w[0], w[1])).or_default().push(wi);
            }
        }
    }
    for (p, delta) in touched {
        if delta == 0 {
            continue;
        }
        let c = counts.entry(p).or_insert(0);
        *c += delta;
        if *c > 0 {
            heap.push((*c, Reverse(p)));
        } else {
            counts.remove(&p);
        }
    }
}
