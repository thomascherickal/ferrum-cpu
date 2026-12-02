use super::*;

/// One deterministic mutation of `seed` (focused on the header region, where the counts are).
pub(crate) fn mutate(seed: &[u8], r: &mut Xs) -> Vec<u8> {
    let mut b = seed.to_vec();
    let hdr = b.len().min(if r.below(4) == 0 { b.len() } else { 4096 });
    for _ in 0..1 + r.below(3) {
        let pos = r.below(hdr.max(1));
        match r.below(10) {
            0 | 1 => {
                let v = U64S[r.below(U64S.len())];
                for (i, x) in v.to_le_bytes().iter().enumerate() {
                    if let Some(s) = b.get_mut(pos + i) {
                        *s = *x;
                    }
                }
            }
            2 => {
                let v = U64S[r.below(U64S.len())] as u32;
                for (i, x) in v.to_le_bytes().iter().enumerate() {
                    if let Some(s) = b.get_mut(pos + i) {
                        *s = *x;
                    }
                }
            }
            3 => {
                if let Some(s) = b.get_mut(pos) {
                    *s ^= 1 << r.below(8);
                }
            }
            4 => b.truncate(pos),
            5 => {
                let n = r.below(16);
                if pos < b.len() {
                    b.drain(pos..(pos + n).min(b.len()));
                }
            }
            6 => {
                let at = pos.min(b.len());
                for _ in 0..r.below(16) {
                    b.insert(at, r.next() as u8);
                }
            }
            // Same-length digit run -> '9's (numbers inside JSON metadata / tokenizer state).
            7 => {
                if let Some(start) = (pos..b.len()).find(|&i| b[i].is_ascii_digit()) {
                    let mut i = start;
                    while i < b.len() && b[i].is_ascii_digit() {
                        b[i] = b'9';
                        i += 1;
                    }
                }
            }
            // Structural character injection (JSON / state-string delimiters).
            9 => {
                let at = (0..b.len())
                    .cycle()
                    .skip(pos)
                    .take(b.len())
                    .find(|&i| b[i].is_ascii_graphic());
                if let Some(i) = at {
                    b[i] = b"\"[]{},:;\n\\<"[r.below(10)];
                }
            }
            // A single digit run -> '0's.
            _ => {
                if let Some(start) = (pos..b.len()).find(|&i| b[i].is_ascii_digit()) {
                    let mut i = start;
                    while i < b.len() && b[i].is_ascii_digit() {
                        b[i] = b'0';
                        i += 1;
                    }
                }
            }
        }
    }
    b
}
