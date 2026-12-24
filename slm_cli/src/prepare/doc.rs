use super::tally::Tally;
use super::*;

impl Tally {
    /// Decode, clean, filter, dedup and route one raw document of `path` (at byte `offset`).
    pub(super) fn take(
        &mut self,
        o: &PrepareOptions,
        path: &Path,
        raw: &[u8],
        offset: u64,
    ) -> Result<(), String> {
        let mut repaired = false;
        let text = match std::str::from_utf8(raw) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) if o.lossy => {
                repaired = true;
                String::from_utf8_lossy(raw)
            }
            Err(e) => {
                return Err(format!(
                    "{}: invalid UTF-8 at byte {} (pass --lossy to replace invalid bytes)",
                    path.display(),
                    offset + e.valid_up_to() as u64
                ))
            }
        };
        // Every line ending is a newline: CRLF, and the lone CR of classic Mac files
        // (which `strip_invisible` would otherwise delete, gluing words together).
        let text = if text.contains('\r') {
            std::borrow::Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
        } else {
            text
        };
        let books = if o.strip_gutenberg {
            gutenberg_bodies(&text)
        } else {
            vec![text.as_ref()]
        };
        for book in books {
            let mut doc = strip_invisible(book);
            if o.nfkc {
                doc = normalize_nfkc(&doc);
            }
            let doc = squeeze_spaces(&clean_corpus(&doc, &self.clean_opts));
            let doc = doc.trim();
            let n = doc.chars().count();
            let reason = if n == 0 {
                Some("empty")
            } else if n < o.min_chars {
                Some("too_short")
            } else if o.max_chars > 0 && n > o.max_chars {
                Some("too_long")
            } else {
                None
            };
            if let Some(r) = reason {
                *self.rejected.entry(r).or_default() += 1;
                continue;
            }
            if o.dedup {
                let d = Sha256::digest(doc.as_bytes());
                let key: [u8; 16] = std::array::from_fn(|i| d[i]);
                if !self.seen.insert(key) {
                    *self.rejected.entry("duplicate").or_default() += 1;
                    continue;
                }
            }
            let mut h = Sha256::new();
            h.update(o.seed.to_le_bytes());
            h.update(doc.as_bytes());
            let d = h.finalize();
            let bucket = u64::from_be_bytes(std::array::from_fn(|i| d[i])) % 10_000;
            let which = if bucket < self.val_cut {
                1
            } else if bucket < self.test_cut {
                2
            } else {
                0
            };
            if which == 0 {
                self.uniq.extend(doc.chars());
                self.lines += doc.lines().count() as u64;
                self.words += doc.split_whitespace().count() as u64;
            }
            if repaired {
                self.lossy_repaired += 1;
            }
            self.splits[which].write(doc)?;
        }
        Ok(())
    }
}
