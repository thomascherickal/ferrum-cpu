use super::*;
use crate::infra::progress::Throttle;

fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_ds_dl_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct FailingReader(usize);

impl Read for FailingReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.0 == 0 {
            return Err(std::io::Error::other("connection reset"));
        }
        let n = self.0.min(buf.len());
        buf[..n].fill(b'x');
        self.0 -= n;
        Ok(n)
    }
}

struct Chunks {
    chunk: usize,
    reads: usize,
}

impl Read for Chunks {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.reads == 0 {
            return Ok(0);
        }
        self.reads -= 1;
        let n = self.chunk.min(buf.len());
        buf[..n].fill(b'x');
        Ok(n)
    }
}

mod part_a;
mod part_b;
mod part_c;
mod url_validation;
