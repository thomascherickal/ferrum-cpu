use super::*;
use crate::prepare::split::hex;

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferrum_prep_unit_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// (documents, offsets, hash hex, total) from `for_each_raw_doc`.
fn split(path: &Path, sep: &str) -> (Vec<Vec<u8>>, Vec<u64>, String, u64) {
    let (mut docs, mut offs) = (Vec::new(), Vec::new());
    let (mut h, mut total) = (Sha256::new(), 0);
    for_each_raw_doc(path, sep, &mut h, &mut total, |d, o| {
        docs.push(d.to_vec());
        offs.push(o);
        Ok(())
    })
    .unwrap();
    (docs, offs, hex(&h.finalize()), total)
}

fn noop_doc(_: &[u8], _: u64) -> Result<(), String> {
    Ok(())
}

mod part_a;
mod part_b;
