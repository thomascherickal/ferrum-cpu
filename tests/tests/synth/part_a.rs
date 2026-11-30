pub(super) const MAGIC: u32 = 0x4655_4747;

pub(super) fn pu32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn pu64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub(super) fn pstr(o: &mut Vec<u8>, s: &str) {
    pu64(o, s.len() as u64);
    o.extend_from_slice(s.as_bytes());
}

pub(super) fn pf32(o: &mut Vec<u8>, v: f32) {
    o.extend_from_slice(&v.to_bits().to_le_bytes());
}

pub(super) fn kv_u32(o: &mut Vec<u8>, k: &str, v: u32) {
    pstr(o, k);
    pu32(o, 4);
    pu32(o, v);
}

pub(super) fn kv_f32(o: &mut Vec<u8>, k: &str, v: f32) {
    pstr(o, k);
    pu32(o, 6);
    pf32(o, v);
}

pub(super) fn kv_str(o: &mut Vec<u8>, k: &str, v: &str) {
    pstr(o, k);
    pu32(o, 8);
    pstr(o, v);
}

pub(super) fn kv_strs(o: &mut Vec<u8>, k: &str, items: &[&str]) {
    pstr(o, k);
    pu32(o, 9);
    pu32(o, 8);
    pu64(o, items.len() as u64);
    for s in items {
        pstr(o, s);
    }
}

/// A tiny complete `llama` GGUF (F32 weights, 10-token tokenizer).
/// Accumulates F32 tensors: their header records, their data and how many there are, with a
/// seeded xorshift generator for the random weights (draws happen in `add_rand` call order).
pub(super) struct Writer {
    pub(super) infos: Vec<u8>,
    pub(super) data: Vec<u8>,
    pub(super) count: u32,
    pub(super) seed: u64,
}

impl Writer {
    pub(super) fn add(&mut self, name: &str, ne: &[usize], vals: &[f32]) {
        let off = self.data.len() as u64;
        for &v in vals {
            pf32(&mut self.data, v);
        }
        pstr(&mut self.infos, name);
        pu32(&mut self.infos, ne.len() as u32);
        for &d in ne {
            pu64(&mut self.infos, d as u64);
        }
        pu32(&mut self.infos, 0); // GGML_F32
        pu64(&mut self.infos, off);
        self.count += 1;
    }
    pub(super) fn add_rand(&mut self, name: &str, ne: &[usize]) {
        let vals: Vec<f32> = (0..ne.iter().product::<usize>())
            .map(|_| {
                self.seed ^= self.seed << 13;
                self.seed ^= self.seed >> 7;
                self.seed ^= self.seed << 17;
                (self.seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect();
        self.add(name, ne, &vals);
    }
    pub(super) fn add_ones(&mut self, name: &str, n: usize) {
        self.add(name, &[n], &vec![1.0; n]);
    }
}
