use super::*;

pub(in super::super) fn post(addr: &str, path: &str, body: &Value) -> (u16, Value) {
    let (s, b) = http(addr, "POST", path, &body.to_string());
    (s, serde_json::from_str(&b).unwrap())
}

pub(in super::super) fn results(addr: &str, path: &str, body: Value) -> Vec<Value> {
    let (s, v) = post(addr, path, &body);
    assert_eq!(s, 200, "{path}: {v}");
    v["results"].as_array().unwrap().clone()
}

/// Score objects agree: equal keys and counts, and log-probabilities equal up to JSON's float
/// parsing (serde_json reads floats to within an ULP or so, not always exactly).
pub(in super::super) fn same_scores(got: &[Value], want: &[Value]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        let (mut g, mut w) = (g.clone(), w.clone());
        let (a, b) = (g["logprob"].take(), w["logprob"].take());
        let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
        assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{a} vs {b}");
        assert_eq!(g, w);
    }
}

pub(in super::super) fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    }
}
