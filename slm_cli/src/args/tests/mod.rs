use super::*;

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

const SPEC: Spec = &[
    ("stop", Kind::StrList),
    ("temp", Kind::F32),
    ("stream", Kind::Bool),
    ("n", Kind::Usize),
    ("seed", Kind::U64),
    ("budget", Kind::F64),
    ("name", Kind::Str),
];

fn err(raw: &[&str]) -> String {
    Args::parse(&s(raw), SPEC)
        .err()
        .expect("expected parse error")
}

mod part_a;
mod part_b;
mod part_c;
mod part_d;
mod part_e;
