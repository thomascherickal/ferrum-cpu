use super::*;
use std::io::{Read, Write};
use std::sync::Mutex;

fn model_file(name: &str) -> String {
    let p = std::env::temp_dir().join(format!("ferrum-bind-{}-{name}", std::process::id()));
    let m = crate::test_util::model(0);
    std::fs::write(&p, m.to_bytes_quantized().unwrap()).unwrap();
    p.to_string_lossy().into_owned()
}

fn cfg(model: String, token: Option<&str>) -> Config {
    Config {
        model,
        port: 0,
        token: token.map(String::from),
        ..Config::default()
    }
}

/// One blocking HTTP/1.1 request; returns the status code.
fn status(addr: SocketAddr, method: &str, path: &str, auth: Option<&str>) -> u16 {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    let auth = auth.map_or(String::new(), |a| format!("Authorization: {a}\r\n"));
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Length: 0\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out.split(' ').nth(1).unwrap().parse().unwrap()
}

mod guards;
mod part_a;
