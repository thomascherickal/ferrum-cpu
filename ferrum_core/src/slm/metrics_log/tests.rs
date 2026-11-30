use super::*;

#[test]
fn eta_formats_seconds_minutes_hours() {
    assert_eq!(format_eta(0.4), "0s");
    assert_eq!(format_eta(45.0), "45s");
    assert_eq!(format_eta(185.0), "3m05s");
    assert_eq!(format_eta(7380.0), "2h03m");
    assert_eq!(format_eta(-3.0), "0s");
}

#[test]
fn csv_has_one_header_and_appends_on_resume() {
    let p = std::env::temp_dir().join(format!("ferrum_csv_{}.csv", std::process::id()));
    let path = p.to_str().unwrap();
    let row = |step| Row {
        step,
        epoch: 1,
        loss: 2.5,
        lr: 0.01,
        grad_norm: Some(0.5),
        tokens: 100.0,
        elapsed: step as f64,
    };
    let mut a = CsvLog::open(path, false).unwrap();
    a.write(&row(1)).unwrap();
    let mut b = CsvLog::open(path, true).unwrap();
    b.write(&row(2)).unwrap();
    let text = std::fs::read_to_string(&p).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], HEADER.trim());
    assert_eq!(lines[1], "1,1,2.5,0.01,0.5,100.0,1.000");
    assert_eq!(lines.len(), 3, "{text}");
    std::fs::remove_file(p).unwrap();
}
