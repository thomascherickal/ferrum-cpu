use super::*;

#[test]
fn statusline_records_both_figures_and_survives_garbage() {
    if !have_jq() {
        return;
    }
    let d = tmp("sl");
    let json = format!(
        r#"{{"cwd":"{}","context_window":{{"remaining_percentage":37.5}},"rate_limits":{{"five_hour":{{"used_percentage":42}}}}}}"#,
        d.display()
    );
    assert_eq!(
        run("statusline.sh", &d, &[], &[], &json),
        "ctx 62.5% 5h 42%"
    );
    let usage = std::fs::read_to_string(d.join(".superpowers/usage.json")).unwrap();
    assert!(
        usage.contains("\"five_hour_used_percentage\": 42"),
        "{usage}"
    );
    let ctx = std::fs::read_to_string(d.join(".superpowers/context.json")).unwrap();
    assert!(ctx.contains("62.5"), "{ctx}");
    assert_eq!(
        run("statusline.sh", &d, &[], &[], "not json {{"),
        "ctx ?% 5h ?%"
    );
}

#[test]
fn hook_fires_once_at_98_on_either_figure_and_rearms_below_90() {
    if !have_jq() {
        return;
    }
    let d = tmp("hk");
    assert_eq!(hook(&d, &[], &[]), "", "no figure");
    write(&d, "usage.json", "five_hour_used_percentage", 97.9, 0);
    assert_eq!(hook(&d, &[], &[]), "", "just under");
    write(&d, "context.json", "context_used_percentage", 98.0, 0);
    let out = hook(&d, &[], &[]);
    assert!(
        out.contains("HANDOFF.md") && out.contains("rule 17") && out.contains("PostToolUse"),
        "{out}"
    );
    assert_eq!(hook(&d, &[], &[]), "", "latched: no second nag");
    write(&d, "context.json", "context_used_percentage", 10.0, 0);
    write(&d, "usage.json", "five_hour_used_percentage", 50.0, 0);
    assert_eq!(hook(&d, &[], &[]), "");
    write(&d, "usage.json", "five_hour_used_percentage", 99.0, 0);
    assert!(
        hook(&d, &["UserPromptSubmit"], &[]).contains("UserPromptSubmit"),
        "re-armed"
    );
}

#[test]
fn hook_ignores_stale_or_garbage_figures_and_honours_overrides() {
    if !have_jq() {
        return;
    }
    let d = tmp("hk2");
    write(&d, "usage.json", "five_hour_used_percentage", 99.0, 3600);
    assert_eq!(hook(&d, &[], &[]), "", "stale");
    assert!(hook(&d, &[], &[("HANDOFF_MAX_AGE", "7200")]).contains("HANDOFF.md"));
    std::fs::write(d.join(".superpowers/usage.json"), "{{ nope").unwrap();
    assert_eq!(hook(&d, &[], &[]), "", "garbage");
    write(&d, "context.json", "context_used_percentage", 10.0, 0);
    assert_eq!(
        hook(&d, &[], &[]),
        "",
        "re-arm the latch the 7200 s run set"
    );
    write(&d, "context.json", "context_used_percentage", 80.0, 0);
    assert!(hook(&d, &[], &[("HANDOFF_AT", "75")]).contains("75%"));
}
