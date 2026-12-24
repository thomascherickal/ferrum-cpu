use super::*;

/// Parse `--flag value` pairs (program name already stripped). A flag given
/// twice takes its last value. `--help`/`-h` anywhere in flag position wins.
pub fn parse_args(args: &[String]) -> Result<Parsed, String> {
    let Config {
        mut model,
        mut host,
        mut port,
        mut limits,
        mut token,
        mut allow_unauthenticated,
        mut quant,
        mut force,
    } = Config::default();
    let mut it = args.iter();
    while let Some(name) = it.next() {
        if name == "--help" || name == "-h" {
            return Ok(Parsed::Help);
        }
        if name == "--version" || name == "-V" {
            return Ok(Parsed::Version);
        }
        if name == "--allow-unauthenticated" {
            allow_unauthenticated = true;
            continue;
        }
        if name == "--force" {
            force = true;
            continue;
        }
        if !name.starts_with("--") {
            return Err(format!("unexpected argument '{name}'"));
        }
        if !KNOWN.contains(&name.as_str()) {
            return Err(format!("unknown flag {name} (valid: {})", KNOWN.join(" ")));
        }
        let allow_dash = name == "--token";
        let v = it
            .next()
            .filter(|v| {
                if allow_dash {
                    v.as_str() != "-h" && v.as_str() != "--help"
                } else {
                    !v.starts_with('-')
                }
            })
            .ok_or(format!("{name} needs a value"))?;
        match name.as_str() {
            "--model" => model = v.clone(),
            "--host" => host = v.clone(),
            "--port" => port = parse_value(name, v)?,
            "--max-batch" => limits.max_batch = parse_value(name, v)?,
            "--max-chars" => limits.max_chars = parse_value(name, v)?,
            "--max-body" => limits.max_body = parse_value(name, v)?,
            "--repetition-penalty" => limits.repetition_penalty = parse_value(name, v)?,
            "--token" => token = Some(v.clone()),
            "--quant" => {
                quant = ferrum_core::memory::import_precision(v)
                    .ok_or_else(|| format!("--quant must be int4|int8|f32 (got '{v}')"))?
            }
            _ => limits.max_tokens = parse_value(name, v)?,
        }
    }
    if model.is_empty() {
        return Err(USAGE.into());
    }
    for (flag, v) in [
        ("--max-batch", limits.max_batch),
        ("--max-chars", limits.max_chars),
        ("--max-body", limits.max_body),
        ("--max-tokens", limits.max_tokens),
    ] {
        if v == 0 {
            return Err(format!("{flag} must be at least 1 (got 0)"));
        }
    }
    if !(limits.repetition_penalty.is_finite() && limits.repetition_penalty > 0.0) {
        return Err(format!(
            "--repetition-penalty must be a positive number, got {}",
            limits.repetition_penalty
        ));
    }
    if token.as_deref() == Some("") {
        return Err("--token must not be empty".into());
    }
    Ok(Parsed::Run(Config {
        model,
        host,
        port,
        limits,
        token,
        allow_unauthenticated,
        quant,
        force,
    }))
}
