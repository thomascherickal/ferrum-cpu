use super::*;

impl Args {
    #[cfg(test)]
    pub(crate) fn parse(raw: &[String], spec: Spec) -> Result<Self, String> {
        Self::parse_for("", raw, spec)
    }

    pub(crate) fn parse_for(cmd: &str, raw: &[String], spec: Spec) -> Result<Self, String> {
        let mut a = Args {
            positional: Vec::new(),
            verbose: false,
            flags: Default::default(),
            bools: Default::default(),
        };
        let mut i = 0;
        while i < raw.len() {
            let arg = &raw[i];
            if arg == "--verbose" || arg == "-v" {
                a.verbose = true;
            } else if let Some(name) = arg.strip_prefix("--") {
                let kind = spec
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, k)| *k)
                    .ok_or_else(|| {
                        let valid: Vec<String> =
                            spec.iter().map(|(n, _)| format!("--{n}")).collect();
                        let for_cmd = if cmd.is_empty() {
                            String::new()
                        } else {
                            format!(" for '{cmd}'")
                        };
                        format!(
                            "unknown flag --{name}{for_cmd} (valid: {})",
                            valid.join(" ")
                        )
                    })?;
                if kind == Kind::Bool {
                    a.bools.insert(name.to_string());
                } else {
                    let val = raw
                        .get(i + 1)
                        .ok_or_else(|| format!("--{name} needs a value"))?;
                    let ok = match kind {
                        Kind::Usize => val.parse::<usize>().is_ok(),
                        Kind::U64 => val.parse::<u64>().is_ok(),
                        Kind::F32 => val.parse::<f32>().is_ok(),
                        Kind::F64 => val.parse::<f64>().is_ok(),
                        Kind::Str | Kind::StrList | Kind::Bool => true,
                    };
                    if !ok {
                        return Err(format!(
                            "--{name}: cannot parse '{val}' as {}",
                            kind_name(kind)
                        ));
                    }
                    a.flags
                        .entry(name.to_string())
                        .or_default()
                        .push(val.clone());
                    i += 1;
                }
            } else {
                a.positional.push(arg.clone());
            }
            i += 1;
        }
        Ok(a)
    }

    /// Last value of `key` (values were validated at parse time).
    pub(crate) fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> T {
        self.value(key)
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    }

    pub(crate) fn value(&self, key: &str) -> Option<&str> {
        self.flags
            .get(key)
            .and_then(|v| v.last())
            .map(String::as_str)
    }

    pub(crate) fn get_all(&self, key: &str) -> Vec<String> {
        self.flags.get(key).cloned().unwrap_or_default()
    }

    pub(crate) fn has(&self, key: &str) -> bool {
        self.bools.contains(key)
    }
}
