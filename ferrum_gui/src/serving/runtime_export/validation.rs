use super::*;

pub(super) fn name_ok(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && !name.starts_with(['-', '/', '.'])
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._:/-".contains(c));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "'{name}' is not a usable model name: use letters, digits and . _ : / - only, not starting with - . or /"
        ))
    }
}

pub(super) fn repo_ok(repo: &str) -> Result<(), String> {
    let ok = !repo.is_empty()
        && !repo.starts_with(['-', '/', '.'])
        && !repo.contains("..")
        && repo
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._/-".contains(c));
    if ok {
        Ok(())
    } else {
        Err(format!("'{repo}' is not a usable repo name"))
    }
}

pub(super) fn bin_ok(target: Target, path: &Path) -> Result<(), String> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let allowed: &[&str] = match target {
        Target::Ollama => &["ollama", "ollama.exe"],
        Target::Lmstudio => &["lms", "lms.exe"],
    };
    if allowed.contains(&name.as_str()) {
        Ok(())
    } else {
        Err(format!(
            "tool path must point to {} (got '{name}')",
            allowed[0]
        ))
    }
}

/// Validate the form: paths through the path guard, names as the tools accept them.
pub(super) fn checked(
    p: &RuntimeParams,
) -> Result<(std::path::PathBuf, Option<String>, String), String> {
    let model = checked_path("model path", &p.model_path, true)?;
    let bin = Some(p.bin.trim().to_string()).filter(|b| !b.is_empty());
    if let Some(b) = &bin {
        let bin_path = checked_path("tool path", b, true)?;
        bin_ok(p.target, &bin_path)?;
    }
    match p.target {
        Target::Ollama => {
            name_ok(p.name.trim())?;
            if !p.modelfile_out.trim().is_empty() {
                checked_path("Modelfile output path", p.modelfile_out.trim(), false)?;
            }
            Ok((model, bin, p.name.trim().to_string()))
        }
        Target::Lmstudio => {
            let repo = match p.repo.trim() {
                "" => rx::default_lmstudio_repo(&model),
                r => r.to_string(),
            };
            repo_ok(&repo)?;
            Ok((model, bin, repo))
        }
    }
}
