use super::*;

pub fn cmd_export_lmstudio(
    positional: &[String],
    repo: Option<&str>,
    bin: Option<&str>,
) -> Result<(), String> {
    let [model] = positional else {
        return Err(USAGE_LMSTUDIO.into());
    };
    let default_repo;
    let repo = match repo {
        Some(r) => r,
        None => {
            default_repo = default_lmstudio_repo(Path::new(model));
            &default_repo
        }
    };
    let key = export_lmstudio(Path::new(model), repo, bin)?;
    println!("imported into LM Studio as modelKey '{key}'  (try: lms load {key})");
    Ok(())
}
