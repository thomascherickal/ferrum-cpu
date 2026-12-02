use super::*;

/// Run the whole pipeline. On any error (or a stop) the previous outputs are
/// left untouched and no `*.part` file remains.
pub fn prepare(
    o: &PrepareOptions,
    progress: &mut dyn FnMut(PrepareProgress),
) -> Result<PrepareReport, String> {
    if !(0.0..1.0).contains(&o.val_frac)
        || !(0.0..1.0).contains(&o.test_frac)
        || o.val_frac + o.test_frac >= 1.0
    {
        return Err("--val-frac and --test-frac must be in [0, 1) and sum to less than 1".into());
    }
    let out = Path::new(&o.out);
    // An input that is one of this run's own outputs is refused here, untouched.
    let files = crate::util::err_str(expand_inputs(&o.inputs, out))?;
    crate::util::fmt_err(
        std::fs::create_dir_all(out),
        &format!("cannot create directory {}", out.display()),
    )?;
    // Everything is written to `*.part` and renamed into place only after every input was read
    // and validated, so a failed run leaves the previous outputs untouched.
    let r = build(o, out, files, progress);
    if r.is_err() {
        for n in OUTPUTS {
            let _ = std::fs::remove_file(part(out, n));
        }
    }
    r
}
