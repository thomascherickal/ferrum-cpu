use super::*;

/// Every `code` a command can answer, with the hint shown under the message.
pub const CODES: [(&str, &str); 11] = [
    ("cancelled", "You stopped it. Nothing was lost; start it again when you are ready."),
    ("busy", "Wait for the running job to finish, or press its Stop button."),
    ("memory", "Pick a smaller model or output type, lower batch, context or width, close other programs, or tick the \"anyway\" option if you accept the risk."),
    ("not_found", "Check the path, or use Browse to pick the file."),
    ("path", "Use a regular file or folder you can access; devices and system folders are refused."),
    ("network", "Check your internet connection and the address. The host may be slow, down or need credentials."),
    ("invalid", "Fix the value named in the message and try again."),
    ("model", "The file may be damaged or not a model this tab supports. Inspect it on the Models or GGUF tab."),
    ("io", "Check that the folder exists, is writable and has free space."),
    ("internal", "This looks like a bug. Use Copy details and report it."),
    ("error", "If this is unexpected, use Copy details and report it."),
];

/// A command failure as the webview receives it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CmdError {
    pub code: &'static str,
    pub message: String,
    pub hint: &'static str,
}

/// The code for a message, by what it says (first match wins; `"error"` when nothing fits).
pub fn classify(message: &str) -> &'static str {
    let m = message.to_lowercase();
    let has = |needles: &[&str]| needles.iter().any(|n| m.contains(n));
    if has(&["cancelled", "canceled"]) {
        "cancelled"
    } else if has(&["already running"]) {
        "busy"
    } else if has(&["task error"]) {
        "internal"
    } else if has(&["exceeds 90%", "would need about", "needs about"]) {
        "memory"
    } else if has(&["does not exist", "no such file"]) {
        "not_found"
    } else if has(&[
        "device or system path",
        "is a directory",
        "is not a directory",
        "not a regular file",
        "please provide a path",
        "path contains a nul",
        "path is longer",
    ]) {
        "path"
    } else if has(&[
        "download failed",
        "read failed",
        "timed out",
        "connection",
        "kaggle needs credentials",
    ]) {
        "network"
    } else if has(&[
        "must be",
        "must start",
        "is required",
        "provide ",
        "unknown ",
        "needs the",
        "is empty",
        "divisible",
        "nothing left",
    ]) {
        "invalid"
    } else if has(&[
        "not a valid model",
        "cannot load",
        "cannot open",
        "no tokenizer",
        "not runnable",
        "checkpoint",
    ]) {
        "model"
    } else if has(&[
        "cannot read",
        "cannot write",
        "cannot create",
        "cannot access",
        "cannot save",
        "cannot resolve",
        "write failed",
        "cannot move",
    ]) {
        "io"
    } else {
        "error"
    }
}

pub(super) fn hint_for(code: &str) -> &'static str {
    CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map_or(CODES[CODES.len() - 1].1, |(_, h)| h)
}
