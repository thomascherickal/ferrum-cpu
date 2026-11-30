use super::*;

impl From<String> for CmdError {
    fn from(message: String) -> Self {
        let code = classify(&message);
        CmdError {
            code,
            hint: hint_for(code),
            message,
        }
    }
}

impl From<&str> for CmdError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl std::fmt::Display for CmdError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// A `CmdError` reads as its message, so `err.contains("...")` works on it as it did on the
/// `String` the commands used to return.
impl std::ops::Deref for CmdError {
    type Target = str;
    fn deref(&self) -> &str {
        &self.message
    }
}

/// Run `f` on a blocking task and flatten the two failure layers (the task itself, then `f`).
pub async fn blocking<T, F>(f: F) -> Result<T, CmdError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    match tauri::async_runtime::spawn_blocking(f).await {
        Ok(res) => res.map_err(CmdError::from),
        Err(e) => Err(CmdError::from(format!("task error: {e}"))),
    }
}

/// [`blocking`] for work that cannot fail.
pub async fn blocking_ok<T, F>(f: F) -> Result<T, CmdError>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    blocking(move || Ok(f())).await
}
