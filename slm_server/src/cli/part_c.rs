use super::*;

/// Entry point behind `main`: parse `args`, print usage for `--help`, else serve.
pub async fn start(
    args: &[String],
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    match parse_args(args)? {
        Parsed::Help => {
            println!("{USAGE}");
            Ok(())
        }
        Parsed::Version => {
            println!("ferrum-serve {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Parsed::Run(mut cfg) => {
            // The flag wins; the environment keeps the secret out of `ps`.
            cfg.token = cfg
                .token
                .or_else(|| std::env::var("FERRUM_TOKEN").ok().filter(|t| !t.is_empty()));
            run(cfg, shutdown).await
        }
    }
}

/// Load the model, bind, print the banner, and serve until `shutdown` resolves.
pub async fn run(
    cfg: Config,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    let bound = bind(cfg, None).await?;
    for line in &bound.banner {
        eprintln!("{line}");
    }
    bound.serve(shutdown).await
}
