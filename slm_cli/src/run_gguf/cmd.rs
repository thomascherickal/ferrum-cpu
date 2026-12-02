use super::*;

pub(crate) fn cmd_run_gguf(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let (params, ids_arg) = parse_flags(args)?;
    let text_stops = args.get_all("stop");
    let path = &args.positional[0];
    let prompt_text = args.positional[1..].join(" ");
    let (resume, quant, prec) = precision(args)?;
    let (g, tok, model) = open_model(args, path, &resume, quant, prec, &text_stops)?;
    let (prompt_ids, fmt) = prompt_ids(args, &g, &tok, ids_arg, &prompt_text)?;
    generate(
        args,
        &model,
        &tok,
        fmt,
        &params,
        &prompt_ids,
        &prompt_text,
        &text_stops,
    )
}
