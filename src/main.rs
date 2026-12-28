//! Standalone pure Kuma v2 source converter. No network, build or submission.
#![forbid(unsafe_code)]

mod blocks;
mod checked;
mod semantic;

use kuma_codegen::{
    frame::{original_source_comment, Profile, LIMIT},
    pair,
    providers::Providers,
};
use kuma_syntax::{parse_v2, source_mode, uses_cpp, uses_cpp_line_numbers, Mode, SourceUnit};
use std::{env, fs, io::Write, path::Path, process::ExitCode};

type Result<T> = std::result::Result<T, (u8, String)>;

struct References {
    headers: String,
    converter: String,
    acl: &'static str,
}

fn reference(repository: &str, revision: &str) -> Result<String> {
    if revision.len() != 40
        || !revision
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(error("公開コミットの40桁のSHAを指定してください"));
    }
    Ok(format!(
        "https://github.com/facedolid/{repository}/tree/{revision}"
    ))
}

fn run() -> Result<()> {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    let local = args.last().is_some_and(|s| s == "--local");
    if local {
        args.pop();
    }
    let [source, include, acl, headers, converter] = args.as_slice() else {
        return Err(error(
            "usage: kuma-converter FILE.kuma INCLUDE ACL HEADERS_SHA CONVERTER_SHA [--local]",
        ));
    };
    let name = Path::new(source)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.chars().any(char::is_control))
        .ok_or_else(|| error("ファイル名を確認してください"))?;
    let refs = References {
        headers: reference("atcoder-headers", headers.to_str().unwrap_or(""))?,
        converter: reference("kuma-converter", converter.to_str().unwrap_or(""))?,
        acl: "https://github.com/atcoder/ac-library/tree/864245a00b00dd008d1abfdc239618fdb7d139da",
    };
    let text = fs::read_to_string(source).map_err(|e| error(e.to_string()))?;
    let providers = Providers::load(Path::new(include), Path::new(acl)).map_err(error)?;
    let cpp = render(name, &text, local, &refs, &providers)?;
    std::io::stdout()
        .lock()
        .write_all(cpp.as_bytes())
        .map_err(|e| error(e.to_string()))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            eprintln!("{msg}");
            ExitCode::from(code)
        }
    }
}

fn error(message: impl Into<String>) -> (u8, String) {
    (1, message.into())
}

fn pure(name: &str, text: &str) -> Result<Vec<kuma_syntax::Node>> {
    let reject = || error("純Kuma v2だけを実行できます");
    if !name.ends_with(".kuma")
        || name.contains(['/', '\\'])
        || text.trim().is_empty()
        || source_mode(text, Mode::Auto) != Mode::Auto
        || uses_cpp(text, true, true).map_err(|_| reject())?
        || uses_cpp_line_numbers(text)
    {
        return Err(reject());
    }
    match parse_v2(text, name).map_err(|e| error(e.message))? {
        SourceUnit::Kuma { view, nodes }
            if view.kuma == text
                && view.spans.is_empty()
                && view.includes.is_empty()
                && view.globals.is_empty()
                && view.regions.is_empty()
                && view.user_macros.is_empty()
                && view.bindings.is_empty() =>
        {
            Ok(nodes)
        }
        _ => Err(reject()),
    }
}

fn render(
    name: &str,
    text: &str,
    local: bool,
    refs: &References,
    providers: &Providers,
) -> Result<String> {
    use Profile::*;
    let nodes = pure(name, text)?;
    let archive = original_source_comment(text, name);
    let mut cpp = format!(
        "// Library: {}\n// Converter: {}\n// AtCoder Library: {}\n{archive}",
        refs.headers, refs.converter, refs.acl
    );
    for profile in [
        Optimized,
        Unoptimized,
        BaseSequences,
        Original,
        CompactLayout,
    ] {
        let unit = checked::lower(&nodes, "entry.kuma", text, profile)
            .map_err(|e| error(e.message))?;
        let raw = unit.link(providers, profile).map_err(error)?.candidate.text;
        if raw.is_empty() {
            return Err(error("固定版の生成結果が空です"));
        }
        let normalized = normalize_directives(&raw);
        kuma_syntax::lex(&normalized, true).map_err(|e| error(e.message))?;
        pair::verify_expansion(&normalized, providers.headers()).map_err(error)?;
        let body = if local { raw } else { normalized };
        if cpp.len() + body.len() <= LIMIT {
            cpp.push_str(&body);
            return Ok(cpp);
        }
    }
    Err(error("原文と出典を含むC++が524288バイトを超えています"))
}

// Never edit comments, strings or continuations.
fn normalize_directives(raw: &str) -> String {
    const SUFFIX: &str = " \"entry.kuma\"";
    let mask = kuma_syntax::code_mask(raw, Default::default()).text;
    let mut out = String::with_capacity(raw.len());
    let mut continued = false;
    let mut after_cr = false;
    for (chunk, masked) in raw
        .split_inclusive(['\r', '\n'])
        .zip(mask.split_inclusive(['\r', '\n']))
    {
        if after_cr && chunk == "\n" {
            out.push('\n');
            after_cr = false;
            continue;
        }
        after_cr = chunk.ends_with('\r');
        let line = chunk.trim_end_matches(['\r', '\n']);
        let directive = line.trim_start_matches([' ', '\t']);
        let active =
            directive.starts_with('#') && masked.trim_start_matches([' ', '\t']).starts_with('#');
        if !continued
            && active
            && directive
                .strip_prefix("#line ")
                .and_then(|s| s.strip_suffix(SUFFIX))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        {
            out.push_str(&line[..line.len() - SUFFIX.len()]);
            out.push_str(&chunk[line.len()..]);
        } else {
            out.push_str(chunk);
        }
        continued = (continued || active) && line.trim_end_matches([' ', '\t']).ends_with('\\');
    }
    out
}
