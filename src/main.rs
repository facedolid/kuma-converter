//! Standalone Kuma v2 source converter. No network, build or submission.
#![forbid(unsafe_code)]

mod blocks;
mod checked;
mod semantic;

use kuma_codegen::{
    frame::{original_source_comment, Profile, LIMIT},
    pair,
    providers::Providers,
};
use kuma_syntax::{parse_v2, source_mode, uses_cpp_line_numbers, Mode, SourceUnit};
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
    // Validation only. This command cannot emit, compile or authorize a frame.
    if args.as_slice() == ["--check-mobile-source"] {
        use std::io::Read;
        let mut source = String::new();
        std::io::stdin()
            .lock()
            .take(kuma_syntax::mobile::MAX_SOURCE as u64 + 1)
            .read_to_string(&mut source)
            .map_err(|e| error(e.to_string()))?;
        kuma_sema::frontend::check_mobile_source(&source).map_err(|e| error(e.to_string()))?;
        return std::io::stdout()
            .lock()
            .write_all(b"kuma-mobile-source-v1\n")
            .map_err(|e| error(e.to_string()));
    }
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
    let cpp = render_fixed(name, &text, local, &refs, &providers)?;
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

fn render(
    name: &str,
    text: &str,
    local: bool,
    refs: &References,
    providers: &Providers,
) -> Result<String> {
    use Profile::*;
    let (view, nodes) = fixed_input(name, text, providers)?;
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
        let unit = checked::lower_fixed(
            &view,
            &nodes,
            "entry.kuma",
            text,
            profile,
            providers,
        )
        .map_err(source_error)?;
        let raw = unit.link(providers, profile).map_err(error)?.candidate.text;
        if raw.is_empty() {
            return Err(error("固定版の生成結果が空です"));
        }
        let normalized = normalize_directives(&raw, false);
        kuma_syntax::lex_native(&normalized).map_err(|e| error(e.message))?;
        pair::verify_expansion(&normalized, providers.headers()).map_err(error)?;
        // The installed frame reader permits only entry.kuma as a
        // local name. Retain its diagnostics, not generated filenames.
        let body = if local {
            normalize_directives(&raw, true)
        } else {
            normalized
        };
        if cpp.len() + body.len() <= LIMIT {
            cpp.push_str(&body);
            return Ok(cpp);
        }
    }
    Err(error("原文と出典を含むC++が524288バイトを超えています"))
}

// The approved Mobile job and the public converter share the same choice.
// No fallback to native C++ after a failed Kuma parse. An archive receives
// no generated main, runtime or implicit namespace.
fn render_fixed(
    name: &str,
    text: &str,
    local: bool,
    refs: &References,
    providers: &Providers,
) -> Result<String> {
    if kuma_syntax::native_unit(text, name) {
        native_archive(name, text, refs, providers)
    } else {
        render(name, text, local, refs, providers)
    }
}

fn native_archive(
    name: &str,
    text: &str,
    refs: &References,
    providers: &Providers,
) -> Result<String> {
    if !name.ends_with(".kuma")
        || name.contains(['/', '\\'])
        || name.chars().any(char::is_control)
        || text.contains('\0')
        || text.len() > LIMIT
    {
        return Err(error(
            "保存した .kuma ファイルとサイズ上限を確認してください",
        ));
    }
    let source = text.strip_prefix('\u{feff}').unwrap_or(text);
    let edits =
        kuma_syntax::cpp23::desktop_archive_edits(source).map_err(|e| source_error(e.into()))?;
    let mut cpp = format!(
        "// Library: {}\n// Converter: {}\n// AtCoder Library: {}\n{}#line 1\n",
        refs.headers,
        refs.converter,
        refs.acl,
        original_source_comment(text, name)
    );
    let archive = cpp.len();
    let mut cursor = 0;
    for (span, edit) in edits {
        use kuma_syntax::cpp23::ArchiveEdit;
        cpp.push_str(&source[cursor..span.start]);
        cursor = span.end;
        let (key, after) = match edit {
            ArchiveEdit::Identifier(joined) => {
                cpp.push_str(&joined);
                continue;
            }
            ArchiveEdit::Acl { key, after } => (key, after),
        };
        if !providers.acl().contains_key(&key) {
            return Err(error(format!("固定ACLにないヘッダです atcoder/{key}")));
        }
        let include = format!("#include <atcoder/{key}>\n");
        let expanded =
            kuma_codegen::inline::inline(&include, &Default::default(), providers.acl(), "", false)
                .map_err(error)?;
        cpp.push_str(&expanded.text);
        cpp.push_str(&format!("\n#line {after}"));
        if cpp.len() > LIMIT {
            return Err(error("原文と出典を含むC++が524288バイトを超えています"));
        }
    }
    cpp.push_str(&source[cursor..]);
    if cpp.len() > LIMIT {
        return Err(error("原文と出典を含むC++が524288バイトを超えています"));
    }
    // Both archive profiles pass the same installed numeric-marker check.
    // The source comment retains the spelling of the original directive.
    let normalized = normalize_directives(&cpp[archive..], false);
    pair::verify_expansion(&normalized, providers.headers()).map_err(error)?;
    cpp.truncate(archive);
    cpp.push_str(&normalized);
    Ok(cpp)
}

fn source_error(e: kuma_sema::Diagnostic) -> (u8, String) {
    let site = e
        .location
        .map(|p| format!("{}:{}: ", p.line, p.column))
        .unwrap_or_default();
    let hint = e.hint.map(|s| format!("\n  {s}")).unwrap_or_default();
    error(format!("{site}[{}] {}{hint}", e.code, e.message))
}

// The desktop converter accepts checked projections with a closed set of
// headers. No native translation unit, filesystem lookup or global macros.
// A mobile job additionally runs mobile_input() on the original bytes before emit.
fn fixed_input(
    name: &str,
    text: &str,
    providers: &Providers,
) -> Result<(kuma_syntax::Projection, Vec<kuma_syntax::Node>)> {
    const EXPECTED: &str = "固定版ではKuma v2の式、文と明示したC++断片を使ってください";
    let reject = || error(EXPECTED);
    if !name.ends_with(".kuma")
        || name.contains(['/', '\\'])
        || name.chars().any(char::is_control)
        || text.trim().is_empty()
        || text.contains('\0')
        || source_mode(text, Mode::Auto) == Mode::Cpp
        || uses_cpp_line_numbers(text)
    {
        return Err(reject());
    }
    let SourceUnit::Kuma { view, nodes } =
        parse_v2(text, name).map_err(|e| source_error(e.into()))?
    else {
        return Err(error(format!(
            "{EXPECTED}\n  固定版では main を自動生成します。C++の main 定義を外し、Kumaの文は行頭から、C++の文は cpp {{ ... }} の中に書いてください。"
        )));
    };
    // A standard library module must be built with the caller's compiler
    // flags. Neither a paired single-file archive nor Mobile loads a BMI.
    if nodes
        .iter()
        .any(|n| n.kind == "cpp23" && n.token.text == "import")
    {
        return Err(error(
            "モジュールを使う場合は対応するC++環境でインターフェースを先にビルドしてください",
        ));
    }
    if !view.user_macros.is_empty() || !view.bindings.is_empty() {
        return Err(reject());
    }
    for (line, body) in &view.globals {
        kuma_syntax::cpp23::check_fixed_global(body).map_err(|mut e| {
            if let Some(t) = &mut e.token {
                t.line += line - 1;
            }
            source_error(e.into())
        })?;
    }
    for (literal, site) in &view.includes {
        let angle = literal.strip_prefix('<').and_then(|s| s.strip_suffix('>'));
        let quoted = literal.strip_prefix('"').and_then(|s| s.strip_suffix('"'));
        let permitted = angle.is_some_and(kuma_syntax::standard::is_header)
            || quoted.is_some_and(|h| kuma_core::CPP23_HEADERS.contains(&h))
            || angle
                .and_then(|s| s.strip_prefix("atcoder/"))
                .is_some_and(|s| providers.acl().contains_key(s))
            || quoted.or(angle).is_some_and(|s| {
                (s == "ac.hpp" || s.starts_with("ac_") && s.ends_with(".hpp"))
                    && providers.headers().contains_key(s)
            });
        if !permitted {
            return Err(error(format!(
                "{}:{}: [KUMA_V2_CPP] 固定版の標準・ACL・同梱ヘッダに限ります",
                site.line, site.column
            )));
        }
    }
    Ok((view, nodes))
}

// Never edit comments, strings or continuations.
fn normalize_directives(raw: &str, keep_entry: bool) -> String {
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
        if let Some(number) =
            kuma_syntax::cpp23::numeric_line(directive).filter(|_| !continued && active)
        {
            out.push_str(&line[..line.len() - directive.len()]);
            out.push_str("#line ");
            out.push_str(number);
            if keep_entry && directive.ends_with(" \"entry.kuma\"") {
                out.push_str(" \"entry.kuma\"");
            }
            out.push_str(&chunk[line.len()..]);
        } else {
            out.push_str(chunk);
        }
        continued = (continued || active) && line.trim_end_matches([' ', '\t']).ends_with('\\');
    }
    out
}
