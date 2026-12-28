//! Source selection and syntax diagnostics at the Kuma v2 converter boundary.
//! Header loading, native compiler invocation and semantic checks are external.
use crate::mask::{is_alnum, is_space};
use crate::native_bodies::has_native_main;
use crate::{
    code_mask, lex, parse, project, source_mode, uses_cpp_line_numbers, KumaError, Mode, Node,
    ParseOptions, Projection, Token,
};
use std::path::Path;

fn has_cpp_region(mask: &str) -> bool {
    let mut checked_to = 0;
    for (at, _) in mask.match_indices("cpp") {
        if mask[..at].ends_with(|c| c == '_' || is_alnum(c)) {
            continue;
        }
        let rest = &mask[at + 3..];
        let stripped = rest.trim_start_matches([' ', '\t']);
        if stripped.starts_with('{')
            || rest.len() != stripped.len()
                && stripped
                    .strip_prefix("global")
                    .is_some_and(|s| s.trim_start_matches([' ', '\t']).starts_with('{'))
        {
            return true;
        }
        // All later cpp< prefixes on this logical segment share the
        // same closing candidates. Still test simple and global markers.
        if at < checked_to {
            continue;
        }
        if let Some(after) = stripped.strip_prefix('<') {
            let end = after.find([';', '\n']).unwrap_or(after.len());
            checked_to = mask.len() - after.len() + end;
            for (i, _) in after[..end].match_indices('>') {
                if i > 0
                    && after[i + 1..]
                        .trim_start_matches([' ', '\t'])
                        .starts_with('{')
                {
                    return true;
                }
            }
        }
    }
    false
}
fn after_space(input: &str) -> Option<&str> {
    let trimmed = input.trim_start_matches(is_space);
    (trimmed.len() != input.len()).then_some(trimmed)
}
fn main_arguments(input: &str) -> Option<&str> {
    let s = input.trim_start_matches([' ', '\t']);
    let after = if let Some(signed) = s.strip_prefix("signed") {
        let s = after_space(signed)?;
        if let Some(int) = s.strip_prefix("int") {
            after_space(int)?
        } else {
            s
        }
    } else {
        after_space(s.strip_prefix("int").or_else(|| s.strip_prefix("auto"))?)?
    };
    after
        .strip_prefix("main")?
        .trim_start_matches(is_space)
        .strip_prefix('(')
}

fn has_main(mask: &str) -> bool {
    let starts = std::iter::once(0).chain(mask.match_indices('\n').map(|(i, _)| i + 1));
    let mut checked_to = 0;
    for start in starts {
        if start < checked_to {
            continue;
        }
        let Some(args) = main_arguments(&mask[start..]) else {
            continue;
        };
        // The reference allows newlines and unbalanced parentheses here.
        // Nested prefixes before the next delimiter have the same last ')'
        // and trailing return type, or have no closing parenthesis at all.
        let Some(brace) = args.find([';', '{', '}']) else {
            return false;
        };
        checked_to = mask.len() - args.len() + brace;
        if args.as_bytes()[brace] != b'{' {
            continue;
        }
        let Some((_, suffix)) = args[..brace].rsplit_once(')') else {
            continue;
        };
        let suffix = suffix.trim_matches(is_space);
        if suffix.is_empty()
            || suffix
                .strip_prefix("->")
                .is_some_and(|s| s.trim_start_matches(is_space) == "int")
        {
            return true;
        }
    }
    false
}

/// A .cpp input is always native. A C++ main in a .kuma document must not
/// take precedence over explicit Kuma declarations or C++ islands.
pub fn native_unit(source: &str, filename: &str) -> bool {
    if Path::new(filename)
        .extension()
        .is_some_and(|ext| ext == "cpp")
        || source_mode(source, Mode::Auto) == Mode::Cpp
    {
        return true;
    }
    if !source.contains("main") {
        return false;
    }
    let mask = code_mask(source, Default::default()).text;
    if mask.contains(":=") || has_cpp_region(&mask) {
        return false;
    }
    has_main(&mask)
}

fn std_qualifier(tokens: &[Token], mut index: usize) -> bool {
    let before = |i: usize| i.checked_sub(1).map_or("", |n| tokens[n].text.as_str());
    let next = tokens[index + 1].text.as_str();
    let after = tokens.get(index + 2).map(|t| t.text.as_str());
    if before(index) == "ranges" && before(index - 1) == "::" && before(index - 2) == "std" {
        return tokens[index + 1].kind == "IDENT";
    }
    if before(index) == "atcoder" {
        return tokens[index + 1].kind == "IDENT";
    }
    if matches!(next, "mod" | "set_mod") {
        // The checked static member may follow an explicit decimal ID.
        // Template validation and the const/dynamic distinction belong to
        // the parser, not this pre-parse native syntax check.
        let mut end = index;
        if before(end) == ">" && end >= 3 && tokens[end - 2].kind == "NUMBER" {
            end -= 2;
            if before(end) == "-" {
                end -= 1;
            }
            if before(end) != "<" {
                return false;
            }
            end -= 1;
        }
        if end >= 3
            && before(end - 1) == "::"
            && before(end - 2) == "atcoder"
            && crate::acl::type_header(before(end)) == Some("modint")
        {
            return true;
        }
    }
    if matches!(next, "std" | "atcoder") && after == Some("::") {
        return true;
    }
    if before(index) == "std" {
        if crate::parser::std_header(next).is_some()
            || crate::parser::is_std_type(next)
            || next == "ranges" && after == Some("::")
            || tokens[index + 1].kind == "IDENT" && matches!(after, Some("(" | "<"))
        {
            return true;
        }
        index -= 1;
        if before(index) == "::" {
            index -= 1
        }
    } else if next != "std" {
        return false;
    }
    if before(index) == "const" {
        index -= 1
    }
    if before(index) == "(" {
        index -= 1
    }
    matches!(before(index), "catch" | "throw")
}
fn native_keyword(text: &str) -> bool {
    matches!(
        text,
        "template"
            | "namespace"
            | "class"
            | "using"
            | "typedef"
            | "enum"
            | "concept"
            | "extern"
            | "union"
    )
}

fn cpp_tokens(tokens: &[Token], mixed: bool, pure_v2: bool) -> bool {
    let mut square = 0isize;
    for (i, token) in tokens.iter().enumerate() {
        let text = token.text.as_str();
        if matches!(token.kind.as_str(), "CPP_DIRECTIVE" | "CPP_LITERAL")
            || native_keyword(text)
            || !pure_v2 && matches!(text, "try" | "catch" | "throw")
        {
            return true;
        }
        match text {
            "[" => square += 1,
            "]" => square -= 1,
            "::" if square == 0 && (!pure_v2 || !std_qualifier(tokens, i)) => return true,
            _ => {}
        }
    }
    tokens.iter().any(|t| t.text == "main")
        && (has_native_main(tokens)
            || mixed
                && tokens
                    .windows(2)
                    .any(|w| w[0].text == "main" && w[0].indent == 0 && w[1].text == ":"))
}

pub fn uses_cpp(source: &str, strict_lex: bool, pure_v2: bool) -> Result<bool, KumaError> {
    match lex(source, true) {
        Ok(tokens) => Ok(cpp_tokens(
            &tokens,
            source_mode(source, Mode::Auto) == Mode::Mixed,
            pure_v2,
        )),
        Err(e) if strict_lex => Err(e),
        Err(_) => Ok(true),
    }
}

fn boundary_error(tokens: &[Token]) -> KumaError {
    let index = tokens.iter().enumerate().position(|(i, t)| {
        native_keyword(&t.text)
            || t.text == "__LINE__"
            || t.text == "::" && !std_qualifier(tokens, i)
            || t.text == "int" && tokens[i + 1].text == "main"
    });
    let main = index.is_some_and(|i| {
        tokens[i].text == "int"
            && tokens.get(i + 1..i + 5).is_some_and(|s| {
                s.iter()
                    .map(|t| t.text.as_str())
                    .eq(["main", "(", ")", "{"])
            })
            && tokens[i + 5..].iter().any(|t| t.text == ":=")
    });
    let hint = if main {
        "Kumaでは main を自動生成します。int main() { を main: に替え、対応する } を外して中のKuma文を1段字下げしてください。C++の文は cpp { ... } に書きます。"
    } else {
        "型・関数は cpp global { ... }、文は cpp { ... }、式は cpp<T>{...} に書きます。Kumaの実行文は行頭か main: の中に置けます。"
    };
    KumaError {
        message: "C++の宣言や式は範囲を明示してください".into(),
        token: index.map(|i| tokens[i].clone()),
        code: "KUMA_V2_CPP",
        hint: Some(hint.into()),
    }
}

/// A native input remains byte-identical in the caller. For a checked unit,
/// keep the unmodified source alongside the projection for diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceUnit {
    Native,
    Kuma { view: Projection, nodes: Vec<Node> },
}

pub fn parse_v2(source: &str, filename: &str) -> Result<SourceUnit, KumaError> {
    if native_unit(source, filename) {
        return Ok(SourceUnit::Native);
    }
    let view = project(source, false)?;
    let nodes = parse_projected(&view)?;
    Ok(SourceUnit::Kuma { view, nodes })
}

/// Parse an already projected v2 source. The converter can validate and
/// freeze quoted includes between project() and this step, before syntax
/// diagnostics. Only explicit standard headers affect the pure grammar.
pub fn parse_projected(view: &Projection) -> Result<Vec<Node>, KumaError> {
    let mode = source_mode(&view.kuma, Mode::Auto);
    let tokens = lex(&view.kuma, true)?;
    if mode != Mode::Auto || cpp_tokens(&tokens, false, true) || uses_cpp_line_numbers(&view.kuma) {
        return Err(boundary_error(&tokens));
    }
    let options = ParseOptions {
        standard_headers: view.standard_headers(),
        ..ParseOptions::v2()
    };
    parse(&view.kuma, options)
}
