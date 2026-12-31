//! Extra admission checks for jobs on the Mobile host. This is deliberately
//! narrower than desktop C++. The compiler and runtime still need separate
//! OS sandboxes. No text accepted here is substituted into a conversion.
use crate::{
    acl, code_mask, lex_spanned, native_unit, project, source_mode, standard,
    uses_cpp_line_numbers, KumaError, Mode, Projection, Token,
};
use std::collections::BTreeSet;

pub const MAX_SOURCE: usize = 65_536;

// Names in addition to the checked Kuma surface. Only offer these *inside*
// an explicit C++ body: types and overloads there belong to the C++ driver.
#[rustfmt::skip]
pub const EXTRA_STD: &[&str] = &[
    "cin", "cout", "cerr", "endl", "flush", "fixed", "setprecision", "boolalpha", "size_t",
    "ptrdiff_t", "int32_t", "int64_t", "uint32_t", "uint64_t", "priority_queue", "optional",
    "nullopt", "string_view", "numeric_limits", "tie", "move", "exchange", "forward", "make_heap",
    "push_heap", "pop_heap", "sort_heap", "nth_element", "partial_sort", "partition",
    "stable_partition", "minmax_element", "find_if", "find_if_not", "count_if", "all_of", "any_of",
    "none_of", "for_each", "equal", "equal_range", "copy", "copy_if", "copy_n", "reverse_copy",
    "rotate", "transform", "unique", "remove_if", "merge", "inplace_merge", "set_union",
    "set_difference", "set_intersection", "set_symmetric_difference", "includes", "partial_sum",
    "adjacent_difference", "inner_product", "reduce", "transform_reduce", "inclusive_scan",
    "exclusive_scan", "next", "prev", "advance", "distance", "rbegin", "rend", "back_inserter",
    "to_string", "stoi", "stoll", "getline", "sin", "cos", "tan", "acos", "asin", "atan2", "log",
    "log2", "exp", "fabs", "fmod", "isfinite",
];

#[rustfmt::skip]
pub const EXTRA_RANGES: &[&str] = &[
    "minmax_element", "nth_element", "partial_sort", "partition", "rotate", "unique", "all_of",
    "any_of", "none_of", "find_if", "count_if", "equal_range", "equal", "copy", "transform",
    "distance", "next", "prev", "rbegin", "rend",
];

pub(crate) fn error(line: usize, column: usize, detail: &str) -> KumaError {
    KumaError::new(
        format!("MobileのC++では{detail}"),
        Token::new("CPP", "cpp", line, column, 0),
    )
    .with_code("KUMA_MOBILE_CPP")
    .with_hint(
        "Kumaの変数は @名前 で参照し、標準名とACL名には std:: または atcoder:: を付けてください。",
    )
}

#[rustfmt::skip]
const PRIMITIVE: &[&str] = &[
    "auto", "bool", "char", "short", "int", "long", "signed", "unsigned", "float", "double",
    "size_t", "ptrdiff_t", "int32_t", "int64_t", "uint32_t", "uint64_t",
];

#[rustfmt::skip]
const RESERVED: &[&str] = &[
    "asm", "extern", "import", "module", "namespace", "using", "main", "operator",
    "reinterpret_cast", "const_cast", "new", "delete", "system", "popen", "fork", "vfork",
    "execve", "getenv", "setenv", "fopen", "freopen", "open", "socket", "connect", "syscall",
    "dlopen", "dlsym", "exit", "abort",
];

#[rustfmt::skip]
const KEYWORD: &[&str] = &[
    "std", "atcoder", "const", "constexpr", "true", "false", "nullptr", "if", "else", "for",
    "while", "do", "break", "continue", "return", "switch", "case", "default", "static_cast",
    "sizeof", "void", "decltype", "and", "or", "not", "xor", "mutable", "noexcept",
];

fn primitive(word: &str) -> bool {
    PRIMITIVE.contains(&word)
}

fn value_type(word: &str) -> bool {
    primitive(word)
        || standard::type_header(word).is_some()
        || acl::type_header(word).is_some()
        || matches!(word, "priority_queue" | "optional" | "string_view")
}

fn library(root: &str, name: &str) -> bool {
    match root {
        "std" => {
            name == "ranges"
                || standard::type_header(name).is_some()
                || standard::function(name).is_some()
                || EXTRA_STD.contains(&name)
        }
        "ranges" => {
            standard::function(&format!("ranges::{name}")).is_some() || EXTRA_RANGES.contains(&name)
        }
        "atcoder" => acl::header(name).is_some(),
        ">" | ">>" => matches!(name, "mod" | "set_mod" | "min" | "max" | "lowest"),
        _ => acl::type_header(root).is_some() && matches!(name, "mod" | "set_mod"),
    }
}

#[rustfmt::skip]
const MEMBERS: &[&str] = &[
    "begin", "end", "cbegin", "cend", "rbegin", "rend", "crbegin", "crend", "size", "empty",
    "front", "back", "push_back", "pop_back", "push_front", "pop_front", "push", "pop", "top",
    "at", "assign", "insert", "emplace", "emplace_back", "emplace_front", "reserve", "resize",
    "capacity", "clear", "swap", "erase", "find", "rfind", "lower_bound", "upper_bound",
    "equal_range", "contains", "count", "first", "second", "length", "substr", "append", "replace",
    "compare", "starts_with", "ends_with", "fill", "flip", "set", "reset", "test", "all", "any",
    "none", "to_string", "to_ullong", "to_ulong", "value", "value_or", "has_value", "data", "base",
    "sort", "reverse", "unique", "remove", "tie", "precision", "sync_with_stdio",
];

fn member(name: &str) -> bool {
    MEMBERS.contains(&name)
        || acl::DSU_METHODS
            .iter()
            .chain(acl::MODINT_METHODS)
            .any(|m| m.0 == name)
}

// Only recognize local declarations headed by built-in or explicitly
// qualified value types. This is a name filter, never a C++ type checker.
fn declarator(tokens: &[Token]) -> bool {
    let mut left = tokens;
    // Simple groups such as int a, b; and auto [lo, hi]. Do not treat a
    // comma after an initializer or function argument as a declaration.
    for _ in 0..32 {
        let [rest @ .., id, comma] = left else { break };
        if id.kind != "IDENT" || comma.text != "," {
            break;
        }
        left = rest;
    }
    let binding = left.last().is_some_and(|t| t.text == "[");
    if binding {
        left = &left[..left.len() - 1];
    }
    while let Some((t, rest)) = left.split_last() {
        if !matches!(t.text.as_str(), "const" | "&" | "&&") {
            break;
        }
        left = rest;
    }
    let Some((t, rest)) = left.split_last() else {
        return false;
    };
    if binding {
        return t.text == "auto";
    }
    if value_type(&t.text) {
        return true;
    }
    if !matches!(t.text.as_str(), ">" | ">>") {
        return false;
    }
    let mut depth = t.text.len();
    for (i, token) in rest.iter().enumerate().rev().take(128) {
        match token.text.as_str() {
            ">" => depth += 1,
            ">>" => depth += 2,
            "<" => {
                depth -= 1;
                if depth == 0 {
                    return i > 0 && value_type(&rest[i - 1].text);
                }
            }
            ";" | "{" | "}" | "=" => break,
            _ => {}
        }
    }
    false
}

enum Refusal {
    Body(String),
    Name(usize, String),
}

fn body_allowed(body: &str, locals: &mut BTreeSet<String>) -> Result<(), Refusal> {
    let code = code_mask(body, Default::default()).text;
    if !code.is_ascii()
        || code.contains(['#', '\\'])
        || ["%:", "??", "[["].iter().any(|s| code.contains(s))
    {
        return Err(Refusal::Body(
            "前処理、拡張構文、非ASCII識別子は使えません".into(),
        ));
    }
    // The projection validates each @ reference before admission. Preserve
    // its offset while using the ordinary token scanner for names/operators.
    let probe = code.replace('@', " ");
    let mut tokens: Vec<Token> = Vec::new();
    for (token, span) in lex_spanned(&probe, true).map_err(|e| Refusal::Body(e.message))? {
        if matches!(token.kind.as_str(), "NEWLINE" | "EOF") {
            continue;
        }
        if token.kind == "IDENT" {
            let name = token.text.as_str();
            let left = |n: usize| {
                tokens
                    .len()
                    .checked_sub(n)
                    .map_or("", |i| tokens[i].text.as_str())
            };
            let denied = || Refusal::Name(span.start, name.to_owned());
            if name.starts_with('_')
                || name.contains("__")
                || name.starts_with("kuma_gen_")
                || RESERVED.contains(&name)
            {
                return Err(denied());
            }
            if code[..span.start].ends_with('@') {
                // The semantic stage resolves the actual Kuma binding.
            } else if left(1) == "." || left(1) == "->" {
                if !member(name) {
                    return Err(denied());
                }
            } else if left(1) == "::" && !matches!(name, "std" | "atcoder") {
                if !library(left(2), name) {
                    return Err(denied());
                }
            } else if !primitive(name) && !KEYWORD.contains(&name) {
                // Never use a local from an earlier scope to authorize an
                // unqualified call. Direct initialization is a declaration.
                if declarator(&tokens) {
                    locals.insert(name.to_owned());
                } else if !locals.contains(name) || code[span.end..].trim_start().starts_with('(') {
                    return Err(denied());
                }
            }
        }
        tokens.push(token);
    }
    Ok(())
}

/// Also used with the recoverable editor projection. Passing a draft here
/// can never authorize a job: check_source always reprojects the original.
pub fn check_regions(source: &str, view: &Projection) -> Result<(), KumaError> {
    if !view.globals.is_empty() || !view.includes.is_empty() || !view.user_macros.is_empty() {
        return Err(error(1, 1, "ヘッダ指定、マクロ、cpp global は使えません"));
    }
    if view.regions.len() != view.spans.len() {
        return Err(error(1, 1, "未確定のC++範囲は使えません"));
    }
    let mut locals = BTreeSet::new();
    for ((&(line, column), (body, _)), &(_, end)) in view.regions.iter().zip(&view.spans) {
        match body_allowed(body, &mut locals) {
            Ok(()) => continue,
            Err(Refusal::Body(reason)) => return Err(error(line, column, &reason)),
            Err(Refusal::Name(offset, name)) => {
                let mut issue = error(line, column, &format!("「{name}」をこの位置で使えません"));
                // Each masked scalar occupies one ASCII byte here. Use the
                // original span, never the editor's UTF-16-padded projection.
                let at = end
                    .checked_sub(1 + body.chars().count())
                    .and_then(|start| source.char_indices().nth(start + offset))
                    .map(|(byte, _)| byte)
                    .filter(|&byte| source[byte..].starts_with(&name))
                    .and_then(|byte| kuma_core::LineIndex::new(source).position(byte));
                if let Some(pos) = at {
                    issue.token = Some(Token::new("IDENT", name, pos.line, pos.column, 0));
                }
                return Err(issue);
            }
        }
    }
    Ok(())
}

pub fn check_source(source: &str) -> Result<(), KumaError> {
    if source.len() > MAX_SOURCE
        || source.contains('\0')
        || source.trim().is_empty()
        || source_mode(source, Mode::Auto) != Mode::Auto
        || native_unit(source, "Play.kuma")
        || uses_cpp_line_numbers(source)
    {
        return Err(error(
            1,
            1,
            "64 KiB以内のKuma v2の本文を指定してください。mainや混在指定は不要です",
        ));
    }
    let view = project(source, false)?;
    check_regions(source, &view)?;
    if !view.bindings.is_empty() {
        return Err(error(1, 1, "未確定のC++範囲は使えません"));
    }
    crate::dispatch::projected_parser(&view, false)?.program()?;
    Ok(())
}
