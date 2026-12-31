//! Extra admission checks for jobs on the Mobile host. This is deliberately
//! narrower than desktop C++. The compiler and runtime still need separate
//! OS sandboxes. No text accepted here is substituted into a conversion.
use crate::{
    acl, code_mask, lex_spanned, native_unit, project, source_mode, standard,
    uses_cpp_line_numbers, KumaError, Mode, Projection, Token,
};
use std::collections::BTreeSet;

pub const MAX_SOURCE: usize = 65_536;

// Contest APIs in addition to the checked Kuma surface. Types and overloads
// belong to the same C++ compiler for direct statements and explicit regions.
#[rustfmt::skip]
pub const EXTRA_STD: &[&str] = &[
    "cin", "cout", "cerr", "endl", "flush", "fixed", "setprecision", "boolalpha", "size_t",
    "ptrdiff_t", "int32_t", "int64_t", "uint32_t", "uint64_t", "priority_queue", "optional",
    "nullopt", "string_view", "numeric_limits", "tie", "move", "exchange", "forward", "make_heap",
    "push_heap", "pop_heap", "sort_heap", "nth_element", "partial_sort", "partition",
    "stable_partition", "minmax_element", "find_if", "find_if_not", "count_if", "all_of", "any_of",
    "none_of", "for_each", "equal", "equal_range", "copy", "copy_if", "copy_n", "reverse_copy",
    "rotate", "transform", "unique", "remove", "remove_if", "merge", "inplace_merge", "set_union",
    "set_difference", "set_intersection", "set_symmetric_difference", "includes", "partial_sum",
    "adjacent_difference", "inner_product", "reduce", "transform_reduce", "inclusive_scan",
    "exclusive_scan", "next", "prev", "advance", "distance", "rbegin", "rend", "back_inserter",
    "to_string", "stoi", "stoll", "getline", "sin", "cos", "tan", "acos", "asin", "atan2", "log",
    "log2", "exp", "fabs", "fmod", "isfinite",
    "ios", "ios_base", "clog", "ws", "istringstream", "ostringstream", "stringstream",
    "istream", "ostream", "span", "variant", "visit", "views", "complex", "valarray",
    "stol", "stoul", "stoull", "stof", "stod", "stold", "fill_n", "iter_swap", "swap_ranges",
    "erase", "erase_if", "is_heap", "is_heap_until", "istream_iterator", "ostream_iterator",
    "crbegin", "crend", "to_array", "forward_list", "numbers", "byteswap", "is_integral_v",
    "underlying_type_t", "is_function_v", "front_inserter", "inserter", "apply", "tuple_cat",
    "ignore", "as_const", "to_underlying", "initializer_list", "byte", "int8_t", "int16_t",
    "uint8_t", "uint16_t", "expected", "println", "print", "format", "is_same_v", "extent_v",
    "remove_cvref_t", "pair", "exception", "runtime_error", "out_of_range", "invalid_argument",
    "logic_error", "length_error", "greater_equal", "less_equal", "hash", "function",
    "make_unique", "unique_ptr", "make_shared", "shared_ptr", "weak_ptr", "ref", "cref",
    "reference_wrapper", "move_only_function",
];

#[rustfmt::skip]
pub const EXTRA_RANGES: &[&str] = &[
    "minmax_element", "nth_element", "partial_sort", "partition", "rotate", "unique", "all_of",
    "any_of", "none_of", "find_if", "count_if", "equal_range", "equal", "copy", "transform",
    "distance", "next", "prev", "rbegin", "rend", "iota", "fold_left", "fold_right", "fold_left_first",
    "fold_right_last", "contains", "contains_subrange", "to", "remove", "remove_if", "make_heap",
    "push_heap", "pop_heap", "sort_heap", "is_heap", "is_heap_until",
];

pub(crate) fn error(line: usize, column: usize, detail: &str) -> KumaError {
    KumaError::new(
        format!("MobileのC++では{detail}"),
        Token::new("CPP", "cpp", line, column, 0),
    )
    .with_code("KUMA_MOBILE_CPP")
    .with_hint(
        "標準名とACL名には std:: または atcoder:: を付けてください。cpp ブロック内でKumaの変数を参照するときだけ @名前 を使います。",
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
    "try", "catch", "throw", "alignof", "static_assert", "consteval",
];

fn primitive(word: &str) -> bool {
    PRIMITIVE.contains(&word)
}

fn value_type(word: &str) -> bool {
    primitive(word)
        || standard::type_header(word).is_some()
        || acl::type_header(word).is_some()
        || crate::cpp23::header("atcoder", word).is_some()
        || matches!(
            word,
            "priority_queue"
                | "optional"
                | "string_view"
                | "span"
                | "variant"
                | "complex"
                | "valarray"
                | "forward_list"
                | "istringstream"
                | "ostringstream"
                | "stringstream"
                | "function"
                | "unique_ptr"
                | "shared_ptr"
                | "weak_ptr"
                | "int8_t"
                | "int16_t"
                | "uint8_t"
                | "uint16_t"
        )
}

/// Candidate names for completion. Overloads that share a spelling with
/// a resource operation must additionally pass library_reference.
pub fn library(root: &str, name: &str) -> bool {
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
        "atcoder" => acl::header(name).is_some() || crate::cpp23::header("atcoder", name).is_some(),
        "ios" | "ios_base" => name == "sync_with_stdio",
        "numbers" => matches!(name, "pi" | "pi_v" | "e" | "e_v" | "sqrt2" | "sqrt2_v"),
        "views" => matches!(
            name,
            "iota"
                | "reverse"
                | "filter"
                | "transform"
                | "take"
                | "drop"
                | "all"
                | "keys"
                | "values"
                | "enumerate"
                | "zip"
                | "join"
                | "split"
                | "slide"
                | "chunk"
        ),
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
    "real", "imag", "str", "sum", "add", "get", "prod", "all_prod", "apply", "max_right",
    "min_left", "add_edge", "flow", "slope", "edges", "get_edge", "change_edge", "min_cut",
    "scc", "add_clause", "satisfiable", "answer", "what", "shrink_to_fit", "subspan", "size_bytes",
    "remove_prefix", "remove_suffix", "find_first_of", "find_last_of", "c_str", "to_vector",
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

fn reserved(name: &str) -> bool {
    !name.is_ascii()
        || name.starts_with('_')
        || name.contains("__")
        || name.starts_with("kuma_gen_")
        || RESERVED.contains(&name)
}

fn permitted_spelling(code: &str) -> bool {
    code.is_ascii() && !code.contains(['#', '\\']) && !code.contains("%:") && !code.contains("??")
}

// The <algorithm> overload and the C file operation have the same name.
// Only a direct three-argument call is eligible. A reference to the overload
// set or ambiguous top-level template commas are never sufficient.
fn remove_algorithm(after: &[Token]) -> bool {
    let Some((open, tail)) = after.split_first() else {
        return false;
    };
    if open.text != "(" {
        return false;
    }
    let mut close = vec![")"];
    let mut commas = 0;
    for t in tail {
        match t.text.as_str() {
            "(" => close.push(")"),
            "[" => close.push("]"),
            "{" => close.push("}"),
            right @ (")" | "]" | "}") => {
                if close.pop() != Some(right) {
                    return false;
                }
                if close.is_empty() {
                    return commas == 2;
                }
            }
            "<" | ">" | ">>" | ";" if close.len() == 1 => return false,
            "," if close.len() == 1 => commas += 1,
            _ => {}
        }
    }
    false
}

fn library_reference(root: &str, name: &str, after: &[Token]) -> bool {
    if (root, name) == ("std", "remove") {
        return remove_algorithm(after);
    }
    library(root, name)
}

// Look only at original tokens. A checked operand or capture must resolve at
// this precise occurrence. Unknown calls are never authorized by a name in a
// different block. Explicit cpp still uses @ for a Kuma binding.
fn allowed_name(
    token: &Token,
    tokens: &[Token],
    locals: &mut BTreeSet<String>,
    after: &[Token],
    binding: impl FnOnce() -> bool,
) -> bool {
    let name = token.text.as_str();
    let left = |n: usize| {
        tokens
            .len()
            .checked_sub(n)
            .map_or("", |i| tokens[i].text.as_str())
    };
    if reserved(name) {
        return false;
    }
    if matches!(left(1), "." | "->") {
        return member(name);
    }
    if left(1) == "::" && !matches!(name, "std" | "atcoder") {
        return library_reference(left(2), name, after);
    }
    if primitive(name) || KEYWORD.contains(&name) {
        return true;
    }
    if declarator(tokens) {
        locals.insert(name.to_owned());
        return true;
    }
    let call = after.first().is_some_and(|t| t.text == "(");
    (!call && locals.contains(name)) || binding()
}

fn body_allowed(body: &str, locals: &mut BTreeSet<String>) -> Result<(), Refusal> {
    let code = code_mask(body, Default::default()).text;
    if !permitted_spelling(&code) || code.contains("[[") {
        return Err(Refusal::Body(
            "前処理、拡張構文、非ASCII識別子は使えません".into(),
        ));
    }
    // The projection validates each @ reference before admission. Preserve
    // its offset while using the ordinary token scanner for names/operators.
    let probe = code.replace('@', " ");
    let (tokens, spans): (Vec<_>, Vec<_>) = lex_spanned(&probe, true)
        .map_err(|e| Refusal::Body(e.message))?
        .into_iter()
        .filter(|(t, _)| !matches!(t.kind.as_str(), "NEWLINE" | "EOF"))
        .unzip();
    for (i, (token, span)) in tokens.iter().zip(&spans).enumerate() {
        if token.kind == "IDENT" {
            let marked = code[..span.start].ends_with('@');
            let allowed = if marked {
                !reserved(&token.text)
            } else {
                allowed_name(token, &tokens[..i], locals, &tokens[i + 1..], || false)
            };
            if !allowed {
                return Err(Refusal::Name(span.start, token.text.clone()));
            }
        }
    }
    Ok(())
}

/// Literal keys only. No filesystem lookup, user search path, macro,
/// conditional directive, or inclusion of arbitrary files on the host.
pub fn header(literal: &str) -> bool {
    if matches!(literal, "\"ac.hpp\"" | "\"ac_io.hpp\"") {
        return true;
    }
    let Some(header) = literal.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
        return false;
    };
    if let Some(acl) = header.strip_prefix("atcoder/") {
        return matches!(
            acl,
            "all"
                | "convolution"
                | "dsu"
                | "fenwicktree"
                | "lazysegtree"
                | "math"
                | "maxflow"
                | "mincostflow"
                | "modint"
                | "scc"
                | "segtree"
                | "string"
                | "twosat"
        );
    }
    matches!(
        header,
        "algorithm"
            | "array"
            | "bit"
            | "bitset"
            | "bits/stdc++.h"
            | "cassert"
            | "cctype"
            | "charconv"
            | "climits"
            | "cmath"
            | "compare"
            | "complex"
            | "concepts"
            | "cstddef"
            | "cstdint"
            | "deque"
            | "exception"
            | "expected"
            | "format"
            | "forward_list"
            | "functional"
            | "initializer_list"
            | "iomanip"
            | "ios"
            | "iosfwd"
            | "iostream"
            | "istream"
            | "iterator"
            | "limits"
            | "list"
            | "map"
            | "memory"
            | "numbers"
            | "numeric"
            | "optional"
            | "ostream"
            | "print"
            | "queue"
            | "ranges"
            | "set"
            | "span"
            | "sstream"
            | "stack"
            | "stdexcept"
            | "string"
            | "string_view"
            | "tuple"
            | "type_traits"
            | "unordered_map"
            | "unordered_set"
            | "utility"
            | "valarray"
            | "variant"
            | "vector"
    )
}

/// Also used with the recoverable editor projection. Passing a draft here
/// can never authorize a job: check_source always reprojects the original.
pub fn check_regions(source: &str, view: &Projection) -> Result<(), KumaError> {
    if !view.globals.is_empty() || !view.user_macros.is_empty() {
        return Err(error(1, 1, "マクロ、cpp global は使えません"));
    }
    for (literal, at) in &view.includes {
        if !header(literal) {
            return Err(denied(
                at,
                "固定版で確認できる標準・ACL・同梱ヘッダだけを使えます",
            ));
        }
    }
    let preamble =
        view.includes.len() + usize::from(source_mode(source, Mode::Auto) == Mode::Mixed);
    if preamble + view.regions.len() != view.spans.len() {
        return Err(error(1, 1, "未確定のC++範囲は使えません"));
    }
    let mut locals = BTreeSet::new();
    for ((&(line, column), (body, _)), &(_, end)) in
        view.regions.iter().zip(view.spans.iter().skip(preamble))
    {
        match body_allowed(body, &mut locals) {
            Ok(()) => continue,
            Err(Refusal::Body(reason)) => return Err(error(line, column, &reason)),
            Err(Refusal::Name(offset, name)) => {
                let mut issue = error(line, column, &refusal(&name));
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

fn refusal(name: &str) -> String {
    let reason = match name {
        "ifstream" | "ofstream" | "fstream" | "filesystem" | "filebuf" | "fopen" | "freopen"
        | "open" | "remove" => "ファイル操作に使える名前です",
        "socket" | "connect" | "send" | "recv" => "外部との通信は許可されていません",
        "fork" | "vfork" | "execve" | "system" | "popen" | "thread" | "jthread" | "async"
        | "getenv" | "setenv" => "別のプロセスやスレッド、ホストの環境にはアクセスできません",
        "asm" | "extern" | "dlopen" | "dlsym" | "syscall" | "new" | "delete"
        | "reinterpret_cast" | "const_cast" => "メモリや実行環境への直接操作は検査できません",
        _ => "この位置で参照できる変数や、確認済みの標準・ACL名ではありません",
    };
    format!("「{name}」を使えません。{reason}")
}

fn denied(token: &Token, detail: &str) -> KumaError {
    let mut issue = error(token.line, token.column, detail);
    issue.token = Some(token.clone());
    issue
}

// The archive path keeps native C++ semantics. Admit only an inspectable
// single entry point, with an optional standard using-directive. In mixed
// code imports remain explicit. The OS sandbox is mandatory on both paths.
fn check_native(source: &str, view: &Projection) -> Result<(), KumaError> {
    let boundary = || {
        error(
            1,
            1,
            "単独の int main() と確認済みの標準・ACLヘッダを使ってください",
        )
    };
    let code = code_mask(&view.kuma, Default::default()).text;
    if !view.regions.is_empty()
        || view.includes.iter().any(|(h, _)| h.starts_with('"'))
        || !permitted_spelling(&code)
        || code.contains("[[")
    {
        return Err(boundary());
    }
    // The independent archive pass must approve the same unmodified source.
    crate::cpp23::desktop_archive_edits(source)?;
    let tokens = crate::lex_native(&view.kuma)?
        .into_iter()
        .filter(|t| !matches!(t.kind.as_str(), "NEWLINE" | "EOF"))
        .collect::<Vec<_>>();
    let mut it = tokens.iter().peekable();
    let using_std = it.next_if(|p| p.text == "using").is_some();
    if using_std {
        for expected in ["namespace", "std", ";"] {
            it.next_if(|p| p.text == expected).ok_or_else(boundary)?;
        }
    }
    it.next_if(|p| matches!(p.text.as_str(), "int" | "signed"))
        .ok_or_else(boundary)?;
    it.next_if(|p| p.text == "main").ok_or_else(boundary)?;
    it.next_if(|p| p.text == "(").ok_or_else(boundary)?;
    it.next_if(|p| p.text == "void");
    it.next_if(|p| p.text == ")").ok_or_else(boundary)?;
    it.next_if(|p| p.text == "{").ok_or_else(boundary)?;
    let body = &tokens[tokens.len() - it.len()..];
    let mut depth = 1usize;
    let mut locals = BTreeSet::new();
    let mut closures = Vec::new();
    for (i, token) in body.iter().enumerate() {
        let name = token.text.as_str();
        let after = &body[i + 1..];
        match name {
            "{" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    return if after.is_empty() {
                        Ok(())
                    } else {
                        Err(boundary())
                    };
                }
                while closures.last().is_some_and(|&(_, level)| level > depth) {
                    closures.pop();
                }
            }
            ":=" | "@" | "#" => return Err(boundary()),
            _ => {}
        }
        if token.kind != "IDENT" {
            continue;
        }
        if !allowed_name(token, &body[..i], &mut locals, after, || {
            (using_std && library_reference("std", name, after))
                || closures.iter().rev().any(|&(s, _)| s == name)
        }) {
            return Err(denied(token, &refusal(name)));
        }
        if i > 0
            && body[i - 1].text == "auto"
            && matches!(after, [eq, open, ..] if eq.text == "=" && open.text == "[")
        {
            closures.push((name, depth));
        }
    }
    Err(boundary())
}

/// Inspect the caller's exact token stream, keeping Kuma collections out
/// of the native attribute check and requiring actual binding sites.
fn check_fragments(
    source: &str,
    tokens: &[Token],
    fragments: &crate::cpp23::Fragments,
    resolved: &mut impl FnMut(&Token) -> bool,
) -> Result<(), KumaError> {
    use crate::cpp23::Form;
    // A bare resource call can parse as an ordinary Kuma call even when
    // there is no C++ fragment. Keep genuine Kuma function bindings legal.
    for (i, token) in tokens.iter().enumerate() {
        if token.kind == "IDENT"
            && matches!(
                token.text.as_str(),
                "system"
                    | "fopen"
                    | "freopen"
                    | "open"
                    | "popen"
                    | "getenv"
                    | "setenv"
                    | "socket"
                    | "connect"
                    | "send"
                    | "recv"
                    | "fork"
                    | "vfork"
                    | "execve"
                    | "syscall"
                    | "dlopen"
                    | "dlsym"
            )
            && tokens.get(i + 1).is_some_and(|t| t.text == "(")
            && !resolved(token)
        {
            return Err(denied(token, &refusal(&token.text)));
        }
    }
    if fragments.is_empty() {
        return Ok(());
    }
    let code = code_mask(source, Default::default()).text;
    if !permitted_spelling(&code) {
        return Err(error(
            1,
            1,
            "前処理、行の連結、拡張構文、非ASCII識別子は使えません",
        ));
    }
    for (anchor, part) in fragments.values() {
        if part.form() == Form::Definition || part.allocation().is_some() {
            return Err(denied(
                anchor,
                "グローバルなC++定義・動的な生ポインタ操作は使えません",
            ));
        }
        let mut locals = BTreeSet::new();
        let slice = &tokens[part.source_tokens.clone()];
        let written: Vec<_> = slice
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .cloned()
            .collect();
        for (i, token) in written.iter().enumerate() {
            let after = &written[i + 1..];
            if token.kind == "CPP_DIRECTIVE"
                || token.text == "[" && after.first().is_some_and(|t| t.text == "[")
            {
                return Err(denied(token, "前処理指令やC++属性は使えません"));
            }
            let name = token.text.as_str();
            let output = i == 0
                && matches!(part.form(), Form::Print | Form::Println)
                && matches!(name, "print" | "println");
            if token.kind == "IDENT"
                && !output
                && !allowed_name(token, &written[..i], &mut locals, after, || resolved(token))
            {
                return Err(denied(token, &refusal(name)));
            }
        }
    }
    Ok(())
}

pub fn check_source(source: &str) -> Result<(), KumaError> {
    check_with_bindings(source, |_| false)
}

/// The semantic frontend supplies resolved occurrence sites. Without that
/// evidence an unqualified name crossing into native C++ is refused.
pub fn check_with_bindings(
    source: &str,
    mut resolved: impl FnMut(&Token) -> bool,
) -> Result<(), KumaError> {
    if source.len() > MAX_SOURCE
        || source.contains('\0')
        || source.trim().is_empty()
        || uses_cpp_line_numbers(source)
        || source
            .split(['\r', '\n'])
            .any(|line| line.trim_end().ends_with('\\'))
    {
        return Err(error(
            1,
            1,
            "64 KiB以内の本文を指定してください。NUL、行の連結、行番号マクロは使えません",
        ));
    }
    let view = project(source, false)?;
    check_regions(source, &view)?;
    if !view.bindings.is_empty() {
        return Err(error(1, 1, "未確定のC++範囲は使えません"));
    }
    if native_unit(source, "Play.kuma") {
        return check_native(source, &view);
    }
    crate::dispatch::inspected_parser(&view, |tokens, fragments| {
        check_fragments(&view.kuma, tokens, fragments, &mut resolved)
    })?
    .program()?;
    Ok(())
}
