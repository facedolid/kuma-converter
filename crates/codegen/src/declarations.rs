//! Namespace-level units in the pinned provider headers. These rules mirror
//! kuma_v2_pure.declarations, not a parser for arbitrary user C++.
use crate::lex::{code_mask, identifiers};
use std::borrow::Cow;
use std::collections::BTreeSet;

#[derive(Debug)]
pub(crate) struct Unit {
    pub names: BTreeSet<String>,
    pub uses: BTreeSet<String>,
    pub text: String,
}

const UNCLOSED: &str = "ヘッダの宣言が閉じていません";

fn word(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn first_word(s: &str) -> &str {
    s.split(|c| !word(c)).next().unwrap_or_default()
}

fn after_keyword<'a>(s: &'a str, keyword: &str) -> Option<&'a str> {
    let tail = s.strip_prefix(keyword)?;
    tail.starts_with(char::is_whitespace)
        .then(|| tail.trim_start())
}

fn keyword(s: &str) -> bool {
    // Keep this list in sync with submit._CXX_KEYWORDS.
    const WORDS: &str = "alignas alignof and and_eq asm auto bitand bitor bool break case catch
        char class compl concept const consteval constexpr constinit continue co_await co_return
        co_yield decltype default delete do double dynamic_cast else enum explicit export extern
        false float for friend goto if inline int long mutable namespace new noexcept not not_eq
        nullptr operator or or_eq private protected public register reinterpret_cast requires
        return short signed sizeof static static_assert static_cast struct switch template this
        thread_local throw true try typedef typeid typename union unsigned using virtual void
        volatile wchar_t while xor xor_eq";
    WORDS.split_ascii_whitespace().any(|w| w == s)
}

fn template_tail(s: &str) -> Option<&str> {
    s.trim_start()
        .strip_prefix("template")?
        .trim_start()
        .strip_prefix('<')
}

// Ignore comparisons and nested lambda bodies inside template arguments.
fn without_template(s: &str) -> &str {
    let Some(tail) = template_tail(s) else {
        return s;
    };
    let (mut angles, mut groups) = (1, 0);
    for (i, byte) in tail.bytes().enumerate() {
        match byte {
            b'(' | b'[' | b'{' => groups += 1,
            b')' | b']' | b'}' => groups -= 1,
            b'<' if groups == 0 => angles += 1,
            b'>' if groups == 0 => {
                angles -= 1;
                if angles == 0 {
                    return &tail[i + 1..];
                }
            }
            _ => {}
        }
    }
    s
}

// Return the offset after the closing delimiter, with the opener at byte zero.
fn group_end(s: &str, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0;
    for (i, b) in s.bytes().enumerate() {
        depth += i32::from(b == open) - i32::from(b == close);
        if depth == 0 {
            return Some(i + 1);
        }
    }
    None
}

fn is_type(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| word(c) || c.is_whitespace() || ":<>,*&".contains(c))
}

fn declared_function(line: &str) -> Option<&str> {
    let (prefix, _) = line.split_once('(')?;
    let (ty, name) = prefix.trim_end().rsplit_once(char::is_whitespace)?;
    (is_type(ty.trim()) && name.chars().all(word)).then_some(name)
}

fn trailing_clause(prefix: &str) -> bool {
    let prefix = without_template(prefix).trim();
    if declared_function(prefix).is_none()
        || prefix.contains('{')
        || prefix.split(|c| !word(c)).any(|w| w == "requires")
    {
        return false;
    }
    let declarator = prefix.split_once("->").map_or(prefix, |(head, _)| head);
    declarator.rsplit_once(')').is_some_and(|(_, tail)| {
        tail.split_whitespace()
            .all(|w| matches!(w, "noexcept" | "const"))
    })
}

// A requires-expression can end several lines before the actual declarator.
// A trailing requires-clause, however, precedes the actual function body.
fn without_requirements(s: &str) -> Cow<'_, str> {
    let mut text = Cow::Borrowed(s);
    let mut start = 0;
    while let Some(pos) = text[start..].find("requires") {
        let i = start + pos;
        let tail = &text[i + "requires".len()..];
        start = text.len() - tail.trim_start().len();
        if text[..i].ends_with(word) || tail.starts_with(word) || trailing_clause(&text[..i]) {
            continue;
        }
        let mut body = &text[start..];
        if body.starts_with('(') {
            let Some(end) = group_end(body, b'(', b')') else {
                continue;
            };
            body = body[end..].trim_start();
        }
        if body.starts_with('{') {
            let Some(end) = group_end(body, b'{', b'}') else {
                break;
            };
            let end = text.len() - body.len() + end;
            text.to_mut().replace_range(i..end, " ");
            start = i;
        }
    }
    text
}

fn balance(s: &str, open: u8, close: u8) -> i32 {
    s.bytes()
        .map(|b| i32::from(b == open) - i32::from(b == close))
        .sum()
}

fn block_end(lines: &[&str], start: usize) -> usize {
    let mut template = template_tail(lines[start]).is_some();
    let mut depth = 0;
    let mut started = false;
    for i in start..lines.len() {
        let block;
        let mut line = lines[i];
        if template {
            block = lines[start..=i].join("\n");
            line = without_template(&block);
            if line == block {
                continue;
            }
            template = false;
        }
        depth += balance(line, b'{', b'}');
        started |= line.contains('{');
        if started && depth == 0 {
            if without_requirements(without_template(&lines[start..=i].join("\n"))).contains('{') {
                return i + 1;
            }
            started = false;
        }
        if !started && line.trim_end().ends_with(';') {
            return i + 1;
        }
    }
    lines.len()
}

fn declaration_end(lines: &[&str], start: usize) -> Result<usize, String> {
    let mut i = start;
    let mut parens = 0;
    while i < lines.len() {
        let next = block_end(lines, i);
        for line in &lines[i..next] {
            parens += balance(line, b'(', b')');
        }
        if parens <= 0 && lines[next - 1].trim_end().ends_with([';', '}']) {
            return Ok(next);
        }
        i = next;
    }
    Err(UNCLOSED.to_owned())
}

fn function_name(line: &str) -> Option<&str> {
    declared_function(line).or_else(|| {
        line.match_indices('(').find_map(|(i, _)| {
            let name = line[..i].trim_end().rsplit(|c| !word(c)).next()?;
            (name.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic()) && !keyword(name))
                .then_some(name)
        })
    })
}

fn object_name(line: &str) -> Option<&str> {
    let constant = matches!(first_word(line), "inline" | "constexpr" | "static");
    let pos = line.find(['{', '=', ';', '['])?;
    let (ty, name) = line[..pos].trim_end().rsplit_once(char::is_whitespace)?;
    let tail = &line[pos..];
    if (!constant || tail.starts_with('['))
        && (!is_type(ty) || !tail.ends_with(';') || tail.contains(['(', ')']))
    {
        return None;
    }
    name.chars().all(word).then_some(name)
}

fn fallback_function(signature: &str) -> Option<&str> {
    for (i, _) in signature.match_indices('(') {
        let tail = &signature[i + 1..];
        if let Some(after) = tail.strip_prefix("auto)") {
            if signature[..i].ends_with("decltype") && after.starts_with(char::is_whitespace) {
                let after = after.trim_start();
                let name = first_word(after);
                if !name.is_empty() && after[name.len()..].trim_start().starts_with('(') {
                    return Some(name);
                }
            }
        }
        let name = first_word(tail);
        if !name.is_empty()
            && tail[name.len()..]
                .strip_prefix(')')
                .is_some_and(|s| s.trim_start().starts_with('('))
        {
            return Some(name);
        }
    }
    None
}

fn defined_names(block: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let signature = without_template(block)
        .split('{')
        .next()
        .unwrap_or_default();
    if signature.starts_with("using namespace ")
        || signature.split(|c| !word(c)).any(|s| s == "operator")
    {
        return names;
    }

    let cleaned = without_requirements(block);
    let decl = without_template(&cleaned).trim_start();
    if let Some(tail) = after_keyword(decl, "concept") {
        let name = first_word(tail);
        if tail[name.len()..].trim_start().starts_with('=') {
            names.insert(name.to_owned());
            return names;
        }
    }
    let decl = &decl[..decl.find('{').map_or(decl.len(), |i| i + 1)];
    let mut declares_type = false;
    for raw in decl.lines() {
        let line = without_template(raw).trim_start();
        if let Some(tail) = after_keyword(line, "struct")
            .or_else(|| after_keyword(line, "class"))
            .or_else(|| after_keyword(line, "enum"))
        {
            names.insert(first_word(after_keyword(tail, "class").unwrap_or(tail)).to_owned());
            declares_type = true;
        } else if let Some(tail) = after_keyword(line, "using") {
            let alias = first_word(tail);
            if tail[alias.len()..].trim_start().starts_with('=') {
                names.insert(alias.to_owned());
            } else if let Some((_, name)) = tail
                .strip_suffix(';')
                .and_then(|s| s.trim_end().rsplit_once("::"))
            {
                if name.chars().all(word) {
                    names.insert(name.to_owned());
                }
            }
        } else if let Some(tail) = after_keyword(line, "namespace") {
            let name = first_word(tail);
            if tail[name.len()..].trim_start().starts_with('{') {
                names.insert(name.to_owned());
            }
        } else if let Some(tail) = line
            .strip_prefix('#')
            .and_then(|s| after_keyword(s.trim_start(), "define"))
        {
            names.insert(first_word(tail).to_owned());
        }
    }
    let function = if declares_type {
        None
    } else {
        decl.lines().find_map(function_name)
    };
    if let Some(name) = function {
        names.insert(name.to_owned());
    } else {
        names.extend(
            decl.lines()
                .filter_map(|l| object_name(without_template(l).trim()))
                .map(String::from),
        );
    }
    names.retain(|n| !n.is_empty() && !keyword(n));
    if names.is_empty() {
        if let Some(name) = fallback_function(signature) {
            names.insert(name.to_owned());
        }
    }
    names
}

fn is_namespace(line: &str) -> bool {
    line.strip_prefix("namespace ")
        .and_then(|s| s.strip_suffix('{'))
        .is_some_and(|s| {
            let s = s.trim_end_matches(' ');
            !s.is_empty() && s.chars().all(|c| word(c) || c == ':')
        })
}

fn range_wrapper(line: &str) -> Option<&str> {
    line.strip_prefix("AC_RANGE_ALGORITHM_WRAPPER_(")
        .or_else(|| line.strip_prefix("AC_RANGE_EXTREMA_WRAPPER_("))?
        .strip_suffix(')')
        .filter(|s| !s.is_empty() && s.chars().all(word))
}

pub(crate) fn declarations(body: &str, optional_macros: bool) -> Result<Vec<Unit>, String> {
    declarations_matching(body, optional_macros, &|_| true)
}

/// Keep checking every declaration boundary. Only copy text and index uses
/// for names the caller can select, including every overload of those names.
pub(crate) fn declarations_matching(
    body: &str,
    optional_macros: bool,
    keep: &dyn Fn(&BTreeSet<String>) -> bool,
) -> Result<Vec<Unit>, String> {
    let mask = code_mask(body);
    let original: Vec<_> = body.lines().collect();
    let lines: Vec<_> = mask.lines().collect();
    if original.len() != lines.len() {
        return Err(UNCLOSED.to_owned());
    }
    let mut units = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let start = i;
        let line = lines[i].trim();
        i += 1;
        if line.is_empty() {
            continue;
        }
        let mut names = BTreeSet::new();
        let mut declaration = false;
        if let Some(name) = range_wrapper(line) {
            names.insert(name.to_owned());
        } else if line.starts_with('#') {
            if optional_macros {
                if let Some(name) = after_keyword(line, "#define").map(first_word) {
                    if !matches!(
                        name,
                        "" | "trace"
                            | "trace_idx"
                            | "AC_HAS_ACL"
                            | "AC_RANGE_ALGORITHM_WRAPPER_"
                            | "AC_RANGE_EXTREMA_WRAPPER_"
                    ) {
                        names.insert(name.to_owned());
                    }
                }
            }
            while original[i - 1].ends_with('\\') {
                if i == original.len() {
                    return Err(UNCLOSED.to_owned());
                }
                i += 1;
            }
        } else if line != "}" && !is_namespace(line) {
            i = declaration_end(&lines, start)?;
            declaration = true;
        }

        let masked = lines[start..i].join("\n");
        if declaration {
            names = defined_names(&masked);
        }
        // The native print overload may still be indexed as ::print below.
        let defer = optional_macros && names.contains("print");
        if !defer && !keep(&names) {
            continue;
        }
        let mut text = String::new();
        for src in &original[start..i] {
            if !src.trim().is_empty() && !src.trim_start().starts_with("//") {
                text.push_str(src);
                text.push('\n');
            }
        }
        let mut uses = identifiers(&masked);
        if optional_macros && !line.starts_with('#') && uses.contains("print") {
            // The native ::print overloads are separate from kuma_rt::print.
            if names.len() == 1 && names.remove("print") {
                names.insert("::print".to_owned());
            }
            if text.contains("::print") {
                uses.insert("::print".to_owned());
            }
        }
        if optional_macros && line.starts_with("#define") {
            for prefix in ["AC_REP_2_", "AC_COLLECT_BIND_"] {
                if uses.contains(prefix) {
                    uses.insert(format!("{prefix}0"));
                    uses.insert(format!("{prefix}1"));
                }
            }
        }
        if !defer || keep(&names) {
            units.push(Unit { names, uses, text });
        }
    }
    Ok(units)
}
