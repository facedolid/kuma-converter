//! Expose explicit C++ islands to the Kuma v2 parser without interpreting their bodies.

use crate::mask::is_space;
use crate::{
    code_mask, cpp_include_operand, cpp_line_splices, source_mode, KumaError, MaskOptions, Mode,
    Token,
};
use std::collections::{BTreeMap, BTreeSet};

type Span = (usize, usize);

/// Spans are half-open Unicode scalar ranges in the original input. Region keys
/// are one-based (line, column); their reference spans are relative to the body.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Projection {
    pub kuma: String,
    pub spans: Vec<Span>,
    pub includes: Vec<(String, Token)>,
    pub globals: Vec<(usize, String)>,
    pub user_macros: BTreeSet<String>,
    pub regions: BTreeMap<(usize, usize), (String, Vec<Span>)>,
    /// Editor completion ranges omit '@' and may be empty at the cursor.
    pub bindings: Vec<Span>,
}

impl Projection {
    /// Compatibility aliases recognized only with the bundled ac.hpp.
    pub const AC_TYPE_ALIASES: &'static [(&'static str, &'static str)] = &[
        ("vi", "vec<i32>"),
        ("sll", "set<i64>"),
        ("mll", "map<i64,i64>"),
        ("msi", "map<str,i32>"),
        ("pll", "pair<i64,i64>"),
    ];

    /// Names available to the checked parser and the editor. Only exact
    /// project headers opt into their legacy vocabulary. Never resolve a path
    /// or infer names from generated runtime includes.
    pub fn checked_headers<'a>(literals: impl Iterator<Item = &'a str>) -> BTreeSet<String> {
        let mut headers = BTreeSet::new();
        for literal in literals {
            match literal {
                "\"ac_io.hpp\"" | "<ac_io.hpp>" => {
                    headers.insert("ac_io.hpp".to_owned());
                    headers.insert("ac.hpp".to_owned());
                }
                "\"ac.hpp\"" => {
                    headers.insert("ac.hpp".to_owned());
                }
                _ => {
                    if let Some(name) = literal.strip_prefix('<').and_then(|s| s.strip_suffix('>'))
                    {
                        headers.insert(name.to_owned());
                    }
                }
            }
        }
        headers
    }

    pub fn visible_headers(&self) -> BTreeSet<String> {
        Self::checked_headers(self.includes.iter().map(|(literal, _)| literal.as_str()))
    }

    pub fn standard_headers(&self) -> BTreeSet<String> {
        self.includes
            .iter()
            .filter_map(|(literal, _)| {
                Some(literal.strip_prefix('<')?.strip_suffix('>')?.to_owned())
            })
            .collect()
    }
}

fn error(message: &str, token: &Token) -> KumaError {
    KumaError::new(message, token.clone()).with_code("KUMA_V2_CPP")
}

pub(crate) fn build_condition(line: &str) -> bool {
    let flag = |name: &str| matches!(name, "LOCAL" | "NDEBUG");
    if let Some(name) = line
        .strip_prefix("ifdef")
        .or_else(|| line.strip_prefix("ifndef"))
    {
        return name.starts_with(is_space) && flag(name.trim_start_matches(is_space));
    }
    let Some(tail) = line.strip_prefix("if") else {
        return false;
    };
    let trimmed = tail.trim_start_matches(is_space);
    let test = match trimmed.strip_prefix('!') {
        Some(negated) => negated.trim_start_matches(is_space),
        None if tail != trimmed => trimmed,
        None => return false,
    };
    let Some(name) = test.strip_prefix("defined") else {
        return false;
    };
    if name.starts_with(is_space) && flag(name.trim_start_matches(is_space)) {
        return true;
    }
    name.trim_start_matches(is_space)
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .is_some_and(|s| flag(s.trim_matches(is_space)))
}

fn name_start(c: char) -> bool {
    c == '_' || c.is_ascii_alphabetic()
}

fn name_char(c: char) -> bool {
    c == '_' || c.is_ascii_alphanumeric()
}

fn macro_name(after_hash: &str) -> Option<&str> {
    let text = after_hash.trim_start_matches([' ', '\t']);
    let rest = text
        .strip_prefix("define")
        .or_else(|| text.strip_prefix("undef"))?;
    let name = rest
        .strip_prefix([' ', '\t'])?
        .trim_start_matches([' ', '\t']);
    if !name.starts_with(name_start) {
        return None;
    }
    Some(&name[..name.find(|c| !name_char(c)).unwrap_or(name.len())])
}

fn native_directives(
    code: &[char],
    global: bool,
    token: &Token,
    macros: &mut BTreeSet<String>,
) -> Result<(), KumaError> {
    let mut branches = Vec::new();
    for line in code.split(|c| *c == '\n') {
        let Some(hash) = line.iter().position(|c| !matches!(*c, ' ' | '\t')) else {
            continue;
        };
        if line[hash] != '#' {
            continue;
        }
        let contents: String = line[hash + 1..].iter().collect();
        let text = contents.trim_matches(is_space);
        if build_condition(text) {
            branches.push(false);
        } else if text == "else" && branches.last() == Some(&false) {
            *branches.last_mut().unwrap() = true;
        } else if text == "endif" && !branches.is_empty() {
            branches.pop();
        } else {
            match macro_name(&contents) {
                Some(name) if global => { macros.insert(name.to_owned()); }
                None if !branches.is_empty() => return Err(error(
                    "LOCAL・NDEBUG の分岐内に include や他の前処理指令は置けません", token)),
                _ => return Err(error(
                    "includeは先頭に、1行の #define と #undef は cpp global に書き、条件分岐は LOCAL・NDEBUG に限ってください", token)),
            }
        }
    }
    if !branches.is_empty() {
        return Err(error(
            "C++の同じ範囲内で LOCAL・NDEBUG の分岐を #endif で閉じてください",
            token,
        ));
    }
    Ok(())
}

fn skip_spaces(code: &[char], mut pos: usize) -> usize {
    while matches!(code.get(pos), Some(' ' | '\t')) {
        pos += 1;
    }
    pos
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Directive,
    Global,
    Statement,
    Value,
}

/// Return the start of the marker and the end of the opening construct.
/// As in the Python multiline pattern, only LF starts a new directive/statement.
fn next_start(code: &[char], mut pos: usize) -> Option<(Kind, usize, usize)> {
    while pos < code.len() {
        if pos == 0 || code[pos - 1] == '\n' {
            pos = skip_spaces(code, pos);
            if code.get(pos) == Some(&'#') {
                let end = code[pos..]
                    .iter()
                    .position(|c| matches!(*c, '\r' | '\n'))
                    .unwrap_or(code.len() - pos);
                return Some((Kind::Directive, pos, pos + end));
            }
            if code[pos..].starts_with(&['c', 'p', 'p']) {
                let after = skip_spaces(code, pos + 3);
                if code.get(after) == Some(&'{') {
                    return Some((Kind::Statement, pos, after + 1));
                }
                if after > pos + 3 && code[after..].starts_with(&['g', 'l', 'o', 'b', 'a', 'l']) {
                    let open = skip_spaces(code, after + 6);
                    if code.get(open) == Some(&'{') {
                        return Some((Kind::Global, pos, open + 1));
                    }
                }
            }
        }
        if code[pos..].starts_with(&['c', 'p', 'p', '<'])
            && (pos == 0 || !name_char(code[pos - 1]) && code[pos - 1] != '.')
        {
            let mut open = pos + 4;
            while let Some(&c) = code.get(open) {
                if !name_char(c) && !matches!(c, ',' | '<' | '>' | '(' | ')' | ':' | ' ' | '\t') {
                    break;
                }
                open += 1;
            }
            let mut end = open;
            while end > pos + 4 && matches!(code[end - 1], ' ' | '\t') {
                end -= 1;
            }
            if end >= pos + 6 && code[end - 1] == '>' && code.get(open) == Some(&'{') {
                return Some((Kind::Value, pos, open + 1));
            }
            // All nested candidates in this run share the same invalid suffix.
            pos = open;
        } else {
            pos += 1;
        }
    }
    None
}

fn closing_brace(code: &[char], begin: usize) -> Option<usize> {
    let mut depth = 1;
    for (i, c) in code.iter().enumerate().skip(begin) {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn line_starts(source: &[char]) -> Vec<usize> {
    let mut starts = vec![0];
    for (i, &c) in source.iter().enumerate() {
        if c == '\n' || c == '\r' && source.get(i + 1) != Some(&'\n') {
            starts.push(i + 1);
        }
    }
    starts
}

/// Hide native text while retaining original line breaks and Kuma identifiers.
/// Editor mode preserves UTF-16 column widths and accepts incomplete bindings.
pub fn project(source: &str, editor: bool) -> Result<Projection, KumaError> {
    let old_marker = source_mode(source, Mode::Auto) == Mode::Mixed;
    if !old_marker && !source.contains('#') && !source.contains("cpp") {
        return Ok(Projection {
            kuma: source.to_owned(),
            ..Projection::default()
        });
    }
    if source.contains('\0') {
        return Err(KumaError {
            message: "ソースにNUL文字は使えません".into(),
            code: "KUMA_V2_CPP",
            token: None,
            hint: None,
        });
    }
    let masked: Vec<_> = code_mask(source, MaskOptions::default())
        .text
        .chars()
        .collect();
    let chars: Vec<_> = source.chars().collect();
    let starts = line_starts(&chars);
    let mut blank = vec![false; chars.len()];
    let mut view = Projection::default();
    let mut cursor = 0;
    let mut preamble = true;
    let mut direct_prefix = false;
    let mut filename_marker = None;
    if old_marker {
        cursor = starts.get(1).copied().unwrap_or(chars.len());
        blank[..cursor].fill(true);
        view.spans.push((0, cursor));
    }
    while let Some((kind, start, begin)) = next_start(&masked, cursor) {
        let line = starts.partition_point(|&p| p <= start);
        let column = start - starts[line - 1] + 1;
        let token = Token::new(
            "CPP",
            if kind == Kind::Directive { "#" } else { "cpp" },
            line,
            column,
            0,
        );
        preamble = preamble && masked[cursor..start].iter().all(|&c| is_space(c));
        if kind == Kind::Directive {
            let directive: String = chars[start..begin].iter().collect();
            // Never turn an include into an unchecked preprocessor token.
            // Other directives stay visible to the desktop parser, which
            // requires a complete, constrained file-scope prefix.
            if (direct_prefix || preamble && crate::cpp23::preprocessor::starts_prefix(&directive))
                && view.globals.is_empty()
                && cpp_include_operand(&directive).is_none()
            {
                if directive.contains('"') && crate::cpp23::numeric_line(&directive).is_some() {
                    filename_marker = Some(token);
                }
                direct_prefix = true;
                preamble = false;
                cursor = begin;
                continue;
            }
            let literal = cpp_include_operand(&directive)
                .filter(|name| !name.is_empty() && preamble && view.globals.is_empty())
                .ok_or_else(|| {
                    error(
                        "先頭に #include <...> または #include \"...\" を書いてください",
                        &token,
                    )
                })?;
            view.includes.push((literal, token));
            blank[start..begin].fill(true);
            cursor = begin;
            view.spans.push((start, cursor));
            continue;
        }
        let end = closing_brace(&masked, begin)
            .ok_or_else(|| error("C++の範囲を閉じる } が必要です", &token))?;
        let body: String = chars[begin..end].iter().collect();
        let code = &masked[begin..end];
        if !cpp_line_splices(&body).is_empty() {
            return Err(error("C++の範囲内では行の連結は使えません", &token));
        }
        native_directives(code, kind == Kind::Global, &token, &mut view.user_macros)?;
        if kind == Kind::Global {
            if !preamble || column != 1 || code.contains(&'@') {
                return Err(error(
                    "cpp global はKumaの実行文より前に置き、Kumaの変数は引数で渡してください",
                    &token,
                ));
            }
            view.globals.push((line, body));
            blank[start..=end].fill(true);
        } else {
            preamble = false;
            if kind == Kind::Value && body.chars().all(is_space) {
                return Err(error("cpp<T> の中にC++の式を書いてください", &token));
            }
            blank[begin..end].fill(true);
            let mut refs = Vec::new();
            for (a, c) in code.iter().enumerate() {
                if *c != '@' {
                    continue;
                }
                let mut b = a + 1;
                if code.get(b).is_some_and(|&c| name_start(c)) {
                    while code.get(b).is_some_and(|&c| name_char(c)) {
                        b += 1;
                    }
                }
                if editor {
                    view.bindings.push((begin + a + 1, begin + b));
                }
                if b == a + 1 {
                    if editor {
                        continue;
                    }
                    return Err(error("@ の直後にKumaの変数名を書いてください", &token));
                }
                refs.push((a, b));
                blank[begin + a + 1..begin + b].fill(false);
            }
            view.regions.insert((line, column), (body, refs));
        }
        cursor = end + 1;
        view.spans.push((start, cursor));
    }
    // A cpp<T> body will be blanked below. Check the masked original
    // first: an inserted line marker would otherwise change __FILE__.
    if let Some(marker) = filename_marker {
        let code: String = masked.iter().collect();
        if code
            .split(|c: char| c != '_' && !c.is_alphanumeric())
            .any(crate::cpp23::preprocessor::observes_filename)
        {
            return Err(error("ファイル名を使う場合は名前付き #line とKumaを混在できません。C++ファイルでビルドしてください", &marker));
        }
    }
    view.kuma.reserve(source.len());
    for (c, hide) in chars.into_iter().zip(blank) {
        if hide && !matches!(c, '\r' | '\n') {
            view.kuma.push(' ');
            if editor && c.len_utf16() == 2 {
                view.kuma.push(' ');
            }
        } else {
            view.kuma.push(c);
        }
    }
    Ok(view)
}
