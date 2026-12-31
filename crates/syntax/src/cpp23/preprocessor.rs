//! Directives for a mixed file form a single prefix. Keep its bytes together
//! so that only the C++ preprocessor decides which declarations are active.
//! Never preprocess the rest of the document or invoke a compiler in the LSP.
use super::{cpp_type, problem, validate, Context, Form, Fragment, KumaError, Scan, Token};
use std::collections::BTreeSet;

fn split(line: &str) -> (&str, &str) {
    let s = line.strip_prefix('#').unwrap_or(line).trim_start();
    let n = s
        .find(|c: char| c != '_' && !c.is_ascii_alphanumeric())
        .unwrap_or(s.len());
    (&s[..n], s[n..].trim())
}

pub(crate) fn starts_prefix(line: &str) -> bool {
    matches!(
        split(line).0,
        "define" | "if" | "ifdef" | "ifndef" | "pragma" | "line"
    )
}

pub(super) fn unconditional(token: &Token) -> bool {
    token.kind == "NEWLINE"
        || token.kind == "CPP_DIRECTIVE"
            && matches!(split(&token.text).0, "define" | "undef" | "line" | "pragma")
}

fn macro_name(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_uppercase())
        && s.bytes()
            .all(|b| b == b'_' || b.is_ascii_uppercase() || b.is_ascii_digit())
        && !matches!(s, "ATCODER" | "ONLINE_JUDGE" | "LOCAL" | "NDEBUG" | "EOF")
        && !s.contains("__")
}

pub(crate) fn simple_define(line: &str) -> bool {
    let ("define", arg) = split(line) else {
        return false;
    };
    let (name, body) = split(arg);
    macro_name(name) && !body.contains(['{', '}', ';'])
}

fn standard_header(s: &str) -> bool {
    s.strip_prefix('<')
        .and_then(|x| x.strip_suffix('>'))
        .is_some_and(|name| kuma_core::CPP23_HEADERS.contains(&name))
}

fn condition(s: &str, headers: &BTreeSet<String>) -> bool {
    if s.contains("__has_include") {
        // No arbitrary file probes, nested expansion or include_next.
        return s
            .strip_prefix("__has_include")
            .and_then(|v| v.trim().strip_prefix('('))
            .and_then(|v| v.strip_suffix(')'))
            .is_some_and(|v| standard_header(v.trim()) || headers.contains(v.trim()));
    }
    !s.is_empty()
}

impl Scan<'_> {
    pub(super) fn preprocessing_prefix(
        &self,
        start: usize,
    ) -> Result<(usize, Fragment), KumaError> {
        let mut branches = Vec::new();
        let mut diagnostics = 0usize;
        let mut headers = BTreeSet::new();
        let mut macros = BTreeSet::new();
        let mut declarations = Vec::new();
        let mut pos = start;
        let mut end = start;
        let mut code = String::new();
        let mut from = self.spans[start].start;
        while let Some(t) = self.tokens.get(pos) {
            if t.kind == "EOF" {
                break;
            }
            if t.kind == "NEWLINE" {
                pos += 1;
                continue;
            }
            if t.kind != "CPP_DIRECTIVE" {
                if branches.is_empty() {
                    break;
                }
                // Conditional branches contain complete C++ data declarations.
                // Never move Kuma statements, calls or half a scope to file scope.
                let stop = self.end(pos);
                if stop <= pos {
                    return Err(problem(
                        t,
                        "条件分岐には完結したC++の変数宣言を書いてください",
                    ));
                }
                let names = self.declarations(pos, stop, Form::Statement);
                let tokens = &self.tokens[pos..stop];
                if names.is_empty()
                    || (!cpp_type(&t.text)
                        && !matches!(
                            t.text.as_str(),
                            "constexpr" | "const" | "static" | "inline" | "constinit" | "std"
                        ))
                    || tokens.iter().any(|w| {
                        matches!(
                            w.text.as_str(),
                            "cpp" | ":=" | "input" | "print" | "println" | "#" | "%" | "[" | "]"
                        )
                    })
                {
                    return Err(problem(
                        t,
                        "条件分岐には完結したC++の変数宣言を書いてください",
                    ));
                }
                validate(tokens, Context::Mixed)?;
                declarations.extend(names);
                pos = stop;
                if self.word(pos) == ";" {
                    pos += 1;
                } else {
                    let until = self.spans[stop - 1].end;
                    code.push_str(&self.source[from..until]);
                    code.push(';');
                    from = until;
                }
                end = pos;
                continue;
            }

            let (key, arg) = split(&t.text);
            let invalid = || {
                problem(t,"この前処理指令はKumaとの混在では使えません。完全なC++ファイルで指定してください")
            };
            if t.text.contains(['\n', '\r', '\\'])
                || arg.contains(['#', '\0'])
                || arg.contains("%:")
                || arg.contains("??")
            {
                return Err(invalid());
            }
            let mut fields = crate::lex_native(arg).map_err(|_| invalid())?;
            fields.pop(); // EOF
            validate(&fields, Context::Directive).map_err(|e| problem(t, &e.message))?;
            match key {
                "define" => {
                    let (name, body) = split(arg);
                    if !macro_name(name)
                        || arg.contains("__has_include")
                        || body.contains(['{', '}', ';'])
                        || fields.iter().any(|w| {
                            matches!(
                                w.text.as_str(),
                                "cpp" | "input" | "print" | "println" | ":="
                            )
                        })
                    {
                        return Err(invalid());
                    }
                    if standard_header(body) && branches.is_empty() && !macros.contains(name) {
                        headers.insert(name.to_owned());
                    } else {
                        headers.remove(name);
                    }
                    macros.insert(name.to_owned());
                    let column = t.column + t.text[..t.text.len() - arg.len()].chars().count();
                    declarations.push(Token::new("IDENT", name, t.line, column, t.indent));
                }
                "undef" if macros.contains(arg) && branches.is_empty() => {
                    headers.remove(arg);
                    macros.remove(arg);
                    declarations.retain(|n| n.text != arg);
                }
                "if" if condition(arg, &headers) => branches.push((false, arg == "0")),
                "ifdef" | "ifndef" if fields.len() == 1 && fields[0].kind == "IDENT" => {
                    branches.push((false, false))
                }
                "elif" | "elifdef" | "elifndef" | "else" => {
                    let (seen_else, skipped) = branches.last_mut().ok_or_else(invalid)?;
                    if *seen_else
                        || (key == "else" && !arg.is_empty())
                        || (key != "else" && !condition(arg, &headers))
                    {
                        return Err(invalid());
                    }
                    *seen_else = key == "else";
                    *skipped = false;
                }
                "endif" if arg.is_empty() && branches.pop().is_some() => {}
                "pragma" if arg == "GCC diagnostic push" && branches.is_empty() => diagnostics += 1,
                "pragma"
                    if arg == "GCC diagnostic pop" && branches.is_empty() && diagnostics > 0 =>
                {
                    diagnostics -= 1
                }
                "line"
                    if branches.is_empty()
                        && matches!(fields.first(),Some(n) if n.kind=="NUMBER"&&n.text.bytes().all(|b|b.is_ascii_digit()))
                        && (fields.len() == 1
                            || fields.len() == 2
                                && fields[1].kind == "STRING"
                                && fields[1].text.bytes().all(|b| {
                                    b.is_ascii_alphanumeric() || b"\".-_".contains(&b)
                                })) => {}
                // A null directive, or an unknown directive without operands in
                // a provably skipped group. No file or pragma operands allowed.
                "" if arg.is_empty() => {}
                _ if arg.is_empty() && !key.is_empty() && branches.last().is_some_and(|p| p.1) => {}
                _ => return Err(invalid()),
            }
            pos += 1;
            end = pos;
        }
        if !branches.is_empty() || diagnostics != 0 {
            return Err(problem(
                &self.tokens[start],
                "冒頭の条件分岐または diagnostic push を閉じてください",
            ));
        }
        code.push_str(&self.source[from..self.spans[end - 1].end]);
        code.push('\n');
        Ok((
            end,
            Fragment {
                source_tokens: start..end,
                form: Form::Definition,
                allocation: None,
                scalar_bounds: Default::default(),
                code,
                declarations,
                binding_type: None,
                references: Vec::new(),
                field_types: Vec::new(),
                answer_call: false,
                declare_after_expression: false,
                bare_names: BTreeSet::new(),
                arrays: Vec::new(),
                options: Vec::new(),
                separators: Vec::new(),
            },
        ))
    }
}

// The archive and local build retain names. A self-contained bundle has
// only numeric line markers. Strip only the same simple file names admitted
// by the checked #line grammar, never paths, macros or escape sequences.
pub fn numeric_line(directive: &str) -> Option<&str> {
    let rest = directive
        .strip_prefix('#')?
        .trim_start_matches([' ', '\t'])
        .strip_prefix("line")?;
    let digits = rest
        .strip_prefix([' ', '\t'])?
        .trim_start_matches([' ', '\t']);
    let digits = digits.trim_end_matches([' ', '\t']);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return Some(digits);
    }
    let split = digits.find([' ', '\t'])?;
    let number = &digits[..split];
    let filename = digits[split..]
        .trim_matches([' ', '\t'])
        .strip_prefix('"')?
        .strip_suffix('"')?;
    (!number.is_empty()
        && number.bytes().all(|b| b.is_ascii_digit())
        && !filename.is_empty()
        && filename
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b)))
    .then_some(number)
}

// Keep these two function-like replacements in C++ source. Stringifying a
// parameter produces a literal. A paste is more sensitive: allow a single
// macro with no forwarding definitions and require *every* use to name a
// previously visible, already validated identifier. Never expand macros
// here or let them pick new identifiers or files.
fn checked_replacement(tokens: &[Token], at: usize, arg: &str) -> bool {
    let Some((signature, body)) = arg.split_once(')') else {
        return false;
    };
    let Some((name, args)) = signature.split_once('(') else {
        return false;
    };
    if !macro_name(name) {
        return false;
    }
    let args: Vec<_> = args.split(',').map(str::trim).collect();
    if !args.iter().all(|s| {
        s.starts_with(|c: char| c.is_ascii_alphabetic())
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    }) {
        return false;
    }
    let body = body.trim();
    if let [param] = args.as_slice() {
        return body.strip_prefix('#').is_some_and(|s| s.trim() == *param);
    }
    let [left, right] = args.as_slice() else {
        return false;
    };
    if left == right
        || !body
            .split_once("##")
            .is_some_and(|(a, b)| a.trim() == *left && b.trim() == *right)
    {
        return false;
    }
    let mut used = false;
    let mut words = BTreeSet::new();
    for (i, t) in tokens.iter().enumerate() {
        if t.kind == "CPP_DIRECTIVE"
            && i != at
            && (i > at
                || crate::cpp_include_operand(&crate::logical_cpp_directive(&t.text)).is_none())
        {
            return false;
        }
        if t.kind != "IDENT" {
            continue;
        }
        if t.text != name {
            words.insert(t.text.as_str());
            continue;
        }
        let Some([open, a, comma, b, close]) = tokens.get(i + 1..i + 6) else {
            return false;
        };
        if i < at
            || open.text != "("
            || comma.text != ","
            || close.text != ")"
            || a.kind != "IDENT"
            || b.kind != "IDENT"
            || !words.contains(format!("{}{}", a.text, b.text).as_str())
        {
            return false;
        }
        used = true;
    }
    used
}

pub(crate) fn observes_filename(name: &str) -> bool {
    matches!(
        name,
        "__FILE__"
            | "__builtin_FILE"
            | "__FILE_NAME__"
            | "source_location"
            | "stacktrace"
            | "assert"
    )
}

/// Return only ACL dependencies, in the original physical coordinates.
pub fn desktop_acl_includes(
    source: &str,
) -> Result<Vec<(std::ops::Range<usize>, String, usize)>, KumaError> {
    Ok(desktop_archive_edits(source)?
        .into_iter()
        .filter_map(|(span, edit)| match edit {
            ArchiveEdit::Acl { key, after } => Some((span, key, after)),
            ArchiveEdit::Identifier(_) => None,
        })
        .collect())
}

#[derive(Debug, PartialEq, Eq)]
pub enum ArchiveEdit {
    Acl { key: String, after: usize },
    Identifier(String),
}

/// Ordered, non-overlapping edits in the original source. The installed
/// archive reader accepts continuations in directives only. For ordinary
/// identifiers emit the validated phase-2 spelling, keeping the physical
/// line count. Never rewrite a comment, literal or directive as code.
pub fn desktop_archive_edits(
    source: &str,
) -> Result<Vec<(std::ops::Range<usize>, ArchiveEdit)>, KumaError> {
    let (tokens, ranges) = crate::lexer::archive_ranges(source)?;
    validate(&tokens, Context::File)?;
    let mut named_line = None;
    let mut uses_filename = tokens.iter().any(|t| observes_filename(&t.text));
    let mut splice = None;
    let mut has_define = false;
    // (physical line, presumed line) of the most recent unconditional
    // marker. A conditional #line cannot be evaluated by the archive.
    let mut origin = Some((1usize, 1usize));
    let mut found = Vec::new();
    let mut headers = BTreeSet::new();
    let mut skipped = Vec::new();
    for (i, (t, span)) in tokens.iter().zip(ranges).enumerate() {
        let invalid = || {
            problem(t,"固定版のC++では標準ヘッダと固定ACLだけを使い、独立したモジュールや独自の前処理はC++ファイルでビルドしてください")
        };
        if t.text == "%"
            && tokens
                .get(i + 1)
                .is_some_and(|n| matches!(n.text.as_str(), ":" | "::"))
        {
            return Err(invalid());
        }
        if t.kind == "IDENT" && source[span.clone()].contains('\\') {
            // A newline after this token is whitespace. It cannot be
            // introduced inside a stringified argument, a location
            // builtin, or a token whose expansion depends on its line.
            if t.text.starts_with("__") {
                return Err(invalid());
            }
            splice = Some(t);
            let mut joined = t.text.clone();
            joined.extend(
                source[span.clone()]
                    .chars()
                    .filter(|&c| matches!(c, '\r' | '\n')),
            );
            found.push((span, ArchiveEdit::Identifier(joined)));
            continue;
        }
        if t.kind != "CPP_DIRECTIVE" {
            continue;
        }
        let logical = crate::logical_cpp_directive(&t.text);
        let (key, arg) = split(&logical);
        if let Some(literal) = crate::cpp_include_operand(&logical) {
            if let Some(name) = literal
                .strip_prefix("<atcoder/")
                .and_then(|s| s.strip_suffix('>'))
            {
                let (physical, presumed) = origin.ok_or_else(invalid)?;
                let next = t.line + t.text.matches('\n').count() + 1;
                let after = presumed
                    .checked_add(next - physical)
                    .filter(|&line| line <= i32::MAX as usize)
                    .ok_or_else(invalid)?;
                found.push((
                    span,
                    ArchiveEdit::Acl {
                        key: name.to_owned(),
                        after,
                    },
                ));
                continue;
            }
            let Some(name) = literal
                .strip_prefix('<')
                .and_then(|s| s.strip_suffix('>'))
                .or_else(|| literal.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
            else {
                return Err(invalid());
            };
            if !crate::standard::is_header(name)
                && !matches!(
                    name,
                    "assert.h"
                        | "ctype.h"
                        | "errno.h"
                        | "fenv.h"
                        | "float.h"
                        | "inttypes.h"
                        | "limits.h"
                        | "locale.h"
                        | "math.h"
                        | "setjmp.h"
                        | "signal.h"
                        | "stdarg.h"
                        | "stdatomic.h"
                        | "stddef.h"
                        | "stdint.h"
                        | "stdio.h"
                        | "stdlib.h"
                        | "string.h"
                        | "time.h"
                        | "uchar.h"
                        | "wchar.h"
                        | "wctype.h"
                )
            {
                return Err(invalid());
            }
            continue;
        }
        if arg.contains("%:") || arg.contains("??") {
            return Err(invalid());
        }
        let checked = if let Some((prefix, _)) = arg.split_once('#') {
            if key != "define" || !checked_replacement(&tokens, i, arg) {
                return Err(invalid());
            }
            prefix
        } else {
            arg
        };
        let fields = crate::lex_native(checked).map_err(|_| invalid())?;
        validate(&fields, Context::FileDirective).map_err(|e| problem(t, &e.message))?;
        uses_filename |= fields.iter().any(|t| observes_filename(&t.text));
        match key {
            "define" if !arg.contains("__has_include") => {
                has_define = true;
                let (name, body) = split(arg);
                if standard_header(body) && skipped.is_empty() {
                    headers.insert(name.to_owned());
                } else {
                    headers.remove(name);
                }
            }
            "undef" => {
                headers.remove(arg);
            }
            "if" if condition(arg, &headers) => skipped.push(arg == "0"),
            "ifdef" | "ifndef" => skipped.push(false),
            "elif" | "elifdef" | "elifndef" if condition(arg, &headers) => {
                *skipped.last_mut().ok_or_else(invalid)? = false
            }
            "else" => *skipped.last_mut().ok_or_else(invalid)? = false,
            "error" | "warning" => {}
            "endif" => {
                skipped.pop().ok_or_else(invalid)?;
            }
            _ if arg.is_empty() && skipped.last() == Some(&true) => {}
            "line" if skipped.last() == Some(&true) && numeric_line(&t.text).is_some() => {}
            "line" => {
                let number = numeric_line(&t.text).ok_or_else(invalid)?;
                origin = if skipped.is_empty() {
                    Some((t.line + 1, number.parse::<usize>().map_err(|_| invalid())?))
                } else {
                    None
                };
                if arg.contains('"') {
                    named_line = Some(t);
                }
            }
            "pragma" if matches!(arg, "GCC diagnostic push" | "GCC diagnostic pop" | "once") => {}
            "" if arg.is_empty() => {}
            _ => return Err(invalid()),
        }
    }
    if let Some(id) = splice.filter(|_| has_define || uses_filename) {
        return Err(problem(
            id,
            "マクロやソース位置を使う場合は識別子を1行で書いてください",
        ));
    }
    // The submission verifier requires numeric markers. Never silently
    // change a program that reads its virtual source file name.
    if let Some(marker) = named_line.filter(|_| uses_filename) {
        return Err(problem(marker, "ファイル名を使う場合は名前付き #line を単体変換できません。C++ファイルでビルドしてください"));
    }
    if !skipped.is_empty() {
        return Err(problem(
            tokens.last().unwrap(),
            "前処理の条件分岐を閉じてください",
        ));
    }
    Ok(found)
}
