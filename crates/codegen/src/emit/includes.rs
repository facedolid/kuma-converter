//! Resolve explicit includes and freeze their slots before lowering.
use super::{local::Reader, quote, LocalHeaders};
use crate::{
    frame::LIMIT,
    lex::non_code,
    providers::{Headers, ENTRY},
    select::Names,
};
use kuma_core::{Diagnostic, Span};
use std::fmt::Write;

#[derive(Clone, Default, Debug)]
pub(super) struct Resolved {
    pub(super) preamble: String,
    pub(super) roots: Names,
    pub(super) fragments: Vec<String>,
    pub(super) user_macros: Names,
    pub(super) local_bytes: usize,
    pub(super) explicit_lookup: bool,
}

struct Resolver<'a> {
    headers: &'a Headers,
    acl: &'a Headers,
    local: Reader<'a>,
    origin: &'a str,
    once: Names,
    stack: Names,
    out: Resolved,
}

/// Literals include their delimiters. Nested errors point to the top-level
/// directive. Slots start at zero, before global blocks or generated regions.
pub(super) fn resolve<'a>(
    includes: &[(&'a str, Span)],
    headers: &Headers,
    acl: &Headers,
    local: impl Into<LocalHeaders<'a>>,
) -> Result<Resolved, Diagnostic> {
    let mut resolver = Resolver {
        headers,
        acl,
        local: Reader::new(local.into()),
        origin: "",
        once: Names::new(),
        stack: Names::new(),
        out: Resolved::default(),
    };
    for &(literal, span) in includes {
        resolver.origin = literal;
        resolver.out.explicit_lookup |=
            !literal.starts_with('<') || literal.starts_with("<atcoder/");
        resolver
            .emit(literal, "")
            .map_err(|message| Diagnostic::error("KUMA_V2_CPP", message, Some(span)))?;
    }
    resolver.out.explicit_lookup |= !resolver.out.roots.is_empty();
    Ok(resolver.out)
}

fn path_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('/')
        && !name.split('/').any(|s| s == "..")
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_./+-".contains(&c))
}

impl Resolver<'_> {
    fn emit(&mut self, literal: &str, parent: &str) -> Result<(), String> {
        let (name, quoted) =
            if let Some(s) = literal.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                (s, true)
            } else if let Some(s) = literal.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
                (s, false)
            } else {
                return Err(format!("includeのファイル名を確認してください {literal}"));
            };
        if !path_name(name) {
            return Err(format!("includeのファイル名を確認してください {name}"));
        }
        let relative = parent
            .split('/')
            .chain(name.split('/'))
            .filter(|p| !p.is_empty() && *p != ".")
            .collect::<Vec<_>>()
            .join("/");
        if self.headers.contains_key(name) || name.starts_with("atcoder/") {
            if quoted && self.local.get(&relative, true, 0, self.origin)?.is_some() {
                return Err(format!(
                    "同名のヘッダがあります。固定版は <{name}> で指定してください"
                ));
            }
            if let Some(acl) = name.strip_prefix("atcoder/") {
                if !self.acl.contains_key(acl) {
                    return Err(format!("固定版ACLにこのヘッダはありません {name}"));
                }
                writeln!(self.out.preamble, "#include <{name}>").unwrap();
            } else if name == ENTRY {
                return Err("Kumaの実行時ヘッダは自動で追加します".into());
            } else {
                self.out.roots.insert(name.into());
                writeln!(self.out.preamble, "#include \"{name}\"").unwrap();
            }
        } else if quoted && kuma_core::CPP23_HEADERS.contains(&name) {
            // Never read or silently bypass a source-relative namesake.
            if self.local.get(&relative, true, 0, self.origin)?.is_some() {
                return Err(format!(
                    "同名のヘッダがあります。標準ヘッダは <{name}> で指定してください"
                ));
            }
            writeln!(self.out.preamble, "#include <{name}>").unwrap();
        } else if quoted {
            let file = relative.rsplit('/').next().unwrap();
            let missing = || format!("手元のヘッダを確認してください {relative}");
            if !file.rsplit_once('.').is_some_and(|(stem, ext)| {
                !stem.is_empty() && matches!(ext, "h" | "hh" | "hpp" | "hxx")
            }) {
                return Err(missing());
            }
            let data = self
                .local
                .get(&relative, false, LIMIT - self.out.local_bytes, self.origin)?
                .ok_or_else(missing)?;
            if self.once.contains(&relative) {
                return Ok(());
            }
            if self.stack.contains(&relative) {
                return Err(format!("ヘッダの循環参照です {relative}"));
            }
            if data.len() >= LIMIT - self.out.local_bytes || self.stack.len() >= 64 {
                return Err(format!(
                    "自作ヘッダのサイズか参照の深さが上限を超えました {relative}"
                ));
            }
            self.out.local_bytes += data.len();
            self.stack.insert(relative.clone());
            self.expand(&relative, data.strip_prefix('\u{feff}').unwrap_or(&data))?;
            self.stack.remove(&relative);
        } else {
            writeln!(self.out.preamble, "#include {literal}").unwrap();
        }
        Ok(())
    }

    fn slot(&mut self, text: &str) {
        writeln!(self.out.preamble, "\0{}\0", self.out.fragments.len()).unwrap();
        self.out.fragments.push(text.to_owned());
    }

    fn expand(&mut self, relative: &str, body: &str) -> Result<(), String> {
        if body.contains('\0')
            || body.split_inclusive('\n').any(|s| {
                s.ends_with('\n') && s.trim_end_matches(['\r', '\n', ' ', '\t']).ends_with('\\')
            })
        {
            return Err(format!("ヘッダにNUL文字や行の連結は使えません {relative}"));
        }
        let invalid = || {
            format!("自作ヘッダでは二重読み込みの防止、先頭の #include、LOCAL・NDEBUG の分岐、1行の #define と #undef を使えます {relative}")
        };
        // Preserve UTF-8 byte indices, including inside non-ASCII comments.
        let mut mask = body.as_bytes().to_vec();
        non_code(body, |start, end| {
            for byte in &mut mask[start..end] {
                if !matches!(*byte, b'\n' | b'\r') {
                    *byte = b' ';
                }
            }
        });
        let mask = std::str::from_utf8(&mask).map_err(|_| invalid())?;
        // Avoid treating unmodelled preprocessing forms as opaque C++.
        if mask.lines().any(|line| {
            let first = line.trim_start();
            line.contains('\r')
                || first.starts_with("%:")
                || first.starts_with("??=")
                || (first.starts_with('#') && directive(line).is_none())
        }) {
            return Err(invalid());
        }
        let (mut offset, limit) = if let Some((name, start, end)) = guard(mask) {
            self.once.insert(relative.into());
            writeln!(
                self.out.preamble,
                "#ifdef {name}\n#error Conflicting include guard: {name}\n#endif"
            )
            .unwrap();
            self.slot(&body[..start]);
            (start, end)
        } else {
            (0, body.len())
        };
        let mut branches = Vec::new();
        let mut cursor = offset;
        for line in mask[offset..limit].split_inclusive('\n') {
            let start = cursor;
            cursor += line.len();
            let line = line.strip_suffix('\n').unwrap_or(line);
            let Some(command) = directive(line) else {
                continue;
            };
            if build_condition(command) {
                branches.push(false);
                continue;
            }
            if command == "else" && branches.last() == Some(&false) {
                *branches.last_mut().unwrap() = true;
                continue;
            }
            if command == "endif" && branches.pop().is_some() {
                continue;
            }
            if let Some(name) = macro_name(command) {
                self.out.user_macros.insert(name.into());
                continue;
            }
            if !branches.is_empty() {
                return Err("LOCAL・NDEBUG の分岐内に include や他の前処理指令は置けません".into());
            }
            if !mask[offset..start].trim().is_empty() {
                return Err(format!(
                    "ヘッダの前処理指令は先頭にまとめてください {relative}"
                ));
            }
            if offset < start {
                self.slot(&body[offset..start]);
            }
            // Consume only the directive itself. The following native slot
            // retains attribution comments, original indentation and newline.
            if argument(command, "pragma") == Some("once") {
                self.once.insert(relative.into());
                offset = start + line.trim_end().len();
            } else {
                let raw = &body[start..start + line.len()];
                let (child, consumed) = include_operand(raw).ok_or_else(invalid)?;
                self.emit(
                    child,
                    relative.rsplit_once('/').map_or("", |(parent, _)| parent),
                )?;
                offset = start + consumed;
            }
        }
        if !branches.is_empty() {
            return Err("C++の同じ範囲内で LOCAL・NDEBUG の分岐を #endif で閉じてください".into());
        }
        let number = body[..offset].bytes().filter(|&b| b == b'\n').count() + 1;
        writeln!(self.out.preamble, "#line {number} {}", quote(relative)).unwrap();
        self.slot(&body[offset..]);
        Ok(())
    }
}

fn directive(line: &str) -> Option<&str> {
    Some(
        line.trim_start_matches([' ', '\t'])
            .strip_prefix('#')?
            .trim_matches([' ', '\t', '\r']),
    )
}

fn argument<'a>(command: &'a str, name: &str) -> Option<&'a str> {
    let tail = command.strip_prefix(name)?;
    tail.starts_with([' ', '\t'])
        .then(|| tail.trim_start_matches([' ', '\t']))
}

fn identifier(s: &str) -> Option<&str> {
    if !s.as_bytes().first()?.is_ascii_alphabetic() && !s.starts_with('_') {
        return None;
    }
    let end = s
        .bytes()
        .position(|b| !b.is_ascii_alphanumeric() && b != b'_')
        .unwrap_or(s.len());
    Some(&s[..end])
}

pub(super) fn provider_macros(body: &str) -> impl Iterator<Item = &str> {
    body.lines()
        .filter_map(directive)
        .filter_map(|cmd| argument(cmd, "define"))
        .filter_map(identifier)
}

fn macro_name(command: &str) -> Option<&str> {
    identifier(argument(command, "define").or_else(|| argument(command, "undef"))?)
}

fn build_condition(command: &str) -> bool {
    let is_flag = |name: &str| matches!(name, "LOCAL" | "NDEBUG");
    if let Some(name) = argument(command, "ifdef").or_else(|| argument(command, "ifndef")) {
        return is_flag(name);
    }
    let Some(tail) = command.strip_prefix("if") else {
        return false;
    };
    let condition = tail.trim_start();
    let condition = if let Some(negated) = condition.strip_prefix('!') {
        negated.trim_start()
    } else if condition != tail {
        condition
    } else {
        return false;
    };
    let Some(rest) = condition.strip_prefix("defined") else {
        return false;
    };
    if let Some(name) = rest
        .trim_start()
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
    {
        is_flag(name.trim())
    } else {
        rest.starts_with(char::is_whitespace) && is_flag(rest.trim())
    }
}

fn guard(mask: &str) -> Option<(&str, usize, usize)> {
    let (first, tail) = mask.trim_start().split_once('\n')?;
    let name = argument(directive(first)?, "ifndef")?;
    if identifier(name)? != name || matches!(name, "LOCAL" | "NDEBUG") {
        return None;
    }
    let (second, tail) = tail.trim_start().split_once('\n')?;
    let define = argument(directive(second)?, "define")?;
    if define != name && argument(define, name) != Some("1") {
        return None;
    }
    let trimmed = tail.trim_end();
    let last = trimmed.rsplit('\n').next()?;
    if directive(last)? != "endif" {
        return None;
    }
    let start = mask.len() - tail.len();
    Some((name, start, start + trimmed.len() - last.len()))
}

fn trivia(mut text: &str) -> Option<&str> {
    loop {
        text = text.trim_start_matches([' ', '\t']);
        let Some(comment) = text.strip_prefix("/*") else {
            return Some(text);
        };
        text = comment.split_once("*/")?.1;
    }
}

pub(super) fn include_operand(raw: &str) -> Option<(&str, usize)> {
    let line = raw.trim_start().strip_prefix('#')?;
    let rest = trivia(trivia(line)?.strip_prefix("include")?)?;
    let end = match rest.as_bytes().first()? {
        b'"' => '"',
        b'<' => '>',
        _ => return None,
    };
    let (_, tail) = rest[1..].split_once(end)?;
    let extra = trivia(tail.trim_end())?;
    if !extra.is_empty() && !extra.starts_with("//") {
        return None;
    }
    Some((&rest[..rest.len() - tail.len()], raw.len() - tail.len()))
}
