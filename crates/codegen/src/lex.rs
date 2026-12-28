//! Lexical boundaries used by the checked provider scanner. Never interpret a
//! quoted include or a name inside a string/comment as a dependency.
use std::collections::BTreeSet;

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

pub(crate) fn identifiers(masked: &str) -> BTreeSet<String> {
    masked
        .split(|c| !word(c))
        .filter(|name| !name.is_empty() && name.is_ascii() && !name.as_bytes()[0].is_ascii_digit())
        .map(str::to_owned)
        .collect()
}

fn raw(text: &str) -> Option<usize> {
    let tail = ["R\"", "u8R\"", "uR\"", "UR\"", "LR\""]
        .iter()
        .find_map(|p| text.strip_prefix(p))?;
    for (i, c) in tail.char_indices().take(17) {
        match c {
            '(' => {
                let token = format!("){}\"", &tail[..i]);
                let begin = text.len() - tail.len() + i + 1;
                return Some(
                    text[begin..]
                        .find(&token)
                        .map_or(text.len(), |end| begin + end + token.len()),
                );
            }
            ')' | '\\' => return None,
            c if c.is_whitespace() => return None,
            _ => {}
        }
    }
    None
}

fn number(b: &[u8]) -> usize {
    let base = match b {
        [b'0', b'x' | b'X', d, ..] if d.is_ascii_hexdigit() => 16,
        [b'0', b'b' | b'B', b'0' | b'1', ..] => 2,
        _ => 10,
    };
    let mut i = if base == 10 { 0 } else { 2 };
    let digit = |d: &u8| (*d as char).is_digit(base);
    let digits = |mut j: usize| {
        while b.get(j).is_some_and(digit)
            || (b.get(j) == Some(&b'\'') && b.get(j + 1).is_some_and(digit))
        {
            j += 1;
        }
        j
    };
    i = digits(i);
    if base == 10 {
        if b.get(i) == Some(&b'.') && b.get(i + 1) != Some(&b'.') {
            i = digits(i + 1);
        }
        if matches!(b.get(i), Some(b'e' | b'E')) {
            let next = i + 1 + usize::from(matches!(b.get(i + 1), Some(b'+' | b'-')));
            if b.get(next).is_some_and(digit) {
                i = digits(next);
            }
        }
        while matches!(b.get(i), Some(b'f' | b'F' | b'l' | b'L' | b'u' | b'U')) {
            i += 1;
        }
    } else {
        while matches!(b.get(i), Some(b'l' | b'L' | b'u' | b'U')) {
            i += 1;
        }
    }
    i
}

pub(crate) fn non_code(text: &str, mut visit: impl FnMut(usize, usize)) {
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let start = i;
        match bytes[i] {
            b'0'..=b'9' | b'.'
                if bytes[i] != b'.' || bytes.get(i + 1).is_some_and(u8::is_ascii_digit) =>
            {
                i += number(&bytes[i..]);
                continue;
            }
            b'R' | b'u' | b'U' | b'L' if !text[..i].chars().next_back().is_some_and(word) => {
                if let Some(n) = raw(&text[i..]) {
                    i += n;
                } else {
                    i += 1;
                    continue;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                i += text[i..].find(['\r', '\n']).unwrap_or(text.len() - i);
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                i = text[i + 2..].find("*/").map_or(text.len(), |n| i + n + 4);
            }
            quote @ (b'"' | b'\'') => {
                i += 1;
                while i < bytes.len() {
                    let c = bytes[i];
                    i += 1;
                    if c == quote {
                        break;
                    }
                    if c == b'\\' {
                        i = (i + 1).min(bytes.len());
                    }
                }
            }
            _ => {
                i += 1;
                continue;
            }
        }
        visit(start, i);
    }
}

pub(crate) fn code_mask(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut last = 0;
    non_code(text, |start, end| {
        result.push_str(&text[last..start]);
        for c in text[start..end].chars() {
            result.push(if c == '\r' || c == '\n' { c } else { ' ' });
        }
        last = end;
    });
    result.push_str(&text[last..]);
    result
}
