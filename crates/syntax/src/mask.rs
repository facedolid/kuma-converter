//! Position-preserving masking for Kuma and C++ text. All returned offsets
//! count Unicode scalar values in the original text, including both halves of CRLF.

#[path = "mask/unicode.rs"]
mod unicode;

#[derive(Clone, Copy, Debug, Default)]
pub struct MaskOptions {
    /// Report ordinary quoted strings and characters, excluding C++ raw strings.
    pub strings: bool,
    /// Follow continued line comments and report their entire spans.
    pub spliced_comments: bool,
    /// Follow comment continuations, hide newlines inside block comments, and
    /// mark the ends of literal tokens with '@' for directive recognition.
    pub directive_mask: bool,
    pub keep_literals: bool,
}

#[derive(Clone, Debug)]
pub struct MaskResult {
    pub text: String,
    pub strings: Vec<(usize, usize)>,
    pub spliced_comments: Vec<(usize, usize)>,
}

pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn contains(ranges: &[(u32, u32)], c: char) -> bool {
    let key = c as u32;
    let index = ranges.partition_point(|&(_, end)| end < key);
    ranges.get(index).is_some_and(|&(start, _)| start <= key)
}

// The reference frontend uses Unicode 16. Exclude later assignments in
// both the raw-string boundary test and the rendering of unexpected input.
pub(crate) fn is_unassigned(c: char) -> bool {
    contains(unicode::UNASSIGNED, c)
}

pub(crate) fn is_alnum(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric();
    }
    // Rust Alphabetic also covers marks and some symbols. Exclude most
    // combining marks with escape_debug, then correct the measured delta.
    if c.is_numeric() || (c.is_alphabetic() && c.escape_debug().count() == 1) {
        !is_unassigned(c) && !contains(unicode::NON_ALNUM, c)
    } else {
        contains(unicode::ALNUM, c)
    }
}

fn digits(bytes: &[u8], mut i: usize, radix: u32) -> usize {
    while let Some(&byte) = bytes.get(i) {
        if (byte as char).is_digit(radix) {
            i += 1;
        } else if byte == b'\''
            && bytes
                .get(i + 1)
                .is_some_and(|&b| (b as char).is_digit(radix))
        {
            i += 2;
        } else {
            break;
        }
    }
    i
}

// Shared with the lexer. A digit separator must never start a character
// literal, and the dots of a range must not become part of its first operand.
pub(crate) fn number_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let radix = match bytes {
        [b'0', b'x' | b'X', ..] => 16,
        [b'0', b'b' | b'B', ..] => 2,
        _ => 10,
    };
    if radix != 10 && bytes.get(2).is_some_and(|&b| (b as char).is_digit(radix)) {
        let mut i = digits(bytes, 2, radix);
        while matches!(bytes.get(i), Some(b'u' | b'U' | b'l' | b'L')) {
            i += 1;
        }
        return i;
    }

    let mut i = match bytes {
        [b'.', b'0'..=b'9', ..] => digits(bytes, 1, 10),
        [b'0'..=b'9', ..] => {
            let end = digits(bytes, 0, 10);
            if bytes.get(end) == Some(&b'.') && bytes.get(end + 1) != Some(&b'.') {
                digits(bytes, end + 1, 10)
            } else {
                end
            }
        }
        _ => return 0,
    };
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        let j = i + 1 + usize::from(matches!(bytes.get(i + 1), Some(b'+' | b'-')));
        if bytes.get(j).is_some_and(u8::is_ascii_digit) {
            i = digits(bytes, j, 10);
        }
    }
    while matches!(bytes.get(i), Some(b'f' | b'F' | b'l' | b'L' | b'u' | b'U')) {
        i += 1;
    }
    i
}

pub(crate) enum RawLiteral {
    Closed(usize),
    Unclosed,
}

pub(crate) fn raw_literal(text: &str, masking: bool) -> Option<RawLiteral> {
    let prefix = match text.as_bytes() {
        [b'u', b'8', b'R', b'"', ..] => 4,
        [b'u' | b'U' | b'L', b'R', b'"', ..] => 3,
        [b'R', b'"', ..] => 2,
        _ => return None,
    };
    let raw = &text[prefix..];
    for (index, c) in raw.char_indices().take(17) {
        if c == '(' {
            let closing = format!("){}\"", &raw[..index]);
            let body = prefix + index + 1;
            return Some(match text[body..].find(&closing) {
                Some(pos) => RawLiteral::Closed(body + pos + closing.len()),
                None => RawLiteral::Unclosed,
            });
        }
        // Masking excludes all Python whitespace. The C++ lexer excludes
        // only spaces, tabs and normalized newlines.
        if matches!(c, ')' | '\\' | ' ' | '\t' | '\n') || (masking && is_space(c)) {
            return None;
        }
    }
    None
}

fn comment_len(text: &str, follow: bool) -> (usize, bool) {
    let mut start = 2;
    while let Some(pos) = text[start..].find(['\r', '\n']) {
        let end = start + pos;
        if !follow
            || !text[start..end]
                .trim_end_matches([' ', '\t'])
                .ends_with('\\')
        {
            return (end, start > 2);
        }
        start = end
            + if text[end..].starts_with("\r\n") {
                2
            } else {
                1
            };
    }
    (text.len(), start > 2)
}

fn quoted_len(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            quote if quote == bytes[0] => return i + 1,
            _ => i += 1,
        }
    }
    text.len()
}

pub fn code_mask(text: &str, options: MaskOptions) -> MaskResult {
    let mut result = MaskResult {
        text: String::with_capacity(text.len()),
        strings: Vec::new(),
        spliced_comments: Vec::new(),
    };
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut copied = 0;
    let mut scalar = 0;
    while i < bytes.len() {
        // Skipping ordinary code bytewise is safe. Only ASCII candidates
        // and the ends of complete tokens are used to slice UTF-8.
        let byte = bytes[i];
        if !matches!(
            byte,
            b'.' | b'0'..=b'9' | b'R' | b'u' | b'U' | b'L' | b'/' | b'"' | b'\''
        ) {
            i += 1;
            continue;
        }
        let tail = &text[i..];
        let mut literal = false;
        let mut spliced = false;
        let mut block = false;
        let len = match byte {
            b'0'..=b'9' | b'.' => {
                i += number_len(tail).max(1);
                continue;
            }
            b'u' | b'U' | b'R' | b'L' => {
                if text[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c == '_' || is_alnum(c))
                {
                    i += 1;
                    continue;
                }
                let Some(raw) = raw_literal(tail, true) else {
                    i += 1;
                    continue;
                };
                literal = true;
                match raw {
                    RawLiteral::Closed(len) => len,
                    RawLiteral::Unclosed => tail.len(),
                }
            }
            b'/' if tail.starts_with("//") => {
                let (len, continued) =
                    comment_len(tail, options.directive_mask || options.spliced_comments);
                spliced = continued;
                len
            }
            b'/' if tail.starts_with("/*") => {
                block = true;
                tail[2..].find("*/").map_or(tail.len(), |pos| pos + 4)
            }
            b'"' | b'\'' => {
                literal = true;
                quoted_len(tail)
            }
            _ => {
                i += 1;
                continue;
            }
        };

        let plain = &text[copied..i];
        result.text.push_str(plain);
        let token = &tail[..len];
        if options.strings || options.spliced_comments {
            let start = scalar + plain.chars().count();
            scalar = start + token.chars().count();
            if options.strings && matches!(byte, b'"' | b'\'') {
                result.strings.push((start, scalar));
            }
            if options.spliced_comments && spliced {
                result.spliced_comments.push((start, scalar));
            }
        }

        if literal && options.keep_literals {
            result.text.push_str(token);
        } else {
            for (pos, c) in token.char_indices() {
                result.text.push(
                    if literal && options.directive_mask && (pos == 0 || pos + c.len_utf8() == len)
                    {
                        '@'
                    } else if matches!(c, '\r' | '\n') && !(block && options.directive_mask) {
                        c
                    } else {
                        ' '
                    },
                );
            }
        }
        i += len;
        copied = i;
    }
    result.text.push_str(&text[copied..]);
    result
}
