//! A range or edit remains a checked Kuma operation when its integer
//! operand is a C++ expression. Delimit the operand before choosing the
//! statement language. Never reparse a failed Kuma check as C++.
use super::{Form, Fragments, KumaError, Scan, Token};
use std::ops::Range;

impl Scan<'_> {
    // Skip nested calls and indexing without treating their commas as
    // separators. The enclosing parser still owns the delimiters.
    pub(super) fn bound_separator(&self, start: usize, end: usize, separators: &[&str]) -> usize {
        let mut i = start;
        while i < end {
            let word = self.word(i);
            if separators.contains(&word) {
                break;
            }
            if matches!(word, "(" | "[" | "{") {
                let Some(&close) = self.layout.pairs.get(&i) else {
                    return end;
                };
                if close >= end {
                    return end;
                }
                i = close;
            } else if word == "<" && i > start && self.tokens[i - 1].kind == "IDENT" {
                // Do not split an explicit function template argument list.
                let after = self.after_angles(i, end);
                if after < end && matches!(self.word(after), "(" | "{" | "::") {
                    i = after - 1;
                }
            }
            i += 1;
        }
        i
    }

    fn native_bound(&self, range: Range<usize>) -> Option<Range<usize>> {
        let start = self.after_lines(range.start);
        let mut end = range.end;
        while end > start && self.tokens[end - 1].kind == "NEWLINE" {
            end -= 1;
        }
        if start >= end {
            return None;
        }
        let mut native = false;
        for i in start..end {
            let name = self.word(i);
            if matches!(
                name,
                ":=" | "input" | "cpp" | "=>" | ".." | "..=" | "**=" | ";"
            ) {
                return None;
            }
            if i > start && matches!(self.word(i - 1), "." | "->" | "::") {
                continue;
            }
            native |= self.names.contains(name)
                || matches!(name, "static_cast" | "dynamic_cast" | "sizeof" | "alignof")
                    && matches!(self.word(i + 1), "(" | "<");
        }
        native.then_some(start..end)
    }

    // Yield only complete, unambiguous argument positions. A native
    // object's method named pop_at, or a variable named range, is not
    // a Kuma intrinsic.
    pub(super) fn integer_operands(&self, start: usize, end: usize) -> Vec<Range<usize>> {
        let mut result = Vec::new();
        if end < start + 3 {
            return result;
        }
        let head = self.word(start);
        let mut a = start;
        let loop_in = head == "for" && self.word(start + 2) == "in";
        if loop_in {
            a += 3;
            let mid = self.bound_separator(a, end, &["..", "{", ":"]);
            if self.word(mid) == ".." {
                let stop = self.bound_separator(mid + 1, end, &["{", ":"]);
                result.extend(self.native_bound(a..mid));
                result.extend(self.native_bound(mid + 1..stop));
                return result;
            }
        } else if self.word(start + 1) == ":=" || self.word(start + 1) == "=" {
            a += 2;
        } else if matches!(head, "print" | "println" | "return") {
            a += 1;
        } else if let Some(eq) = (start..end).take(5).find(|&k| self.word(k) == ":=") {
            a = eq + 1;
        }
        let mut stop = end;
        if self.word(a) == "(" && self.layout.pairs.get(&a) == Some(&(end - 1)) {
            a += 1;
            stop -= 1;
        }
        if a >= stop || self.names.contains(self.word(a)) {
            return result;
        }
        let (open, count) = match self.word(a) {
            "range" | "irange" if loop_in => (a + 1, 3),
            "input" if !loop_in => {
                let open = if self.word(a + 1) == "<" {
                    self.after_angles(a + 1, stop)
                } else {
                    a + 1
                };
                (open, 2)
            }
            _ if !loop_in && self.tokens[a].kind == "IDENT" && self.word(a + 1) == "." => {
                let n = match self.word(a + 2) {
                    "pop_at" | "insert_at" | "erase_at" | "emplace_at" => 1,
                    "erase_range" => 2,
                    _ => return result,
                };
                (a + 3, n)
            }
            _ => return result,
        };
        if open >= stop || self.word(open) != "(" {
            return result;
        }
        let Some(&close) = self.layout.pairs.get(&open) else {
            return result;
        };
        if close >= stop
            || close + 1 < stop && !(loop_in && matches!(self.word(close + 1), "{" | ":" | "\n"))
        {
            return result;
        }
        let mut arg = open + 1;
        for _ in 0..count {
            if arg >= close {
                break;
            }
            let comma = self.bound_separator(arg, close, &[","]);
            result.extend(self.native_bound(arg..comma));
            arg = comma + 1;
        }
        result
    }

    pub(super) fn integer_token(
        &self,
        range: Range<usize>,
        fragments: &mut Fragments,
        out: &mut Vec<Token>,
    ) -> Result<(), KumaError> {
        let first = &self.tokens[range.start];
        let mut operands = Vec::new();
        let part = self.fragment(range.start, range.end, Form::Integer, &mut operands)?;
        fragments.insert((first.line, first.column), (first.clone(), Box::new(part)));
        out.push(Token::new(
            "CPP23_INTEGER",
            "_",
            first.line,
            first.column,
            first.indent,
        ));
        for operand in operands {
            let at = &self.tokens[operand.start];
            out.push(Token::new(
                "CPP23_OPERAND",
                "@",
                at.line,
                at.column,
                at.indent,
            ));
            out.extend_from_slice(&self.tokens[operand]);
        }
        // Keep the final embedded operand from consuming the outer '..'.
        let last = &self.tokens[range.end - 1];
        out.push(Token::new(
            "CPP23_END",
            "",
            last.line,
            last.column,
            last.indent,
        ));
        Ok(())
    }
}
