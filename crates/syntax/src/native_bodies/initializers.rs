//! Safe boundaries for native C++ data members and inferred initializer expressions.

use super::{BTreeMap, BTreeSet, NativeBodies, Token};
use crate::{Node, Value};

/// True for explicit Kuma syntax, including a for clause inside brackets.
pub fn explicit_expression(tokens: &[Token]) -> bool {
    let mut square = 0isize;
    for token in tokens {
        match token.text.as_str() {
            ":=" | "=>" | ".." => return true,
            "[" => square += 1,
            "]" => square -= 1,
            "for" if square != 0 => return true,
            _ => {}
        }
    }
    false
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemberRange {
    /// Token index of the semicolon, boundary newline, or closing class brace.
    pub end: usize,
    pub terminated: bool,
}

fn non_field(text: &str) -> bool {
    matches!(
        text,
        "using"
            | "typedef"
            | "template"
            | "friend"
            | "class"
            | "struct"
            | "union"
            | "enum"
            | "virtual"
            | "static_assert"
            | "alignas"
    )
}

fn continued(text: &str) -> bool {
    matches!(
        text,
        "=" | ":="
            | "=>"
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "&"
            | "|"
            | "^"
            | "&&"
            | "||"
            | "<<"
            | ">>"
            | "<"
            | ">"
            | "<="
            | ">="
            | "=="
            | "!="
            | "?"
            | ":"
            | ","
            | "."
            | "->"
            | "::"
            | "!"
            | "~"
            | ".."
            | "**"
    )
}

/// Direct members of named classes. Keys are indices in the unfiltered token stream.
pub fn member_ranges(tokens: &[Token], macros: &BTreeSet<String>) -> BTreeMap<usize, MemberRange> {
    let mut result = BTreeMap::new();
    if !tokens
        .iter()
        .any(|t| matches!(t.text.as_str(), "class" | "struct" | "union"))
    {
        return result;
    }
    let mut layout = NativeBodies::new(tokens, macros);
    layout.members(&mut result);
    result
}

impl NativeBodies<'_> {
    pub(super) fn members(&mut self, result: &mut BTreeMap<usize, MemberRange>) {
        for (i, token) in self.tokens.iter().enumerate() {
            if !matches!(token.text.as_str(), "class" | "struct" | "union")
                || self.opaque[i]
                || self.text(self.previous[i]) == "enum"
            {
                continue;
            }
            if let Some((opening, closing)) = self.class_body(i) {
                self.collect_members(opening, closing, result);
            }
        }
    }

    fn class_body(&self, index: usize) -> Option<(usize, usize)> {
        let name = self.following[index];
        if self.tokens.get(name)?.kind != "IDENT" {
            return None;
        }
        let mut opening = self.following[name];
        loop {
            opening = match self.text(opening) {
                ";" | ">" | ">>" | "," | "=" | "(" | ")" | "}" | "" => return None,
                "<" => self.angles(opening)?,
                "{" => return Some((opening, self.pairs[opening]?)),
                _ => self.following[opening],
            };
        }
    }

    fn member_start(&self, start: usize) -> bool {
        let text = self.text(start);
        if non_field(text)
            || matches!(text, "public" | "private" | "protected" | "~")
            || matches!(self.text(self.following[start]), ":=" | "(")
        {
            return true;
        }
        let mut cursor = start;
        let mut identifiers = 0;
        while let Some(token) = self.tokens.get(cursor) {
            match (token.kind.as_str(), token.text.as_str()) {
                ("NEWLINE", _) => return false,
                ("IDENT", _) => {
                    identifiers += 1;
                    if identifiers >= 2 {
                        return true;
                    }
                }
                (_, "<") => {
                    let Some(after) = self.angles(cursor) else {
                        return false;
                    };
                    cursor = after;
                    continue;
                }
                (_, "::" | "*" | "**" | "&" | "&&") => {}
                _ => return false,
            }
            cursor += 1;
        }
        false
    }

    fn elidable_field(&self, start: usize, end: usize, following: usize) -> bool {
        if non_field(self.text(start)) {
            return false;
        }
        let Some(last) = (start..end)
            .rev()
            .find(|&i| self.tokens[i].kind != "NEWLINE")
        else {
            return false;
        };
        let next = self.text(following);
        if continued(self.text(last)) || continued(next) || matches!(next, "(" | "[" | "{" | ";") {
            return false;
        }
        if next != "}"
            && self.tokens[following].kind != "CPP_DIRECTIVE"
            && !self.member_start(following)
        {
            return false;
        }
        let mut names = 0;
        let mut cursor = start;
        while cursor <= last {
            let text = self.text(cursor);
            if self.tokens[cursor].kind == "CPP_DIRECTIVE" || self.macro_calls.contains_key(&cursor)
            {
                return false;
            }
            match text {
                "=" | ":=" | "{" => return names > 0 && (text == ":=" || names >= 2),
                "<" => {
                    let Some(after) = self.angles(cursor).filter(|&i| i <= end) else {
                        return false;
                    };
                    cursor = after;
                    continue;
                }
                "(" | "[" | "," | ":" | ";" | "}" | "=>" => return false,
                _ if self.tokens[cursor].kind == "IDENT" => names += 1,
                "*" | "**" | "&" | "&&" | "::" => {}
                _ => return false,
            }
            cursor = self.following[cursor];
        }
        names >= 2 && self.tokens[last].kind == "IDENT"
    }

    fn collect_members(
        &mut self,
        opening: usize,
        closing: usize,
        result: &mut BTreeMap<usize, MemberRange>,
    ) {
        let mut member = self.following[opening];
        'members: while member < closing {
            if let Some(&end) = self.macro_calls.get(&member) {
                let next = self.following[end];
                if self.text(next) == ";" {
                    member = self.following[next];
                    continue;
                }
                if next > end + 1 {
                    // A member macro owns any punctuation in its expansion.
                    member = next;
                    continue;
                }
            }
            if self.tokens[member].kind == "CPP_DIRECTIVE" {
                member = self.following[member];
                continue;
            }
            let next = self.following[member];
            if matches!(self.text(member), "public" | "private" | "protected")
                && self.text(next) == ":"
            {
                member = self.following[next];
                continue;
            }
            let mut cursor = member;
            let mut initialized = false;
            while cursor < closing {
                if let Some(&body) = self.functions.get(&cursor) {
                    let end = self.definition_end(body);
                    member = self.following[end - 1];
                    if self.text(member) == ";" {
                        member = self.following[member];
                    }
                    continue 'members;
                }
                let text = self.text(cursor);
                if text == ";" {
                    result.insert(
                        member,
                        MemberRange {
                            end: cursor,
                            terminated: true,
                        },
                    );
                    member = self.following[cursor];
                    continue 'members;
                }
                if self.tokens[cursor].kind == "NEWLINE" {
                    let mut following = cursor + 1;
                    while following < closing && self.tokens[following].kind == "NEWLINE" {
                        following += 1;
                    }
                    if self.elidable_field(member, cursor, following) {
                        result.insert(
                            member,
                            MemberRange {
                                end: cursor,
                                terminated: false,
                            },
                        );
                        member = following;
                        continue 'members;
                    }
                }
                initialized |= matches!(text, "=" | ":=" | "{");
                cursor = match text {
                    "(" | "[" | "{" => self.pairs[cursor].unwrap_or(cursor) + 1,
                    // After an initializer starts, '<' can compare operands.
                    // Skip only templates followed by a call, construction or scope.
                    "<" => self
                        .angles(cursor)
                        .filter(|&after| {
                            after <= closing
                                && (!initialized || matches!(self.text(after), "(" | "{" | "::"))
                        })
                        .map_or(cursor + 1, |after| self.previous[after] + 1),
                    _ => cursor + 1,
                };
            }
            if self.elidable_field(member, closing, closing) {
                result.insert(
                    member,
                    MemberRange {
                        end: closing,
                        terminated: false,
                    },
                );
            }
            break;
        }
    }
}

/// Check a type-only probe. Predicate expressions run solely at initialization.
pub fn inferred_field_safe(node: &Node) -> bool {
    safe_expression(node, None)
}

/// The expression returned by a single-expression or single-return lambda.
pub fn captureless_lambda_return(node: &Node) -> Option<&Node> {
    if node.kind != "lambda" {
        return None;
    }
    if let Some(value) = node.extra.get("return_expression").and_then(Value::as_node) {
        return Some(value);
    }
    if node.extra.get("expression") == Some(&Value::Bool(true)) {
        return node.children.first();
    }
    let [statement] = node.extra.get("body")?.as_list()? else {
        return None;
    };
    let statement = statement.as_node()?;
    if statement.kind == "return" && statement.children.len() == 1 {
        statement.children.first()
    } else {
        None
    }
}

/// Only explicit empty captures or provably closed arrow bodies are accepted.
pub fn captureless_field_closure(node: &Node) -> bool {
    if node.extra.get("captureless_lambda") == Some(&Value::Bool(true)) {
        return true;
    }
    let Some(returned) = captureless_lambda_return(node) else {
        return false;
    };
    let Some(parameters) = node.extra.get("params").and_then(Value::as_list) else {
        return false;
    };
    let mut bound = BTreeSet::new();
    for parameter in parameters {
        let Value::Tuple(pair) = parameter else {
            return false;
        };
        let Some(name) = pair.first().and_then(Value::as_str) else {
            return false;
        };
        bound.insert(name);
    }
    safe_expression(returned, Some(&bound))
}

// Both checks visit the same expression kinds. With a scope, additionally
// prove that references and calls do not require any captures.
fn safe_expression<'a>(node: &'a Node, bound: Option<&BTreeSet<&'a str>>) -> bool {
    let mut pending = vec![node];
    while let Some(expr) = pending.pop() {
        match expr.kind.as_str() {
            "comprehension" => {
                if !safe_comprehension(expr, bound) {
                    return false;
                }
                continue;
            }
            "name" => {
                if let Some(scope) = bound {
                    if !expr.value.as_str().is_some_and(|name| scope.contains(name)) {
                        return false;
                    }
                    continue;
                }
            }
            "call" => {
                let name = expr.value.as_str().unwrap_or("");
                if let Some(scope) = bound {
                    if !scope.contains(name)
                        && !matches!(
                            name,
                            "abs"
                                | "min"
                                | "max"
                                | "len"
                                | "sum"
                                | "zip"
                                | "enumerate"
                                | "i32"
                                | "i64"
                                | "ll"
                                | "f64"
                                | "int"
                                | "double"
                                | "bool"
                        )
                    {
                        return false;
                    }
                } else if matches!(name, "input" | "print" | "debug") {
                    return false;
                }
            }
            "literal" | "unary" | "binary" | "ternary" | "index" | "member" | "method"
            | "invoke" | "array" | "tuple" => {}
            _ => return false,
        }
        pending.extend(&expr.children);
        if let Some(Value::Map(kwargs)) = expr.extra.get("kwargs") {
            for value in kwargs.values() {
                let Some(arg) = value.as_node() else {
                    return false;
                };
                pending.push(arg);
            }
        }
    }
    true
}

fn safe_comprehension<'a>(node: &'a Node, bound: Option<&BTreeSet<&'a str>>) -> bool {
    let Some(clauses) = node.extra.get("clauses").and_then(Value::as_list) else {
        return false;
    };
    let mut scope = bound.cloned();
    for value in clauses {
        let Some(clause) = value.as_node() else {
            return false;
        };
        if scope.is_none() && clause.kind != "comp_for" {
            continue;
        }
        let Some(operand) = clause.children.first() else {
            return false;
        };
        if !safe_expression(operand, scope.as_ref()) {
            return false;
        }
        if let Some(names) = scope.as_mut().filter(|_| clause.kind == "comp_for") {
            let Some(pattern) = clause.extra.get("pattern").and_then(Value::as_node) else {
                return false;
            };
            // The range expression cannot see the pattern it introduces.
            let mut stack = vec![pattern];
            while let Some(item) = stack.pop() {
                if item.kind == "bind_name" {
                    let Some(name) = item.value.as_str() else {
                        return false;
                    };
                    names.insert(name);
                } else {
                    stack.extend(&item.children);
                }
            }
        }
    }
    node.children
        .first()
        .is_some_and(|mapped| safe_expression(mapped, scope.as_ref()))
}
