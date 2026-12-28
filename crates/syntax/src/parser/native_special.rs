//! C++ catch declarations and calls that opt in to Kuma shorthand.

use super::*;
use crate::mask::is_space;

fn contains_slice(node: &Node) -> bool {
    node.kind == "slice" || node.children.iter().any(contains_slice)
}

impl Parser {
    pub(super) fn native_try(&mut self) -> Result<Node, KumaError> {
        let start = self.expect("try")?;
        self.require_native_block("try")?;
        let braced = self.at(self.skip_lines(self.position)).text == "{";
        let body = self.block(&start)?;
        let mut handlers = Vec::new();
        let mut catch_all = false;
        loop {
            let after_body = self.position;
            self.newlines();
            let handler = self.current().clone();
            if handler.text != "catch"
                || self
                    .native_layout_headers
                    .last()
                    .is_some_and(|&n| handler.indent <= n)
                || !braced && handler.indent < start.indent
            {
                self.position = after_body;
                break;
            }
            if !braced && handler.indent != start.indent {
                return Err(
                    KumaError::new("catch は try と同じ段に置いてください", handler)
                        .with_code("KUMA_LAYOUT"),
                );
            }
            if catch_all {
                return Err(KumaError::new(
                    "すべての例外を捕まえる catch は最後に置いてください",
                    handler,
                )
                .with_code("KUMA_CPP"));
            }
            self.take();
            let declaration = self.native_catch_declaration()?;
            if declaration.is_empty() {
                return Err(KumaError::new(
                    "catch に例外の型、または ... を指定してください",
                    handler,
                )
                .with_code("KUMA_CPP"));
            }
            catch_all = declaration == "...";
            self.require_native_block("catch")?;
            handlers.push(Value::Tuple(vec![
                declaration.into(),
                self.block(&handler)?.into(),
            ]));
        }
        if handlers.is_empty() {
            return Err(
                KumaError::new("try には少なくとも一つの catch が必要です", start)
                    .with_code("KUMA_CPP"),
            );
        }
        Ok(Node::new("cpp_try", start)
            .with("body", body)
            .with("handlers", handlers))
    }

    fn require_native_block(&self, keyword: &str) -> Result<(), KumaError> {
        if self.current().kind == "NEWLINE" || self.text() == "{" {
            return Ok(());
        }
        Err(self
            .err(format!(
                "{keyword} の本体には字下げまたは {{ ... }} が必要です"
            ))
            .with_code("KUMA_CPP"))
    }

    fn native_catch_declaration(&mut self) -> Result<String, KumaError> {
        let first = self.current().clone();
        if first.kind == "NEWLINE" {
            return Ok("...".into());
        }
        if first.text == "(" {
            let last = self.cpp_group()?;
            let group = self.cpp_range(&first, &last);
            return Ok(group[1..group.len() - 1].trim_matches(is_space).to_owned());
        }
        let begin = self.position;
        while !matches!(self.current().kind.as_str(), "NEWLINE" | "EOF") && self.text() != "{" {
            self.take();
        }
        if self.position == begin {
            return Ok(String::new());
        }
        Ok(self
            .cpp_range(&first, self.at(self.position - 1))
            .trim_matches(is_space)
            .to_owned())
    }

    /// A parenthesized output call stays native unless it contains a slice.
    /// Object aliases and macros using # or ## must see the original tokens.
    pub(super) fn parenthesized_println_slice(&mut self) -> Result<Option<Node>, KumaError> {
        let name = self.text();
        if !matches!(name, "print" | "println") || self.next(1) != "(" {
            return Ok(None);
        }
        if (name == "print" && self.preserve_print) || (name == "println" && self.preserve_println)
        {
            return Ok(None);
        }
        let mark = self.mark();
        let start = self.take();
        self.take();
        self.group_depth += 1;
        let args = self.native_call_arguments(true);
        self.group_depth = mark.1;
        match args {
            Ok(args) if self.at_end() && args.iter().any(contains_slice) => Ok(Some(
                Node::spelled("cpp_bare_call", start).with_children(args),
            )),
            result => self.restore_native_call(mark, result),
        }
    }

    fn native_call_arguments(&mut self, parenthesized: bool) -> Result<Vec<Node>, KumaError> {
        let mut args = Vec::new();
        if !parenthesized || self.text() != ")" {
            loop {
                args.push(self.expression(0)?);
                if !self.accept(",") {
                    break;
                }
            }
        }
        if parenthesized {
            self.expect(")")?;
        }
        Ok(args)
    }

    fn restore_native_call(
        &mut self,
        mark: Mark,
        result: Result<Vec<Node>, KumaError>,
    ) -> Result<Option<Node>, KumaError> {
        self.restore(mark);
        match result {
            Err(error) if error.code == "KUMA_SYNTAX_LIMIT" => Err(error),
            _ => Ok(None),
        }
    }

    pub(super) fn bare_native_call(&mut self) -> Result<Option<Node>, KumaError> {
        if self.current().kind != "IDENT" {
            return Ok(None);
        }
        if matches!(self.next(1), "." | "->" | "::") {
            return Ok(self.qualified_bare_call());
        }
        if !self.native_bare_name(self.text())
            || matches!(
                self.text(),
                "vector"
                    | "string"
                    | "array"
                    | "map"
                    | "set"
                    | "pair"
                    | "tuple"
                    | "optional"
                    | "span"
                    | "unique_ptr"
                    | "shared_ptr"
                    | "function"
            )
        {
            return Ok(None);
        }
        let mark = self.mark();
        let start = self.take();
        if self.at_end() {
            return Ok(Some(
                Node::spelled("cpp_bare_call", start).with("args", Value::List(Vec::new())),
            ));
        }
        if !matches!(
            self.current().kind.as_str(),
            "IDENT" | "NUMBER" | "STRING" | "CHAR"
        ) && !matches!(self.text(), "!" | "~" | "-" | "+")
        {
            self.restore(mark);
            return Ok(None);
        }
        match self.native_call_arguments(false) {
            Ok(args) if self.at_end() => Ok(Some(
                Node::spelled("cpp_bare_call", start).with_children(args),
            )),
            result => self.restore_native_call(mark, result),
        }
    }
}
