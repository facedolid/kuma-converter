//! Disambiguate C++ member calls and braced operands in explicit call arguments.
use super::*;

impl Parser {
    /// Distinguish the template's loop macros from ordinary calls. Only the
    /// known header configuration admits a standalone brace on the next line.
    pub fn template_loop_body(&self, start: usize, stock_only: bool) -> bool {
        let Some(layout) = self.native_layout() else {
            return false;
        };
        let token = self.at(start);
        if !matches!(
            token.text.as_str(),
            "rep" | "rrep" | "repi" | "repl" | "repit" | "repeach"
        ) || self.at(start + 1).text != "("
        {
            return false;
        }
        if stock_only
            && !self
                .native_names()
                .and_then(|n| n.preprocessing.stock_ac_header_line)
                .is_some_and(|line| token.line > line)
        {
            return false;
        }
        let Some(&closing) = layout.pairs.get(&(start + 1)) else {
            return false;
        };
        let next = self.at(closing + 1);
        if next.kind != "NEWLINE" {
            return next.text == "{";
        }
        let body = self.at(self.skip_lines(closing + 1));
        stock_only && body.text == "{" || body.kind != "EOF" && body.indent > token.indent
    }

    pub(super) fn mark_brace_argument(&mut self, minimum: u8) {
        let previous = self.tokens[..self.position]
            .iter()
            .rev()
            .find(|t| t.kind != "NEWLINE");
        let Some(previous) = previous else { return };
        let op = previous.text.as_str();
        if matches!(op, "?" | ":") || minimum == 0 && matches!(op, "(" | "," | "=") {
            let mut target = self.position;
            while self.at(target).text == "(" {
                target += 1;
            }
            self.brace_argument_position = Some(target);
        }
    }

    /// A bare qualified call must end at a statement boundary. Roll back any
    /// split delimiters if the arguments instead belong to a declaration.
    pub(super) fn qualified_bare_call(&mut self) -> Option<Node> {
        let start = self.current().clone();
        let mut pos = self.position + 1;
        while matches!(self.at(pos).text.as_str(), "." | "->" | "::")
            && self.at(pos + 1).kind == "IDENT"
        {
            pos += 2;
        }
        let end = self.at(pos - 1);
        if pos == self.position + 1
            || matches!(
                end.text.as_str(),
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
            return None;
        }
        let follow = self.at(pos);
        if follow.kind == "IDENT" && self.at(pos + 1).text == "("
            || !matches!(follow.kind.as_str(), "IDENT" | "NUMBER" | "STRING" | "CHAR")
                && !matches!(follow.text.as_str(), "!" | "~" | "-" | "+")
        {
            return None;
        }
        let name = self.cpp_range(&start, end);
        let saved = self.mark();
        self.position = pos;
        let mut args = vec![];
        while let Ok(argument) = self.expression(0) {
            args.push(argument);
            if self.at_end() {
                return Some(
                    Node::new("cpp_bare_call", start)
                        .with_value(name)
                        .with_children(args),
                );
            }
            if !self.accept(",") {
                break;
            }
        }
        self.restore(saved);
        None
    }
}
