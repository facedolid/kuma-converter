//! Exception declarations, handlers and the lexical scope of a bare throw.
use super::*;

impl Parser {
    fn standard_exception(&mut self) -> Result<String, KumaError> {
        self.accept("::");
        self.expect("std")?;
        self.expect("::")?;
        let name = self.identifier()?;
        let qualified = format!("std::{}", name.text);
        if qualified != "std::string" && !names::EXCEPTIONS.contains(&qualified.as_str()) {
            return Err(
                KumaError::new(format!("例外の型に {qualified} は使えません"), name)
                    .with_code("KUMA_TYPE"),
            );
        }
        if let Some(sites) = &mut self.sites {
            sites
                .types
                .insert((name.line, name.column), (name, qualified.clone()));
        }
        Ok(qualified)
    }

    pub(super) fn throw_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.take();
        let mut values = Vec::new();
        if self.at_end() {
            if self.catch_function != Some(self.lambda_depth) {
                return Err(KumaError::new(
                    "throw だけで再送出できるのは catch の本体内です",
                    start,
                ));
            }
        } else if self.text() == "::"
            || (self.text() == "std" && self.next(1) == "::" && std_header(self.next(2)).is_none())
        {
            let token = self.current().clone();
            let ty = self.standard_exception()?;
            let (arguments, keywords) = self.arguments(Arguments::default())?;
            if !keywords.is_empty() {
                return Err(KumaError::new(
                    "例外の生成には位置引数を使ってください",
                    token,
                ));
            }
            values.push(
                Node::new("exception_value", token)
                    .with_value(ty)
                    .with_children(arguments),
            );
        } else {
            values.push(self.rhs(false)?);
        }
        self.end_statement(&[])?;
        Ok(Node::new("throw", start).with_children(values))
    }

    fn catch_clause(&mut self, header: Token) -> Result<Node, KumaError> {
        let parens = self.accept("(");
        let mut name = None;
        let mut spelling = None;
        let mut readonly = false;
        let mut reference = false;
        let mut token = self.current().clone();
        if parens && token.text == ")" {
            return Err(KumaError::new(
                "catch に例外の型、または ... を指定してください",
                token,
            ));
        }
        if !self.accept("...") && (parens || (token.kind != "NEWLINE" && token.text != "{")) {
            readonly = self.accept("const");
            token = self.current().clone();
            spelling = Some(
                if matches!(token.text.as_str(), "std" | "::")
                    && (!self.standard_type_head(0) || self.next(2) == "string")
                {
                    self.standard_exception()?
                } else {
                    self.type_name()?
                },
            );
            if !readonly {
                readonly = self.accept("const");
            }
            reference = self.accept("&");
            if self.current().kind == "IDENT" {
                name = Some(self.take());
            }
        }
        if parens {
            self.require(")", "catch の例外宣言を閉じる ) が必要です")?;
        }

        let previous = self.catch_function.replace(self.lambda_depth);
        let body = self.block(&header);
        self.catch_function = previous;
        Ok(Node::new("catch", header)
            .with_value(spelling)
            .with("name", name)
            .with("type_token", token)
            .with("const", readonly)
            .with("reference", reference)
            .with("body", body?))
    }

    pub(super) fn try_statement(&mut self) -> Result<Node, KumaError> {
        let start = self.take();
        let body = self.block(&start)?;
        let mut handlers: Vec<Node> = vec![];
        let mut cleanup = None;
        let at_eof = loop {
            let after = self.position;
            self.newlines();
            let token = self.current().clone();
            if !matches!(token.text.as_str(), "catch" | "finally") || token.indent < start.indent {
                self.position = after;
                break token.kind == "EOF";
            }
            if token.indent != start.indent {
                return Err(KumaError::new(
                    format!("{} は try と同じ段に置いてください", token.text),
                    token,
                )
                .with_code("KUMA_LAYOUT"));
            }
            self.structural_indent(&token)?;
            self.take();
            if cleanup.is_some() {
                return Err(KumaError::new(
                    "finally は最後に一つだけ置いてください",
                    token,
                ));
            }
            if token.text == "catch" {
                if handlers
                    .last()
                    .is_some_and(|handler| handler.value == Value::Null)
                {
                    return Err(KumaError::new(
                        "すべての例外を捕まえる catch は最後に置いてください",
                        token,
                    ));
                }
                handlers.push(self.catch_clause(token)?);
            } else {
                let outer_catch = self.catch_function.take();
                let outer_finally = self.finally_function.replace(self.lambda_depth);
                let block = self.block(&token);
                self.catch_function = outer_catch;
                self.finally_function = outer_finally;
                cleanup = Some(Node::new("finally", token).with("body", block?));
            }
        };
        if handlers.is_empty() && cleanup.is_none() && !(self.allow_unfinished_try && at_eof) {
            return Err(KumaError::new(
                "try には少なくとも一つの catch または finally が必要です",
                start,
            ));
        }
        Ok(Node::new("try", start)
            .with("body", body)
            .with("handlers", handlers)
            .with("finally", cleanup))
    }
}
