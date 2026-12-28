use super::*;

fn layout(token: &Token, message: impl Into<String>) -> KumaError {
    KumaError::new(message, token.clone()).with_code("KUMA_LAYOUT")
}

impl Parser {
    pub fn program(&mut self) -> Result<Vec<Node>, KumaError> {
        let mut nodes = vec![];
        self.separators();
        while self.current().kind != "EOF" {
            if self.text() == "}" {
                return Err(self.err("対応する { がない } です"));
            }
            if self.current().indent > 0 {
                return Err(
                    layout(self.current(), "トップレベルに予期しない字下げがあります")
                        .with_hint("ブロックの外の文は行頭から書いてください。"),
                );
            }
            nodes.push(self.statement(true, &[])?);
            self.separators();
        }
        Ok(nodes)
    }
    pub(super) fn end_statement(&self, end_at: &[&str]) -> Result<(), KumaError> {
        if self.at_end() || end_at.contains(&self.text()) {
            return Ok(());
        }
        if self.current().kind == "IDENT" {
            return Err(self.err("文の続きが解釈できません").with_hint("入れ子の呼び出しは print max(a,b) のように () を残してください。同じ行の別の文は ; で区切ります。"));
        }
        Err(self.err("文末には改行または ; が必要です"))
    }
    pub(super) fn structural_indent(&mut self, t: &Token) -> Result<(), KumaError> {
        if t.indent == 0 {
            return Ok(());
        }
        let prefix = self
            .lines
            .get(t.line - 1)
            .and_then(|line| line.get(..t.indent))
            .unwrap_or_default();
        if prefix.is_empty() {
            return Ok(());
        }
        let tabs = prefix.contains('\t');
        if tabs && prefix.contains(' ') {
            return Err(
                layout(t, "ブロックの字下げでタブとスペースが混在しています")
                    .with_hint("この行の先頭を、スペースだけかタブだけで書き直してください。"),
            );
        }
        let style = if tabs { "tabs" } else { "spaces" };
        if let Some(prev) = self.indent_style {
            if prev != style {
                let established = if prev == "tabs" {
                    "タブ"
                } else {
                    "スペース"
                };
                return Err(
                    layout(t, "ファイル内の字下げ方式が一致しません").with_hint(format!(
                        "前のブロックに合わせて {established} へ統一してください。"
                    )),
                );
            }
        }
        self.indent_style = Some(style);
        if !tabs {
            if let Some(width) = self.indent_width {
                Self::check_width(t, width)?
            } else {
                self.space_indents.push(t.clone())
            }
        }
        Ok(())
    }
    fn check_width(t: &Token, width: usize) -> Result<(), KumaError> {
        if !t.indent.is_multiple_of(width) {
            return Err(layout(
                t,
                format!("字下げは {width} スペースの倍数にしてください"),
            ));
        }
        Ok(())
    }
    pub(super) fn block(&mut self, header: &Token) -> Result<Vec<Node>, KumaError> {
        if self.native_layout.is_some() {
            return self.native_block(header);
        }
        if self.missing_probe_body(header) {
            self.structural_indent(header)?;
            return Ok(Vec::new());
        }
        self.block_base(header)
    }
    pub(super) fn block_base(&mut self, header: &Token) -> Result<Vec<Node>, KumaError> {
        if self.current().kind == "NEWLINE" {
            self.newlines()
        } else if self.text() != "{" {
            return Err(self.err("本体には { ... } または改行と字下げが必要です"));
        }
        let mut body = vec![];
        if self.accept("{") {
            self.separators();
            while self.text() != "}" {
                if self.current().kind == "EOF" {
                    return Err(KumaError::new(
                        "ブロックを閉じる } がありません",
                        header.clone(),
                    ));
                }
                body.push(self.statement(true, &[])?);
                self.separators();
            }
            let closing = self.take();
            self.structural_indent(&closing)?;
            return Ok(body);
        }
        let first = self.current().clone();
        if first.kind == "EOF" || first.text == "}" || first.indent <= header.indent {
            return Err(layout(&first, "制御文の次の行を字下げしてください")
                .with_hint("ブロックは { ... } でも書けます。"));
        }
        self.structural_indent(header)?;
        self.structural_indent(&first)?;
        let delta = first.indent - header.indent;
        let width = match (self.indent_style, self.indent_width) {
            (Some("tabs"), _) => 1,
            (_, Some(width)) => width,
            _ => {
                self.indent_width = Some(delta);
                for token in &self.space_indents {
                    Self::check_width(token, delta)?
                }
                self.space_indents.clear();
                delta
            }
        };
        if delta != width {
            return Err(layout(
                &first,
                format!("ブロックの字下げ幅は {width} 文字に統一してください"),
            ));
        }
        while self.current().kind != "EOF"
            && self.text() != "}"
            && self.current().indent >= first.indent
        {
            if self.current().indent > first.indent {
                return Err(layout(
                    self.current(),
                    "新しいブロックがない位置で字下げが増えています",
                ));
            }
            body.push(self.statement(true, &[])?);
            while self.accept(";") {}
            let separator = self.position;
            self.separators();
            if self.current().kind == "EOF"
                || self.text() == "}"
                || self.current().indent < first.indent
            {
                // A layout lambda leaves a newline for its enclosing statement.
                if self.at(separator).kind == "NEWLINE" {
                    self.position = separator
                }
                break;
            }
        }
        Ok(body)
    }
    pub(super) fn main_entry(&mut self, start: Token) -> Result<Node, KumaError> {
        if self.lambda_depth > 0 || start.column != 1 {
            return Err(KumaError::new("main: はトップレベルにだけ置けます", start));
        }
        self.position += 2;
        let first = self.at(self.skip_lines(self.position));
        if self.current().kind != "NEWLINE" || first.text == "{" {
            return Err(layout(first, "main: の本体は改行と字下げで書いてください"));
        }
        let body = self.block(&start)?;
        if body.is_empty() {
            return Err(KumaError::new("main: の本体を空にできません", start));
        }
        Ok(Node::new("main_entry", start).with("body", body))
    }
}
