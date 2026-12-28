//! Grouped expressions, collection literals and comprehensions.

use super::*;

impl Parser {
    // The caller has consumed the opener, after testing for an arrow header.
    pub(super) fn collection(&mut self, token: Token) -> Result<Node, KumaError> {
        match token.text.as_str() {
            "(" => self.tuple_or_group(token),
            "[" => self.array_literal(token),
            "{" if !self.cpp || self.stock_dict_sites.contains(&(token.line, token.column)) => {
                self.group_depth += 1;
                let result = self.dict_spread_literal(token);
                self.group_depth -= 1;
                result
            }
            "..." => Err(
                KumaError::new("... は配列リテラルの要素として使ってください", token)
                    .with_code("KUMA_ARRAY_SPREAD"),
            ),
            _ => Err(KumaError::new("式が必要です", token)),
        }
    }

    fn tuple_or_group(&mut self, opening: Token) -> Result<Node, KumaError> {
        self.group_depth += 1;
        self.soft_newlines();
        if self.accept(")") {
            self.group_depth -= 1;
            return Ok(Node::new("tuple", opening));
        }
        let first = self.expression(0)?;
        self.soft_newlines();
        let node = if self.accept(",") {
            let mut elements = vec![first];
            self.newlines();
            while self.text() != ")" {
                elements.push(self.expression(0)?);
                self.soft_newlines();
                if !self.accept(",") {
                    break;
                }
                self.newlines();
            }
            Node::new("tuple", opening).with_children(elements)
        } else {
            first
        };
        self.expect(")")?;
        self.group_depth -= 1;
        Ok(node)
    }

    fn array_literal(&mut self, opening: Token) -> Result<Node, KumaError> {
        self.group_depth += 1;
        self.soft_newlines();
        let mut elements = Vec::new();
        let mut has_spread = false;
        while self.text() != "]" {
            let item = if self.text() == "..." {
                let spread = self.take();
                if !self.allow_array_spread {
                    return Err(KumaError::new(
                        "配列リテラルの ... は純Kumaで使ってください",
                        spread,
                    )
                    .with_code("KUMA_ARRAY_SPREAD"));
                }
                self.soft_newlines();
                if self.current().kind == "EOF" || matches!(self.text(), "]" | "," | "for") {
                    return Err(
                        KumaError::new("... の後に展開する配列を書いてください", spread)
                            .with_code("KUMA_ARRAY_SPREAD"),
                    );
                }
                has_spread = true;
                Node::new("spread_element", spread).with_children(vec![self.expression(0)?])
            } else {
                self.expression(0)?
            };
            elements.push(item);
            self.soft_newlines();
            if self.text() == "for" {
                if has_spread {
                    return Err(self
                        .err("内包表記の結果には ... を使えません")
                        .with_code("KUMA_ARRAY_SPREAD"));
                }
                if elements.len() != 1 {
                    return Err(self.err(
                        "内包表記の結果は1つの式です。組を作る場合は (a, b) と書いてください",
                    ));
                }
                let clauses = self.comprehension_clauses()?;
                self.expect("]")?;
                self.group_depth -= 1;
                return Ok(Node::new("comprehension", opening)
                    .with_children(elements)
                    .with("clauses", clauses));
            }
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        self.expect("]")?;
        self.group_depth -= 1;
        let kind = if has_spread { "array_spread" } else { "array" };
        Ok(Node::new(kind, opening).with_children(elements))
    }

    fn dict_spread_literal(&mut self, opening: Token) -> Result<Node, KumaError> {
        self.soft_newlines();
        let mut parts = Vec::new();
        let mut has_spread = false;
        while self.text() != "}" {
            let item = if self.text() == "..." {
                let spread = self.take();
                if !self.allow_dict_spread {
                    return Err(KumaError::new(
                        "辞書リテラルの ... は純Kumaで使ってください",
                        spread,
                    )
                    .with_code("KUMA_DICT_SPREAD"));
                }
                self.soft_newlines();
                if self.current().kind == "EOF" || matches!(self.text(), "}" | ",") {
                    return Err(
                        KumaError::new("... の後に展開する辞書を書いてください", spread)
                            .with_code("KUMA_DICT_SPREAD"),
                    );
                }
                has_spread = true;
                Node::new("spread_element", spread).with_children(vec![self.expression(0)?])
            } else {
                let key = self.expression(0)?;
                self.soft_newlines();
                let value = if self.accept(":") {
                    Some(self.expression(0)?)
                } else {
                    None
                };
                self.soft_newlines();
                if self.text() == "for" {
                    if self.cpp || !parts.is_empty() || !self.allow_dict_spread {
                        return Err(self.err(
                            "波括弧の内包表記は純Kumaで使い、for の前に式を1つ指定してください",
                        ));
                    }
                    let clauses = self.comprehension_clauses()?;
                    self.expect("}")?;
                    let (kind, fields) = match value {
                        Some(v) => ("dict_comprehension", vec![key, v]),
                        None => ("set_comprehension", vec![key]),
                    };
                    return Ok(Node::new(kind, opening)
                        .with_children(fields)
                        .with("clauses", clauses));
                }
                let Some(value) = value else {
                    return Err(self.err("辞書の要素は key: value と書いてください"));
                };
                Node::new("dict_spread_entry", key.token.clone()).with_children(vec![key, value])
            };
            parts.push(item);
            self.soft_newlines();
            if !self.accept(",") {
                break;
            }
            self.newlines();
        }
        self.expect("}")?;
        if !has_spread {
            return Err(KumaError::new(
                "辞書の波括弧リテラルには ... で展開する辞書が必要です",
                opening,
            )
            .with_code("KUMA_DICT_SPREAD")
            .with_hint("個別の要素から作るなら dict([(key, value)]) を使います。"));
        }
        Ok(Node::new("dict_spread", opening).with_children(parts))
    }

    fn comprehension_clauses(&mut self) -> Result<Vec<Node>, KumaError> {
        let mut clauses = Vec::new();
        while matches!(self.text(), "for" | "if") {
            let token = self.take();
            self.soft_newlines();
            let clause = if token.text == "for" {
                if let Some(reference) = self.reference_pattern(&["in"])? {
                    return Err(KumaError::new(
                        "内包表記の分割束縛に ref は使えません",
                        reference.token,
                    )
                    .with_code("KUMA_BORROW"));
                }
                let pattern = self.binding_pattern(true)?;
                self.require("in", "内包表記は for x in iterable と書いてください")?;
                let iterable = self.expression(0)?;
                Node::new("comp_for", token)
                    .with_value(pattern.value.clone())
                    .with_children(vec![iterable])
                    .with("pattern", pattern)
            } else {
                Node::new("comp_if", token).with_children(vec![self.expression(0)?])
            };
            clauses.push(clause);
            self.soft_newlines();
        }
        Ok(clauses)
    }
}
