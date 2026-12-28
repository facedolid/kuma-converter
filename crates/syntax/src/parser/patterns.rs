//! Destructuring patterns and the contextual ref prefix.
use super::*;

impl Parser {
    pub(super) fn reference_pattern(
        &mut self,
        terminators: &[&str],
    ) -> Result<Option<Node>, KumaError> {
        if self.text() != "ref"
            || (self.peek(1).kind != "IDENT" && !matches!(self.next(1), "(" | "["))
        {
            return Ok(None);
        }
        // The name "ref" can also begin an ordinary expression. Only
        // commit to the prefix after a complete binding head.
        let mark = self.mark();
        let start = self.take();
        match self.binding_pattern(false) {
            Ok(pattern) if terminators.contains(&self.text()) => {
                if pattern.kind != "bind_tuple" {
                    return Err(KumaError::new(
                        "ref の分割束縛には名前を2つ以上指定してください",
                        start,
                    )
                    .with_code("KUMA_BORROW"));
                }
                Ok(Some(pattern.with("reference", true)))
            }
            _ => {
                self.restore(mark);
                Ok(None)
            }
        }
    }

    fn binding_atom(&mut self, allow_rest: bool) -> Result<Node, KumaError> {
        self.soft_newlines();
        if matches!(self.text(), "(" | "[") {
            let close = if self.take().text == "(" { ")" } else { "]" };
            self.group_depth += 1;
            let pattern = self.nested(|p| p.binding_pattern(allow_rest))?;
            self.soft_newlines();
            self.expect(close)?;
            self.group_depth -= 1;
            return Ok(pattern);
        }
        let rest = allow_rest && !self.cpp && self.accept("*");
        let name = Node::spelled("bind_name", self.identifier()?);
        Ok(if rest {
            name.with("rest_index", 0usize)
        } else {
            name
        })
    }

    pub(super) fn binding_pattern(&mut self, allow_rest: bool) -> Result<Node, KumaError> {
        self.soft_newlines();
        let start = self.current().clone();
        let first = self.binding_atom(allow_rest)?;
        self.soft_newlines();
        if !self.accept(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        loop {
            items.push(self.binding_atom(allow_rest)?);
            self.soft_newlines();
            if !self.accept(",") {
                break;
            }
        }
        let mut rest = items.iter().enumerate().filter_map(|(index, item)| {
            (item.kind == "bind_name" && item.extra.contains_key("rest_index")).then_some(index)
        });
        let index = rest.next();
        if index.is_some() && (rest.next().is_some() || items.iter().any(|n| n.kind != "bind_name"))
        {
            return Err(KumaError::new(
                "* を使う分割束縛には入れ子のない名前と1つの * を指定してください",
                start,
            ));
        }
        let tuple = Node::new("bind_tuple", start).with_children(items);
        Ok(if let Some(index) = index {
            tuple.with("rest_index", index)
        } else {
            tuple
        })
    }

    pub(super) fn structured_pattern(&mut self) -> Result<Option<Node>, KumaError> {
        if !self.pure_mode || !matches!(self.text(), "auto" | "const") {
            return Ok(None);
        }
        let readonly = self.text() == "const";
        let after_const = usize::from(readonly);
        if self.next(after_const) != "auto" {
            return Ok(None);
        }
        let reference = self.next(after_const + 1) == "&";
        let opening = after_const + 1 + usize::from(reference);
        if self.next(opening) != "[" {
            return Ok(None);
        }
        self.position += opening;
        let start = self.take();
        self.group_depth += 1;
        let names = self.structured_names();
        self.group_depth -= 1;
        Ok(Some(
            Node::new("bind_tuple", start)
                .with_children(names?)
                .with("reference", reference)
                .with("readonly", readonly)
                .with("structured", true),
        ))
    }

    fn structured_names(&mut self) -> Result<Vec<Node>, KumaError> {
        let mut names = vec![];
        loop {
            self.soft_newlines();
            names.push(Node::spelled("bind_name", self.identifier()?));
            self.soft_newlines();
            if !self.accept(",") {
                break;
            }
        }
        self.require("]", "構造化束縛の名前を ] で閉じてください")?;
        Ok(names)
    }
}
