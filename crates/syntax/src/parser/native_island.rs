//! Preserve the original C++ surrounding any parsed fields, function bodies,
//! lambda bodies and individual constructor arguments.
use super::*;

impl Parser {
    pub(super) fn lower_native_island(
        &mut self,
        first: usize,
        end: usize,
        main: bool,
    ) -> Result<Option<Node>, KumaError> {
        let saved = self.native_in_main;
        self.native_in_main = main;
        let result = self.native_sections(first, end, false);
        self.native_in_main = saved;
        result
    }

    pub(super) fn native_sections(
        &mut self,
        first: usize,
        end: usize,
        allow_other_sugar: bool,
    ) -> Result<Option<Node>, KumaError> {
        let mark = self.mark();
        let comparisons = self.chain_comparisons;
        self.chain_comparisons = false;
        let result = self.collect_native_sections(first, end, allow_other_sugar);
        self.restore(mark);
        self.chain_comparisons = comparisons;
        result
    }

    fn collect_native_sections(
        &mut self,
        first: usize,
        end: usize,
        allow_other_sugar: bool,
    ) -> Result<Option<Node>, KumaError> {
        let Some(layout) = self.native_layout() else {
            return Ok(None);
        };
        let opaque: BTreeSet<_> = layout.opaque.range(first..end).copied().collect();
        let ranges: Vec<_> = layout
            .arguments
            .range(first..end)
            .filter(|(i, _)| layout.initializer_arguments[i] < end)
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        let mut edits = self.constructor_expressions(&ranges, &opaque)?;
        let mut sections = Vec::new();
        let mut left = self.at(first).clone();
        let mut cursor = first;
        let mut unsupported = None;
        while cursor < end {
            let start = self.at(cursor).clone();
            let mut edit = edits
                .remove(&cursor)
                .map(|(stop, value)| (stop, Value::Tuple(vec!["expression".into(), value.into()])));
            let member = self
                .native_layout()
                .and_then(|l| l.members.get(&cursor))
                .copied();
            if let Some(range) = member.filter(|r| r.end < end) {
                if let Some(field) = self.field_initializer(cursor, range, &opaque)? {
                    let mut stop = range.end + usize::from(range.terminated);
                    while stop > cursor && self.at(stop - 1).kind == "NEWLINE" {
                        stop -= 1;
                    }
                    edit = Some((stop, Value::Tuple(vec!["field".into(), field.into()])));
                }
            }
            if let Some((stop, section)) = edit {
                Self::push_raw_section(&mut sections, &left, self.cpp_between(&left, &start));
                sections.push(section);
                let last = self.at(stop - 1);
                left = Token::new(
                    "CPP_LITERAL",
                    "",
                    last.line,
                    last.column + last.text.chars().count(),
                    0,
                );
                cursor = stop;
                continue;
            }
            if start.text == "{"
                && self
                    .native_layout()
                    .is_some_and(|l| l.bodies.contains(&cursor))
            {
                self.position = cursor;
                let close = self.cpp_group()?;
                let closing = self.position - 1;
                if closing + 1 == end && self.native_return_fold(first, cursor, closing) {
                    cursor = end;
                    continue;
                }
                if self.native_body_needs_lowering(cursor + 1, closing) {
                    self.position = cursor;
                    self.lambda_depth += 1;
                    let previous = self.group_depth;
                    self.group_depth = 0;
                    let body = self.block(&start);
                    self.group_depth = previous;
                    self.lambda_depth -= 1;
                    let body = body?;
                    if self.position != closing + 1 {
                        return Err(KumaError::new("C++関数本体の範囲を判定できません", start)
                            .with_code("KUMA_CPP"));
                    }
                    Self::push_raw_section(&mut sections, &left, self.cpp_between(&left, &start));
                    left = Token::new("CPP_LITERAL", "", close.line, close.column + 1, 0);
                    sections.push(Value::Tuple(vec![
                        "function".into(),
                        body.into(),
                        start.into(),
                        close.into(),
                    ]));
                }
                cursor = closing + 1;
                continue;
            }
            if !opaque.contains(&cursor) && matches!(start.text.as_str(), ":=" | "=>" | "..") {
                unsupported.get_or_insert(start);
            }
            cursor += 1;
        }
        if let Some(token) = unsupported {
            if allow_other_sugar {
                return Ok(None);
            }
            return Err(KumaError::new(
                "このC++宣言内のKuma構文は関数本体で使用してください",
                token,
            )
            .with_code("KUMA_CPP"));
        }
        if sections.is_empty() {
            return Ok(None);
        }
        let last = self.at(end - 1);
        if (left.line, left.column) < (last.line, last.column + last.text.chars().count()) {
            Self::push_raw_section(&mut sections, &left, self.cpp_range(&left, last));
        }
        Ok(Some(
            Node::new("cpp_opaque_sections", self.at(first).clone()).with("sections", sections),
        ))
    }
}
