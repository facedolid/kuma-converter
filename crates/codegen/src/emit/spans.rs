//! Translate the parser's scalar ranges once, before checking and lowering.
//! Do not search for a body in the source: identical blocks can repeat.
use super::{includes, Names, NativeProjection};
use kuma_core::{Diagnostic, LineIndex, Span};

#[derive(Default, Debug)]
pub struct NativeSpans<'a> {
    pub includes: Vec<(&'a str, Span)>,
    pub globals: Vec<(usize, Span)>,
    pub regions: Vec<Span>,
}

fn stale() -> Diagnostic {
    Diagnostic::error(
        "KUMA_CODEGEN_INVALID_SPAN",
        "C++断片の範囲が原文と一致しません",
        None,
    )
}

impl<'a> NativeSpans<'a> {
    /// Pass only the projection's directives, globals and local regions, in
    /// source order. Remove a legacy first-line mode marker only if syntax
    /// recognized it. Include anchors are Token::span on the original source.
    pub fn from_scalars<'b>(
        source: &str,
        spans: &[(usize, usize)],
        includes: impl IntoIterator<Item = (&'a str, Option<Span>)>,
        globals: &[(usize, String)],
        regions: impl IntoIterator<Item = ((usize, usize), &'b str)>,
    ) -> Result<Self, Diagnostic> {
        let index = LineIndex::new(source);
        let offsets: Vec<_> = source
            .char_indices()
            .map(|(i, _)| i)
            .chain([source.len()])
            .collect();
        let mut spans = spans.iter();
        let mut cursor = 0;
        let mut next = || {
            let &(a, b) = spans.next().ok_or_else(stale)?;
            if a < cursor || b <= a || b >= offsets.len() {
                return Err(stale());
            }
            cursor = b;
            Ok(Span::new(offsets[a], offsets[b]))
        };
        let mut result = Self::default();
        for (literal, anchor) in includes {
            let span = next()?;
            if anchor.ok_or_else(stale)? != Span::new(span.start, span.start + 1)
                || includes::include_operand(&source[span.start..span.end]).map(|p| p.0)
                    != Some(literal)
            {
                return Err(stale());
            }
            result.includes.push((literal, span));
        }
        let mut body_span = |line, column, body: &str| {
            let outer = next()?;
            let pos = index.position(outer.start).ok_or_else(stale)?;
            let end = outer.end - 1;
            let start = end.checked_sub(body.len()).ok_or_else(stale)?;
            let span = Span::new(start, end);
            if (pos.line, pos.column) != (line, column)
                || start <= outer.start
                || !source[outer.start..outer.end].starts_with("cpp")
                || source.as_bytes()[start - 1] != b'{'
                || source.as_bytes()[end] != b'}'
                || span.slice(source) != Some(body)
            {
                return Err(stale());
            }
            Ok(span)
        };
        for (line, body) in globals {
            result.globals.push((*line, body_span(*line, 1, body)?));
        }
        for ((line, column), body) in regions {
            result.regions.push(body_span(line, column, body)?);
        }
        if spans.next().is_some() {
            return Err(stale());
        }
        Ok(result)
    }

    pub fn projection(&self, user_macros: Names) -> NativeProjection<'_> {
        NativeProjection {
            includes: &self.includes,
            globals: &self.globals,
            regions: &self.regions,
            user_macros,
            ..Default::default()
        }
    }
}
