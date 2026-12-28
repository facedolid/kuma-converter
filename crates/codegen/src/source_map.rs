//! Exact copies between a source snapshot and the C++ buffer shown to clangd.
//! Synthetic punctuation and helpers have no mapping. Only diagnostics may use
//! approximate anchors, and those are explicitly marked as inexact.
use kuma_core::{Diagnostic, LineIndex, Span, Utf16Position, Utf16Range};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mapping {
    pub original: Span,
    pub generated: Span,
}

#[derive(Debug)]
pub struct SourceMap<'a> {
    source: LineIndex<'a>,
    cpp: LineIndex<'a>,
    generated: &'a str,
    // Python compares span lengths in Unicode scalars, not bytes. Preserve
    // emission order to break ties, including nested and duplicate copies.
    spans: Vec<(Mapping, usize)>,
}

impl<'a> SourceMap<'a> {
    pub fn new(
        source: &'a str,
        generated: &'a str,
        mappings: &[Mapping],
    ) -> Result<Self, Diagnostic> {
        let mut spans = Vec::with_capacity(mappings.len());
        for &mapping in mappings {
            let original = mapping.original.slice(source);
            let copy = mapping.generated.slice(generated);
            let Some(text) = original.filter(|_| original == copy) else {
                return Err(Diagnostic::error(
                    "KUMA_CPP",
                    "生成した C++ と原文の対応範囲が一致しません",
                    original.map(|_| mapping.original),
                ));
            };
            spans.push((mapping, text.chars().count()));
        }
        Ok(Self {
            source: LineIndex::new(source),
            cpp: LineIndex::new(generated),
            generated,
            spans,
        })
    }

    /// A cursor can sit just after a token. Prefer an explicit zero-width
    /// mark, then the token under the cursor, then one ending at the cursor.
    pub fn to_cpp(&self, point: Utf16Position) -> Option<Utf16Position> {
        let at = self.source.byte_offset(point);
        let (mapping, _) = self
            .spans
            .iter()
            .filter(|(m, _)| m.original.start <= at && at <= m.original.end)
            .min_by_key(|(m, length)| {
                (
                    *length != 0,
                    at == m.original.end,
                    *length,
                    m.generated.start,
                )
            })?;
        self.cpp
            .utf16_position(mapping.generated.start + (at - mapping.original.start))
    }

    pub fn to_cpp_range(&self, range: Utf16Range) -> Option<Utf16Range> {
        let start = self.source.byte_offset(range.start);
        let end = self.source.byte_offset(range.end);
        if start == end {
            let point = self.to_cpp(range.start)?;
            return Some(Utf16Range {
                start: point,
                end: point,
            });
        }
        self.translate(start, end, &self.cpp, |m| (m.original, m.generated))
    }

    pub fn to_source_range(&self, range: Utf16Range) -> Option<Utf16Range> {
        self.translate(
            self.cpp.byte_offset(range.start),
            self.cpp.byte_offset(range.end),
            &self.source,
            |m| (m.generated, m.original),
        )
    }

    // A text edit must fit inside a single proven copy, even if both ends
    // separately have mappings.
    fn translate(
        &self,
        start: usize,
        end: usize,
        target: &LineIndex<'_>,
        direction: impl Fn(&Mapping) -> (Span, Span),
    ) -> Option<Utf16Range> {
        if end < start {
            return None;
        }
        let ((from, to), _) = self
            .spans
            .iter()
            .map(|(mapping, length)| (direction(mapping), *length))
            .filter(|((from, _), _)| from.start <= start && end <= from.end)
            .min_by_key(|(_, length)| *length)?;
        target.utf16_range(Span::new(
            to.start + (start - from.start),
            to.start + (end - from.start),
        ))
    }

    /// Returns (source range, exact). The generated prologue is never owned
    /// by the first token. A nearby helper can only receive a point anchor.
    pub fn diagnostic_anchor(&self, range: Utf16Range) -> (Option<Utf16Range>, bool) {
        if let Some(exact) = self.to_source_range(range) {
            return (Some(exact), true);
        }
        let at = self.cpp.byte_offset(range.start);
        if self.spans.iter().all(|(m, _)| at < m.generated.start) {
            return (None, false);
        }
        let row = self.cpp.position(at).unwrap().line;
        let nearest = self
            .spans
            .iter()
            .filter_map(|(m, length)| {
                let closest = at.clamp(m.generated.start, m.generated.end);
                // Bound the scan before counting scalars, even for large headers.
                if at.abs_diff(closest) > 80 * 4 {
                    return None;
                }
                let distance = self.generated[at.min(closest)..at.max(closest)]
                    .chars()
                    .count();
                if distance > 80 || self.cpp.position(closest)?.line.abs_diff(row) > 1 {
                    return None;
                }
                let original = m.original.start + (closest - m.generated.start);
                Some(((distance, *length), original))
            })
            .min_by_key(|(key, _)| *key);
        let anchor = nearest.and_then(|(_, byte)| self.source.utf16_range(Span::new(byte, byte)));
        (anchor, false)
    }
}
