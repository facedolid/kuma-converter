//! Map a checked v2 projection back to the unmodified UTF-8 input.
use crate::{project, source_mode, Mode, Projection};
use kuma_core::Span;

/// Half-open byte ranges in source order. Header lookup and C++ name
/// resolution remain the responsibility of the caller.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProjectionSpans<'a> {
    /// Literal with delimiters, paired with the entire directive from '#'.
    pub includes: Vec<(&'a str, Span)>,
    /// One-based line of each cpp global and the body inside its braces.
    pub globals: Vec<(usize, Span)>,
    /// Statement and expression bodies, excluding only their outer braces.
    pub regions: Vec<Span>,
    /// Complete `@name` occurrences for `regions[i]`, including the '@' byte.
    pub bindings: Vec<Vec<Span>>,
}

// Scalar ranges are ordered and disjoint in both the full projection and
// each body. Walk them once without allocating a source-sized offset table.
fn byte_ranges(text: &str, base: usize) -> impl FnMut((usize, usize)) -> Option<Span> + '_ {
    let mut chars = text.char_indices();
    let mut cursor = 0;
    let mut byte = move |target: usize| {
        let count = target.checked_sub(cursor)?;
        if count != 0 {
            chars.nth(count - 1)?;
        }
        cursor = target;
        base.checked_add(chars.offset())
    };
    move |(a, b)| Some(Span::new(byte(a)?, byte(b)?))
}

impl Projection {
    /// Require the original non-editor projection before deriving any spans.
    /// In particular, an editor's completion ranges omit '@' and may be empty.
    pub fn native_spans<'a>(&'a self, source: &str) -> Option<ProjectionSpans<'a>> {
        if project(source, false).ok()? != *self {
            return None;
        }
        let mut ranges = self.spans.iter().copied();
        if source_mode(source, Mode::Auto) == Mode::Mixed {
            ranges.next()?; // The hidden first-line marker is not a C++ fragment.
        }
        let mut convert = byte_ranges(source, 0);
        let mut includes = Vec::with_capacity(self.includes.len());
        for (literal, _) in &self.includes {
            includes.push((literal.as_str(), convert(ranges.next()?)?));
        }

        // Globals precede all regions. The closing brace is one byte, and
        // the stored body retains all original whitespace and line endings.
        let mut next_body = |body: &str| {
            let outer = convert(ranges.next()?)?;
            let end = outer.end.checked_sub(1)?;
            let span = Span::new(end.checked_sub(body.len())?, end);
            (span.start > outer.start && span.slice(source)? == body).then_some(span)
        };
        let mut globals = Vec::with_capacity(self.globals.len());
        for (line, body) in &self.globals {
            globals.push((*line, next_body(body)?));
        }
        let mut regions = Vec::with_capacity(self.regions.len());
        let mut bindings = Vec::with_capacity(self.regions.len());
        // Region keys sort by (line, column), including multiple expressions
        // on one line. Never search for the text of a possibly repeated body.
        for (body, refs) in self.regions.values() {
            let span = next_body(body)?;
            regions.push(span);
            bindings.push(
                refs.iter()
                    .copied()
                    .map(byte_ranges(body, span.start))
                    .collect::<Option<_>>()?,
            );
        }
        ranges.next().is_none().then_some(ProjectionSpans {
            includes,
            globals,
            regions,
            bindings,
        })
    }
}
