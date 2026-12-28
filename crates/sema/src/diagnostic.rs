//! Conversion at the core boundary. Keep the v1 spelling length alongside the
//! original byte span because synthetic spellings can extend beyond the line.
use crate::{Diagnostic, Location};
use kuma_core::{DiagnosticRanges, LineIndex, Position, Span, Token, Version1Range};

impl From<Location> for Version1Range {
    fn from(loc: Location) -> Self {
        Self {
            start: Position {
                line: loc.line,
                column: loc.column,
            },
            end: Position {
                line: loc.line,
                column: loc.end_column,
            },
        }
    }
}

impl Location {
    /// Resolve a token in the original immutable document. Preserve the logical
    /// spelling for parser-inserted tokens and normalized newlines.
    pub fn from_token(index: &LineIndex<'_>, token: &Token) -> Option<Self> {
        index.utf16_range(token.span)?;
        let start = index.position(token.span.start)?;
        Some(Self::token(start.line, start.column, &token.text))
    }
}

impl Diagnostic {
    /// An impossible location is an integration failure, distinct from a valid
    /// diagnostic without a source position.
    pub fn into_core(
        self,
        index: &LineIndex<'_>,
    ) -> Option<(kuma_core::Diagnostic, DiagnosticRanges)> {
        let (span, ranges) = if let Some(location) = self.location {
            let ranges = index.ranges_from_version1(location.into())?;
            let span = Span::new(
                index.byte_offset(ranges.lsp.start),
                index.byte_offset(ranges.lsp.end),
            );
            (Some(span), ranges)
        } else {
            (None, index.diagnostic_ranges(None)?)
        };
        let mut diagnostic = kuma_core::Diagnostic::error(self.code, self.message, span);
        diagnostic.hint = self.hint;
        Some((diagnostic, ranges))
    }
}
