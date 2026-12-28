//! Conversion at the shared compiler and editor boundary. All source byte
//! offsets refer to the same unmodified input as the caller's LineIndex.
use crate::{lex_spanned, KumaError, Token};
use kuma_core::{
    Diagnostic, DiagnosticRanges, LineIndex, Position, Span, Token as CoreToken, TokenKind,
};

impl Token {
    pub fn position(&self) -> Position {
        Position {
            line: self.line,
            column: self.column,
        }
    }
    /// Validate the actual spelling. A synthesized token may have no exact source span.
    pub fn span(&self, index: &LineIndex<'_>) -> Option<Span> {
        index.token_span(self.position(), &self.text)
    }
    pub fn core_kind(&self) -> TokenKind {
        match self.kind.as_str() {
            "IDENT" => TokenKind::Ident,
            "NUMBER" => TokenKind::Number,
            "CHAR" => TokenKind::Char,
            "STRING" => TokenKind::String,
            "NEWLINE" => TokenKind::Newline,
            "CPP_DIRECTIVE" => TokenKind::CppDirective,
            "CPP_LITERAL" => TokenKind::CppLiteral,
            "COMMENT" => TokenKind::Comment,
            "INVALID" => TokenKind::Invalid,
            "EOF" => TokenKind::Eof,
            _ => TokenKind::Operator,
        }
    }
    pub fn to_core(&self, index: &LineIndex<'_>) -> Option<CoreToken> {
        Some(CoreToken {
            kind: self.core_kind(),
            text: self.text.clone(),
            span: self.span(index)?,
            indent: self.indent,
        })
    }
}

/// Tokenize once and attach original byte ranges in linear time. Use this for
/// a whole file instead of performing a column lookup for each AST token.
pub fn tokenize(source: &str, cpp: bool) -> Result<Vec<CoreToken>, KumaError> {
    let tokens = lex_spanned(source, cpp)?;
    Ok(tokens
        .into_iter()
        .map(|(t, range)| CoreToken {
            kind: t.core_kind(),
            text: t.text,
            span: Span::new(range.start, range.end),
            indent: t.indent,
        })
        .collect())
}

impl KumaError {
    /// Convert to the shared diagnostic and both public coordinate systems.
    /// A synthetic spelling has a zero-width anchor and its own display width.
    /// Only a file-wide error has no anchor. Reject invalid source coordinates.
    pub fn diagnostic(&self, index: &LineIndex<'_>) -> Option<(Diagnostic, DiagnosticRanges)> {
        let (span, ranges) = if let Some(t) = &self.token {
            let byte = index.byte_at(t.position())?;
            let span = t.span(index).unwrap_or(Span::new(byte, byte));
            (Some(span), index.ranges_for_spelling(byte, &t.text)?)
        } else {
            (None, index.diagnostic_ranges(None)?)
        };
        let mut d = Diagnostic::error(self.code, &self.message, span);
        d.hint.clone_from(&self.hint);
        Some((d, ranges))
    }
}
