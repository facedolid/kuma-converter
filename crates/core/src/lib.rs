//! Shared data for one immutable source snapshot. No I/O, parsing or rendering.
#![forbid(unsafe_code)]

mod position;
pub use position::{
    DiagnosticRanges, LineIndex, Position, Span, Utf16Position, Utf16Range, Version1Range,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenKind {
    Ident,
    Number,
    String,
    Char,
    /// Punctuation and operators retain the exact spelling in Token::text.
    Operator,
    Newline,
    CppDirective,
    CppLiteral,
    Comment,
    Invalid,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    /// Logical spelling with LF newlines. Use span for the original bytes.
    pub text: String,
    pub span: Span,
    /// Leading spaces and tabs, each counting as one character.
    pub indent: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Information,
    Hint,
}

/// A missing span denotes a file-wide diagnostic. Codes retain their KUMA_* spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: String,
    pub message: String,
    pub hint: Option<String>,
    pub span: Option<Span>,
}

impl Diagnostic {
    pub fn error(code: impl Into<String>, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            severity: Severity::Error,
            code: code.into(),
            message: message.into(),
            hint: None,
            span,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for Diagnostic {}
