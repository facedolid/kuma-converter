//! Semantic rules for Kuma v2, shared at the Rust integration boundary.
//! Locations use one-based Unicode columns with an exclusive end, as in model.py.
#![forbid(unsafe_code)]

mod adapter;
mod annotation;
pub mod assignment;
pub mod binding;
pub mod builtin;
pub mod call;
pub mod check;
mod cpp;
mod diagnostic;
pub use annotation::parse_type;
pub mod flow;
pub mod frontend;
pub mod functions;
pub mod infer;
pub mod input;
pub mod literal;
pub mod output;
pub mod program;
pub mod range;
pub mod scope;
pub mod sequence;
pub mod switch;
mod types;
pub mod unary;
pub mod value;
pub mod wide;
pub use types::Type;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Location {
    pub line: usize,
    pub column: usize,
    pub end_column: usize,
}

impl Location {
    pub fn token(line: usize, column: usize, text: &str) -> Self {
        let width = text
            .split('\n')
            .next()
            .unwrap_or_default()
            .chars()
            .count()
            .max(1);
        Self {
            line,
            column,
            end_column: column.saturating_add(width),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
    pub hint: Option<String>,
    pub location: Option<Location>,
}

impl Diagnostic {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            code: "KUMA_TYPE",
            message: message.into(),
            hint: None,
            location: None,
        }
    }

    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = code;
        self
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }

    /// Preserve a more specific error from a nested expression.
    pub fn at(mut self, location: Location) -> Self {
        self.location.get_or_insert(location);
        self
    }
}
