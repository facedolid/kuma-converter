//! Physical tokens, layout-aware Kuma syntax and C++ lexical boundaries.
#![forbid(unsafe_code)]
// The shared syntax/sema interface consumes Option<Token> directly. Keeping
// the 136-byte error inline avoids a second allocation during type trials.
#![allow(
    clippy::result_large_err,
    reason = "preserve the syntax/sema token contract"
)]

mod core;
pub use core::tokenize;
mod model;
pub use model::*;
mod text;
pub use text::InterpolationTextError;
mod lexer;
mod mask;
pub use lexer::{lex, lex_native, lex_spanned};
pub use mask::{code_mask, MaskOptions, MaskResult};
mod directives;
pub use directives::*;
pub mod acl;
pub mod cpp23;
pub mod mobile;
mod parser;
pub mod standard;
pub use parser::{parse, source_mode, MixedConfig, Mode, ParseOptions, Parser};
pub use parser::{parse_editor_prefix, parse_receiver_probe, EditorPrefix, EditorSites};
mod completion_probe;
pub use completion_probe::close_completion_probe;
mod editor;
pub use editor::project_editor;
mod projection;
pub use projection::{project, Projection};
mod projection_spans;
pub use projection_spans::ProjectionSpans;
mod formatter;
pub use formatter::{
    format_editor, format_pure, format_pure_v2, format_source, format_with_mode, FormatEdit,
};
mod dispatch;
pub mod native_bodies;
pub use dispatch::{native_unit, parse_projected, parse_v2, uses_cpp, SourceUnit};
mod global_functions;
pub use global_functions::{global_functions, native_lookup_names};
