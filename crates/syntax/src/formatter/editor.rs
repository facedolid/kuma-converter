//! Whole-document edits for textDocument/formatting.

use super::format_source;
use kuma_core::{LineIndex, Span, Utf16Range};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatEdit {
    pub range: Utf16Range,
    pub new_text: String,
}

/// The caller supplies the server's formatIndent and UTF-8 document limit,
/// an automatic native C++ estimate and whether the document is projected.
/// In the editor, an explicit mode comment wins over the automatic estimate.
/// Use format_with_mode for a command-line override.
/// A view must never overwrite its original source. Like the LSP handler,
/// return no edit on unsafe input, a formatter refusal or unchanged text.
pub fn format_editor(
    source: &str,
    indent: &str,
    native: bool,
    projected: bool,
    max_bytes: usize,
) -> Option<FormatEdit> {
    if projected || source.len() > max_bytes {
        return None;
    }
    let new_text = format_source(source, indent, native).ok()?;
    if new_text == source {
        return None;
    }
    let range = LineIndex::new(source).utf16_range(Span::new(0, source.len()))?;
    Some(FormatEdit { range, new_text })
}
