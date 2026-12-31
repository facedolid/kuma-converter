//! Shared entry points for pure v2 source and already parsed declarations.
//! The caller keeps native C++ bytes. The semantic pass never decodes, edits,
//! or regenerates an input selected for native passthrough.
use crate::{
    Diagnostic, Location, adapter,
    check::{
        self, CheckedUnit, Inspection, Options,
        recovery::{NavigationSyntax, Row},
    },
    value::unsupported,
};
use kuma_core::LineIndex;
use kuma_syntax::{KumaError, MaskOptions, Node, ParseOptions, Projection, SourceUnit};

impl From<KumaError> for Diagnostic {
    fn from(error: KumaError) -> Self {
        Self {
            code: error.code,
            message: error.message,
            hint: error.hint,
            location: error
                .token
                .as_ref()
                .map(|t| Location::token(t.line, t.column, &t.text)),
        }
    }
}

/// Mobile applies a capability check to the same unedited program used by
/// the converter. A name crossing a C++ boundary needs its own resolved
/// occurrence, never a spelling found somewhere else in the document.
pub fn check_mobile_source(source: &str) -> Result<(), Box<KumaError>> {
    let sites = std::cell::OnceCell::new();
    let mut earlier = None;
    kuma_syntax::mobile::check_with_bindings(source, |token| {
        let (resolved, diagnostic) = sites.get_or_init(|| {
            let options = Options {
                filename: "Play.kuma",
                compact_names: false,
                optimize: true,
            };
            let (occurrences, diagnostic) = inspect_source(source, options, false)
                .ok()
                .flatten()
                .map(|r| (r.occurrences, r.error))
                .unwrap_or_default();
            let resolved = occurrences
                .into_iter()
                .map(|item| (item.site.line, item.site.column, item.site.end_column))
                .collect::<std::collections::BTreeSet<_>>();
            (resolved, diagnostic)
        });
        let known = |t: &kuma_syntax::Token| {
            resolved.contains(&(t.line, t.column, t.column + t.text.chars().count()))
        };
        let found = known(token);
        if !found {
            // Inspection stops at the first invalid write. A later stream use
            // may lack its site. This only selects the diagnostic on rejection.
            earlier = diagnostic
                .as_ref()
                .and_then(|d| prior_borrow(source, d, token, known));
        }
        found
    })
    .map_err(|error| Box::new(earlier.unwrap_or(error)))
}

fn prior_borrow(
    source: &str,
    issue: &Diagnostic,
    missing: &kuma_syntax::Token,
    known: impl Fn(&kuma_syntax::Token) -> bool,
) -> Option<KumaError> {
    let at = issue.location?;
    if issue.code != "KUMA_BORROW" || (at.line, at.column) >= (missing.line, missing.column) {
        return None;
    }
    // Only prefer an earlier error for a previously observed name. Keep
    // the Mobile diagnostic for unknown names, calls and inexact spans.
    let tokens = kuma_syntax::lex(source, true).ok()?;
    let i = tokens.iter().position(|t| t == missing)?;
    if tokens.get(i + 1)?.text == "("
        || !tokens[..i]
            .iter()
            .any(|t| t.text == missing.text && known(t))
    {
        return None;
    }
    let token = tokens
        .into_iter()
        .find(|t| (t.line, t.column, t.end_column()) == (at.line, at.column, at.end_column))?;
    Some(KumaError {
        code: issue.code,
        message: issue.message.clone(),
        hint: issue.hint.clone(),
        token: Some(token),
    })
}

/// Check the unprojected Kuma subset. The adapter validates node shape and
/// preserves spellings until the checker requests them.
pub fn analyze_nodes(nodes: &[Node], options: Options<'_>) -> Result<CheckedUnit, Diagnostic> {
    let tree = nodes.iter().map(adapter::statement).collect::<Vec<_>>();
    check::analyze(&tree, options)
}

/// The parsed tree must belong to this exact source. Statement anchors use
/// the original byte offsets, even for CRLF input and non-BMP characters.
pub fn analyze_nodes_with_source(
    source: &str,
    nodes: &[Node],
    options: Options<'_>,
) -> Result<CheckedUnit, Diagnostic> {
    analyze_nodes_with_sequences(source, nodes, options, check::SequenceMode::Refined)
}

/// Profile-aware entry for code generation retries. Pass the same unmodified
/// syntax tree each time. All ownership facts and generated names are local.
pub fn analyze_nodes_with_sequences(
    source: &str,
    nodes: &[Node],
    options: Options<'_>,
    mode: check::SequenceMode,
) -> Result<CheckedUnit, Diagnostic> {
    analyze_projected(source, &Projection::default(), nodes, options, mode)
}

/// Use the same projection and nodes returned by kuma_syntax::parse_v2.
/// Includes are preserved in order. Caller must pass native fragment slots
/// and global spans to a projection-aware backend. For nonstandard headers
/// and macros the caller must prepare the preamble before parsing. This
/// checker verifies directive identity and never reads a local file.
pub fn analyze_projected(
    source: &str,
    view: &Projection,
    nodes: &[Node],
    options: Options<'_>,
    mode: check::SequenceMode,
) -> Result<CheckedUnit, Diagnostic> {
    let prefix = validate_projection(source, view, true)?;
    let includes = view
        .includes
        .iter()
        .map(|(literal, _)| literal.clone())
        .collect();
    let mode = if view.includes.is_empty() && view.globals.is_empty() && view.regions.is_empty() {
        mode
    } else {
        check::SequenceMode::Disabled
    };
    let tree = nodes.iter().map(adapter::statement).collect::<Vec<_>>();
    let regions = check::native::Regions::new(source, view, prefix)?;
    let mut unit = check::analyze_with_includes(&tree, options, mode, includes, regions)?;
    unit.attach_source(
        &LineIndex::new(source),
        &adapter::Extents::new(source, nodes),
    )
    .ok_or_else(|| {
        Diagnostic::new("文の位置を原文に対応付けられません").with_code("KUMA_SEMA_INTERNAL")
    })?;
    Ok(unit)
}

/// Count the optional legacy source-mode line before header and region spans.
/// Syntax stores Unicode character offsets here, before UTF-8 conversion.
pub fn projection_prefix(source: &str, view: &Projection) -> Result<usize, Diagnostic> {
    use kuma_syntax::{Mode, source_mode};
    let ordinary = view.includes.len() + view.regions.len() + view.globals.len();
    let mixed = source_mode(source, Mode::Auto) == Mode::Mixed;
    if view.spans.len() == ordinary && (!mixed || view.kuma.is_empty()) {
        return Ok(0);
    }
    if view.spans.len() == ordinary + 1 && mixed {
        let mut chars = source.chars().peekable();
        let mut end = 0;
        while let Some(c) = chars.next() {
            end += 1;
            if c == '\n' || c == '\r' && chars.peek() != Some(&'\n') {
                break;
            }
        }
        if view.spans.first() == Some(&(0, end))
            && view.spans.get(1).is_none_or(|span| span.0 >= end)
        {
            return Ok(1);
        }
    }
    Err(unsupported("C++ projection"))
}

fn validate_projection(
    source: &str,
    view: &Projection,
    prepared: bool,
) -> Result<usize, Diagnostic> {
    if !view.bindings.is_empty()
        || !prepared
            && (!view.user_macros.is_empty()
                || view.includes.iter().any(|(literal, _)| {
                    !matches!(
                        literal.as_str(),
                        "<algorithm>"
                            | "<iostream>"
                            | "<numeric>"
                            | "<vector>"
                            | "<array>"
                            | "<deque>"
                            | "<string>"
                            | "<utility>"
                            | "<tuple>"
                            | "<map>"
                            | "<set>"
                            | "<stdexcept>"
                            | "<exception>"
                    )
                }))
    {
        return Err(unsupported("C++ projection"));
    }
    projection_prefix(source, view)
}

/// None means the front end selected native C++. For .cpp files, the CLI
/// should check the extension before attempting to decode the source at all.
pub fn analyze_source(
    source: &str,
    options: Options<'_>,
) -> Result<Option<CheckedUnit>, Diagnostic> {
    let SourceUnit::Kuma { view, nodes } = kuma_syntax::parse_v2(source, options.filename)? else {
        return Ok(None);
    };
    // Standalone source analysis has no provider or validated local headers.
    validate_projection(source, &view, false)?;
    analyze_projected(source, &view, &nodes, options, check::SequenceMode::Refined).map(Some)
}

/// On a parser error, one bounded reparse may recover complete statements
/// preceding the broken top-level row. Never fabricate a successful unit.
fn prefix_before_error(
    source: &str,
    filename: &str,
    diagnostic: &Diagnostic,
) -> Option<SourceUnit> {
    if !matches!(
        diagnostic.code,
        "KUMA_V2_CPP" | "KUMA_SYNTAX" | "KUMA_LAYOUT" | "KUMA_BORROW"
    ) {
        return None;
    }
    let at = diagnostic.location?;
    let view = kuma_syntax::project(source, false).ok()?;
    validate_projection(source, &view, true).ok()?;
    let lines = LineIndex::new(&view.kuma);
    let offset = lines.byte_at(kuma_core::Position {
        line: at.line,
        column: at.column,
    })?;
    let tokens = kuma_syntax::tokenize(&view.kuma, true).ok()?;
    let mut start = None;
    let mut first = true;
    for t in tokens.iter().take_while(|t| t.span.start <= offset) {
        match t.kind {
            kuma_core::TokenKind::Newline => first = true,
            kuma_core::TokenKind::Comment | kuma_core::TokenKind::Eof => (),
            _ => {
                if first && t.indent == 0 {
                    start = Some(t.span.start);
                }
                first = false;
            }
        }
    }
    let row = lines.position(start?)?.line;
    let end = LineIndex::new(source).byte_at(kuma_core::Position {
        line: row,
        column: 1,
    })?;
    if end == 0 || end >= source.len() {
        return None;
    }
    kuma_syntax::parse_v2(&source[..end], filename).ok()
}

/// Syntax failures with a usable prefix and semantic failures retain earlier
/// occurrences. Navigation recovery never changes the first diagnostic.
/// The editor checks file/provider availability separately. This stage only
/// observes projected tokens and cannot promote a draft to a CheckedUnit.
pub fn inspect_source(
    source: &str,
    options: Options<'_>,
    recover: bool,
) -> Result<Option<Inspection>, Diagnostic> {
    let (parsed, syntax_error) = match kuma_syntax::parse_v2(source, options.filename) {
        Ok(parsed) => (parsed, None),
        Err(error) => {
            let error = Diagnostic::from(error);
            let Some(parsed) = prefix_before_error(source, options.filename, &error) else {
                return Err(error);
            };
            (parsed, Some(error))
        }
    };
    let SourceUnit::Kuma { view, nodes } = parsed else {
        return Ok(None);
    };
    let tree = nodes.iter().map(adapter::statement).collect::<Vec<_>>();
    validate_projection(source, &view, true)?;
    let lines = LineIndex::new(&view.kuma);
    let tokens = kuma_syntax::tokenize(&view.kuma, true)?;
    let mut report = check::editor::inspect_with_headers(
        &tree,
        options,
        &lines,
        &tokens,
        view.visible_headers(),
        !view.spans.is_empty(),
    )
    .ok_or_else(|| {
        Diagnostic::new("トークン位置を原文に対応付けられません").with_code("KUMA_SEMA_INTERNAL")
    })?;
    if syntax_error.is_some() {
        report.error = syntax_error;
    }
    if recover {
        report.recover_navigation(source, &mut Syntax(options));
    }
    Ok(Some(report))
}

/// Use with Inspection::recover_navigation to observe or limit retries.
pub struct Syntax<'a>(pub Options<'a>);

impl NavigationSyntax for Syntax<'_> {
    fn mask_keep_literals(&self, text: &str) -> String {
        kuma_syntax::code_mask(
            text,
            MaskOptions {
                keep_literals: true,
                ..Default::default()
            },
        )
        .text
    }
    fn classify(&self, text: &str) -> Row {
        let Ok(nodes) = kuma_syntax::parse(text, ParseOptions::v2()) else {
            return Row::Other;
        };
        let [node] = nodes.as_slice() else {
            return Row::Other;
        };
        Row::from(&adapter::statement(node).kind)
    }
    fn inspect(&mut self, source: &str, _control: bool) -> Option<Inspection> {
        inspect_source(source, self.0, false).ok().flatten()
    }
}
