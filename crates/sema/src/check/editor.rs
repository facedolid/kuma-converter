//! Prefix-only editor view of the same semantic pass. An editor may retry a
//! damaged statement on a separate tree for navigation. Only the original
//! pass supplies expression types and the diagnostic. No C++ is exposed.
use super::{Checker, ExpressionInfo, Options, run};
use crate::{Diagnostic, Location, Type, program::Statement, scope::Scope};
use kuma_core::{LineIndex, Token, TokenKind};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Occurrence {
    pub site: Location,
    pub definition: Location,
    pub ty: Type,
}

#[derive(Debug)]
pub struct Inspection {
    pub error: Option<Diagnostic>,
    pub occurrences: Vec<Occurrence>,
    pub expressions: Vec<ExpressionInfo>,
}

#[derive(Debug)]
pub(crate) struct Trace {
    // Only identifiers and the three stop tokens matter to the header search.
    pub(crate) tokens: Vec<(Location, String)>,
    pub(crate) header: Option<Location>,
    pub(crate) occurrences: Vec<Occurrence>,
}

impl Trace {
    fn new(lines: &LineIndex<'_>, tokens: &[Token]) -> Option<Self> {
        let tokens = tokens
            .iter()
            .filter(|t| t.kind == TokenKind::Ident || matches!(t.text.as_str(), "=" | ":=" | "=>"))
            .map(|t| Some((Location::from_token(lines, t)?, t.text.clone())))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            tokens,
            header: None,
            occurrences: vec![],
        })
    }

    pub(crate) fn bind(&mut self, name: &str, ty: &Type) -> Option<Location> {
        let header = self.header?;
        let from = self
            .tokens
            .partition_point(|(at, _)| (at.line, at.column) < (header.line, header.column));
        let definition = self.tokens[from..]
            .iter()
            .take_while(|(_, text)| !matches!(text.as_str(), "=" | ":=" | "=>"))
            .find(|(_, text)| text == name)
            .map_or(header, |(site, _)| *site);
        self.occurrences.push(Occurrence {
            site: definition,
            definition,
            ty: ty.clone(),
        });
        Some(definition)
    }
}

/// Inspect complete statements using sorted lexer tokens from the same source.
/// A parser can supply its usable prefix here and keep its own syntax error in
/// preference to this report. None means the token positions cannot be mapped.
pub fn inspect<'a>(
    nodes: &'a [Statement<'a>],
    options: Options<'a>,
    lines: &LineIndex<'_>,
    tokens: &[Token],
) -> Option<Inspection> {
    inspect_with_headers(nodes, options, lines, tokens, Default::default(), false)
}

pub(crate) fn inspect_with_headers<'a>(
    nodes: &'a [Statement<'a>],
    options: Options<'a>,
    lines: &LineIndex<'_>,
    tokens: &[Token],
    headers: std::collections::BTreeSet<String>,
    native: bool,
) -> Option<Inspection> {
    let mut checker = Checker::new(options);
    if native || !headers.is_empty() {
        checker.facts.mode = super::SequenceMode::Disabled;
    }
    checker.standard_headers = headers;
    let mut scope = Scope::new(true, options.compact_names);
    scope.trace = Some(Trace::new(lines, tokens)?);
    let error = run(&mut checker, &mut scope, nodes).err();
    Some(Inspection {
        error,
        occurrences: scope.trace?.occurrences,
        expressions: checker.expressions,
    })
}
