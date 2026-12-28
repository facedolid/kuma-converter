//! Editor-only parsing. The compiler never consumes a partial statement list.
use super::*;
use crate::Projection;

/// Spellings discarded during compiler parsing, in projected one-based scalar
/// coordinates. Use the projection's line index for conversion to UTF-16.
/// Sites from a failed trial can survive. Resolve a field or keyword only via
/// its completed node, never by listing the collected names as declarations.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EditorSites {
    /// Type identifier position -> original token and canonical spelling.
    pub types: BTreeMap<(usize, usize), (Token, String)>,
    /// Field node token position -> each name in that declaration group.
    pub fields: BTreeMap<(usize, usize), BTreeMap<String, Token>>,
    /// Keyword operand token position -> spelling of the parameter name.
    pub keywords: BTreeMap<(usize, usize), Token>,
}

impl EditorSites {
    pub fn keyword(&self, name: &str, operand: &Node) -> Option<&Token> {
        let token = &operand.token;
        self.keywords
            .get(&(token.line, token.column))
            .filter(|t| t.text == name)
    }

    pub fn field(&self, group: &Node, name: &str) -> Option<&Token> {
        let token = &group.token;
        self.fields.get(&(token.line, token.column))?.get(name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditorPrefix {
    pub nodes: Vec<Node>,
    pub sites: EditorSites,
    pub error: Option<KumaError>,
}

/// Parse an already projected v2 document for hover and navigation. Lexing
/// and the pure-source check must succeed before any prefix can be kept.
/// An incomplete top-level statement is never appended, even if parts of
/// its body parsed. The compiler's layout hint does not apply to this path.
pub fn parse_editor_prefix(view: &Projection) -> Result<EditorPrefix, KumaError> {
    let source = &view.kuma;
    if source_mode(source, Mode::Auto) != Mode::Auto
        || crate::uses_cpp(source, true, true)?
        || crate::uses_cpp_line_numbers(source)
    {
        return Err(KumaError {
            code: "KUMA_V2_PURE",
            token: None,
            message:
                "純Kumaを指定してください。混在指定、C++、前処理指令、行番号マクロは使えません"
                    .into(),
            hint: None,
        });
    }
    let mut parser = Parser::new(
        source,
        ParseOptions {
            standard_headers: view.standard_headers(),
            ..ParseOptions::v2()
        },
    )?;
    parser.sites = Some(Box::default());
    let mut nodes = vec![];
    let error = loop {
        parser.separators();
        let first = parser.current();
        if first.kind == "EOF" {
            break None;
        }
        if first.text == "}" {
            break Some(parser.err("対応する { がない } です"));
        }
        if first.indent != 0 {
            break Some(
                parser
                    .err("トップレベルに予期しない字下げがあります")
                    .with_code("KUMA_LAYOUT"),
            );
        }
        match parser.statement(true, &[]) {
            Ok(node) => nodes.push(node),
            Err(error) => break Some(error),
        }
    };
    Ok(EditorPrefix {
        nodes,
        error,
        sites: *parser.sites.unwrap(),
    })
}

/// Parse a synthetic member completion probe with the reserved cursor in
/// place of the member name. Diagnostics can refer to the synthetic suffix.
/// The caller decides which cursor to insert and whether to retry an edit.
pub fn parse_receiver_probe(
    draft: &str,
    standard_headers: BTreeSet<String>,
) -> Result<Vec<Node>, KumaError> {
    let source = crate::close_completion_probe(draft, false)?;
    let mut parser = Parser::new(
        &source,
        ParseOptions {
            standard_headers,
            pure_v2: true,
            allow_unfinished_try: true,
            ..Default::default()
        },
    )?;
    parser.receiver_probe = true;
    parser.program()
}

impl Parser {
    pub(super) fn missing_probe_body(&self, header: &Token) -> bool {
        self.receiver_probe
            && matches!(header.text.as_str(), "if" | "while" | "for")
            && self.at(self.skip_lines(self.position)).kind == "EOF"
            && self.tokens[..self.position]
                .iter()
                .rev()
                .take_while(|t| *t != header)
                .any(|t| t.kind == "IDENT" && t.text == "kuma_gen_editor_cursor")
    }
}
