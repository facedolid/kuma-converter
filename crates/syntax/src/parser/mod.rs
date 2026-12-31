use crate::{lex, KumaError, Node, Token, Value};
use std::collections::{BTreeMap, BTreeSet};
mod arguments;
mod collections;
mod control;
mod declaration;
mod exceptions;
mod expression;
mod functions;
mod initializers;
mod interpolation;
mod layout;
mod names;
mod native_body;
mod native_calls;
mod native_control;
mod native_declaration;
mod native_island;
mod native_program;
mod native_special;
mod native_statement;
mod patterns;
mod preview;
pub use preview::{parse_editor_prefix, parse_receiver_probe, EditorPrefix, EditorSites};
mod primary;
mod statement;
mod stock;
mod stock_array;
mod stock_matrix;
pub use stock::MixedConfig;
mod types;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    #[default]
    Auto,
    Cpp,
    Mixed,
}

pub fn source_mode(source: &str, mode: Mode) -> Mode {
    if mode != Mode::Auto {
        return mode;
    }
    let first = source
        .strip_prefix('\u{feff}')
        .unwrap_or(source)
        .split(['\r', '\n'])
        .next()
        .unwrap_or_default();
    let Some(rest) = first.trim_matches([' ', '\t']).strip_prefix("//") else {
        return mode;
    };
    let Some(value) = rest.trim_start_matches([' ', '\t']).strip_prefix("kuma:") else {
        return mode;
    };
    match value.trim_matches([' ', '\t']) {
        "cpp" => Mode::Cpp,
        "mixed" => Mode::Mixed,
        _ => mode,
    }
}

#[derive(Default, Debug, Clone)]
pub struct ParseOptions {
    pub mode: Mode,
    pub cpp: bool,
    pub pure_v2: bool,
    pub standard_headers: BTreeSet<String>,
    pub extra_types: BTreeSet<String>,
    pub checked_marker_range_reference: bool,
    pub checked_marker_counted_iterator: bool,
    pub allow_unfinished_try: bool,
}
impl ParseOptions {
    pub fn v2() -> Self {
        Self {
            pure_v2: true,
            extra_types: ["Line2", "Segment2", "Circle", "Affine2", "Sphere", "Cuboid"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            ..Self::default()
        }
    }
}

pub fn parse(source: &str, options: ParseOptions) -> Result<Vec<Node>, KumaError> {
    Parser::new(source, options)?.program()
}

fn scalar(name: &str) -> bool {
    names::SCALARS.contains(&name)
}
fn direct_scalar(name: &str) -> bool {
    (scalar(name) && !matches!(name, "void" | "long")) || name == "long long"
}
pub(crate) fn is_bare_call(name: &str) -> bool {
    names::BARE.contains(&name)
}
// Normalize a complete, already delimited C++ storage type with exactly
// the same rules as a checked v2 declaration. No expression is reparsed.
pub(crate) fn storage_annotation(tokens: &[Token]) -> Option<String> {
    let mut input = tokens.to_vec();
    input.push(Token::new("EOF", "", 1, 1, 0));
    let mut parser = Parser::from_tokens("", ParseOptions::v2(), input, Default::default());
    let ty = parser.type_name().ok()?;
    (parser.current().kind == "EOF").then_some(ty)
}
pub(crate) fn is_std_type(name: &str) -> bool {
    types::std_type_header(name).is_some()
}
pub(crate) fn is_std_exception(name: &str) -> bool {
    names::EXCEPTIONS
        .iter()
        .any(|s| s.strip_prefix("std::") == Some(name))
}
pub(crate) fn std_header(name: &str) -> Option<&'static str> {
    crate::standard::function(name).map(|entry| entry.header)
}

#[derive(Default)]
struct Arguments<'a> {
    opening: Option<&'a str>,
    trace_names: bool,
    adaptor_push: bool,
    fill_index: Option<usize>,
    brace_elements: Option<&'a str>,
    spread_callee: Option<&'a str>,
}
type Args = (Vec<Node>, BTreeMap<String, Node>);
type Mark = (usize, usize, usize);

pub struct Parser {
    tokens: Vec<Token>,
    fragments: crate::cpp23::Fragments,
    position: usize,
    lines: Vec<String>,
    group_depth: usize,
    lambda_depth: usize,
    record_depth: usize,
    depth: usize,
    type_splits: Vec<(usize, Token)>,
    cpp: bool,
    chain_comparisons: bool,
    brace_argument_depth: Option<usize>,
    brace_argument_position: Option<usize>,
    native_layout: Option<Box<crate::native_bodies::NativeLayout>>,
    native_names: Option<Box<crate::native_bodies::NativeNames>>,
    native_depth: usize,
    native_switch_depth: usize,
    native_main_entry_depth: usize,
    preserve_print: bool,
    preserve_println: bool,
    native_in_main: bool,
    native_inputs: Vec<bool>,
    native_layout_headers: Vec<usize>,
    pure_v2: bool,
    pure_mode: bool,
    allow_call_spread: bool,
    allow_dict_spread: bool,
    allow_array_spread: bool,
    stock_dict_sites: BTreeSet<(usize, usize)>,
    native_fold: bool,
    stock_matrix: bool,
    has_ellipsis: bool,
    standard_headers: BTreeSet<String>,
    user_types: BTreeSet<String>,
    record_types: BTreeSet<String>,
    bare_functions: BTreeSet<String>,
    checked_marker_range_reference: bool,
    checked_marker_counted_iterator: bool,
    catch_function: Option<usize>,
    finally_function: Option<usize>,
    allow_unfinished_try: bool,
    pub(crate) indent_style: Option<&'static str>,
    pub(crate) indent_width: Option<usize>,
    pub(crate) space_indents: Vec<Token>,
    write_literal: Option<usize>,
    sites: Option<Box<EditorSites>>,
    receiver_probe: bool,
}
impl Parser {
    pub fn new(source: &str, options: ParseOptions) -> Result<Self, KumaError> {
        let tokens = lex(source, options.cpp)?;
        Ok(Self::from_tokens(
            source,
            options,
            tokens,
            Default::default(),
        ))
    }

    pub(crate) fn from_tokens(
        source: &str,
        options: ParseOptions,
        tokens: Vec<Token>,
        fragments: crate::cpp23::Fragments,
    ) -> Self {
        let mode = source_mode(source, options.mode);
        let pure_mode = !options.cpp && mode == Mode::Auto;
        let marker = !options.cpp && mode == Mode::Mixed && source.starts_with("// kuma: mixed\n");
        let record_types: BTreeSet<_> = tokens
            .windows(2)
            .filter(|w| w[0].text == "struct" && w[1].kind == "IDENT")
            .map(|w| w[1].text.clone())
            .collect();
        let mut user_types = record_types.clone();
        if !options.cpp {
            user_types.extend(names::USER_TYPES.iter().map(|&s| s.to_owned()));
        }
        user_types.extend(options.extra_types);
        Self {
            tokens,
            fragments,
            position: 0,
            lines: source
                .replace("\r\n", "\n")
                .replace('\r', "\n")
                .split('\n')
                .map(str::to_owned)
                .collect(),
            group_depth: 0,
            lambda_depth: 0,
            record_depth: 0,
            depth: 0,
            type_splits: vec![],
            cpp: options.cpp,
            chain_comparisons: !options.cpp,
            brace_argument_depth: None,
            brace_argument_position: None,
            native_layout: None,
            native_names: None,
            native_depth: 0,
            native_switch_depth: 0,
            native_main_entry_depth: 0,
            preserve_print: false,
            preserve_println: false,
            native_in_main: false,
            native_inputs: Vec::new(),
            native_layout_headers: Vec::new(),
            pure_v2: options.pure_v2,
            pure_mode,
            allow_call_spread: pure_mode,
            allow_dict_spread: pure_mode,
            allow_array_spread: pure_mode,
            stock_dict_sites: BTreeSet::new(),
            native_fold: false,
            stock_matrix: false,
            has_ellipsis: source.contains("..."),
            standard_headers: options.standard_headers,
            user_types,
            record_types,
            bare_functions: BTreeSet::new(),
            checked_marker_range_reference: marker && options.checked_marker_range_reference,
            checked_marker_counted_iterator: marker && options.checked_marker_counted_iterator,
            catch_function: None,
            finally_function: None,
            allow_unfinished_try: options.allow_unfinished_try,
            indent_style: None,
            indent_width: None,
            space_indents: vec![],
            write_literal: None,
            sites: None,
            receiver_probe: false,
        }
    }
    /// Prepare a legacy C++ parser. Call program() to read the complete file.
    /// For native expressions and declaration trials, use the same cursor. Include function-like macros supplied by the caller
    /// in addition to the definitions discovered in this source.
    /// This is independent of explicit v2 C++ regions, which remain opaque.
    pub fn new_mixed(source: &str, macros: BTreeSet<String>) -> Result<Self, KumaError> {
        Self::new_mixed_configured(source, macros, MixedConfig::default())
    }

    /// Legacy C++ syntax with a checked preprocessing configuration.
    /// The default configuration makes no assumptions about name lookup.
    pub fn new_mixed_configured(
        source: &str,
        macros: BTreeSet<String>,
        config: MixedConfig<'_>,
    ) -> Result<Self, KumaError> {
        let mut parser = Self::new(
            source,
            ParseOptions {
                cpp: true,
                ..Default::default()
            },
        )?;
        use crate::native_bodies::{NativeLayout, NativeNames, Preprocessing};
        let mut preprocessing = Preprocessing::new(&parser.tokens);
        preprocessing.macro_names.extend(macros);
        // Prevent a full rescan of the document on each output statement.
        parser.preserve_print = preprocessing.macro_names.contains("print");
        for token in parser.tokens.iter().filter(|t| t.kind == "CPP_DIRECTIVE") {
            parser.preserve_print |=
                crate::native_bodies::preserves_output_call(&token.text, "print");
            parser.preserve_println |=
                crate::native_bodies::preserves_output_call(&token.text, "println");
        }
        // Merge only authenticated ellipses before constructing token-indexed maps.
        if preprocessing.macro_names.is_empty() {
            parser.configure_spread(config, preprocessing.stock_ac_header_line)?;
        }
        let layout = NativeLayout::new(&parser.tokens, &preprocessing.macro_names);
        let names = NativeNames::collect(&parser.tokens, &layout, preprocessing);
        parser.bare_functions.clone_from(&names.bare_functions);
        parser.native_layout = Some(Box::new(layout));
        parser.native_names = Some(Box::new(names));
        Ok(parser)
    }

    pub fn native_names(&self) -> Option<&crate::native_bodies::NativeNames> {
        self.native_names.as_deref()
    }

    pub fn native_layout(&self) -> Option<&crate::native_bodies::NativeLayout> {
        self.native_layout.as_deref()
    }

    pub fn tokens(&self) -> &[Token] {
        &self.tokens
    }
    pub fn current(&self) -> &Token {
        self.peek(0)
    }
    fn peek(&self, offset: usize) -> &Token {
        self.at(self.position + offset)
    }
    fn at(&self, pos: usize) -> &Token {
        &self.tokens[pos.min(self.tokens.len() - 1)]
    }
    fn text(&self) -> &str {
        &self.current().text
    }
    fn next(&self, n: usize) -> &str {
        &self.peek(n).text
    }
    fn take(&mut self) -> Token {
        let t = self.current().clone();
        if t.kind != "EOF" {
            self.position += 1;
        }
        t
    }
    fn accept(&mut self, text: &str) -> bool {
        if self.text() != text {
            return false;
        }
        self.position += 1;
        true
    }
    fn err(&self, message: impl Into<String>) -> KumaError {
        KumaError::new(message, self.current().clone())
    }
    fn expect(&mut self, text: &str) -> Result<Token, KumaError> {
        if self.text() == text {
            Ok(self.take())
        } else {
            Err(self.err(format!("'{text}' が必要です")))
        }
    }
    fn require(&mut self, text: &str, message: &str) -> Result<Token, KumaError> {
        if self.text() == text {
            Ok(self.take())
        } else {
            Err(self.err(message))
        }
    }
    fn identifier(&mut self) -> Result<Token, KumaError> {
        if self.current().kind == "IDENT" {
            Ok(self.take())
        } else {
            Err(self.err("変数名が必要です"))
        }
    }
    fn skip_lines(&self, mut pos: usize) -> usize {
        while self.at(pos).kind == "NEWLINE" {
            pos += 1
        }
        pos
    }
    fn newlines(&mut self) {
        self.position = self.skip_lines(self.position)
    }
    fn soft_newlines(&mut self) {
        if self.group_depth > 0 {
            self.newlines()
        }
    }
    fn separators(&mut self) {
        while self.current().kind == "NEWLINE" || self.text() == ";" {
            self.position += 1
        }
    }
    fn mark(&self) -> Mark {
        (self.position, self.group_depth, self.type_splits.len())
    }
    fn restore(&mut self, (pos, depth, n): Mark) {
        self.restore_type_trial(pos, depth, n)
    }
    fn known_type(&self, name: &str) -> bool {
        names::TYPES.contains(&name)
            || self.user_types.contains(name)
            || self.pure_mode && self.pure_v2 && matches!(name, "unsigned" | "signed")
    }
    fn matching_paren(&self) -> Option<usize> {
        self.closing_paren(self.position)
    }
    fn closing_paren(&self, start: usize) -> Option<usize> {
        let mut depth = 0usize;
        for (i, t) in self.tokens.iter().enumerate().skip(start) {
            match t.text.as_str() {
                "(" => depth += 1,
                ")" => {
                    depth = depth.checked_sub(1)?;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        None
    }
    fn at_end(&self) -> bool {
        Self::ends_statement(self.current())
    }
    fn ends_statement(token: &Token) -> bool {
        matches!(token.kind.as_str(), "NEWLINE" | "EOF") || matches!(token.text.as_str(), ";" | "}")
    }
    fn nested<T: Send>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, KumaError> + Send,
    ) -> Result<T, KumaError> {
        // A test or editor worker may have only a 2 MiB stack. Keep the
        // common case on the caller and move deep recursive descent to one
        // larger, scoped stack. No input or parser state escapes this call.
        if self.depth >= 192 {
            return Err(self
                .err("構文の入れ子が深すぎます")
                .with_code("KUMA_SYNTAX_LIMIT"));
        }
        self.depth += 1;
        let result = if self.depth == 16 {
            std::thread::scope(|scope| {
                let child = std::thread::Builder::new()
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(scope, || parse(self))
                    .map_err(|_| KumaError {
                        code: "KUMA_SYNTAX_LIMIT",
                        message: "構文解析用のスタックを確保できません".into(),
                        token: None,
                        hint: None,
                    })?;
                match child.join() {
                    Ok(v) => v,
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            })
        } else {
            parse(self)
        };
        self.depth -= 1;
        result
    }
}
