//! The CLI knows the selected compiler, search paths and editor settings.
//! Syntax only consumes the checked facts, and rechecks the source itself.
use super::*;
type Sites = BTreeSet<(usize, usize)>;

/// Preprocessing facts for this specific source and filename. Unknown compiler
/// or quoted-header lookup must leave the corresponding boolean false. No
/// compiler, filesystem or process environment is consulted by the parser.
#[derive(Clone, Copy, Debug, Default)]
pub struct MixedConfig<'a> {
    /// Stock compiler path, environment and compile database resolution.
    pub stock_compiler: bool,
    /// Each quoted include is the package header (no local shadowing).
    pub stock_quoted_headers: bool,
    /// Flags from the driver and the effective compilation database.
    pub compiler_flags: &'a [&'a str],
    pub editor_flags: &'a [&'a str],
    /// An explicit compilation database was supplied, even if flags are empty.
    pub compile_commands: bool,
    /// The driver or preprocessor was overridden, precluding native fold proof.
    pub fold_overrides: bool,
}

fn stock_flags(flags: &[&str]) -> bool {
    const PREFIXES: &[&str] = &[
        "@",
        "-include",
        "--include",
        "-imacros",
        "-D",
        "-U",
        "-Xclang",
        "-I",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-iprefix",
        "-iwithprefix",
        "-isysroot",
        "--sysroot",
        "-nostdinc",
        "-Wp,",
        "--config",
        "--compile-commands-dir",
        "-Xpreprocessor",
        "-B",
        "-specs",
        "--specs",
    ];
    flags
        .iter()
        .all(|flag| *flag == "-DAC_NO_ACL" || !PREFIXES.iter().any(|p| flag.starts_with(p)))
}

impl MixedConfig<'_> {
    pub(super) fn stock_collection(self) -> bool {
        self.stock_compiler
            && self.stock_quoted_headers
            && stock_flags(self.compiler_flags)
            && stock_flags(self.editor_flags)
    }
}

pub(super) fn stock_cpp_identifier(name: &str) -> bool {
    const RESERVED: &str = "alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t
        char32_t class compl concept const const_cast consteval constexpr constinit continue co_await
        co_return co_yield decltype default delete do double dynamic_cast else enum explicit export
        extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq
        nullptr operator or or_eq private protected public register reinterpret_cast requires return
        short signed sizeof static static_assert static_cast struct switch template this thread_local
        throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t
        while xor xor_eq std kuma_rt input";
    !name.contains("__")
        && !name.starts_with("kuma_gen_")
        && !name
            .strip_prefix('_')
            .is_some_and(|s| s.starts_with(|c: char| c.is_ascii_uppercase()))
        && !RESERVED.split_ascii_whitespace().any(|word| word == name)
}

fn include_name(directive: &str) -> Option<&str> {
    let operand = directive
        .strip_prefix('#')?
        .trim_start_matches([' ', '\t'])
        .strip_prefix("include")?;
    operand
        .starts_with([' ', '\t'])
        .then(|| operand.trim_matches([' ', '\t']))
}

impl Parser {
    /// Parse the source passed to the mixed transpiler after native dispatch.
    /// This also enforces the generated identifier namespace, unlike the
    /// general editor/parser constructor. Semantic checks remain downstream.
    pub fn mixed_program(source: &str, config: MixedConfig<'_>) -> Result<Vec<Node>, KumaError> {
        let mut parser = Self::new_mixed_configured(source, BTreeSet::new(), config)?;
        if let Some(token) = parser
            .tokens
            .iter()
            .find(|t| t.kind == "IDENT" && t.text.starts_with("kuma_gen_"))
        {
            return Err(
                KumaError::new("kuma_gen_ は生成コード用の予約名です", token.clone())
                    .with_code("KUMA_CPP"),
            );
        }
        if config.stock_collection()
            && !config.compiler_flags.contains(&"-DAC_NO_ACL")
            && !config.editor_flags.contains(&"-DAC_NO_ACL")
            && source.contains("dynamic_modint")
        {
            parser.stock_matrix = parser.stock_dynamic_matrix_syntax(&parser.lines.join("\n"));
        }
        parser.program()
    }

    pub(super) fn configure_spread(
        &mut self,
        config: MixedConfig<'_>,
        header: Option<usize>,
    ) -> Result<(), KumaError> {
        if !self.has_ellipsis || !config.stock_compiler || !stock_flags(config.compiler_flags) {
            return Ok(());
        }
        let source = self.lines.join("\n");
        if source
            .split('\n')
            .any(|s| s.trim_start_matches([' ', '\t']).starts_with("%:"))
            || !crate::cpp_line_splices(&source).is_empty()
        {
            return Ok(());
        }
        let directives = self
            .tokens
            .iter()
            .filter(|t| t.kind == "CPP_DIRECTIVE")
            .map(|t| include_name(&t.text));
        self.native_fold = !config.compile_commands
            && !config.fold_overrides
            && config.editor_flags.is_empty()
            && directives.clone().all(|name| name == Some("<cstdio>"));
        let Some(line) = header else { return Ok(()) };
        if !config.stock_collection()
            || source_mode(&source, Mode::Auto) == Mode::Cpp
            || source.chars().count() > 12000
            || !directives.into_iter().all(|name| {
                matches!(
                    name,
                    Some("<bits/stdc++.h>" | "\"ac.hpp\"" | "\"ac_io.hpp\"")
                )
            })
        {
            return Ok(());
        }
        self.allow_call_spread = true;
        if source.contains('[') {
            let sites = super::stock_array::stock_array_sites(&source, &self.tokens)?;
            self.allow_array_spread = self.merge_spread_tokens(&sites);
        }
        if source.contains('{') {
            let (openings, dots) = self.dictionary_sites(line);
            if self.merge_spread_tokens(&dots) {
                self.stock_dict_sites = openings;
                self.allow_dict_spread = true;
            }
        }
        Ok(())
    }

    // Authenticate each declaration with the pure grammar first. Do not
    // reinterpret a native initializer list, variadic macro or lambda body.
    fn dictionary_sites(&self, header: usize) -> (Sites, Sites) {
        let mut openings = Sites::new();
        let mut dots = Sites::new();
        if self.tokens.iter().any(|t| {
            t.kind == "IDENT"
                && matches!(
                    t.text.as_str(),
                    "source_location"
                        | "__LINE__"
                        | "__FILE__"
                        | "__FILE_NAME__"
                        | "__BASE_FILE__"
                        | "__COUNTER__"
                        | "__builtin_LINE"
                        | "__builtin_COLUMN"
                        | "__builtin_FUNCTION"
                        | "__builtin_FILE"
                )
        }) {
            return (openings, dots);
        }
        for (i, items) in self.tokens.windows(3).enumerate() {
            let (name, op, open) = (&items[0], &items[1], &items[2]);
            if open.text != "{"
                || op.text != ":="
                || name.kind != "IDENT"
                || open.line <= header
                || !stock_cpp_identifier(&name.text)
            {
                continue;
            }
            let Some(close) = matching_brace(&self.tokens[i + 2..]) else {
                continue;
            };
            let source = self.cpp_range(open, close);
            let Ok(mut proof) = Parser::new(&source, Default::default()) else {
                continue;
            };
            let Ok(literal) = proof.expression(0) else {
                continue;
            };
            if literal.kind != "dict_spread" || proof.current().kind != "EOF" {
                continue;
            }
            for part in literal
                .children
                .iter()
                .filter(|child| child.kind == "spread_element")
            {
                let token = &part.token;
                let offset = if token.line == 1 { open.column - 1 } else { 0 };
                dots.insert((open.line + token.line - 1, token.column + offset));
                openings.insert((open.line, open.column));
            }
        }
        (openings, dots)
    }

    fn merge_spread_tokens(&mut self, sites: &Sites) -> bool {
        if sites.is_empty() {
            return false;
        }
        let mut merged = Vec::with_capacity(self.tokens.len());
        let mut tokens = self.tokens.iter();
        let mut found = 0;
        while let Some(token) = tokens.next() {
            if !sites.contains(&(token.line, token.column)) {
                merged.push(token.clone());
                continue;
            }
            if token.text == ".." {
                if !tokens
                    .next()
                    .is_some_and(|next| next.text == "." && Self::joined(token, next))
                {
                    return false;
                }
            } else if token.text != "..." {
                return false;
            }
            merged.push(Token::new(
                "...",
                "...",
                token.line,
                token.column,
                token.indent,
            ));
            found += 1;
        }
        if found != sites.len() {
            return false;
        }
        self.tokens = merged;
        true
    }

    // Native return folds are only exempt from the '..' syntax check for
    // a complete, single-template definition with exactly one declared pack.
    pub(super) fn native_return_fold(&self, first: usize, opening: usize, closing: usize) -> bool {
        if !self.native_fold || self.at(first).text != "template" {
            return false;
        }
        let head: Vec<_> = self.tokens[first..opening]
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .take(14)
            .collect();
        if head.len() != 13
            || [0, 1, 3, 5, 6, 8, 10, 12].map(|i| head[i].text.as_str())
                != ["template", "<", "...", ">", "int", "(", "...", ")"]
            || !matches!(head[2].text.as_str(), "class" | "typename")
            || ![4, 7, 11]
                .iter()
                .all(|&i| head[i].kind == "IDENT" && stock_cpp_identifier(&head[i].text))
            || head[4].text == head[7].text
            || head[4].text == head[11].text
            || head[7].text == head[11].text
            || head[9].text != head[4].text
        {
            return false;
        }
        let body: Vec<_> = self.tokens[opening + 1..closing]
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .take(11)
            .collect();
        if !matches!(body.len(), 8 | 10)
            || body[0].text != "return"
            || body[1].text != "("
            || body[body.len() - 2].text != ")"
            || body[body.len() - 1].text != ";"
        {
            return false;
        }
        let expression = &body[2..body.len() - 2];
        let Some(pos) = expression.iter().position(|t| t.text == "..") else {
            return false;
        };
        if !expression
            .get(pos + 1)
            .is_some_and(|next| next.text == "." && Self::joined(expression[pos], next))
        {
            return false;
        }
        let variable = &head[11].text;
        let op = |t: &Token| matches!(t.text.as_str(), "+" | "-");
        let number = |t: &Token| t.kind == "NUMBER" && t.text.bytes().all(|c| c.is_ascii_digit());
        match (&expression[..pos], &expression[pos + 2..]) {
            ([], [right, b]) => op(right) && &b.text == variable,
            ([a, left], []) => op(left) && &a.text == variable,
            ([a, left], [right, b]) => {
                op(left)
                    && left.text == right.text
                    && ((&a.text == variable && number(b)) || (number(a) && &b.text == variable))
            }
            _ => false,
        }
    }
}

fn matching_brace(tokens: &[Token]) -> Option<&Token> {
    let mut stack = Vec::new();
    for token in tokens {
        match token.text.as_str() {
            "{" => stack.push("}"),
            "(" => stack.push(")"),
            "[" => stack.push("]"),
            "}" | ")" | "]" => {
                if stack.pop()? != token.text {
                    return None;
                }
                if stack.is_empty() {
                    return Some(token);
                }
            }
            _ => {}
        }
    }
    None
}
