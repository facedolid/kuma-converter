//! Source selection and syntax diagnostics at the Kuma v2 converter boundary.
//! Header loading, native compiler invocation and semantic checks are external.
use crate::mask::is_alnum;
use crate::native_bodies::has_native_main;
use crate::{
    code_mask, project, source_mode, uses_cpp_line_numbers, KumaError, Mode, Node, ParseOptions,
    Projection, Token,
};
use std::path::Path;

fn has_cpp_region(mask: &str) -> bool {
    let mut checked_to = 0;
    let mut cpp_type = false;
    for (at, _) in mask.match_indices("cpp") {
        if mask[..at].ends_with(|c| c == '_' || is_alnum(c)) {
            continue;
        }
        // A qualified name, tag or namespace named cpp is not an island.
        let before = mask[..at].trim_end_matches([' ', '\t']);
        let previous = before
            .rsplit(|c: char| c != '_' && !is_alnum(c))
            .next()
            .unwrap_or_default();
        let rest = &mask[at + 3..];
        if rest.starts_with(|c| c == '_' || is_alnum(c)) {
            continue;
        }
        if matches!(previous, "struct" | "class" | "enum" | "union")
            || previous == "using" && rest.trim_start().starts_with('=')
        {
            cpp_type = true;
            continue;
        }
        // A declared type or a list-initialized variable named cpp is not
        // a language switch. An explicit @ binding still selects Kuma.
        let named_object = rest.trim_start().starts_with('{')
            && (before.ends_with('>')
                || !previous.is_empty()
                    && !matches!(
                        previous,
                        "return" | "co_return" | "co_yield" | "throw" | "case"
                    ));
        if before.ends_with("::") || previous == "namespace" || cpp_type || named_object {
            continue;
        }
        let stripped = rest.trim_start_matches([' ', '\t']);
        if stripped.starts_with('{')
            || rest.len() != stripped.len()
                && stripped
                    .strip_prefix("global")
                    .is_some_and(|s| s.trim_start_matches([' ', '\t']).starts_with('{'))
        {
            return true;
        }
        // All later cpp< prefixes on this logical segment share the
        // same closing candidates. Still test simple and global markers.
        if at < checked_to {
            continue;
        }
        if let Some(after) = stripped.strip_prefix('<') {
            let end = after.find([';', '\n']).unwrap_or(after.len());
            checked_to = mask.len() - after.len() + end;
            for (i, _) in after[..end].match_indices('>') {
                if i > 0
                    && after[i + 1..]
                        .trim_start_matches([' ', '\t'])
                        .starts_with('{')
                {
                    return true;
                }
            }
        }
    }
    false
}
// Inspect only the declarator immediately preceding a file-scope opening
// brace. A prototype, a member called main, and a call in a function body
// are not evidence that the file provides the program entry point.
fn main_header(
    decl: &str,
    aliases: &std::collections::BTreeSet<String>,
    entries: &std::collections::BTreeSet<&str>,
) -> bool {
    if entries.is_empty() && !decl.contains("main") {
        return false;
    }
    let Ok(tokens) = crate::lex_native(decl) else {
        return false;
    };
    let words: Vec<_> = tokens
        .iter()
        .filter(|t| !matches!(t.kind.as_str(), "NEWLINE" | "EOF"))
        .map(|t| t.text.as_str())
        .collect();
    let Some(index) = words
        .iter()
        .position(|&word| word == "main" || entries.contains(word))
    else {
        return false;
    };
    let mut ty = index;
    while ty > 0 && words[ty - 1] == "(" {
        ty -= 1;
    }
    // decltype(expr) can denote int. Its type belongs to the compiler.
    let decltype = ty > 2
        && words[ty - 1] == ")"
        && words[..ty]
            .windows(2)
            .any(|pair| pair == ["decltype", "("] || pair == ["__typeof__", "("]);
    let qualified = (ty >= 3 && words[ty - 2] == "::")
        || (ty >= 2 && matches!(words[ty - 1], ">" | ">>") && words[..ty].contains(&"<"));
    if ty == 0
        || !(decltype
            || qualified
            || matches!(words[ty - 1], "int" | "signed" | "auto" | "int32_t")
            || aliases.contains(words[ty - 1]))
    {
        return false;
    }
    let mut arg = index + 1;
    for _ in ty..index {
        if words.get(arg) != Some(&")") {
            return false;
        }
        arg += 1;
    }
    if words.get(arg) != Some(&"(") {
        return false;
    }
    let mut depth = 0;
    for (i, &word) in words.iter().enumerate().skip(arg) {
        match word {
            "(" => depth += 1,
            ")" => {
                depth -= 1;
                if depth == 0 {
                    return matches!(
                        words.get(i + 1).copied(),
                        None | Some("noexcept" | "throw" | "try" | "->" | "[" | "__attribute__")
                    );
                }
            }
            _ => {}
        }
    }
    false
}

// Do not preprocess the source. Ignore directive lines in the probe so
// braces and a main-like token in a macro do not select a native program.
// The compiler still receives every original byte, including directives.
fn native_declarations(mask: &str) -> bool {
    let mut decl = String::new();
    let mut aliases = std::collections::BTreeSet::new();
    let mut depth = 0usize;
    let mut entries = std::collections::BTreeSet::new();
    let mut conditions = 0usize;
    let mut group_braces = 0usize;
    let mut group = 0usize;
    for line in mask.split_inclusive(['\n', '\r']) {
        // Recognize only an unconditional, single-token alias used at a
        // real function definition. A macro body never counts as a definition.
        if let Some(directive) = line.trim_start().strip_prefix('#') {
            let mut fields = directive.split_whitespace();
            match fields.next() {
                Some("if" | "ifdef" | "ifndef") => conditions += 1,
                Some("endif") => conditions = conditions.saturating_sub(1),
                Some(key @ ("define" | "undef")) => {
                    if let Some(name) = fields.next() {
                        let ident = name.split('(').next().unwrap_or(name);
                        entries.remove(ident);
                        aliases.remove(ident);
                        if key == "define" && conditions == 0 && !name.contains('(') {
                            match (fields.next(), fields.next()) {
                                (Some("main"), None) => {
                                    entries.insert(name);
                                }
                                (Some("int" | "signed"), None) => {
                                    aliases.insert(name.to_owned());
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
            decl.push('\n');
            continue;
        }
        let mut chars = line.chars().peekable();
        while let Some(c) = chars.next() {
            // Digraph braces are punctuation too. Braces inside a decltype,
            // attribute or noexcept operand do not begin a function definition.
            let c = match (c, chars.peek()) {
                ('<', Some('%')) => {
                    chars.next();
                    '{'
                }
                ('%', Some('>')) => {
                    chars.next();
                    '}'
                }
                _ => c,
            };
            if depth == 0 {
                match c {
                    '(' | '[' => group += 1,
                    ')' | ']' => group = group.saturating_sub(1),
                    '{' if group > 0 => group_braces += 1,
                    '}' if group > 0 => group_braces = group_braces.saturating_sub(1),
                    // An incomplete header in an editor must not hide
                    // the following declaration. Preserve lambda bodies.
                    ';' if group_braces == 0 => group = 0,
                    _ => {}
                }
                if group > 0 {
                    decl.push(c);
                    continue;
                }
            }
            match c {
                '{' => {
                    if depth == 0 && main_header(&decl, &aliases, &entries) {
                        return true;
                    }
                    // code_mask removed the string in extern "C" { ... }.
                    if depth > 0 || decl.trim() != "extern" {
                        depth += 1;
                    }
                    decl.clear();
                }
                '}' => {
                    depth = depth.saturating_sub(1);
                    decl.clear();
                }
                _ if depth != 0 => {}
                ';' => {
                    // Module interface units do not have a main. Plain
                    // 'import' alone may precede an implicit main.
                    let s = decl.trim();
                    let mut words = s.split_whitespace().peekable();
                    if words.peek() == Some(&"export") {
                        words.next();
                    }
                    if words.next() == Some("module")
                        && words.next().is_some_and(|name| {
                            name.starts_with(|c: char| c.is_alphabetic() || c == '_')
                        })
                    {
                        return true;
                    }
                    if let Some((before, after)) = s.split_once('=') {
                        let mut names = before.split_whitespace();
                        // The compiler checks the alias's actual type. In
                        // particular, an alias chain need not spell int here.
                        if names.next() == Some("using")
                            && names.clone().count() == 1
                            && !after.trim().is_empty()
                        {
                            aliases.insert(names.next().unwrap().to_owned());
                        }
                    } else if let Some((ty, name)) = s.rsplit_once(char::is_whitespace) {
                        if ty.split_whitespace().next() == Some("typedef") {
                            aliases.insert(name.to_owned());
                        }
                    }
                    decl.clear();
                }
                _ => decl.push(c),
            }
        }
    }
    false
}

// This is a classification probe only. Never pass the mask to the compiler.
fn without_directives(mask: String) -> String {
    if !mask.contains('#') {
        return mask;
    }
    let mut continued = false;
    let mut result = String::with_capacity(mask.len());
    for line in mask.lines() {
        if continued || line.trim_start().starts_with('#') {
            continued = line.trim_end().ends_with('\\');
        } else {
            result.push_str(line);
        }
        result.push('\n');
    }
    result
}

/// Same header in the source-selection probe and in the Kuma parser.
/// A single-line body or a signature with arguments belongs to C++.
pub(crate) fn mixed_main_open(tokens: &[Token], i: usize) -> Option<usize> {
    let word = |i: usize| tokens.get(i).map(|t| t.text.as_str()).unwrap_or("");
    if tokens.get(i)?.column != 1 || word(i) != "int" || word(i + 1) != "main" || word(i + 2) != "("
    {
        return None;
    }
    let close = i + 3 + usize::from(word(i + 3) == "void");
    if word(close) != ")" {
        return None;
    }
    let mut open = close + 1;
    while word(open) == "\n" {
        open += 1;
    }
    (word(open) == "{" && word(open + 1) == "\n").then_some(open)
}

/// Recognize a few unambiguous Kuma statements in an otherwise C++-shaped
/// entry point. In particular, `print(x);` might call an ordinary C++ function.
/// Do not decide based on the success or failure of a C++ compilation.
fn has_kuma_main_body(source: &str) -> bool {
    if !source.contains('\n') {
        return false;
    }
    let Ok(tokens) = crate::lex_native(source) else {
        return false;
    };
    // A macro may supply a missing delimiter, a body or an entire statement.
    // Only an unambiguous Kuma range can override a simple define prefix.
    // Never inspect a disabled preprocessor branch as an active statement.
    let mut macros = false;
    for t in &tokens {
        if t.kind == "CPP_DIRECTIVE" && crate::cpp_include_operand(&t.text).is_none() {
            if !crate::cpp23::preprocessor::simple_define(&t.text) {
                return false;
            }
            macros = true;
        }
    }
    let Some(open) = tokens
        .iter()
        .enumerate()
        .find_map(|(i, _)| mixed_main_open(&tokens, i))
    else {
        return false;
    };
    let mut braces = 1usize;
    let mut group = 0usize;
    let mut lines = tokens[open + 1..]
        .split(|t| matches!(t.kind.as_str(), "NEWLINE" | "EOF"))
        .filter(|l| !l.is_empty())
        .peekable();
    while let Some(line) = lines.next() {
        let head = line[0].text.as_str();
        let second = line.get(1).map_or("", |t| t.text.as_str());
        let next = lines.peek().map_or("", |l| l[0].text.as_str());
        if group == 0
            && macros
            && matches!(line, [f, name, sep, ..] if f.text == "for" && name.kind == "IDENT" && sep.text == "in")
            && line.iter().any(|t| t.text == "..")
        {
            return true;
        }
        if group == 0 && !macros {
            // A C++ control header needs parentheses except for constexpr
            // and consteval. A multiline parenthesized header is still C++.
            if head == "for" && second != "(" && line.iter().any(|t| t.text == "in")
                || matches!(head, "if" | "while")
                    && !matches!(second, "" | "(" | "constexpr" | "consteval" | "!" | "not")
                    && !line
                        .iter()
                        .any(|t| matches!(t.text.as_str(), ";" | "{" | "}"))
            {
                return true;
            }
            let tail = line.last().unwrap().text.as_str();
            if matches!(next, "}" | "return")
                && !matches!(tail, ";" | "{" | "}")
                && (matches!(head, "print" | "println" | "pr" | "write" | "YN")
                    || matches!(line, [root,sep,name,op,..] if root.text=="std" && sep.text=="::"
                      && matches!(name.text.as_str(),"cout"|"cin"|"cerr"|"clog") && matches!(op.text.as_str(),"<<"|">>")))
            {
                return true;
            }
        }
        for token in line {
            match token.text.as_str() {
                "{" => braces += 1,
                "}" => {
                    braces = braces.saturating_sub(1);
                    if braces == 0 {
                        return false;
                    }
                }
                "(" | "[" => group += 1,
                ")" | "]" => group = group.saturating_sub(1),
                _ => {}
            }
        }
    }
    false
}

/// A native translation unit has a positive syntax signal, never just a
/// failed Kuma parse. An explicit Kuma binding or island wins in auto mode.
pub fn native_unit(source: &str, filename: &str) -> bool {
    if kuma_core::cpp_source(Path::new(filename)) {
        return true;
    }
    match source_mode(source, Mode::Auto) {
        Mode::Cpp => return true,
        Mode::Mixed => return false,
        Mode::Auto => {}
    }
    let logical;
    // Phase 2 in C++23 allows spaces or tabs after the backslash.
    // Inspect only the logical spelling. The caller retains the original.
    let source = if source.contains('\\') {
        logical = crate::logical_cpp_directive(source);
        logical.as_str()
    } else {
        source
    };
    if !source.contains("main") && !source.contains("module") {
        return false;
    }
    let mask = code_mask(
        source.trim_start_matches('\u{feff}'),
        crate::MaskOptions {
            spliced_comments: true,
            ..Default::default()
        },
    )
    .text;
    if !native_declarations(&mask) {
        return false;
    }
    let mask = without_directives(mask);
    !mask.contains(":=")
        && !(mask.contains('@') && mask.contains("cpp"))
        && !has_cpp_region(&mask)
        && !has_kuma_main_body(source)
}

fn std_qualifier(tokens: &[Token], mut index: usize) -> bool {
    let before = |i: usize| i.checked_sub(1).map_or("", |n| tokens[n].text.as_str());
    let next = tokens[index + 1].text.as_str();
    let after = tokens.get(index + 2).map(|t| t.text.as_str());
    if before(index) == "ranges" && before(index - 1) == "::" && before(index - 2) == "std" {
        return tokens[index + 1].kind == "IDENT";
    }
    if before(index) == "atcoder" {
        return tokens[index + 1].kind == "IDENT";
    }
    if matches!(next, "mod" | "set_mod") {
        // The checked static member may follow an explicit decimal ID.
        // Template validation and the const/dynamic distinction belong to
        // the parser, not this pre-parse native syntax check.
        let mut end = index;
        if before(end) == ">" && end >= 3 && tokens[end - 2].kind == "NUMBER" {
            end -= 2;
            if before(end) == "-" {
                end -= 1;
            }
            if before(end) != "<" {
                return false;
            }
            end -= 1;
        }
        if end >= 3
            && before(end - 1) == "::"
            && before(end - 2) == "atcoder"
            && crate::acl::type_header(before(end)) == Some("modint")
        {
            return true;
        }
    }
    if matches!(next, "std" | "atcoder") && after == Some("::") {
        return true;
    }
    if before(index) == "std" {
        if crate::parser::std_header(next).is_some()
            || crate::parser::is_std_type(next)
            || next == "ranges" && after == Some("::")
            || tokens[index + 1].kind == "IDENT" && matches!(after, Some("(" | "<"))
        {
            return true;
        }
        index -= 1;
        if before(index) == "::" {
            index -= 1
        }
    } else if next != "std" {
        return false;
    }
    if before(index) == "const" {
        index -= 1
    }
    if before(index) == "(" {
        index -= 1
    }
    matches!(before(index), "catch" | "throw")
}
fn native_keyword(text: &str) -> bool {
    matches!(
        text,
        "template"
            | "namespace"
            | "class"
            | "using"
            | "typedef"
            | "enum"
            | "concept"
            | "extern"
            | "union"
    )
}

fn cpp_tokens(tokens: &[Token], mixed: bool, pure_v2: bool) -> bool {
    let mut square = 0isize;
    for (i, token) in tokens.iter().enumerate() {
        let text = token.text.as_str();
        if matches!(token.kind.as_str(), "CPP_DIRECTIVE" | "CPP_LITERAL")
            || native_keyword(text)
            || !pure_v2 && matches!(text, "try" | "catch" | "throw")
        {
            return true;
        }
        match text {
            "[" => square += 1,
            "]" => square -= 1,
            "::" if square == 0 && (!pure_v2 || !std_qualifier(tokens, i)) => return true,
            _ => {}
        }
    }
    tokens.iter().any(|t| t.text == "main")
        && (has_native_main(tokens)
            || mixed
                && tokens
                    .windows(2)
                    .any(|w| w[0].text == "main" && w[0].indent == 0 && w[1].text == ":"))
}

pub fn uses_cpp(source: &str, strict_lex: bool, pure_v2: bool) -> Result<bool, KumaError> {
    match crate::lexer::lex_ranges(source, true, true) {
        Ok((tokens, ranges)) => Ok(cpp_tokens(
            &tokens,
            source_mode(source, Mode::Auto) == Mode::Mixed,
            pure_v2,
        ) || pure_v2
            && !matches!(crate::cpp23::collect(source, &tokens, ranges), Ok(None))),
        Err(e) if strict_lex => Err(e),
        Err(_) => Ok(true),
    }
}

fn boundary_error(tokens: &[Token]) -> KumaError {
    let index = tokens.iter().enumerate().position(|(i, t)| {
        native_keyword(&t.text)
            || t.text == "__LINE__"
            || t.text == "::" && !std_qualifier(tokens, i)
            || t.text == "int" && tokens[i + 1].text == "main"
    });
    let main = index.is_some_and(|i| {
        tokens[i].text == "int"
            && tokens.get(i + 1..i + 5).is_some_and(|s| {
                s.iter()
                    .map(|t| t.text.as_str())
                    .eq(["main", "(", ")", "{"])
            })
            && tokens[i + 5..].iter().any(|t| t.text == ":=")
    });
    let hint = crate::cpp23::boundary_hint(main);
    KumaError {
        message: "C++の宣言や式は範囲を明示してください".into(),
        token: index.map(|i| tokens[i].clone()),
        code: "KUMA_V2_CPP",
        hint: Some(hint.into()),
    }
}

/// A native input remains byte-identical in the caller. For a checked unit,
/// keep the unmodified source alongside the projection for diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceUnit {
    Native,
    Kuma { view: Projection, nodes: Vec<Node> },
}

pub fn parse_v2(source: &str, filename: &str) -> Result<SourceUnit, KumaError> {
    if native_unit(source, filename) {
        return Ok(SourceUnit::Native);
    }
    let view = project(source, false)?;
    let nodes = parse_projected(&view)?;
    Ok(SourceUnit::Kuma { view, nodes })
}

/// Parse an already projected v2 source. The converter can validate and
/// freeze quoted includes between project() and this step, before syntax
/// diagnostics. Only explicit standard headers affect the pure grammar.
pub fn parse_projected(view: &Projection) -> Result<Vec<Node>, KumaError> {
    projected_parser(view, true)?.program()
}

/// Keep the compiler, editor prefix parser and Mobile on one token stream.
/// Only desktop accepts the C++ statements that require the host compiler.
pub(crate) fn projected_parser(
    view: &Projection,
    desktop: bool,
) -> Result<crate::Parser, KumaError> {
    let mode = source_mode(&view.kuma, Mode::Auto);
    let (tokens, ranges) = crate::lexer::lex_ranges(&view.kuma, true, desktop)?;
    if mode != Mode::Auto || uses_cpp_line_numbers(&view.kuma) {
        return Err(boundary_error(&tokens));
    }
    let options = ParseOptions {
        standard_headers: view.visible_headers(),
        ..ParseOptions::v2()
    };
    if let Some((filtered, fragments)) = crate::cpp23::collect(&view.kuma, &tokens, ranges)? {
        if !desktop {
            if let Some(t) = filtered.iter().find(|t| t.kind == "KUMA_MAIN") {
                return Err(crate::mobile::error(
                    t.line,
                    t.column,
                    "Mobile では main の定義を外してください",
                ));
            }
            if let Some((&(line, column), _)) = fragments.first_key_value() {
                return Err(crate::mobile::error(
                    line,
                    column,
                    "省略記法は使えません。cpp { ... } で範囲を指定してください",
                ));
            }
        }
        if cpp_tokens(&filtered, false, true) {
            return Err(boundary_error(&filtered));
        }
        return Ok(crate::Parser::from_tokens(
            &view.kuma, options, filtered, fragments,
        ));
    }
    if cpp_tokens(&tokens, false, true) {
        return Err(boundary_error(&tokens));
    }
    crate::Parser::new(&view.kuma, options)
}
