//! Prove the literal-only array spread form allowed by the stock C++ header.
//! The caller verifies the compilation environment and merges the proven dots.

use super::stock::stock_cpp_identifier;
use super::*;

type Sites = BTreeSet<(usize, usize)>;

#[derive(Debug, PartialEq, Eq)]
enum Shape {
    Integer,
    String,
    Real,
    Character,
    Boolean,
    Vector(Box<Self>),
    Array(Box<Self>, usize),
}

impl Shape {
    /// Input is the normalized spelling from the pure grammar. Only nested
    /// vector/array types with one of the five supported leaf types qualify.
    fn parse(text: &str) -> Option<Self> {
        match text {
            "i64" | "ll" | "longlong" => Some(Self::Integer),
            "string" | "str" => Some(Self::String),
            "f64" | "double" => Some(Self::Real),
            "char" => Some(Self::Character),
            "bool" => Some(Self::Boolean),
            _ => {
                let (name, inner) = text.strip_suffix('>')?.split_once('<')?;
                match name {
                    "vec" | "vector" => Some(Self::Vector(Box::new(Self::parse(inner)?))),
                    "array" => {
                        let (element, length) = inner.rsplit_once(',')?;
                        let size = length.parse::<usize>().ok()?;
                        if size > i32::MAX as usize {
                            return None;
                        }
                        Some(Self::Array(Box::new(Self::parse(element)?), size))
                    }
                    _ => None,
                }
            }
        }
    }

    fn declared(binding: &Node, infer: impl FnOnce() -> Option<Self>) -> Option<Self> {
        match binding.extra.get("type") {
            None | Some(Value::Null) => infer(),
            Some(Value::Str(s)) if s.starts_with("vec<") || s.starts_with("array<") => {
                Self::parse(s)
            }
            _ => None,
        }
    }

    fn element(&self) -> Option<&Self> {
        match self {
            Self::Vector(ty) | Self::Array(ty, _) => Some(ty),
            _ => None,
        }
    }

    fn scalar(expr: &Node) -> Option<Self> {
        let negative = expr.kind == "unary" && expr.value.as_str() == Some("-");
        let leaf = if negative {
            expr.children.first()?
        } else {
            expr
        };
        if leaf.kind != "literal" {
            return None;
        }
        let raw = leaf.token.text.as_str();
        match leaf.extra.get("type")?.as_str()? {
            "i64"
                if raw == "0"
                    || (raw.len() <= 9
                        && !raw.starts_with('0')
                        && raw.bytes().all(|b| b.is_ascii_digit())) =>
            {
                Some(Self::Integer)
            }
            "f64" if finite_real(raw) => Some(Self::Real),
            "string" if !negative && raw.starts_with('"') && raw.ends_with('"') => {
                Some(Self::String)
            }
            "char" if !negative && ascii_character(raw) => Some(Self::Character),
            "bool" if !negative && matches!(raw, "true" | "false") => Some(Self::Boolean),
            _ => None,
        }
    }

    /// Only the first element determines an untyped array's shape. A typed
    /// container supplies its element type even for an empty initializer.
    fn infer(node: &Node) -> Option<Self> {
        if node.kind == "array" {
            Some(Self::Vector(Box::new(Self::infer(node.children.first()?)?)))
        } else {
            Self::scalar(node)
        }
    }

    fn accepts(&self, node: &Node, wrong_length: &mut Option<Token>) -> bool {
        if node.kind != "array" {
            return Self::scalar(node).as_ref() == Some(self);
        }
        let Some(element) = self.element() else {
            return false;
        };
        if !node
            .children
            .iter()
            .all(|child| element.accepts(child, wrong_length))
        {
            return false;
        }
        if matches!(self, Self::Array(_, size) if node.children.len() != *size) {
            wrong_length.get_or_insert_with(|| node.token.clone());
        }
        true
    }
}

fn finite_real(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\''
            && (i == 0
                || !bytes[i - 1].is_ascii_digit()
                || !bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            return false;
        }
    }
    text.replace('\'', "")
        .parse::<f64>()
        .is_ok_and(f64::is_finite)
}

// The reference accepts just one literal ASCII character and explicitly
// excludes Unicode escapes. Multi-byte and unknown escape spellings fail.
fn ascii_character(text: &str) -> bool {
    let Some(body) = text.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) else {
        return false;
    };
    match body.as_bytes() {
        [ch] => ch.is_ascii() && *ch != 0,
        [b'\\', esc] if b"\\'\"abfnrtv".contains(esc) => true,
        [b'\\', b'x', b'0'..=b'7', digit] => digit.is_ascii_hexdigit(),
        [b'\\', digits @ ..] if (1..=3).contains(&digits.len()) => {
            digits.iter().all(|b| matches!(b, b'0'..=b'7'))
                && (digits.len() < 3 || digits[0] <= b'1')
        }
        _ => false,
    }
}

fn declaration(node: &Node) -> Option<(&str, &Node)> {
    if node.kind != "declare" || node.children.len() != 1 {
        return None;
    }
    let [binding] = node.value.as_list()? else {
        return None;
    };
    let name = binding.as_str()?;
    let (first, rest) = name.as_bytes().split_first()?;
    let spelling = if first.is_ascii_uppercase() {
        rest.iter().all(u8::is_ascii_digit)
    } else {
        first.is_ascii_lowercase() && rest.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
    };
    if !spelling
        || !stock_cpp_identifier(name)
        || matches!(
            name,
            "print" | "vec" | "vector" | "ll" | "i64" | "len" | "cauto" | "linux" | "unix" | "i386"
        )
    {
        return None;
    }
    Some((name, &node.children[0]))
}

fn prints_name(stmt: &Node, name: &str) -> bool {
    let Some(call) = stmt.children.first() else {
        return false;
    };
    call.kind == "call"
        && call.value.as_str() == Some("print")
        && !matches!(call.extra.get("types"), Some(Value::List(types)) if !types.is_empty())
        && !matches!(call.extra.get("kwargs"), Some(Value::Map(args)) if !args.is_empty())
        && matches!(&call.children[..], [arg] if arg.kind == "name" && arg.value.as_str() == Some(name))
}

fn source_name(part: &Node) -> Option<&str> {
    let operand = part.children.first()?;
    if operand.kind != "name" {
        return None;
    }
    operand.value.as_str()
}

/// A length mismatch is a diagnostic only after all declarations and every
/// spread operand have passed the stock grammar. Otherwise leave C++ alone.
fn prove(nodes: &[Node]) -> Option<Result<Sites, KumaError>> {
    let (last, rest) = nodes.split_last()?;
    let (binding, sources) = if last.kind == "exprstmt" {
        let (result, sources) = rest.split_last()?;
        if !prints_name(last, declaration(result)?.0) {
            return None;
        }
        (result, sources)
    } else {
        (last, rest)
    };
    let (result_name, spread) = declaration(binding)?;
    if sources.is_empty() || spread.kind != "array_spread" {
        return None;
    }
    let mut known = BTreeMap::new();
    let mut wrong_length = None;
    for source in sources {
        let (name, init) = declaration(source)?;
        if init.kind != "array" || name == result_name || known.contains_key(name) {
            return None;
        }
        let ty = Shape::declared(source, || Shape::infer(init))?;
        if !ty.accepts(init, &mut wrong_length) {
            return None;
        }
        known.insert(name, (ty, init.children.len()));
    }
    let first = spread
        .children
        .iter()
        .find(|p| p.kind == "spread_element")?;
    let element = known.get(source_name(first)?)?.0.element()?;
    let size = match binding.extra.get("type") {
        None | Some(Value::Null) => None,
        _ => match Shape::declared(binding, || None)? {
            Shape::Array(ty, size) if ty.as_ref() == element => Some(size),
            Shape::Vector(ty) if ty.as_ref() == element => None,
            _ => return None,
        },
    };
    let mut sites = BTreeSet::new();
    let mut count = 0usize;
    for part in &spread.children {
        if part.kind == "spread_element" {
            let (ty, length) = known.get(source_name(part)?)?;
            if ty.element()? != element {
                return None;
            }
            sites.insert((part.token.line, part.token.column));
            count = count.checked_add(*length)?;
        } else {
            if !element.accepts(part, &mut wrong_length) {
                return None;
            }
            count = count.checked_add(1)?;
        }
    }
    if let Some(token) = wrong_length {
        return Some(Err(KumaError::new(
            "初期化の要素数を固定長配列の長さに揃えてください",
            token,
        )
        .with_code("KUMA_ARRAY_SPREAD")));
    }
    if size.is_some_and(|n| n != count) {
        return Some(Err(KumaError::new(
            "展開後の要素数を固定長配列の長さに揃えてください",
            spread.token.clone(),
        )
        .with_code("KUMA_ARRAY_SPREAD")));
    }
    Some(Ok(sites))
}

pub(super) fn stock_array_sites(source: &str, tokens: &[Token]) -> Result<Sites, KumaError> {
    let source = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<_> = source.split('\n').collect();
    let mut last_directive = 0;
    for token in tokens.iter().filter(|t| t.kind == "CPP_DIRECTIVE") {
        last_directive = token.line;
        if let Some(line) = lines.get_mut(token.line - 1) {
            *line = "";
        }
    }
    if source_mode(&source, Mode::Auto) == Mode::Mixed {
        lines[0] = "";
    }
    let Ok(nodes) = parse(&lines.join("\n"), ParseOptions::default()) else {
        return Ok(Sites::new());
    };
    if nodes
        .first()
        .is_none_or(|first| first.token.line <= last_directive)
    {
        return Ok(Sites::new());
    }
    let Some(proof) = prove(&nodes) else {
        return Ok(Sites::new());
    };
    let sites = proof?;
    let mut found = 0;
    for pair in tokens.windows(2) {
        let (dots, dot) = (&pair[0], &pair[1]);
        if sites.contains(&(dots.line, dots.column)) {
            if dots.text != ".."
                || dot.text != "."
                || dot.line != dots.line
                || dot.column != dots.column + 2
            {
                return Ok(Sites::new());
            }
            found += 1;
        }
    }
    Ok(if found == sites.len() {
        sites
    } else {
        Sites::new()
    })
}
