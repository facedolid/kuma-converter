use std::{collections::BTreeMap, fmt};

/// Line and column are one-based Unicode scalar counts. Indent counts tabs
/// and spaces equally. The spelling may contain several physical lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: String,
    pub text: String,
    pub line: usize,
    pub column: usize,
    pub indent: usize,
}

impl Token {
    pub fn new(
        kind: impl Into<String>,
        text: impl Into<String>,
        line: usize,
        column: usize,
        indent: usize,
    ) -> Self {
        Self {
            kind: kind.into(),
            text: text.into(),
            line,
            column,
            indent,
        }
    }
    pub fn end_column(&self) -> usize {
        self.column
            + self
                .text
                .split('\n')
                .next()
                .unwrap_or_default()
                .chars()
                .count()
                .max(1)
    }
}

/// Convert a zero-based character offset in a physical line to UTF-16 units.
pub fn utf16_offset(line: &str, offset: usize) -> usize {
    line.chars().take(offset).map(char::len_utf16).sum()
}

/// Clamp offsets past the end of a line and round down in a surrogate pair.
pub fn char_offset(line: &str, utf16: usize) -> usize {
    let mut remaining = utf16;
    line.chars()
        .take_while(|c| {
            let Some(left) = remaining.checked_sub(c.len_utf16()) else {
                return false;
            };
            remaining = left;
            true
        })
        .count()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KumaError {
    pub code: &'static str,
    pub message: String,
    pub token: Option<Token>,
    pub hint: Option<String>,
}
impl KumaError {
    pub fn new(message: impl Into<String>, token: Token) -> Self {
        Self {
            message: message.into(),
            token: Some(token),
            code: "KUMA_SYNTAX",
            hint: None,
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
}
impl fmt::Display for KumaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(t) = &self.token {
            write!(f, "{}:{}: ", t.line, t.column)?;
        }
        write!(f, "error[{}]: {}", self.code, self.message)?;
        if let Some(h) = &self.hint {
            write!(f, "\n  help: {h}")?;
        }
        Ok(())
    }
}
impl std::error::Error for KumaError {}

/// Preserve Python parser field names, ordered child lists, typed parameter
/// tuples, and integer argument slots. Missing metadata differs from Null.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub kind: String,
    pub token: Token,
    pub value: Value,
    pub children: Vec<Node>,
    pub extra: BTreeMap<String, Value>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Int(usize),
    Str(String),
    Token(Token),
    Cpp23(Box<crate::cpp23::Fragment>),
    Node(Box<Node>),
    List(Vec<Value>),
    Tuple(Vec<Value>),
    Map(BTreeMap<String, Value>),
    Indices(BTreeMap<usize, Value>),
}
impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}
impl From<String> for Value {
    fn from(s: String) -> Self {
        Self::Str(s)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Self::Int(v)
    }
}
impl From<Token> for Value {
    fn from(v: Token) -> Self {
        Self::Token(v)
    }
}
impl From<Node> for Value {
    fn from(v: Node) -> Self {
        Self::Node(Box::new(v))
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self {
        Self::List(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        v.map(Into::into).unwrap_or_default()
    }
}
impl<T: Into<Value>> From<BTreeMap<String, T>> for Value {
    fn from(v: BTreeMap<String, T>) -> Self {
        Self::Map(v.into_iter().map(|(k, v)| (k, v.into())).collect())
    }
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_list(&self) -> Option<&[Value]> {
        if let Self::List(v) = self {
            Some(v)
        } else {
            None
        }
    }
    pub fn as_node(&self) -> Option<&Node> {
        if let Self::Node(v) = self {
            Some(v)
        } else {
            None
        }
    }
}
impl Node {
    pub fn new(kind: impl Into<String>, token: Token) -> Self {
        Self {
            kind: kind.into(),
            token,
            value: Value::Null,
            children: vec![],
            extra: BTreeMap::new(),
        }
    }
    /// Evaluate keyword expressions in source order. The metadata map itself
    /// is sorted by spelling for deterministic lookup. Each parsed argument
    /// occupies its own disjoint region in the same source snapshot.
    /// Return None if the field is absent or malformed.
    pub fn keyword_arguments(&self) -> Option<Vec<(&str, &Node)>> {
        let Value::Map(map) = self.extra.get("kwargs")? else {
            return None;
        };
        let mut args = Vec::with_capacity(map.len());
        for (name, value) in map {
            args.push((name.as_str(), value.as_node()?));
        }
        args.sort_by_key(|(_, node)| (node.token.line, node.token.column));
        Some(args)
    }
    pub fn spelled(kind: &str, token: Token) -> Self {
        let value = token.text.clone();
        Self::new(kind, token).with_value(value)
    }
    pub fn with_value(mut self, value: impl Into<Value>) -> Self {
        self.value = value.into();
        self
    }
    pub fn with_children(mut self, children: Vec<Node>) -> Self {
        self.children = children;
        self
    }
    pub fn with(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.extra.insert(key.to_owned(), value.into());
        self
    }
}
