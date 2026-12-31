//! Shared data for one immutable source snapshot. No I/O, parsing or rendering.
#![forbid(unsafe_code)]

/// Names and closed header keys shared by the desktop syntax and linker.
/// The checked Kuma and Mobile ACL interfaces have their own, smaller surface.
#[rustfmt::skip]
pub const CPP23_ACL: &[(&str, &str)] = &[
    ("fenwick_tree","fenwicktree"), ("segtree","segtree"), ("lazy_segtree","lazysegtree"),
    ("mf_graph","maxflow"), ("mcf_graph","mincostflow"), ("scc_graph","scc"),
    ("two_sat","twosat"), ("pow_mod","math"), ("inv_mod","math"), ("crt","math"),
    ("floor_sum","math"), ("suffix_array","string"), ("lcp_array","string"),
    ("z_algorithm","string"),
];

/// Extensionless library headers for the desktop converter. File-stream
/// and filesystem headers remain out of the archive. A quoted fallback
/// may only select one of these exact keys, never a path or a local file.
/// Availability (notably <print> and <stacktrace>) depends on the toolchain.
#[rustfmt::skip]
pub const CPP23_HEADERS: &[&str] = &[
    "algorithm","any","array","atomic","barrier","bit","bitset","cassert","cctype",
    "cerrno","cfenv","cfloat","charconv","chrono","cinttypes","climits","clocale",
    "cmath","codecvt","compare","complex","concepts","condition_variable","coroutine",
    "csetjmp","csignal","cstdarg","cstddef","cstdint","cstdio","cstdlib","cstring",
    "ctime","cuchar","cwchar","cwctype","deque","exception","execution","expected",
    "flat_map","flat_set","format","forward_list","functional",
    "future","generator","initializer_list","iomanip","ios","iosfwd","iostream",
    "istream","iterator","latch","limits","list","locale","map","mdspan","memory",
    "memory_resource","mutex","new","numbers","numeric","optional","ostream","print",
    "queue","random","ranges","ratio","regex","scoped_allocator","semaphore","set",
    "shared_mutex","source_location","span","spanstream","sstream","stack","stacktrace",
    "stdexcept","stdfloat","stop_token","streambuf","string","string_view","strstream",
    "syncstream","system_error","thread","tuple","type_traits","typeindex","typeinfo",
    "unordered_map","unordered_set","utility","valarray","variant","vector","version",
];

/// A complete C++ file keeps its original bytes. Only the desktop driver
/// accepts these extensions; fixed submissions and Mobile require .kuma.
pub fn cpp_source(path: &std::path::Path) -> bool {
    matches!(
        path.extension().and_then(|s| s.to_str()),
        Some(
            "cpp"
                | "cc"
                | "cp"
                | "cxx"
                | "c++"
                | "C"
                | "CPP"
                | "cppm"
                | "ccm"
                | "cxxm"
                | "c++m"
                | "ixx"
        )
    )
}

mod position;
pub use position::{
    DiagnosticRanges, LineIndex, Position, Span, Utf16Position, Utf16Range, Version1Range,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenKind {
    Ident,
    Number,
    String,
    Char,
    /// Punctuation and operators retain the exact spelling in Token::text.
    Operator,
    Newline,
    CppDirective,
    CppLiteral,
    Comment,
    Invalid,
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    /// Logical spelling with LF newlines. Use span for the original bytes.
    pub text: String,
    pub span: Span,
    /// Leading spaces and tabs, each counting as one character.
    pub indent: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Information,
    Hint,
}

/// A missing span denotes a file-wide diagnostic. Codes retain their KUMA_* spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: String,
    pub message: String,
    pub hint: Option<String>,
    pub span: Option<Span>,
}

impl Diagnostic {
    pub fn error(code: impl Into<String>, message: impl Into<String>, span: Option<Span>) -> Self {
        Self {
            severity: Severity::Error,
            code: code.into(),
            message: message.into(),
            hint: None,
            span,
        }
    }

    pub fn with_hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl std::fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for Diagnostic {}
