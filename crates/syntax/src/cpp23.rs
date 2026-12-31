//! C++ statements in v2. Identify a C++ spelling before type checking, never
//! retry a failed Kuma expression as raw code. Headers, explicit islands and
//! native translation units have already been accounted for by the caller.
mod bounds;
pub(crate) mod preprocessor;
pub use preprocessor::{desktop_acl_includes, desktop_archive_edits, numeric_line, ArchiveEdit};
mod recognize;
mod render;

use crate::{native_bodies::NativeLayout, KumaError, Token};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Definition,
    If,
    Loop,
    Statement,
    PushRange,
    Inferred,
    Integer,
    Return,
    Print,
    Println,
}

impl Form {
    pub fn is_header(self) -> bool {
        matches!(self, Self::If | Self::Loop)
    }
}

/// Keep the desktop parser and the editor's line-based recovery in sync.
/// Mobile reports its own restricted syntax and never suggests globals.
pub fn boundary_hint(main: bool) -> &'static str {
    if main {
        "Kumaでは main を自動生成します。int main() { を main: に替え、対応する } を外して中のKuma文を1段字下げしてください。C++の文は cpp { ... } に書きます。"
    } else {
        "型や関数は行頭に書けます。C++の宣言をまとめるには、Kumaの実行文より前に cpp global { ... } と書きます。文には cpp { ... }、値を返す式には cpp<T>{...} を使ってください。"
    }
}

/// Distinct from all user-spellable type names, including a struct named cpp23.
pub const OPAQUE_TYPE: &str = "<C++>";

/// Explicit allocation statements in a Kuma block. Matching belongs to
/// the block checker, which knows where braced and indented scopes end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Allocation {
    New { name: String, array: bool },
    Delete { name: String, array: bool },
}

/// A single primitive array whose bound is one name. Inside a compound
/// statement, `after` points just past this array's initializer and check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScalarBound {
    pub element: String,
    pub array: String,
    pub after: Option<usize>,
}

/// Only the recognizer can build a fragment. The original token anchor stays
/// in the AST even when the C++ statement occupies several physical lines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fragment {
    // Indices in the original lexer stream, before lowering adds defaults,
    // separates checked operands, or replaces the fragment by one token.
    pub(crate) source_tokens: std::ops::Range<usize>,
    form: Form,
    allocation: Option<Allocation>,
    // An embedded declaration can have its own constant-bound assertion.
    // Only the checker resolving this specific token may supersede it.
    scalar_bounds: BTreeMap<(usize, usize), ScalarBound>,
    code: String,
    // A token is a candidate for lexical name resolution. None denotes a
    // complete checked Kuma operand (e.g. a[-1] in a stream insertion).
    references: Vec<(std::ops::Range<usize>, Option<Token>)>,
    declarations: Vec<Token>,
    binding_type: Option<(String, bool)>,
    declare_after_expression: bool,
    bare_names: BTreeSet<(usize, usize)>,
    field_types: Vec<std::ops::Range<usize>>,
    answer_call: bool,
    arrays: Vec<String>,
    options: Vec<Token>,
    separators: Vec<usize>,
}

impl Fragment {
    pub fn allocation(&self) -> Option<&Allocation> {
        self.allocation.as_ref()
    }
    pub fn form(&self) -> Form {
        self.form
    }
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn references(&self) -> &[(std::ops::Range<usize>, Option<Token>)] {
        &self.references
    }
    pub fn declarations(&self) -> &[Token] {
        &self.declarations
    }
    pub fn binding_type(&self) -> Option<(&str, bool)> {
        self.binding_type
            .as_ref()
            .map(|(ty, readonly)| (ty.as_str(), *readonly))
    }
    pub fn declare_after_expression(&self) -> bool {
        self.declare_after_expression
    }
    pub fn scalar_bound(&self, at: &Token) -> Option<&ScalarBound> {
        self.scalar_bounds.get(&(at.line, at.column))
    }
    pub fn array_checks(&self) -> String {
        array_checks(&self.arrays)
    }
    pub fn options(&self) -> &[Token] {
        &self.options
    }
    pub fn separators(&self) -> &[usize] {
        &self.separators
    }
    pub fn answer_call(&self) -> bool {
        self.answer_call
    }
    pub fn field_types(&self) -> &[std::ops::Range<usize>] {
        &self.field_types
    }
    pub fn bare_name(&self, token: &Token) -> bool {
        self.bare_names.contains(&(token.line, token.column))
    }
}

pub(crate) type Fragments = BTreeMap<(usize, usize), (Token, Box<Fragment>)>;

// Require a constant bound unless a single scalar array declaration
// has a checked runtime extent.
fn array_checks(arrays: &[String]) -> String {
    arrays
        .iter()
        .map(|name| {
            format!(
        "static_assert(sizeof({name}) > 0, \"Kuma: expected a positive constant array bound\"); "
    )
        })
        .collect()
}

// Type aliases can also be C++ declarators, but only in native fragments.
pub fn native_binding_shadow(word: &str) -> bool {
    matches!(word, "pair" | "tuple" | "vector" | "map" | "set" | "string") || function_shadow(word)
}

// Keep this list separate from grammar keywords and output statements.
// A C++ scalar declarator may shadow these functions even in checked code.
pub fn function_shadow(word: &str) -> bool {
    matches!(
        word,
        "abs"
            | "all"
            | "any"
            | "comb"
            | "contains"
            | "count"
            | "enumerate"
            | "enumerate_view"
            | "every"
            | "filter"
            | "len"
            | "max"
            | "min"
            | "reduce"
            | "reverse"
            | "reversed"
            | "size"
            | "some"
            | "sort"
            | "sorted"
            | "sum"
            | "zip"
            | "zip_view"
    )
}

fn cpp_type(word: &str) -> bool {
    matches!(
        word,
        "int"
            | "long"
            | "short"
            | "unsigned"
            | "signed"
            | "char"
            | "bool"
            | "float"
            | "double"
            | "auto"
            | "void"
            | "wchar_t"
            | "char8_t"
            | "char16_t"
            | "char32_t"
            | "__int128"
    )
}

fn cpp_head(word: &str) -> bool {
    matches!(
        word,
        "class"
            | "enum"
            | "union"
            | "template"
            | "namespace"
            | "concept"
            | "typedef"
            | "using"
            | "constexpr"
            | "consteval"
            | "constinit"
            | "volatile"
            | "thread_local"
            | "static"
            | "static_assert"
            | "alignas"
            | "inline"
            | "decltype"
            | "goto"
            | "extern"
            | "delete"
            | "asm"
            | "__int128"
            | "__typeof__"
    )
}

fn cpp_expr(word: &str) -> bool {
    matches!(
        word,
        "static_cast"
            | "dynamic_cast"
            | "const_cast"
            | "reinterpret_cast"
            | "new"
            | "delete"
            | "sizeof"
            | "alignof"
            | "typeid"
            | "noexcept"
            | "nullptr"
            | "decltype"
    )
}

/// Desktop names whose signatures and overloads are resolved by the C++
/// compiler. Do not add these to the checked parser or Mobile allowlist.
#[rustfmt::skip]
pub const STD: &[(&str, &str)] = &[
    ("cin","iostream"), ("cout","iostream"), ("cerr","iostream"), ("clog","iostream"),
    ("istream","istream"), ("ostream","ostream"), ("ios","ios"), ("ios_base","ios"), ("endl","ostream"), ("flush","ostream"), ("ws","istream"), ("getline","string"),
    ("istringstream","sstream"), ("ostringstream","sstream"), ("stringstream","sstream"),
    ("optional","optional"), ("nullopt","optional"), ("variant","variant"), ("visit","variant"),
    ("span","span"), ("string_view","string_view"), ("views","ranges"),
    ("make_unique","memory"), ("unique_ptr","memory"), ("make_shared","memory"),
    ("shared_ptr","memory"), ("weak_ptr","memory"), ("function","functional"),
    ("ref","functional"), ("cref","functional"), ("reference_wrapper","functional"),
    ("invoke","functional"), ("bind","functional"), ("mem_fn","functional"),
    ("complex","complex"), ("valarray","valarray"), ("partial_sum","numeric"),
    ("stoi","string"), ("stol","string"), ("stoll","string"), ("stoul","string"),
    ("stoull","string"), ("stof","string"), ("stod","string"), ("stold","string"), ("to_string","string"),
    ("copy","algorithm"), ("copy_if","algorithm"), ("copy_n","algorithm"), ("unique","algorithm"),
    ("fill_n","algorithm"), ("iter_swap","algorithm"), ("swap_ranges","algorithm"),
    ("rotate","algorithm"), ("reverse_copy","algorithm"), ("remove","algorithm"),
    ("remove_if","algorithm"), ("partition","algorithm"), ("stable_partition","algorithm"),
    ("erase","vector"), ("erase_if","vector"),
    ("nth_element","algorithm"), ("partial_sort","algorithm"), ("minmax_element","algorithm"),
    ("equal","algorithm"), ("equal_range","algorithm"), ("transform","algorithm"),
    ("all_of","algorithm"), ("any_of","algorithm"), ("none_of","algorithm"),
    ("find_if","algorithm"), ("find_if_not","algorithm"), ("count_if","algorithm"),
    ("for_each","algorithm"), ("merge","algorithm"), ("inplace_merge","algorithm"),
    ("set_union","algorithm"), ("set_difference","algorithm"), ("set_intersection","algorithm"),
    ("set_symmetric_difference","algorithm"), ("includes","algorithm"),
    ("make_heap","algorithm"), ("push_heap","algorithm"), ("pop_heap","algorithm"), ("sort_heap","algorithm"),
    ("is_heap","algorithm"), ("is_heap_until","algorithm"),
    ("reduce","numeric"), ("inclusive_scan","numeric"), ("exclusive_scan","numeric"),
    ("inner_product","numeric"), ("adjacent_difference","numeric"), ("transform_reduce","numeric"),
    ("istream_iterator","iterator"), ("ostream_iterator","iterator"),
    ("rbegin","iterator"), ("rend","iterator"), ("crbegin","iterator"), ("crend","iterator"),
    ("to_array","array"), ("forward_list","forward_list"), ("move_only_function","functional"),
    ("numbers","numbers"), ("bit_cast","bit"), ("byteswap","bit"),
    ("is_integral_v","type_traits"), ("underlying_type_t","type_traits"), ("is_function_v","type_traits"),
    ("back_inserter","iterator"), ("front_inserter","iterator"), ("inserter","iterator"),
    ("tie","tuple"), ("apply","tuple"), ("tuple_cat","tuple"), ("ignore","tuple"),
    ("move","utility"), ("forward","utility"), ("exchange","utility"), ("as_const","utility"),
    ("to_underlying","utility"), ("initializer_list","initializer_list"),
    ("size_t","cstddef"), ("ptrdiff_t","cstddef"), ("byte","cstddef"),
    ("int8_t","cstdint"), ("int16_t","cstdint"), ("int32_t","cstdint"), ("int64_t","cstdint"),
    ("uint8_t","cstdint"), ("uint16_t","cstdint"), ("uint32_t","cstdint"), ("uint64_t","cstdint"),
    ("priority_queue","queue"), ("numeric_limits","limits"), ("error_code","system_error"),
    ("expected","expected"), ("println","print"), ("print","print"), ("format","format"),
    ("is_same_v","type_traits"), ("extent_v","type_traits"), ("remove_cvref_t","type_traits"),
];

#[rustfmt::skip]
pub const RANGES: &[(&str, &str)] = &[
    ("iota", "numeric"), ("fold_left","algorithm"), ("fold_right","algorithm"),
    ("fold_left_first","algorithm"), ("fold_right_last","algorithm"),
    ("contains","algorithm"), ("contains_subrange","algorithm"), ("distance","iterator"),
    ("next","iterator"), ("prev","iterator"), ("rbegin","iterator"), ("rend","iterator"),
    ("equal","algorithm"), ("equal_range","algorithm"), ("transform","algorithm"),
    ("minmax_element","algorithm"), ("nth_element","algorithm"), ("partial_sort","algorithm"),
    ("all_of","algorithm"), ("any_of","algorithm"), ("none_of","algorithm"),
    ("find_if","algorithm"), ("count_if","algorithm"), ("partition","algorithm"),
    ("rotate","algorithm"), ("unique","algorithm"), ("copy","algorithm"), ("to","ranges"),
    ("remove","algorithm"), ("remove_if","algorithm"),
    ("make_heap","algorithm"), ("push_heap","algorithm"), ("pop_heap","algorithm"), ("sort_heap","algorithm"),
    ("is_heap","algorithm"), ("is_heap_until","algorithm"),
];

pub use kuma_core::CPP23_ACL as ACL;

pub(crate) fn header(root: &str, name: &str) -> Option<&'static str> {
    let names = match root {
        "std" => STD,
        "atcoder" => ACL,
        _ => return None,
    };
    names.iter().find_map(|&(n, h)| (n == name).then_some(h))
}

fn native_number(word: &str, next: &str) -> bool {
    let hex = word.starts_with("0x") || word.starts_with("0X");
    let unsigned = word
        .trim_end_matches(['L', 'l'])
        .ends_with(['u', 'U', 'z', 'Z']);
    unsigned
        || !hex && word.ends_with(['f', 'F', 'l', 'L']) && word.contains(['.', 'e', 'E'])
        || hex && next.starts_with(['.', 'p', 'P'])
        || matches!(
            next,
            "u" | "U" | "z" | "Z" | "uz" | "UZ" | "zu" | "ZU" | "ULL" | "ull"
        )
        || next.starts_with('_')
}

fn cpp_literal(token: &Token) -> bool {
    if token.kind == "CPP_LITERAL" {
        return true;
    }
    if !matches!(token.kind.as_str(), "CHAR" | "STRING") {
        return false;
    }
    // C++23 delimited escapes. Never treat a second backslash in a
    // literal such as "\\x{42}" as the beginning of another escape.
    let bytes = token.text.as_bytes();
    let mut i = 0;
    while i + 2 < bytes.len() {
        if bytes[i] == b'\\' {
            if matches!(bytes[i + 1], b'x' | b'o' | b'u' | b'N') && bytes[i + 2] == b'{' {
                return true;
            }
            i += 1;
        }
        i += 1;
    }
    false
}

// Standard library module names are the only imports accepted in mixed
// source. A complete native unit uses the target toolchain's own module graph.
fn standard_import(t: &[Token]) -> bool {
    matches!(t, [a, b] if a.text == "import" && b.text == "std")
        || matches!(t, [a, b, dot, compat]
            if a.text == "import" && b.text == "std" && dot.text == "." && compat.text == "compat")
}

fn plausible(t: &[Token]) -> bool {
    t.iter().enumerate().any(|(i, token)| {
        let w = token.text.as_str();
        cpp_head(w)
            || w == "import"
            || token.kind == "CPP_DIRECTIVE"
            || token.kind == "IDENT" && !w.is_ascii()
            || cpp_expr(w)
            || cpp_literal(token)
            || matches!(
                w,
                "struct"
                    | "const"
                    | "&&"
                    | "&"
                    | "->"
                    | "{"
                    | "["
                    | "::"
                    | "*"
                    | "**"
                    | "wchar_t"
                    | "char8_t"
                    | "char16_t"
                    | "char32_t"
                    | "if"
                    | "for"
                    | "while"
                    | "do"
                    | "signed"
                    | "unsigned"
                    | "short"
                    | "float"
                    | "long"
                    | "double"
                    | "<="
                    | "?"
                    | ";"
            )
            || token.kind == "NUMBER"
                && native_number(w, t.get(i + 1).map_or("", |tok| tok.text.as_str()))
            || cpp_type(w)
                && t.get(i + 1)
                    .is_some_and(|t| t.text == "(" || w == "auto" && function_shadow(&t.text))
            || i > 0 && (w == "auto" || w == "int") && matches!(t[i - 1].text.as_str(), "(" | "=")
            || w == "=" && i >= 2 && t[i - 2].text == "="
            || matches!(
                w,
                "and"
                    | "or"
                    | "not"
                    | "xor"
                    | "bitand"
                    | "bitor"
                    | "and_eq"
                    | "or_eq"
                    | "not_eq"
                    | "compl"
                    | "xor_eq"
            )
            || matches!(
                w,
                "+=" | "-=" | "*=" | "/=" | "%=" | "<<=" | ">>=" | "|=" | "&=" | "^="
            )
            || i > 0 && token.kind == "STRING" && t[i - 1].kind == "STRING"
    })
}

fn problem(token: &Token, message: &str) -> KumaError {
    KumaError::new(message, token.clone()).with_code("KUMA_V2_CPP")
}

// Desktop language boundary. File/process APIs remain restricted even in
// native bodies. The Mobile validator rejects these fragments before calling
// a compiler. A desktop compiler is not a sandbox.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    Mixed,
    LocalUsing,
    Main,
    Directive,
    File,
    FileDirective,
}

/// A fixed desktop bundle may contain an explicit global declaration.
/// It has no Kuma bindings and cannot change the preprocessor or import
/// a namespace into the generated runtime. Mobile rejects this form earlier.
pub fn check_fixed_global(body: &str) -> Result<(), KumaError> {
    let tokens = crate::lex_native(body)?;
    validate(&tokens, Context::Mixed)
}

fn validate(tokens: &[Token], context: Context) -> Result<(), KumaError> {
    validate_scopes(tokens, context, |_| None, |_| false)
}

// [cpp.module] and [cpp.import] reserve the spelling at a directive
// boundary (possibly following export). A declaration such as "int module"
// or a qualified call api::import(x) is an ordinary name. Do not admit
// a header-unit or module-id operand, even in an invalid mid-line directive.
fn ordinary_module_name(tokens: &[Token], i: usize) -> bool {
    let Some(previous) = i.checked_sub(1).and_then(|j| tokens.get(j)) else {
        return false;
    };
    if previous.line != tokens[i].line
        || previous.kind == "NEWLINE"
        || previous.kind == "CPP_DIRECTIVE"
        || previous.text == "export"
    {
        return false;
    }
    let Some(next) = tokens.get(i + 1) else {
        return false;
    };
    match next.kind.as_str() {
        "STRING" | "CPP_LITERAL" | "CPP_DIRECTIVE" | "EOF" | "NEWLINE" => false,
        "IDENT" => tokens[i].text == "module" && tokens.get(i + 2).is_some_and(|t| t.text == "{"),
        _ => {
            !matches!(next.text.as_str(), "<" | ":")
                && !(next.text == ";" && matches!(previous.text.as_str(), ";" | "{" | "}"))
        }
    }
}

fn validate_scopes(
    tokens: &[Token],
    context: Context,
    body_end: impl Fn(usize) -> Option<usize>,
    inspected: impl Fn(usize) -> bool,
) -> Result<(), KumaError> {
    let unit = matches!(context, Context::File | Context::FileDirective);
    let directive = matches!(context, Context::Directive | Context::FileDirective);
    let mut callable_end = 0;
    let mut groups = Vec::new();
    let mut last = "";
    for (i, t) in tokens.iter().enumerate() {
        // Only complete, explicitly delimited C++ functions and lambdas
        // own a C++ lookup scope. An initializer list or an ordinary Kuma
        // branch cannot introduce an unqualified standard name.
        if t.text == "{" {
            if let Some(end) = body_end(i) {
                callable_end = callable_end.max(end);
            }
        }
        let callable = i < callable_end;
        let native_memory = unit || callable || context == Context::Main || inspected(i);
        // Placement and array new in sizeof/decltype/noexcept are never
        // evaluated. A following statement must not inherit this exception.
        if t.kind != "NEWLINE" {
            match t.text.as_str() {
                "(" => groups.push(
                    groups.last() == Some(&true)
                        || matches!(last, "sizeof" | "decltype" | "noexcept"),
                ),
                ")" => {
                    groups.pop();
                }
                _ => {}
            }
            last = &t.text;
        }
        let unevaluated = groups.last() == Some(&true);
        // The three-argument remove algorithm shares its name with the C
        // file API. Admit only a call with at least two top-level separators.
        let previous = || {
            tokens[..i]
                .iter()
                .rev()
                .find(|x| x.kind != "NEWLINE")
                .map(|x| x.text.as_str())
        };
        let ranges_remove = || {
            tokens[..i]
                .iter()
                .rev()
                .filter(|t| t.kind != "NEWLINE")
                .take(4)
                .map(|t| t.text.as_str())
                .eq(["::", "ranges", "::", "std"])
        };
        if t.text == "remove" && !matches!(previous(), Some("." | "->")) && !ranges_remove() {
            let mut commas = 0;
            let mut depth = 0;
            for next in tokens[i + 1..].iter().filter(|x| x.kind != "NEWLINE") {
                match next.text.as_str() {
                    "(" if depth == 0 => depth = 1,
                    _ if depth == 0 => break,
                    "(" | "[" | "{" => depth += 1,
                    ")" | "]" | "}" => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    "," if depth == 1 => commas += 1,
                    _ => {}
                }
            }
            if commas < 2 {
                return Err(problem(
                    t,
                    "std::remove は先頭、終端、値を指定する形で使ってください",
                ));
            }
        }
        if matches!(t.text.as_str(), "module" | "import") {
            if context != Context::File {
                return Err(problem(
                    t,
                    "モジュールを使う場合はC++ファイルでビルドしてください",
                ));
            }
            if !ordinary_module_name(tokens, i) {
                return Err(problem(t,"単体変換器はモジュールをビルドしません。C++環境でインターフェースと利用側を別々にビルドしてください"));
            }
        }
        let empty_asm = t.text == "asm"
            && tokens
                .get(i + 1..i + 4)
                .is_some_and(|s| s.iter().map(|t| t.text.as_str()).eq(["(", "\"\"", ")"]));
        if t.kind == "CPP_DIRECTIVE" && !unit
            || t.text == "main" && !unit
            || t.text == "asm" && !empty_asm
            || t.text.starts_with("kuma_gen_")
            || t.text.starts_with("__")
                && !matches!(t.text.as_str(), "__int128" | "__typeof__")
                && !(unit
                    && matches!(
                        t.text.as_str(),
                        "__LINE__"
                            | "__FILE__"
                            | "__cplusplus"
                            | "__func__"
                            | "__DATE__"
                            | "__TIME__"
                            | "__attribute__"
                            | "__PRETTY_FUNCTION__"
                    ))
                && !(directive
                    && (t.text.starts_with("__cpp_")
                        || matches!(t.text.as_str(), "__GNUC__" | "__GNUC_MINOR__" | "__clang__")))
                && !(directive
                    && matches!(
                        t.text.as_str(),
                        "__VA_OPT__"
                            | "__VA_ARGS__"
                            | "__cplusplus"
                            | "__has_cpp_attribute"
                            | "__has_include"
                    ))
            || matches!(t.text.as_str(), "new" | "reinterpret_cast" | "const_cast")
                && !unevaluated
                && !native_memory
            || t.text == "extern"
                && !unit
                && !tokens
                    .get(i + 1)
                    .is_some_and(|s| matches!(s.text.as_str(), "\"C\"" | "\"C++\""))
            || matches!(
                t.text.as_str(),
                "kuma_rt"
                    | "system"
                    | "popen"
                    | "fork"
                    | "vfork"
                    | "execve"
                    | "getenv"
                    | "setenv"
                    | "fopen"
                    | "freopen"
                    | "tmpfile"
                    | "rename"
                    | "open"
                    | "socket"
                    | "connect"
                    | "syscall"
                    | "dlopen"
                    | "dlsym"
                    | "exit"
                    | "abort"
                    | "filesystem"
                    | "fstream"
                    | "ifstream"
                    | "ofstream"
                    | "filebuf"
                    | "basic_filebuf"
                    | "basic_fstream"
                    | "basic_ifstream"
                    | "basic_ofstream"
                    | "wfilebuf"
                    | "wfstream"
                    | "wifstream"
                    | "wofstream"
                    | "_Pragma"
            )
            || t.text == "delete" && !native_memory && !unevaluated && previous() != Some("=")
        {
            return Err(problem(t, "この名前はC++風の省略記法では使えません"));
        }
        if t.text == "using" && !unit && !callable && context != Context::LocalUsing {
            let root = tokens[i + 1..]
                .iter()
                .find(|n| n.kind != "NEWLINE" && n.text != "::");
            if root.is_some_and(|n| matches!(n.text.as_str(), "namespace" | "std" | "atcoder")) {
                return Err(problem(
                    t,
                    "標準名とACL名には std:: または atcoder:: を付けてください",
                ));
            }
        }
    }
    Ok(())
}

fn contains(tokens: &[Token], word: &str) -> bool {
    tokens.iter().any(|t| t.text == word)
}

fn adjacent(tokens: &[Token], a: &str, b: &str) -> bool {
    tokens.windows(2).any(|w| w[0].text == a && w[1].text == b)
}

struct Scan<'a> {
    source: &'a str,
    tokens: &'a [Token],
    spans: Vec<std::ops::Range<usize>>,
    layout: NativeLayout,
    main_end: usize,
    imports: BTreeSet<String>,
    names: BTreeSet<String>,
    types: BTreeSet<String>,
    arrays: BTreeSet<String>,
    comment_breaks: BTreeSet<usize>,
}

impl Scan<'_> {
    fn word(&self, i: usize) -> &str {
        self.tokens.get(i).map_or("", |t| t.text.as_str())
    }

    fn comment_break(&self, i: usize) -> bool {
        self.comment_breaks.contains(&self.spans[i].start)
    }

    fn after_lines(&self, mut i: usize) -> usize {
        while self.tokens.get(i).is_some_and(|t| t.kind == "NEWLINE") {
            i += 1;
        }
        i
    }

    // In an alias the last '*' or '&&' completes a type, rather than
    // continuing a product or conjunction on the next line. Likewise '>>'
    // may close two template argument lists. The same rule applies inside
    // a namespace or class body and in the implicit main.
    fn alias_end(&self, start: usize, last: usize, next: usize) -> bool {
        if !matches!(self.word(last), "*" | "**" | "&&" | ">>")
            || matches!(
                self.word(next),
                "const" | "volatile" | ">" | ">>" | "," | "*" | "&" | "&&"
            )
        {
            return false;
        }
        for i in (start..last).rev() {
            match self.word(i) {
                ";" | "{" | "}" => break,
                "\n" if i == start
                    || !continued(self.word(i - 1), self.word(self.after_lines(i))) =>
                {
                    break
                }
                "using" => {
                    return self.word(i + 2) == "="
                        && (self.word(last) != ">>" || contains(&self.tokens[i..last], "<"))
                }
                _ => {}
            }
        }
        false
    }

    // Skip balanced subexpressions. In particular, neither the semicolons in
    // a for header nor braces inside a raw literal end a statement.
    fn end(&self, start: usize) -> usize {
        let mut i = start;
        while i < self.tokens.len() && self.tokens[i].kind != "EOF" {
            match self.word(i) {
                ";" if self.word(start) == "do"
                    && self.word(self.after_lines(i + 1)) == "while"
                    || matches!(self.word(start), "if" | "do")
                        && self.word(self.after_lines(i + 1)) == "else" =>
                {
                    i = self.after_lines(i + 1);
                }
                ";" | "}" => break,
                "\n" => {
                    if self.comment_break(i) {
                        i += 1;
                        continue;
                    }
                    let next = self.after_lines(i);
                    if i > start && self.alias_end(start, i - 1, next) {
                        break;
                    }
                    let block = self.word(next) == "{"
                        && (matches!(
                            self.word(i - 1),
                            ")" | "]" | "const" | "noexcept" | "override" | "else" | "try"
                        ) || matches!(
                            self.word(start),
                            "class"
                                | "struct"
                                | "namespace"
                                | "union"
                                | "enum"
                                | "template"
                                | "extern"
                        ));
                    let post_test = self.word(start) == "do"
                        && self.word(i - 1) == "}"
                        && self.word(next) == "while";
                    let constraint = self.word(start) == "template"
                        && self.word(start + 1) == "<"
                        && matches!(self.word(i - 1), ">" | ">>")
                        && (self.after_angles(start + 1, i) == i
                            || contains(&self.tokens[start..i], "requires")
                                && !self.tokens[start..i]
                                    .iter()
                                    .any(|t| matches!(t.text.as_str(), "{" | "=")));
                    if i == start
                        || !block
                            && !constraint
                            && !post_test
                            && !continued(self.word(i - 1), self.word(next))
                    {
                        break;
                    }
                    i = next;
                }
                "(" | "[" | "{" => {
                    let Some(&close) = self.layout.pairs.get(&i) else {
                        break;
                    };
                    if self.word(i) == "{"
                        && !matches!(
                            self.word(close + 1),
                            "" | "\n" | ";" | "}" | "else" | "catch"
                        )
                        && (matches!(
                            self.word(start),
                            "namespace"
                                | "extern"
                                | "if"
                                | "while"
                                | "switch"
                                | "for"
                                | "try"
                                | "{"
                        ) || self
                            .layout
                            .functions
                            .range(start..i)
                            .any(|(_, &body)| body == i))
                    {
                        // A definition or a compound statement can be
                        // followed by another statement on the same line.
                        return close + 1;
                    }
                    i = close + 1;
                }
                _ => i += 1,
            }
        }
        i
    }

    // A named import or a using-directive is emitted at its lexical site,
    // never as part of the generated prelude. A nested namespace still
    // needs an explicit qualifier. Retain the source token for the LSP.
    fn local_imports(&self, start: usize, end: usize) -> Option<Vec<Token>> {
        if self.word(start) != "using" {
            return None;
        }
        let mut words = self.tokens[start + 1..end]
            .iter()
            .filter(|t| t.kind != "NEWLINE")
            .peekable();
        if words.peek()?.text == "namespace" {
            words.next();
            if words.peek()?.text == "::" {
                words.next();
            }
            let namespace = words.next()?;
            return (namespace.text == "std" && words.next().is_none())
                .then(|| vec![namespace.clone()]);
        }
        let mut names = Vec::new();
        loop {
            if words.peek()?.text == "::" {
                words.next();
            }
            if !matches!(words.next()?.text.as_str(), "std" | "atcoder")
                || words.next()?.text != "::"
            {
                return None;
            }
            let mut name = words.next()?;
            while words.peek().is_some_and(|t| t.text == "::") {
                words.next();
                name = words.next()?;
            }
            if name.kind != "IDENT"
                || matches!(
                    name.text.as_str(),
                    "std" | "atcoder" | "print" | "println" | "read" | "write" | "input"
                )
            {
                return None;
            }
            names.push(name.clone());
            match words.next() {
                None => return Some(names),
                Some(t) if t.text == "," => {}
                _ => return None,
            }
        }
    }

    fn imported(&self, i: usize) -> bool {
        if self.imports.is_empty() || i > 0 && matches!(self.word(i - 1), "." | "->" | "::") {
            return false;
        }
        let name = self.word(i);
        if name.is_empty()
            || matches!(
                name,
                "std" | "atcoder" | "print" | "println" | "read" | "write" | "input"
            )
        {
            return false;
        }
        self.imports.contains(name)
            || self.imports.contains("std")
                && (header("std", name).is_some()
                    || crate::standard::type_header(name).is_some()
                    || matches!(self.word(i + 1), "(" | "<")
                        && crate::standard::function(name).is_some())
    }

    fn after_angles(&self, open: usize, end: usize) -> usize {
        let mut depth = 0;
        for i in open..end {
            match self.word(i) {
                "<" => depth += 1,
                ">" => depth -= 1,
                ">>" => depth -= 2,
                _ => {}
            }
            if depth <= 0 {
                return i + 1;
            }
        }
        end
    }
}

fn continued(left: &str, right: &str) -> bool {
    matches!(
        left,
        "(" | "["
            | "using"
            | "namespace"
            | ","
            | "."
            | "="
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "<<"
            | ">>"
            | "&&"
            | "||"
            | "?"
            | "->"
            | "::"
            | "+="
            | "-="
            | "*="
            | "/="
            | "=="
            | "!="
            | "<"
            | "<="
            | ">="
    ) || matches!(right, "." | "->" | "<<" | ">>" | "&&" | "||" | "," | ";")
        || right == "::" && matches!(left, "std" | "atcoder")
        || left == "}" && matches!(right, "else" | "catch")
}

/// Editors must leave fragment bytes alone. First mask explicit cpp blocks
/// so their contents can never enable desktop syntax for a Mobile document.
pub fn present(source: &str) -> bool {
    let projected;
    let src = if source.contains("cpp") || source.contains('#') {
        let Ok(view) = crate::project(source, false) else {
            return false;
        };
        projected = view;
        &projected.kuma
    } else {
        source
    };
    let Ok((tokens, ranges)) = crate::lexer::lex_ranges(src, true, true) else {
        return false;
    };
    !matches!(collect(src, &tokens, ranges), Ok(None))
}

/// Return a stream with one opaque token per statement. Ordinary Kuma still
/// uses its own lexer, and no C++ fragment is inferred from a diagnostic.
pub(crate) fn collect(
    source: &str,
    tokens: &[Token],
    ranges: Vec<std::ops::Range<usize>>,
) -> Result<Option<(Vec<Token>, Fragments)>, KumaError> {
    collect_with_headers(source, tokens, ranges, &mut |_, _, _, _| {})
}

/// Complete native control variables, macros and non-ASCII C++ names
/// which the ordinary Kuma declaration index cannot see. The parser owns
/// the scope, including a following else. No names from explicit cpp blocks.
pub fn visible_headers(source: &str, cursor: usize) -> Option<Vec<kuma_core::Span>> {
    Some(
        visible_bindings(source, cursor)?
            .into_iter()
            .map(|(span, _)| span)
            .collect(),
    )
}

/// A checked range index keeps type i64, even if a native call supplied
/// its upper bound. Other native types require the C++ compiler.
pub fn visible_bindings(
    source: &str,
    cursor: usize,
) -> Option<Vec<(kuma_core::Span, Option<&'static str>)>> {
    let index = kuma_core::LineIndex::new(source);
    let at = index.position(cursor)?;
    let projected;
    let src = if source.contains("cpp") || source.contains('#') {
        projected = crate::project(source, false).ok()?;
        &projected.kuma
    } else {
        source
    };
    let (mut tokens, mut ranges) = crate::lexer::lex_ranges(src, true, true).ok()?;
    // Only the completion copy may have unfinished control blocks. Count
    // tokens, so braces inside strings and comments never end a scope.
    let depth = tokens.iter().fold(0usize, |n, t| match t.text.as_str() {
        "{" => n + 1,
        "}" => n.saturating_sub(1),
        _ => n,
    });
    if depth > 32 {
        return None;
    }
    let draft;
    let src = if depth > 0 {
        draft = format!("{src}\n{}", "}".repeat(depth));
        (tokens, ranges) = crate::lexer::lex_ranges(&draft, true, true).ok()?;
        &draft
    } else {
        src
    };
    let pos = tokens
        .partition_point(|t| t.kind != "EOF" && (t.line, t.column) <= (at.line, at.column))
        .checked_sub(1)?;
    let mut visible = Vec::new();
    collect_with_headers(src, &tokens, ranges, &mut |start, end, names, ty| {
        if (start..end).contains(&pos) {
            for name in names {
                if let Some(a) = index.byte_at(kuma_core::Position {
                    line: name.line,
                    column: name.column,
                }) {
                    let span = kuma_core::Span::new(a, a + name.text.len());
                    if span.slice(source) == Some(&name.text) {
                        visible.push((span, ty));
                    }
                }
            }
        }
    })
    .ok()?;
    Some(visible)
}

fn collect_with_headers(
    source: &str,
    tokens: &[Token],
    ranges: Vec<std::ops::Range<usize>>,
    header: &mut dyn FnMut(usize, usize, &[Token], Option<&'static str>),
) -> Result<Option<(Vec<Token>, Fragments)>, KumaError> {
    if !plausible(tokens) {
        return Ok(None);
    }
    // Preserve physical newlines for Kuma. In retained C++ a line inside
    // a block comment cannot terminate a statement or trigger insertion.
    let mut comment_breaks = BTreeSet::new();
    if source.contains("/*") {
        let masked = crate::code_mask(
            source,
            crate::MaskOptions {
                directive_mask: true,
                ..Default::default()
            },
        );
        for ((at, ch), masked) in source.char_indices().zip(masked.text.chars()) {
            if ch == '\n' && masked != '\n' {
                comment_breaks.insert(at);
            }
        }
    }
    let mut scan = Scan {
        source,
        tokens,
        spans: ranges,
        layout: NativeLayout::new(tokens, &BTreeSet::new()),
        main_end: 0,
        imports: BTreeSet::new(),
        names: BTreeSet::new(),
        types: BTreeSet::new(),
        arrays: BTreeSet::new(),
        comment_breaks,
    };
    scan.indirect_functions();
    let mut fragments = Fragments::new();
    let mut filtered = Vec::new();
    let mut braced_main = false;
    let (mut i, mut cursor) = (0, 0);
    let mut braces = Vec::<usize>::new();
    let mut locals = Vec::<(usize, usize, usize, Token)>::new();
    let mut imports = Vec::<(usize, usize, usize, Token)>::new();
    while i + 1 < tokens.len() {
        let first = &tokens[i];
        // The separators in a for header, calls and subscript expressions are
        // not statement boundaries. Only descend into actual statement blocks.
        let mut next = i + 1;
        if let Some(&close) = scan.layout.pairs.get(&i) {
            match scan.word(i) {
                "(" | "[" => next = close + 1,
                "{" => braces.push(close),
                "}" => {
                    braces.pop();
                }
                _ => {}
            }
        }
        let else_if = i > 0 && scan.word(i - 1) == "else" && scan.word(i) == "if";
        if first.kind == "NEWLINE"
            || i > 0 && !else_if && !matches!(scan.word(i - 1), "\n" | ";" | "{" | "}")
        {
            i = next;
            continue;
        }
        while imports
            .last()
            .is_some_and(|(end, indent, ..)| i >= *end || first.indent < *indent)
        {
            let (until, _, after, name) = imports.pop().unwrap();
            if name.text != "std" {
                header(after, i.min(until), std::slice::from_ref(&name), None);
            }
            scan.imports.remove(&name.text);
        }
        while locals
            .last()
            .is_some_and(|(end, indent, ..)| i >= *end || first.indent < *indent)
        {
            let (until, _, after, name) = locals.pop().unwrap();
            if !name.text.is_ascii() || (braced_main && after < scan.main_end) {
                header(after, i.min(until), std::slice::from_ref(&name), None);
            }
            scan.names.remove(&name.text);
            scan.types.remove(&name.text);
            scan.arrays.remove(&name.text);
        }
        // Only reached after the native translation-unit decision. In a
        // mixed program the multiline, parameterless entry is the braced
        // spelling of main:. Retain all body tokens, spans and nested scopes.
        if braces.is_empty() && first.text == "int" {
            if let Some(open) = crate::dispatch::mixed_main_open(tokens, i) {
                filtered.extend_from_slice(&tokens[cursor..i]);
                filtered.push(Token::new(
                    "KUMA_MAIN",
                    "main",
                    first.line,
                    first.column,
                    first.indent,
                ));
                braced_main = true;
                if let Some(&end) = scan.layout.pairs.get(&open) {
                    scan.main_end = end;
                    braces.push(end);
                }
                cursor = open;
                i = open + 1;
                continue;
            }
        }
        if first.kind == "CPP_DIRECTIVE" {
            if tokens[..i].iter().any(|t| t.kind != "NEWLINE") {
                return Err(problem(
                    first,
                    "前処理指令は #include の後、最初の宣言や文の前にまとめてください",
                ));
            }
            let (end, part) = scan.preprocessing_prefix(i)?;
            // Never guess which branch the target preprocessor selects.
            if tokens[i..end].iter().all(preprocessor::unconditional) {
                header(end, tokens.len(), &part.declarations, None);
            }
            scan.names
                .extend(part.declarations.iter().map(|t| t.text.clone()));
            fragments.insert((first.line, first.column), (first.clone(), Box::new(part)));
            filtered.extend_from_slice(&tokens[cursor..i]);
            filtered.push(Token::new(
                "CPP23",
                "_",
                first.line,
                first.column,
                first.indent,
            ));
            cursor = end;
            i = end;
            continue;
        }
        let end = scan.end(i);
        if end <= i {
            i = next;
            continue;
        }
        let bounds = scan.integer_operands(i, end);
        if !bounds.is_empty() {
            if first.text == "for" && scan.word(i + 2) == "in" && tokens[i + 1].kind == "IDENT" {
                let after = scan.bound_separator(i + 3, end, &["{", ":"]);
                let body = after + usize::from(scan.word(after) == ":");
                header(
                    body,
                    scan.body_end(i, body),
                    &tokens[i + 1..i + 2],
                    Some("i64"),
                );
            }
            for range in bounds {
                filtered.extend_from_slice(&tokens[cursor..range.start]);
                cursor = range.end;
                scan.integer_token(range, &mut fragments, &mut filtered)?;
            }
            i = cursor;
            continue;
        }
        let Some((form, end)) = scan.control_header(i, end).or_else(|| {
            (!else_if)
                .then(|| scan.form(i, end, braces.last().copied().unwrap_or(tokens.len())))
                .flatten()
                .map(|kind| (kind, end))
        }) else {
            i = next;
            continue;
        };
        if first.text == "{" {
            braces.pop();
        }
        let mut expressions = Vec::new();
        let fragment = scan.fragment(i, end, form, &mut expressions)?;
        scan.arrays.extend(fragment.arrays.iter().cloned());
        let (expires, indent) = if form.is_header() {
            let expires = scan.body_end(i, end);
            header(end, expires, &fragment.declarations, None);
            (expires, 0)
        } else {
            (braces.last().copied().unwrap_or(tokens.len()), first.indent)
        };
        if form == Form::Statement {
            if let Some(names) = scan.local_imports(i, end) {
                for name in names {
                    if scan.imports.insert(name.text.clone()) {
                        imports.push((expires, indent, end, name));
                    }
                }
            }
        }
        for name in &fragment.declarations {
            if fragment.binding_type.is_some() {
                continue;
            }
            if matches!(
                scan.word(i),
                "struct"
                    | "class"
                    | "enum"
                    | "union"
                    | "using"
                    | "namespace"
                    | "template"
                    | "typedef"
            ) && !scan.elaborated(i, end)
                || form.is_header() && contains(&tokens[i..end], "using")
            {
                scan.types.insert(name.text.clone());
            }
            if scan.names.insert(name.text.clone()) {
                locals.push((expires, indent, end, name.clone()));
            }
        }
        fragments.insert(
            (first.line, first.column),
            (first.clone(), Box::new(fragment)),
        );
        filtered.extend_from_slice(&tokens[cursor..i]);
        filtered.push(Token::new(
            "CPP23",
            "_",
            first.line,
            first.column,
            first.indent,
        ));
        for operand in expressions {
            let at = &tokens[operand.start];
            filtered.push(Token::new(
                "CPP23_OPERAND",
                "@",
                at.line,
                at.column,
                at.indent,
            ));
            filtered.extend_from_slice(&tokens[operand]);
        }
        if scan.word(end - 1) == "}" && !matches!(scan.word(end), "" | "\n" | ";" | "}") {
            let close = &tokens[end - 1];
            filtered.push(Token::new(
                ";",
                ";",
                close.line,
                close.column + 1,
                close.indent,
            ));
        }
        cursor = end;
        i = end;
    }
    for (until, _, after, name) in imports {
        if name.text != "std" {
            header(after, until, std::slice::from_ref(&name), None);
        }
    }
    for (until, _, after, name) in locals {
        if !name.text.is_ascii() || (braced_main && after < scan.main_end) {
            header(after, until, std::slice::from_ref(&name), None);
        }
    }
    if fragments.is_empty() && !braced_main {
        return Ok(None);
    }
    filtered.extend_from_slice(&tokens[cursor..]);
    if let Some(token) = filtered
        .iter()
        .find(|t| t.kind == "IDENT" && !t.text.is_ascii())
    {
        return Err(KumaError::new(
            "識別子は ASCII 英数字と _ を使ってください",
            token.clone(),
        ));
    }
    // Mixed lexing separates the prefix ellipsis. Rejoin the adjacent
    // punctuation in Kuma expressions, never in a C++ pack expansion.
    if source.contains("...") {
        let mut joined: Vec<Token> = Vec::new();
        for token in filtered {
            if token.text == "." {
                if let Some(prev) = joined.last_mut().filter(|t| {
                    t.text == ".." && t.line == token.line && t.column + 2 == token.column
                }) {
                    prev.text.push('.');
                    prev.kind = prev.text.clone();
                    continue;
                }
            }
            joined.push(token);
        }
        filtered = joined;
    }
    Ok(Some((filtered, fragments)))
}
