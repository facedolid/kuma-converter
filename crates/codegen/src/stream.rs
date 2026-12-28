//! Select the native stream overloads without importing global print macros.
use crate::declarations::declarations;
use crate::lex::non_code;
use crate::select::Names;

// C++ fragments from kuma_v2_runtime.py at 5b2b54bf3. write_wide can also be
// shared with the checked runtime when its integer writer was already emitted.
pub(crate) const WIDE_OUTPUT: &str = r#"inline void write_wide(std::ostream& os, unsigned __int128 n) {
    char buffer[40];
    int i = 0;
    do {
        buffer[i++] = static_cast<char>('0' + n % 10);
        n /= 10;
    } while (n);
    while (i) os << buffer[--i];
}
inline void write_wide(std::ostream& os, __int128 n) {
    if (n < 0) os << '-';
    const auto bits = static_cast<unsigned __int128>(n);
    write_wide(os, n < 0 ? -bits : bits);
}
"#;
const IO: &str = r#"namespace ac_detail::io {
template<class T> inline constexpr bool is_range_v =
    requires(const T& t) { std::begin(t); std::end(t); } && !same_as<T,string> && !same_as<T,string_view>;
template<class T> inline constexpr bool is_modint_v = requires(const T& t) { t.val(); };
template<class Os> void write_char_as_display(Os& os, char c) {
    if (c == 0 || c == 1) os << (c ? "true" : "false");
    else os << c;
}
"#;
const RANGE_SEPARATOR: &str = r#"template<class R, class S, class... Ts> inline constexpr bool prefer_range_sep_print_v =
    is_range_v<R> && (same_as<S,char> || same_as<S,string_view>) &&
    (sizeof...(Ts) == 0 || (sizeof...(Ts) == 1 && (same_as<Ts,bool> && ...)));
"#;
const OUTPUT: &str = r#"} namespace ac_detail::output {
namespace detail {
using std::remove_cvref_t;
using io::is_range_v;
template<class T> inline constexpr char natural_range_sep_v =
    (is_range_v<T> || requires { typename tuple_size<T>::type; } || requires(const T& t) { t.to_ullong(); }) ? '\n' : ' ';
}
"#;

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

// Prefix whole identifiers only. The byte offsets from non_code also work
// for multibyte text in literals and comments.
fn prefix_code(
    text: &str,
    dst: &mut String,
    prefix: &str,
    matches: impl Fn(&str, &str, &str) -> bool,
) {
    let mut last = 0;
    let mut emit = |start, end| {
        let code = &text[last..start];
        let mut from = 0;
        let mut i = 0;
        for token in code.split_inclusive(|c| !word(c)) {
            let name = token.trim_end_matches(|c| !word(c));
            if !name.is_empty() && matches(&code[..i], name, &code[i + name.len()..]) {
                dst.push_str(&code[from..i]);
                dst.push_str(prefix);
                from = i;
            }
            i += token.len();
        }
        dst.push_str(&code[from..]);
        dst.push_str(&text[start..end]);
        last = end;
    };
    non_code(text, &mut emit);
    emit(text.len(), text.len());
}

fn qualify(code: &str, dst: &mut String) {
    prefix_code(code, dst, "std::", |before, name, _| {
        !before.ends_with(['.', ':'])
            && matches!(
                name,
                "apply"
                    | "bitset"
                    | "cout"
                    | "defaultfloat"
                    | "enable_if_t"
                    | "fixed"
                    | "is_same_v"
                    | "optional"
                    | "pair"
                    | "same_as"
                    | "setprecision"
                    | "size_t"
                    | "string"
                    | "string_view"
                    | "tuple"
                    | "tuple_size"
                    | "vector"
            )
    });
}

pub(crate) fn stream_provider(
    header: &str,
    kinds: &Names,
    shared_wide: bool,
) -> Result<(String, Names), String> {
    let mut operations: Names = ["pr", "println", "print_fixed"]
        .into_iter()
        .filter(|name| kinds.contains(*name))
        .map(str::to_owned)
        .collect();
    let mut items = Names::from(["write_item".into()]);
    if !operations.is_empty() {
        items.insert("write_range".into());
    }
    if operations.contains("pr") {
        items.insert("write_pr_item".into());
    }
    if operations.contains("println") || operations.contains("print_fixed") {
        operations.insert("::print".into());
        items.extend(["write_items", "write", "writeln"].map(str::to_owned));
    }

    let mut includes = Names::from(["string_view".into()]);
    if operations.contains("print_fixed") {
        includes.extend(["iomanip", "vector"].map(str::to_owned));
    }
    for name in ["optional", "bitset"] {
        if kinds.contains(name) {
            includes.insert(name.into());
        }
    }
    let mut stream = String::new();
    for name in includes {
        stream.push_str(&format!("#include <{name}>\n"));
    }

    let mut code = String::from("namespace kuma_gen_stream {\n");
    let wide = kinds.contains("i128") || kinds.contains("u128");
    if wide {
        code.push_str(if shared_wide {
            "using ::kuma_rt::write_wide;\n"
        } else {
            WIDE_OUTPUT
        });
    }
    code.push_str(IO);
    if !operations.is_empty() {
        code.push_str(RANGE_SEPARATOR);
    }
    code.push_str(OUTPUT);
    if operations.contains("::print") {
        code.push_str("inline bool finish() { return true; }\n");
    }

    let mut functions = String::new();
    for unit in declarations(header, true)? {
        let mut body = unit.text;
        if body.starts_with('#') {
            continue;
        }
        if !unit.names.is_disjoint(&items) {
            if unit.names.contains("write_item") {
                if [
                    "pair", "tuple", "optional", "bitset", "stack", "queue", "setpq",
                ]
                .iter()
                .any(|name| !kinds.contains(*name) && body.contains(&format!("{name}<")))
                {
                    continue;
                }
                if wide {
                    body=body.replace("if constexpr (ac_detail::io::is_modint_v<T>)",
                        "if constexpr (same_as<T, __int128> || same_as<T, unsigned __int128>) {\n        write_wide(os, x);\n    } else if constexpr (ac_detail::io::is_modint_v<T>)");
                }
            }
            code.push_str(&body);
        }
        if !unit.names.is_disjoint(&operations) {
            if body.contains("vector<vector<T>>") && !operations.contains("print_fixed") {
                continue;
            }
            let private = body.replace("::print(", "::kuma_gen_stream::print(");
            prefix_code(&private, &mut functions, "emit_", |_, name, tail| {
                matches!(name, "print" | "pr" | "println" | "print_fixed") && tail.starts_with('(')
            });
        }
    }
    code.push_str("}\n");
    code.push_str(&functions);
    code.push_str("}\n");
    qualify(&code, &mut stream);
    items.extend(
        operations
            .into_iter()
            .map(|s| s.trim_start_matches(':').to_owned()),
    );
    Ok((stream, items))
}
