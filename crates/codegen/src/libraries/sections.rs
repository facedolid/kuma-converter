//! Narrow only the verified library sections named by the checked emitter.
use crate::declarations::declarations;
use crate::lex::{code_mask, identifiers};
use crate::providers::Headers;
use crate::select::{quoted, Names};
use std::borrow::Cow;

const MISSING: &str = "固定したヘッダと一致しません";

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn section<'a>(body: &'a str, begin: &str, end: &str) -> Result<&'a str, String> {
    let start = body.find(begin).ok_or(MISSING)?;
    let (part, _) = body[start..].split_once(end).ok_or(MISSING)?;
    Ok(part)
}

// These pinned guards have known closing lines. Do not evaluate other
// preprocessor conditions or interpret names inside arbitrary native code.
fn omit(body: &str, begin: &str, end: &str) -> Result<String, String> {
    let mut out = String::with_capacity(body.len());
    let mut lines = body.split_inclusive('\n');
    while let Some(line) = lines.next() {
        if line != begin {
            out.push_str(line);
        } else if !lines.by_ref().any(|line| line == end) {
            return Err(MISSING.into());
        }
    }
    Ok(out)
}

fn number_section(headers: &Headers, code: &str) -> Result<String, String> {
    let body = headers.get("ac_math.hpp").ok_or(MISSING)?;
    let arithmetic = section(
        body,
        "#include \"ac_arith_sum_signed.hpp\"",
        "T linear_recurrence_term(",
    )?;
    let (numbers, _) = arithmetic
        .rsplit_once("namespace ac_detail {")
        .ok_or(MISSING)?;
    let numbers = omit(numbers, "#ifndef AC_HAS_ACL\n", "#endif\n")?.replace(
        "requires io::is_range_v<Range>",
        "requires std::ranges::range<Range>",
    );
    let modint = code.match_indices("atcoder::").any(|(pos, _)| {
        !code[..pos].ends_with(word)
            && (code[pos..].starts_with("atcoder::static_modint")
                || code[pos..].starts_with("atcoder::dynamic_modint")
                || code[pos..].starts_with("atcoder::modint"))
    });
    let dynamic = code.contains("kuma_rt::DynamicModint<");
    if !modint && !dynamic {
        return omit(&numbers, "#ifdef AC_HAS_ACL\n", "#endif\n");
    }
    let traits = headers.get("ac.hpp").ok_or(MISSING)?;
    let start = traits
        .find("template <class T>\nstruct is_modint :")
        .ok_or(MISSING)?;
    let traits = &traits[start..];
    let marker = traits
        .find("inline constexpr bool is_modint_v =")
        .ok_or(MISSING)?;
    let end = marker + traits[marker..].find('\n').ok_or(MISSING)?;
    let mut result = String::from("namespace ac_detail::io {\n");
    result.push_str(&traits[..end]);
    if dynamic {
        result.push_str("\ntemplate<int Id> struct is_modint<::kuma_rt::DynamicModint<Id>> : std::true_type {};");
    }
    result.push_str("\n}\n");
    result.push_str(&numbers);
    Ok(result)
}

pub(super) fn point_writer(runtime: &str) -> String {
    if !runtime.contains("struct PrintOptions") {
        return String::new();
    }
    let output = if runtime.contains("std::ostream* output") {
        "*options.output"
    } else {
        "std::cout"
    };
    let wide = if runtime.contains("void write_wide(") {
        "if constexpr (std::same_as<T, __int128> || std::same_as<T, unsigned __int128>)
            ::kuma_rt::write_wide(out, point[i]);
        else "
    } else {
        ""
    };
    format!(
        "template<class T, std::size_t N>
void kuma_gen_write(const Point<T, N>& point, const ::kuma_rt::PrintOptions& options) {{
    auto& out = {output};
    for (std::size_t i = 0; i < N; ++i) {{
        if (i) out << ' ';
        {wide}out << point[i];
    }}
}}
"
    )
}

// A checked point-only Fenwick instantiation needs its alternative in
// conditional_t to be declared, but it does not instantiate the range tree.
fn point_fenwick(code: &str, data: &str) -> Result<Option<String>, String> {
    const POINT: &[&str] = &[
        "CheckedFenwick32<false>",
        "CheckedFenwickInteger<long long, false>",
        "CheckedFenwickInteger<unsigned int, false>",
        "CheckedFenwickInteger<unsigned long long, false>",
    ];
    let masked = code_mask(code);
    let mut rest = String::new();
    let mut last = 0;
    for (at, _) in masked.match_indices("CheckedFenwick") {
        if !masked[..at].ends_with(word) {
            if let Some(pattern) = POINT.iter().find(|&&p| masked[at..].starts_with(p)) {
                rest.push_str(&masked[last..at]);
                last = at + pattern.len();
            }
        }
    }
    if last == 0 {
        return Ok(None);
    }
    rest.push_str(&masked[last..]);
    let names = identifiers(&rest);
    if [
        "CheckedFenwickInteger",
        "CheckedFenwick32",
        "RangeFenwick",
        "FenwickIndexProduct",
        "checked_fenwick_set",
    ]
    .iter()
    .any(|&name| names.contains(name))
    {
        return Ok(None);
    }
    let mut out = String::new();
    for item in declarations(data, false)? {
        if item.names.len() == 1 && item.names.contains("RangeFenwick") {
            out.push_str("template <class T>\nclass RangeFenwick;\n");
        } else {
            out.push_str(&item.text);
        }
    }
    Ok(Some(out))
}

pub(super) fn specialize(
    generated: &str,
    narrowed: &str,
    libraries: &Names,
    checked_only: bool,
    headers: &mut Cow<'_, Headers>,
) -> Result<bool, String> {
    let numbers = libraries.contains("ac_math.hpp");
    let graph = libraries.contains("ac_graph_algorithms.hpp");
    let dfs_only = generated.contains("#define kuma_gen_dfs_only\n");
    if (numbers && !generated.contains("#define kuma_gen_number_only\n"))
        || (graph && !dfs_only && !generated.contains("#define kuma_gen_tree_only\n"))
    {
        return Ok(false);
    }
    if checked_only && libraries.len() == 1 && libraries.contains("ac_fenwick.hpp") {
        let name = "ac_fenwick.hpp";
        if let Some(data) = point_fenwick(narrowed, headers.get(name).ok_or(MISSING)?)? {
            headers.to_mut().insert(name.into(), data);
        }
    }
    let includes = |name| narrowed.split('\n').any(|line| quoted(line) == Some(name));
    if includes("ac_range.hpp") {
        let body = headers.get("ac_range.hpp").ok_or(MISSING)?;
        let end = "#endif // kuma_gen_ordered_subsequences_only";
        let trees = section(body, "namespace ac_detail {", end)?;
        let algorithms = section(
            body,
            "namespace ac_detail::algorithm {\ntemplate <class R, class Compare>",
            end,
        )?;
        let code = code_mask(generated);
        let mut range = String::new();
        if code
            .match_indices("::ac_detail::RangeAddRangeExtremum")
            .any(|(pos, name)| {
                !code[..pos].ends_with(word)
                    && !code[..pos].ends_with([':', '>'])
                    && !code[pos + name.len()..].starts_with(word)
            })
        {
            range.push_str("#include \"ac_range_add_sum.hpp\"\n");
        }
        range.push_str(&trees.replace("#endif\n// @ac-acl-end", ""));
        range.push_str(algorithms);
        headers.to_mut().insert("ac_range.hpp".into(), range);
    }
    if includes("ac_advanced.hpp") {
        let data = headers
            .get("ac_advanced.hpp")
            .ok_or(MISSING)?
            .replace("#include \"ac_swag.hpp\"\n", "");
        headers.to_mut().insert("ac_advanced.hpp".into(), data);
    }
    if numbers {
        let data = number_section(headers, &code_mask(generated))?;
        headers.to_mut().insert("ac_math.hpp".into(), data);
    }
    if graph {
        let name = "ac_graph_algorithms.hpp";
        let body = headers.get(name).ok_or(MISSING)?;
        let open = "#ifndef kuma_gen_tree_only\n";
        let close = "#endif // kuma_gen_tree_only";
        let data = if dfs_only {
            section(body, open, close)?.to_owned() + "#endif\n"
        } else {
            let tree = omit(body, open, "#endif // kuma_gen_tree_only\n")?;
            declarations(&tree, false)?
                .into_iter()
                .filter(|item| !item.text.contains("operator<<"))
                .map(|item| item.text)
                .collect()
        };
        headers.to_mut().insert(name.into(), data);
    }
    Ok(true)
}
