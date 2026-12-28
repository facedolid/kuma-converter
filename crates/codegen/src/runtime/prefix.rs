//! Adapt scalar algorithms and verified 1D, 2D and 3D prefix helpers.
use crate::declarations::declarations;
use crate::lex::non_code;
use crate::providers::Headers;
use crate::select::Names;

// Only the selected ac.hpp declarations need std qualification. Both headers
// use aliases from ac.hpp that the standalone runtime does not define.
pub(super) fn qualify(text: &str, algorithm: bool, expand_ll: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut visit = |start, end| {
        let code = &text[last..start];
        let mut pos = 0;
        let mut copied = 0;
        let separator = |c: char| c != '_' && !c.is_alphanumeric();
        for token in code.split_inclusive(separator) {
            let name = token.trim_end_matches(separator);
            let before = &code[..pos];
            let mut from = pos;
            let replacement = match name {
                "i128" | "u128" => {
                    if before.ends_with("::") {
                        from -= 2;
                    }
                    Some(if name == "i128" {
                        "__int128"
                    } else {
                        "__uint128_t"
                    })
                }
                "ll" if expand_ll => Some("long long"),
                "ull" if expand_ll && !algorithm => Some("unsigned long long"),
                "ld" if algorithm => Some("long double"),
                "vll" if algorithm => Some("std::vector<long long>"),
                "vector"
                | "map"
                | "pair"
                | "invalid_argument"
                | "size_t"
                | "overflow_error"
                | "all_of"
                | "numeric_limits"
                | "string"
                | "ranges"
                | "identity"
                | "projected"
                | "indirect_strict_weak_order"
                | "less"
                | "sort"
                | "unique"
                | "lower_bound"
                | "upper_bound"
                | "is_same_v"
                | "remove_cv_t"
                | "optional"
                | "in_place"
                | "nullopt"
                | "remove_reference_t"
                | "decay_t"
                | "is_floating_point_v"
                    if algorithm && !before.ends_with(['.', ':']) =>
                {
                    out.push_str(&code[copied..pos]);
                    out.push_str("std::");
                    copied = pos;
                    None
                }
                _ => None,
            };
            if let Some(replacement) = replacement {
                out.push_str(&code[copied..from]);
                out.push_str(replacement);
                copied = pos + name.len();
            }
            pos += token.len();
        }
        out.push_str(&code[copied..]);
        out.push_str(&text[start..end]);
        last = end;
    };
    non_code(text, &mut visit);
    visit(text.len(), text.len());
    out
}

pub(super) fn algorithms(headers: &Headers, selected: &Names) -> Result<String, String> {
    if selected.is_empty() {
        return Ok(String::new());
    }
    let header = headers.get("ac.hpp").ok_or("未確認のヘッダです ac.hpp")?;
    let mut body = String::new();
    for unit in declarations(header, true)? {
        if !selected.is_disjoint(&unit.names) {
            body.push_str(&unit.text);
        }
    }
    body = body.replace("ALL(vals)", "vals.begin(), vals.end()");
    if selected.contains("merge_interval_pairs") {
        body = body
            .replace("sort(ALL(sorted));", "sort(sorted.begin(), sorted.end());")
            .replace(
                "chmax(result.back().second, r);",
                "result.back().second = std::max(result.back().second, r);",
            );
    }
    // The checked 2D wrapper validates rectangularity in both build modes.
    let mut body = body
        .replace(
            "#ifdef LOCAL\n    assert(ac_detail::grid::rectangular(a));\n#endif\n",
            "",
        )
        .replace(
            "ac_detail::grid::rectangular3d(",
            "::kuma_rt::rectangular3d(",
        );
    if super::any(selected, "range_min range_max range_minmax") {
        body = body
            .replace("ac_detail::io::is_range_v<T>",
                     "(!std::same_as<T, std::string> && requires(const T& a) { std::begin(a); std::end(a); })")
            .replace("= begin(values);", "= std::begin(values);")
            .replace("= end(values);", "= std::end(values);");
    }
    let body = body
        .replace("ac_detail::checked_range_index(", "checked_range_index(")
        .replace("ac_detail::algorithm::range_value_t<R>",
                 "std::decay_t<decltype(*std::begin(std::declval<const R&>()))>")
        .replace("ac_detail::frequencies_impl(", "::kuma_rt::frequencies_impl(")
        .replace("ac_detail::positions_impl(", "::kuma_rt::positions_impl(")
        .replace("ac_detail::kuma_record_fields_own_values", "kuma_record_fields_own_values")
        .replace(
            "io::is_tuple_v<V> || io::is_pair_v<V>",
            "requires { typename std::tuple_size<V>::type; } && !requires { typename V::value_type; }",
        )
        .replace("::ac_detail::validate_ordered_finite", "::kuma_rt::validate_ordered_finite");
    Ok(qualify(&body, true, true))
}

pub(super) fn helpers(needed: &Names, checked: &mut String) -> Names {
    let mut selected = Names::new();
    if needed.contains("ExactInt128Sum") || needed.contains("PrefixTotal") {
        selected.insert("ExactInt128Sum".into());
    }
    let has_table = needed.contains("PrefixTotal") || needed.contains("checked_prefix_endpoint");
    if has_table {
        if needed.contains("PrefixTotal") {
            *checked = checked.replace("::ac_detail::algorithm::ExactInt128Sum", "ExactInt128Sum");
        }
        if needed.contains("checked_prefix_sum2d") {
            selected.insert("prefix_sum2d".into());
            *checked = checked.replace("::prefix_sum2d(grid)", "::kuma_rt::prefix_sum2d(grid)");
        }
        if needed.contains("checked_prefix_sum3d") || needed.contains("checked_range_sum3d") {
            selected.insert("rectangular3d".into());
            *checked = checked.replace(
                "ac_detail::grid::rectangular3d(",
                "::kuma_rt::rectangular3d(",
            );
        }
        if needed.contains("checked_prefix_sum3d") {
            selected.insert("prefix_sum3d".into());
            *checked = checked.replace("::prefix_sum3d(volume)", "::kuma_rt::prefix_sum3d(volume)");
        }
        // Preserve the evaluation order of corners in the non-integer case.
        *checked = checked
            .replace(
                "return ::range_sum(prefix, front, top, left, back, bottom, right);",
                "return prefix[back][bottom][right] - prefix[front][bottom][right]
             - prefix[back][top][right] - prefix[back][bottom][left]
             + prefix[front][top][right] + prefix[front][bottom][left]
             + prefix[back][top][left] - prefix[front][top][left];",
            )
            .replace(
                "return ::range_sum(table, r1, c1, r2, c2);",
                "if (r1 == r2 || c1 == c2) return T{};
        return table[r2][c2] - table[r1][c2] - table[r2][c1] + table[r1][c1];",
            )
            .replace(
                "::ac_detail::nested_sum::kuma_integer<T>",
                "std::integral<T>",
            );
    }
    if needed.contains("Prefix2D") {
        *checked = checked.replace(
            "ac_detail::io::is_modint_v<T>",
            "requires (T x) { x.val(); T::mod(); }",
        );
    }
    let body = checked.replace(
        "::ac_detail::prefix_sum::tuple_like_v<T>",
        "requires { typename std::tuple_size<T>::type; }",
    );
    *checked = qualify(&body, false, has_table);
    selected
}
