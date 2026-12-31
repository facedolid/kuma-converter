//! Select the standalone runtime in dependency order. Ok(None) asks the
//! caller to try full declaration selection. A missing required header or a
//! provider error must propagate to the caller.
use super::{
    acl, algorithm, any, axis, checked_helpers, code_mask, declarations, direct_feature, headers,
    modint, prefix, qualified, refactor, rename, sequence, standard_includes, stock, word, Context,
    Headers, Names, CHECKED, ENTRY, PROVIDERS, STOCK,
};

fn needs_full_runtime(features: &Names) -> bool {
    any(
        features,
        "STOCK_OUTPUT STOCK_VECTOR_PRINT MIXED_SLICE_COPY SORTED_LIST_SLICE",
    ) || (features.contains("RANGE_SLICE") && !features.contains("INTEGER_RANGE"))
        || features.iter().any(|feature| {
            !headers::supports(feature)
                && !crate::emit::iterator::supports(feature)
                && !STOCK.iter().any(|(k, _)| k == feature)
        })
}

// Inspect the masked text before ACL and radix rewriting change generated code.
fn requested_helpers(
    masked: &str,
    features: &Names,
    context: Context,
    axes: bool,
) -> Option<(Names, Names)> {
    let external: Names = qualified(masked, "::")
        .filter(|name| match *name {
            "kuma_gen_abs" => !features.contains("CHECKED_ABS"),
            "kuma_gen_axis_sum" => !features.contains("AXIS_SUM"),
            "kuma_gen_axis_extreme" => !features.contains("AXIS_EXTREME"),
            "KumaRectangles" | "kuma_gen_make_rectangles" => !features.contains("RECTANGLES"),
            _ => true,
        })
        .filter(|name| {
            !matches!(
                *name,
                "std"
                    | "kuma_rt"
                    | "debug"
                    | "atcoder"
                    | "kuma_gen_checked_iterator"
                    | "kuma_gen_print_arg"
            )
        })
        .map(str::to_owned)
        .collect();
    if context != Context::Libraries && !external.is_empty() {
        return None;
    }
    let mut needed: Names = qualified(masked, "kuma_rt::").map(str::to_owned).collect();
    if axes {
        needed.remove("axis");
    }
    if features.contains("RECTANGLES") {
        needed.remove("KumaRectangles");
        needed.remove("kuma_gen_make_rectangles");
    }
    // Other split overloads rely on the original split_edges in ac_io.hpp.
    if needed.remove("split_edges")
        && (!needed.contains("split_words")
            || masked.match_indices("::split").any(|(pos, _)| {
                let suffix = &masked[pos + "::split".len()..];
                !suffix
                    .strip_prefix("_into")
                    .unwrap_or(suffix)
                    .starts_with(word)
            }))
    {
        return None;
    }
    Some((external, needed))
}

fn supported_helpers(needed: &Names, features: &mut Names) -> bool {
    for helper in needed {
        if let Some(feature) = direct_feature(helper) {
            if !features.contains(feature) {
                return false;
            }
            continue;
        }
        match helper.as_str() {
            "i128" | "u128" => continue,
            "parse_decimal" => {
                features.insert("STOCK_READ".into());
                continue;
            }
            "sequence_length" | "bounded_sequence_length" => {
                features.insert("VIEW_LENGTH".into());
                continue;
            }
            "checked_input_dimension" => {
                features.insert("STOCK_INPUT_DIMENSION".into());
                continue;
            }
            "checked_vector_index" => {
                features.insert("STOCK_VECTOR_INDEX".into());
                continue;
            }
            n if algorithm::supports(n)
                || CHECKED
                    .split_ascii_whitespace()
                    .chain(refactor::DIRECT_CHECKED.split_ascii_whitespace())
                    .any(|s| s == n)
                || PROVIDERS.iter().any(|(k, _)| *k == n) =>
            {
                continue
            }
            _ => return false,
        }
    }
    true
}

// Algorithm selection can add dependencies to the checked helper bodies.
// Keep that step ahead of feature completion and stock overload emission.
fn adapt_helpers(
    headers: &Headers,
    features: &Names,
    checked: &mut String,
    needed: &mut Names,
    external: &Names,
) -> Result<Names, String> {
    if features.contains("STOCK_ASSOCIATIVE_READ") {
        let header = headers
            .get("kuma_associative_input.hpp")
            .ok_or("未確認のヘッダです kuma_associative_input.hpp")?;
        for unit in declarations(header, false)? {
            if unit.names.contains("read_counted_associative") {
                checked.push_str(&unit.text);
            }
        }
    }
    for name in [
        "checked_ll",
        "validate_ordered_finite",
        "checked_range_index",
    ] {
        let old = format!("::ac_detail::{name}(");
        if checked.contains(&old) {
            needed.insert(name.into());
            *checked = checked.replace(&old, &format!("::kuma_rt::{name}("));
        }
    }
    let mut selected = algorithm::select(needed, external);
    sequence::adapt(checked, needed, &mut selected);
    if needed.iter().any(|name| {
        name.contains("prefix") || name.starts_with("Prefix") || name == "checked_range_sum3d"
    }) {
        selected.extend(prefix::helpers(needed, checked));
    }
    modint::adapt(checked, needed, headers)?;
    Ok(selected)
}

fn complete_features(
    checked: &str,
    needed: &Names,
    features: &mut Names,
    print_kinds: &Names,
) -> bool {
    if any(needed, "numeric_cast checked_u128_to_signed") {
        features.insert("INTEGRAL_CAST".into());
    }
    if needed.contains("sequence_algorithm_range")
        || checked.split(|c| !word(c)).any(|s| s == "Range")
    {
        features.insert("INTEGER_RANGE".into());
    }
    if checked.contains("sequence_length(")
        || any(
            needed,
            "checked_prefix_sum_values checked_crt checked_range_mex",
        )
    {
        features.insert("VIEW_LENGTH".into());
    }
    if checked.contains("ac_detail::") {
        return false;
    }
    if checked.contains("checked_vector_index(") {
        features.insert("STOCK_VECTOR_INDEX".into());
    }
    if any(needed, "checked_input_padding checked_input_shape") {
        features.insert("STOCK_INPUT_DIMENSION".into());
    }
    if any(needed, "read_vec read_mat read_mat3")
    || any(
        features,
        "STOCK_READ_ALL STOCK_PAIR_READ STOCK_ARRAY_READ STOCK_OPTIONAL_READ STOCK_POINT_READ STOCK_FIXED_MODINT_READ",
    )
{
    features.insert("STOCK_READ".into());
}
    if any(needed, "read_line read_all_lines discard_line") || features.contains("STOCK_READ_ALL") {
        features.insert("STOCK_CHECK_INPUT".into());
    }
    if any(
    features,
    "STOCK_PRINT STOCK_TUPLE_PRINT STOCK_MATRIX_PRINT STOCK_BOOL_PROXY_PRINT STOCK_WINDOW_ROW_PRINT STOCK_MAP_PRINT",
) {
    features.insert("STOCK_OUTPUT".into());
}
    if any(features, "STOCK_PRINT STOCK_MATRIX_PRINT")
        && (!features.contains("STOCK_PRINT")
            || any(
                print_kinds,
                "vec array set multiset deque list unordered_set",
            ))
    {
        features.insert("STOCK_VECTOR_PRINT".into());
    }
    true
}

fn stock_body(
    masked: &str,
    needed: &Names,
    features: &mut Names,
    wide: bool,
    wide_container: bool,
) -> String {
    let integer_read = features.remove("STOCK_UNSIGNED_READ")
        || ((wide_container || needed.contains("i128")) && features.contains("STOCK_READ"));
    if integer_read || features.contains("STOCK_LD_READ") {
        features.extend(["STOCK_READ".into(), "STOCK_CHECK_INPUT".into()]);
    }
    let mut body = String::new();
    if wide {
        body.push_str("using i128 = __int128; using u128 = unsigned __int128;\n");
    }
    let wide_print = wide && features.contains("STOCK_PRINT");
    for &(name, cpp) in STOCK {
        if features.contains(name) {
            // The tuple writer can be an explicit request. Otherwise emit
            // each overload just before its first dependent writer.
            if name == "STOCK_MAP_PRINT" && !features.contains("STOCK_TUPLE_PRINT") {
                body.push_str(stock::TUPLE_PRINT);
            }
            if matches!(name, "STOCK_MATRIX_PRINT" | "STOCK_PRINT")
                && features.remove("STOCK_VECTOR_PRINT")
            {
                body.push_str(stock::VECTOR_PRINT);
            }
            body.push_str(cpp);
            // Overloads must precede generic tuple and container writers.
            if name == "STOCK_OUTPUT" && wide_print {
                body.push_str(crate::stream::WIDE_OUTPUT);
                body.push_str(stock::INTEGER_OUTPUT);
            }
        }
    }
    if integer_read || needed.contains("parse_decimal") {
        body.push_str(stock::DECIMAL_INPUT);
    }
    if integer_read {
        body.push_str(stock::INTEGER_INPUT);
    }
    if wide && !wide_print && masked.contains("::debug::trace_impl_named") {
        body.push_str(crate::stream::WIDE_OUTPUT);
    }
    if needed.contains("debug_print") {
        body = stock::debug_writer(&body);
    }
    for &(name, cpp) in PROVIDERS {
        if needed.contains(name) {
            body.push_str(cpp);
        }
    }
    body
}

pub(crate) fn standalone(
    generated: &str,
    features: &Names,
    print_kinds: &Names,
    headers: &Headers,
    context: Context,
) -> Result<Option<(String, Headers, Names)>, String> {
    if needs_full_runtime(features) {
        return Ok(None);
    }
    let pure = context == Context::Pure;
    let mut generated = rename(generated, pure);
    let masked = code_mask(&generated);
    let axes = any(features, "AXIS_SUM AXIS_EXTREME");
    let Some((external, mut needed)) = requested_helpers(&masked, features, context, axes) else {
        return Ok(None);
    };
    let Some(acl) = acl::prepare(&mut generated, &masked, &mut needed, &external) else {
        return Ok(None);
    };
    let mut features = features.clone();
    features.insert("STOCK_INIT".into());
    let Some(radix) = refactor::radix_calls(pure, &features, &mut needed, &masked) else {
        return Ok(None);
    };
    // The graph-path adapter also rewrites its checked chmin call.
    if external.contains("CheckedFloydWarshall") {
        needed.insert("checked_integer_extreme_update".into());
    }
    let dynamic = needed.contains("DynamicModint");
    if dynamic && features.contains("WINDOWS_VIEW") {
        needed.insert("WindowModulus".into());
    }
    // These wrappers are definitions in the checked program itself. The
    // wide accumulator also needs the exact 128-bit read/write overloads.
    let wide_container = any(&features, "WIDE_RANGE_ADD WIDE_FENWICK");
    if wide_container {
        for name in ["WideRangeAdd", "WideFenwick", "WideIntegerSum"] {
            needed.remove(name);
        }
    }
    let wide = wide_container || any(&needed, "i128 u128");
    if !supported_helpers(&needed, &mut features) {
        return Ok(None);
    }
    if needed.contains("YN") {
        needed.insert("answer".into());
    }
    // These rank operations test tuple ownership inside a selected helper.
    if any(&needed, "kth_by kth_view") {
        needed.insert("is_tuple".into());
    }
    let Some(mut checked) = checked_helpers(headers, &mut needed)? else {
        return Ok(None);
    };
    let mut selected = adapt_helpers(headers, &features, &mut checked, &mut needed, &external)?;
    let algorithms = prefix::algorithms(headers, &selected)?;
    if !complete_features(&checked, &needed, &mut features, print_kinds) {
        return Ok(None);
    }
    let mut body = stock_body(&masked, &needed, &mut features, wide, wide_container);
    body.push_str(&algorithms);
    body.push_str(&refactor::radix(headers, &radix)?);
    selected.extend(radix);
    if axes {
        body.push_str(&axis::providers(headers, &features, &mut selected)?);
    }
    body.push_str(&acl.providers(headers, &mut selected)?);
    body.push_str(&checked);
    if features.contains("STOCK_READ") {
        if dynamic {
            body.push_str(modint::DYNAMIC_READ);
        }
        if qualified(&masked, "atcoder::").any(|name| matches!(name, "dynamic_modint" | "modint")) {
            modint::acl_dynamic_read(&mut body);
        }
    }
    let mut header = standard_includes(&(masked + &body));
    acl.includes(&needed, &mut header);
    let mut supplied = Headers::new();
    for (name, body) in headers::select(&features, headers)? {
        header.push_str(&format!("#include \"{name}\"\n"));
        let body = if pure && name == "kuma_windows.hpp" {
            refactor::window_header(&body, &needed)?
        } else {
            body
        };
        supplied.insert(name, body);
    }
    header.push_str("namespace kuma_rt {\n");
    header.push_str(&body);
    header.push_str("}\n");
    supplied.insert(ENTRY.into(), header);
    Ok(Some((generated, supplied, selected)))
}
