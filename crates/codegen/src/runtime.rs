//! Small standalone runtime for checked I/O and selected sequence helpers.
//! Missing features and external lookups defer to full declaration selection.
mod acl;
pub(crate) use acl::NUMBER_ONLY;
mod algorithm;
mod axis;
mod headers;
mod modint;
mod prefix;
mod refactor;
mod sequence;
mod stock;

use crate::declarations::{declarations, declarations_matching};
use crate::lex::{code_mask, non_code};
use crate::providers::{Headers, ENTRY};
use crate::select::Names;

const CHECKED: &str = "error count dimension checked_input_padding checked_input_shape
    read_vec read_mat read_mat3 read_line read_line_after_whitespace read_line_as
    read_all_lines read_all_lines_as discard_line pop_back sort
    count_matching any_matching all_matching reverse reversed algorithm_bounds
    checked_ordered_rows checked_view_index checked_view_adjacent_index associative_from_rows dict_from_rows dict_get
    numeric_cast checked_u128_to_signed checked_u128_arithmetic compare_u128_integers checked_integer_extreme_update
    checked_prefix_value checked_prefix_tuple_difference checked_prefix_sum_values checked_prefix_sum
    wide_prefix_integer PrefixTotal prefix_result checked_prefix_sum2d prefix_rectangle checked_prefix_endpoint
    Prefix2D checked_prefix_sum3d checked_range_sum3d
    suffix_array_bytes z_algorithm_bytes lcp_array_bytes suffix_array_ints z_algorithm_ints
    lcp_array_ints checked_suffix_upper checked_lcp_offsets acl_sequence_length sequence_as_vector
    DynamicModint checked_mint_raw WindowModulus ModulusBound validate_current_modints
    is_tuple is_optional take_sequence_element forward_values ForwardValues sequence_algorithm_range
    checked_crt checked_crt_size check_convolution_modulus convolution_mod_ntt_limit convolution_length_fits
    convolution_mod_crt checked_convolution_mod_runtime checked_convolution_mod checked_convolution_mod_mint
    checked_convolution_ll checked_convolution998_mint CheckedRangeStorage CheckedSccGraph CheckedTwoSat
    SequenceSetOperation sequence_set_operation sequence_is_sorted sequence_merge
    sequence_includes sequence_replace_copy sequence_remove_copy sequence_partial_sort_copy
    sequence_copy sequence_copy_if sequence_copy_to sequence_copy_within validate_copy_row_widths
    sequence_move_to sequence_move_within sequence_move_interval sequence_transform
    checked_search_interval checked_reorder_interval sequence_partition sequence_partition_copy
    sequence_rotate sequence_rotate_copy sequence_reverse_copy sequence_reorder_interval_copy
    is_index_edit_sequence sequence_sort sort_range reverse_range sequence_search_n_idx
    BoundKind checked_view_binary_search checked_view_bound checked_view_contains
    checked_view_partition
    fold sequence_fold sequence_fold_order checked_prefix_scan_range prefix_scan_sequence
    checked_range_mex checked_run_length_decode
    RangeExtrema range_extrema checked_range_span checked_view_extrema checked_range_axis_sum
    checked_range_axis_extreme ExtremaNumber ExtremaProjection CheckedExtremaProjection
    projected_extreme_position projected_extreme_index projected_extreme_range_value
    projected_extreme_value
    kth_rank kth_offset kth_owned_key kth_by kth_view
    BorrowedPairwiseView CollectionInteger CombinationIndicesView CombinationsView
    kuma_mask_integral mask_reject_negative mask_has_bit mask_bit_count SetBitsView SubmasksView
    mask_set_bits mask_submasks";
const ACL_STRING: &str = "suffix_array_bytes z_algorithm_bytes lcp_array_bytes
    suffix_array_ints z_algorithm_ints lcp_array_ints";
const PROVIDERS: &[(&str, &str)] = &[
    ("map", stock::MAP),
    ("filter", stock::FILTER),
    ("kuma_reduce", stock::KUMA_REDUCE),
    ("kuma_sum_cast", stock::KUMA_SUM_CAST),
    ("run_length_encode", stock::RUNS),
    ("is_chars", stock::CHARS),
    ("checked_range_index", stock::RANGE_INDEX),
    ("fast_io", stock::FAST_IO),
    ("answer", stock::ANSWER),
    ("YN", stock::YN),
    ("split_words", stock::SPLIT_WORDS),
];

fn any(names: &Names, words: &str) -> bool {
    words
        .split_ascii_whitespace()
        .any(|word| names.contains(word))
}

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

fn qualified<'a>(text: &'a str, namespace: &'a str) -> impl Iterator<Item = &'a str> {
    text.match_indices(namespace).filter_map(move |(i, _)| {
        let prefix = &text[..i];
        if prefix.ends_with(word) || (namespace == "::" && prefix.ends_with([':', '>'])) {
            return None;
        }
        text[i + namespace.len()..]
            .split(|c| !word(c))
            .next()
            .filter(|s| !s.is_empty())
    })
}

// Only rewrite exact runtime references in code, never the original spelling
// inside a user's literal or a #line filename.
fn rename(generated: &str, pure: bool) -> String {
    const REFS: &[(&str, &str)] = &[
        (
            "::ac_detail::nested_sum::kuma_reduce",
            "::kuma_rt::kuma_reduce",
        ),
        (
            "::ac_detail::nested_sum::kuma_sum_cast",
            "::kuma_rt::kuma_sum_cast",
        ),
        (
            "::ac_detail::nested_sum::rectangular",
            "::kuma_rt::axis::rectangular",
        ),
        (
            "::ac_detail::nested_sum::axis_sum_impl",
            "::kuma_rt::axis::axis_sum_impl",
        ),
        (
            "::ac_detail::io::is_range_v<std::remove_cvref_t<decltype(value)>>",
            "::kuma_rt::axis::is_range_v<std::remove_cvref_t<decltype(value)>>",
        ),
        (
            "::axis_min<Axis>(values)",
            "::kuma_rt::axis::axis_extreme_impl<Axis>(values, std::less<>{})",
        ),
        (
            "::axis_max<Axis>(values)",
            "::kuma_rt::axis::axis_extreme_impl<Axis>(values, std::greater<>{})",
        ),
        ("::split_edges", "::kuma_rt::split_edges"),
        ("::kuma_rt::cpp_map", "::kuma_rt::map"),
        ("::kuma_rt::cpp_filter", "::kuma_rt::filter"),
        ("kuma_rt::cpp_map", "kuma_rt::map"),
        ("kuma_rt::cpp_filter", "kuma_rt::filter"),
        ("std::optional<::i128>", "std::optional<__int128>"),
        (
            "::ac_detail::prime_detail::pow_mod_u64",
            "::kuma_rt::pow_mod_u64",
        ),
        (
            "::ac_detail::int128_io::parse_u128",
            "::kuma_rt::parse_decimal",
        ),
        ("::i128", "::kuma_rt::i128"),
        ("::u128", "::kuma_rt::u128"),
        ("::run_length_encode", "::kuma_rt::run_length_encode"),
        ("::is_chars", "::kuma_rt::is_chars"),
        (
            "::ac_detail::checked_range_index",
            "::kuma_rt::checked_range_index",
        ),
        (
            "::split_into<std::vector<std::string>>",
            "::kuma_rt::split_words",
        ),
        ("::fast_io", "::kuma_rt::fast_io"),
        ("::pow_mod", "::atcoder::pow_mod"),
        ("::inv_mod", "::atcoder::inv_mod"),
        ("::convolution998", "::kuma_rt::convolution998"),
        ("::YN", "::kuma_rt::YN"),
        ("::Yes", "::kuma_rt::answer<true, false>"),
        ("::No", "::kuma_rt::answer<false, false>"),
        ("::YES", "::kuma_rt::answer<true, true>"),
        ("::NO", "::kuma_rt::answer<false, true>"),
    ];
    let extra = if pure { refactor::PURE_RENAME } else { &[] };
    let mut result = String::with_capacity(generated.len());
    let mut last = 0;
    let mut rewrite = |start, end| {
        let part = &generated[last..start];
        let mut copied = 0;
        for (i, _) in part.match_indices([':', 'k', 's']) {
            if i < copied || part[..i].ends_with(word) || part[..i].ends_with([':', '>']) {
                continue;
            }
            let tail = &part[i..];
            if let Some(&(from, to)) = REFS.iter().chain(extra).find(|(name, _)| {
                tail.strip_prefix(name)
                    .is_some_and(|s| !s.starts_with(word))
            }) {
                result.push_str(&part[copied..i]);
                result.push_str(to);
                copied = i + from.len();
            } else if let Some((length, namespace, name)) = algorithm::reference(tail) {
                result.push_str(&part[copied..i]);
                result.push_str(namespace);
                result.push_str(name);
                copied = i + length;
            }
        }
        result.push_str(&part[copied..]);
        result.push_str(&generated[start..end]);
        last = end;
    };
    non_code(generated, &mut rewrite);
    rewrite(generated.len(), generated.len());
    result
}

fn checked_helpers(headers: &Headers, needed: &mut Names) -> Result<Option<String>, String> {
    if !any(needed, CHECKED) && !any(needed, refactor::DIRECT_CHECKED) {
        return Ok(Some(String::new()));
    }
    let Some(header) = headers.get(ENTRY) else {
        return Ok(None);
    };
    // A helper may need other checked helpers, even when the original source
    // never mentions them. Retain the full set of possible dependencies.
    let candidates: Names = CHECKED
        .split_ascii_whitespace()
        .chain(refactor::DIRECT_CHECKED.split_ascii_whitespace())
        .map(str::to_owned)
        .collect();
    let mut units = declarations_matching(header, false, &|names| !names.is_disjoint(&candidates))?;
    units.retain_mut(refactor::checked_unit);
    loop {
        let before = needed.len();
        for unit in &units {
            if !unit.names.is_disjoint(needed) {
                needed.extend(
                    CHECKED
                        .split_ascii_whitespace()
                        .filter(|n| unit.uses.contains(*n))
                        .map(str::to_owned),
                );
            }
        }
        if needed.len() == before {
            break;
        }
    }
    if CHECKED
        .split_ascii_whitespace()
        .chain(refactor::DIRECT_CHECKED.split_ascii_whitespace())
        .any(|n| needed.contains(n) && !units.iter().any(|u| u.names.contains(n)))
    {
        return Ok(None);
    }
    let body: String = units
        .into_iter()
        .filter(|u| !u.names.is_disjoint(needed))
        .map(|u| u.text)
        .collect();
    Ok(Some(prefix::qualify(&body, false, false)))
}

fn standard_includes(code: &str) -> String {
    let symbols: Names = qualified(code, "std::").map(str::to_owned).collect();
    let mut headers: std::collections::BTreeSet<_> = "algorithm bit cmath concepts cstdint functional iostream iterator limits numeric stdexcept string tuple type_traits utility"
        .split_ascii_whitespace().collect();
    for header in "array bitset deque list map optional queue ranges set span stack string_view unordered_set unordered_map variant vector numbers".split_ascii_whitespace() {
        if symbols.contains(header) { headers.insert(header); }
    }
    for (header, names) in [
        ("new", "bad_alloc bad_array_new_length"),
        ("typeinfo", "bad_cast bad_typeid"),
        ("exception", "bad_exception"),
        ("compare", "strong_ordering"),
        ("map", "multimap"),
        ("optional", "nullopt"),
        ("queue", "priority_queue"),
        ("ranges", "views"),
        ("set", "multiset"),
        ("unordered_set", "unordered_multiset"),
        ("unordered_map", "unordered_multimap"),
        ("variant", "monostate"),
        (
            "memory",
            "make_shared make_unique shared_ptr unique_ptr addressof",
        ),
        (
            "random",
            "mt19937_64 mt19937 uniform_int_distribution random_device",
        ),
        ("iomanip", "setprecision setw setfill"),
        ("locale", "use_facet ctype"),
        ("sstream", "ostringstream istringstream"),
    ] {
        if any(&symbols, names) {
            headers.insert(header);
        }
    }
    if code.contains("assert(") {
        headers.insert("cassert");
    }
    headers
        .into_iter()
        .map(|h| format!("#include <{h}>\n"))
        .collect()
}

// Input and output helpers are ordered like tools/kuma/runtime.py. The vector
// and matrix readers use the checked header rather than their stock versions.
const STOCK: &[(&str, &str)] = &[
    ("CHECKED_ABS", ""),
    ("POWER", ""),
    ("AXIS_SUM", ""),
    ("AXIS_EXTREME", ""),
    ("RECTANGLES", ""),
    ("GRID_DISTANCE", ""),
    ("FIND_SUBGRID", ""),
    ("EXPAND_AT", ""),
    ("WIDE_RANGE_ADD", ""),
    ("WIDE_FENWICK", ""),
    ("STOCK_INIT", stock::INIT),
    ("STOCK_READ", stock::READ),
    ("STOCK_UNSIGNED_READ", ""),
    ("STOCK_CHECK_INPUT", stock::CHECK_INPUT),
    ("STOCK_PAIR_READ", stock::PAIR_READ),
    ("STOCK_ARRAY_READ", stock::ARRAY_READ),
    ("STOCK_OPTIONAL_READ", stock::OPTIONAL_READ),
    ("STOCK_READ_ALL", stock::READ_ALL),
    ("STOCK_LD_READ", stock::LD_READ),
    ("STOCK_POINT_READ", stock::POINT_READ),
    ("STOCK_FIXED_MODINT_READ", modint::FIXED_READ),
    ("STOCK_ASSOCIATIVE_READ", ""),
    ("STOCK_INPUT_DIMENSION", stock::INPUT_DIMENSION),
    ("STOCK_VECTOR", ""),
    ("STOCK_MATRIX", ""),
    ("STOCK_RANGE_BOUND", stock::RANGE_BOUND),
    ("STOCK_HAS_INDEX", stock::HAS_INDEX),
    ("STOCK_INDEX", stock::INDEX),
    ("STOCK_VECTOR_INDEX", stock::VECTOR_INDEX),
    ("STOCK_UNSIGNED_CAST", stock::UNSIGNED_CAST),
    ("STOCK_OUTPUT", stock::OUTPUT),
    ("STOCK_TUPLE_PRINT", stock::TUPLE_PRINT),
    ("STOCK_WINDOW_ROW_PRINT", stock::WINDOW_ROW_PRINT),
    ("STOCK_MATRIX_PRINT", stock::MATRIX_PRINT),
    ("STOCK_MAP_PRINT", stock::MAP_PRINT),
    ("STOCK_BOOL_PROXY_PRINT", stock::BOOL_PROXY_PRINT),
    ("STOCK_PRINT", stock::PRINT),
];

// Helpers named directly by a checked emitter have unambiguous providers.
// Type-dependent features (e.g. tuple printing) still come from sema.
fn direct_feature(name: &str) -> Option<&'static str> {
    Some(match name {
        "power_m8" => "POWER",
        "checked_find_subgrid" => "FIND_SUBGRID",
        "checked_expand_at" => "EXPAND_AT",
        "checked_grid_bfs_dist_if" => "GRID_DISTANCE",
        "init" => "STOCK_INIT",
        "read" => "STOCK_READ",
        "check_input" => "STOCK_CHECK_INPUT",
        "read_vec" => "STOCK_VECTOR",
        "read_mat" | "checked_input_shape" => "STOCK_MATRIX",
        "read_all" => "STOCK_READ_ALL",
        "print" | "debug_print" | "PrintOptions" => "STOCK_PRINT",
        "range_bound" => "STOCK_RANGE_BOUND",
        "checked_index" => "STOCK_INDEX",
        "has_index" => "STOCK_HAS_INDEX",
        "checked_unsigned_cast" => "STOCK_UNSIGNED_CAST",
        "WindowsView" | "check_window_binding" | "checked_window_binding_width" => "WINDOWS_VIEW",
        "zip" => "EAGER_ZIP",
        "enumerate" => "EAGER_ENUMERATE",
        "EnumerateView" => "ENUMERATE_VIEW",
        "ZipView" => "ZIP_VIEW",
        "ProductView" => "PRODUCT_VIEW",
        "checked_enumerate_start" => "ENUMERATE_START",
        "zip_longest" => "ZIP_LONGEST",
        "Range" | "range" | "range_args" => "INTEGER_RANGE",
        "slice" => "SLICE_COPY",
        "slice_argument" | "slice_bounds" => "SLICE_BOUNDS",
        "assign_slice" => "SLICE_ASSIGNMENT",
        "range_slice" => "RANGE_SLICE",
        "slice_view" => "VIEW_SLICE",
        "checked_integral_cast" => "INTEGRAL_CAST",
        "read_counted_associative" => "STOCK_ASSOCIATIVE_READ",
        "read_linear_container" => "STOCK_LINEAR_CONTAINER_READ",
        "SetPriorityOrder" => "HEAP_ORDER",
        "append_checked_heap" => "HEAP_BATCH",
        _ => return None,
    })
}

/// Fill gaps in CheckedUnit metadata for explicit helper references only.
/// Called before any native C++ slots are restored. Comments, string data
/// and #line filenames never select a provider.
pub(crate) fn complete_checked_features(generated: &str, features: &mut Names) {
    let masked = code_mask(generated);
    features.extend(
        qualified(&masked, "kuma_rt::")
            .filter(|name| {
                !matches!(
                    *name,
                    // A shaped multi-column input calls read<T> inside its
                    // loop without selecting the standalone reader. Only a
                    // checked STOCK_READ effect can authorize that provider.
                    "init"
                        | "read"
                        | "read_counted_associative"
                        // Deque and matrix access use the same helper as
                        // vectors. Only sema knows whether STOCK_INDEX applies.
                        | "checked_index"
                        | "power_m8"
                        | "checked_find_subgrid"
                        | "checked_expand_at"
                        | "checked_grid_bfs_dist_if"
                )
            })
            .filter_map(direct_feature)
            .map(str::to_owned),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Context {
    Pure,
    Mixed,
    Libraries,
}

pub(crate) fn standalone(
    generated: &str,
    features: &Names,
    print_kinds: &Names,
    headers: &Headers,
    context: Context,
) -> Result<Option<(String, Headers, Names)>, String> {
    if any(
        features,
        "STOCK_OUTPUT STOCK_VECTOR_PRINT MIXED_SLICE_COPY SORTED_LIST_SLICE",
    ) || (features.contains("RANGE_SLICE") && !features.contains("INTEGER_RANGE"))
        || features.iter().any(|feature| {
            !headers::supports(feature)
                && !crate::emit::iterator::supports(feature)
                && !STOCK.iter().any(|(k, _)| k == feature)
        })
    {
        return Ok(None);
    }
    let pure = context == Context::Pure;
    let mut generated = rename(generated, pure);
    let masked = code_mask(&generated);
    let external: Names = qualified(&masked, "::")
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
                "std" | "kuma_rt" | "debug" | "atcoder" | "kuma_gen_checked_iterator"
            )
        })
        .map(str::to_owned)
        .collect();
    if context != Context::Libraries && !external.is_empty() {
        return Ok(None);
    }
    let mut needed: Names = qualified(&masked, "kuma_rt::").map(str::to_owned).collect();
    let axes = any(features, "AXIS_SUM AXIS_EXTREME");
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
        return Ok(None);
    }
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
    for helper in &needed {
        if let Some(feature) = direct_feature(helper) {
            if !features.contains(feature) {
                return Ok(None);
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
            _ => return Ok(None),
        }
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
            checked = checked.replace(&old, &format!("::kuma_rt::{name}("));
        }
    }
    let mut selected = algorithm::select(&mut needed, &external);
    sequence::adapt(&mut checked, &needed, &mut selected);
    if needed.iter().any(|name| {
        name.contains("prefix") || name.starts_with("Prefix") || name == "checked_range_sum3d"
    }) {
        selected.extend(prefix::helpers(&needed, &mut checked));
    }
    modint::adapt(&mut checked, &needed, headers)?;
    let algorithms = prefix::algorithms(headers, &selected)?;
    if any(&needed, "numeric_cast checked_u128_to_signed") {
        features.insert("INTEGRAL_CAST".into());
    }
    if needed.contains("sequence_algorithm_range")
        || checked.split(|c| !word(c)).any(|s| s == "Range")
    {
        features.insert("INTEGER_RANGE".into());
    }
    if checked.contains("sequence_length(")
        || any(
            &needed,
            "checked_prefix_sum_values checked_crt checked_range_mex",
        )
    {
        features.insert("VIEW_LENGTH".into());
    }
    if checked.contains("ac_detail::") {
        return Ok(None);
    }
    if checked.contains("checked_vector_index(") {
        features.insert("STOCK_VECTOR_INDEX".into());
    }
    if any(&needed, "checked_input_padding checked_input_shape") {
        features.insert("STOCK_INPUT_DIMENSION".into());
    }
    if any(&needed, "read_vec read_mat read_mat3")
        || any(
            &features,
            "STOCK_READ_ALL STOCK_PAIR_READ STOCK_ARRAY_READ STOCK_OPTIONAL_READ STOCK_POINT_READ STOCK_FIXED_MODINT_READ",
        )
    {
        features.insert("STOCK_READ".into());
    }
    if any(&needed, "read_line read_all_lines discard_line") || features.contains("STOCK_READ_ALL")
    {
        features.insert("STOCK_CHECK_INPUT".into());
    }
    if any(
        &features,
        "STOCK_PRINT STOCK_TUPLE_PRINT STOCK_MATRIX_PRINT STOCK_BOOL_PROXY_PRINT STOCK_WINDOW_ROW_PRINT STOCK_MAP_PRINT",
    ) {
        features.insert("STOCK_OUTPUT".into());
    }
    if any(&features, "STOCK_PRINT STOCK_MATRIX_PRINT")
        && (!features.contains("STOCK_PRINT")
            || any(
                print_kinds,
                "vec array set multiset deque list unordered_set",
            ))
    {
        features.insert("STOCK_VECTOR_PRINT".into());
    }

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
