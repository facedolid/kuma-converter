//! Map the exact spellings used in Kuma's checked C++ expressions. Only
//! references that pass the lexical guards in runtime::rename arrive here.
use super::{any, word, Names};

const PUBLIC: &str = "sorted_by count_by group_by range_min range_max range_minmax
    sort_unique sorted_copy compress transpose ceil_div floor_div mex positions frequencies
    between ExactInt128Sum merge_interval_pairs INF EPS PI eq sgn";
const PRIVATE: &str = "kuma_rounded_division kuma_wrap checked_ll checked_add_i128
    checked_mul_i128 checked_integer_power kuma_record_fields_own_values
    validate_ordered_finite positions_impl frequencies_impl prefix_scan_values prefix_scan_range";
const INDEX: &str = "lower_bound_idx upper_bound_idx find_idx rfind_idx find_if_idx find_if_not_idx
    adjacent_find_idx partition_point_idx min_element_idx max_element_idx minmax_element_idx
    is_sorted_until_idx search_n_idx argsort";
const PRIVATE_INDEX: &str = "checked_find_last_index";
const RANGES: &str =
    "binary_search is_sorted is_partitioned equal is_permutation lexicographical_compare";

fn member(list: &str, name: &str) -> bool {
    list.split_ascii_whitespace().any(|s| s == name)
}

pub(super) fn supports(name: &str) -> bool {
    [PUBLIC, PRIVATE, INDEX, PRIVATE_INDEX]
        .iter()
        .any(|list| member(list, name))
}

/// Return the number of bytes to skip, the new namespace and the original name.
pub(super) fn reference(tail: &str) -> Option<(usize, &'static str, &str)> {
    let global = tail.strip_prefix("::")?;
    let private = global.strip_prefix("ac_detail::");
    let nested = private.and_then(|s| s.strip_prefix("algorithm::"));
    let rest = nested.or(private).unwrap_or(global);
    let name = rest.split(|c| !word(c)).next()?;
    let ns = if nested.is_some() {
        matches!(name, "ExactInt128Sum" | "merge_interval_pairs").then_some("::kuma_rt::")?
    } else if private.is_some() {
        (member(PRIVATE, name) || member(PRIVATE_INDEX, name)).then_some("::kuma_rt::")?
    } else if member(RANGES, name) {
        "::std::ranges::"
    } else {
        (member(PUBLIC, name) || member(INDEX, name)).then_some("::kuma_rt::")?
    };
    Some((tail.len() - rest.len() + name.len(), ns, name))
}

pub(super) fn select(needed: &mut Names, external: &Names) -> Names {
    if any(needed, INDEX) || any(needed, PRIVATE_INDEX) {
        needed.insert("checked_range_index".into());
    }
    let mut selected: Names = needed.iter().filter(|s| supports(s)).cloned().collect();
    if any(&selected, "eq sgn") {
        selected.extend(["sgn".into(), "EPS".into()]);
    }
    if external.contains("CheckedSparseTable") {
        selected.insert("validate_ordered_finite".into());
    }
    if selected.contains("prefix_scan_values") {
        selected.insert("prefix_scan_range".into());
    }
    if selected.contains("frequencies") {
        selected.extend(["frequencies_impl".into(), "validate_ordered_finite".into()]);
    }
    if selected.contains("frequencies_impl") {
        selected.insert("kuma_record_fields_own_values".into());
    }
    if any(&selected, "sorted_by count_by group_by") {
        selected.extend([
            "kuma_record_fields_own_values".into(),
            "validate_ordered_finite".into(),
        ]);
    }
    if selected.contains("positions") {
        selected.insert("positions_impl".into());
    }
    selected
}
