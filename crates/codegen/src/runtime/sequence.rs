//! Dependencies of checked sequence templates. Only the selected, verified
//! provider declarations are adapted here. User code is never an input.
use super::{word, Names};
use crate::lex::non_code;

const FORWARD: &str = "copy copy_backward copy_if partition partition_copy stable_partition
    reverse_copy rotate rotate_copy transform set_union set_symmetric_difference
    includes merge remove_copy_if replace_copy_if";

/// The wrappers in ac.hpp forward directly to the corresponding C++20
/// customization point. Preserve the surrounding checked interval logic.
fn forward_calls(body: &str) -> String {
    // non_code reports UTF-8 byte offsets. A scalar-width mask cannot
    // index the original header after non-ASCII text.
    let mut out = String::with_capacity(body.len());
    let mut last = 0;
    non_code(body, |start, end| {
        forward_code(&body[last..start], &mut out);
        out.push_str(&body[start..end]);
        last = end;
    });
    forward_code(&body[last..], &mut out);
    out
}

fn forward_code(code: &str, out: &mut String) {
    let mut cursor = 0;
    for (start, _) in code.match_indices("::") {
        let prefix = &code[..start];
        if prefix.ends_with(word) || prefix.ends_with([':', '>']) {
            continue;
        }
        let rest = &code[start + 2..];
        let name = rest.split(|c| !word(c)).next().unwrap_or_default();
        if rest[name.len()..].starts_with('(')
            && FORWARD.split_ascii_whitespace().any(|s| s == name)
        {
            out.push_str(&code[cursor..start]);
            out.push_str("std::ranges::");
            cursor = start + 2;
        }
    }
    out.push_str(&code[cursor..]);
}

pub(super) fn adapt(checked: &mut String, needed: &Names, selected: &mut Names) {
    if checked.is_empty() {
        return;
    }
    for (feature, provider, from, to) in [
        (
            "checked_prefix_scan_range",
            "prefix_scan_range",
            "::ac_detail::prefix_scan_range<",
            "::kuma_rt::prefix_scan_range<",
        ),
        (
            "checked_range_span",
            "range_minmax",
            "::range_minmax(values)",
            "::kuma_rt::range_minmax(values)",
        ),
        (
            "sequence_search_n_idx",
            "search_n_idx",
            "::search_n_idx(",
            "::kuma_rt::search_n_idx(",
        ),
    ] {
        if needed.contains(feature) {
            selected.insert(provider.to_owned());
            *checked = checked.replace(from, to);
        }
    }
    if needed.contains("kth_owned_key") {
        *checked = checked.replace(
            "::ac_detail::io::is_tuple_v<K> || ::ac_detail::io::is_pair_v<K>",
            "is_tuple<K>::value",
        );
    }
    if needed.iter().any(|name| name.starts_with("sequence_")) {
        *checked = forward_calls(checked);
    }
}
