//! Resolve only compiler-owned requests against the verified split headers.
//! Declaration owners and order follow kuma_v2_libraries.py at cbcc10def.
use crate::lex::non_code;
use crate::select::Names;
use std::collections::BTreeSet;
use std::fmt::Write;

const DIRECT: &[(&str, &str)] = &[
    (
        "ac_math.hpp",
        "nCr nPr nHr ac_detail::kuma_nCr ac_detail::kuma_nPr ac_detail::kuma_nHr
     ac_detail::KumaCombCount ac_detail::kuma_wide_count ac_detail::CheckedComb
     ac_detail::integer_nth_root ac_detail::exact_integer_nth_root extended_gcd
     ac_detail::kuma_extended_gcd gcd_range lcm_bounded lcm_bounded_range arith_sum geom_sum
     sum_sq sum_cu ac_detail::kuma_arith_sum_integer ac_detail::kuma_geom_sum_integer
     ac_detail::kuma_arith_sum ac_detail::kuma_geom_sum ac_detail::kuma_modular_power_sum
     ac_detail::kuma_integer_power_sum is_prime prime_factorize primes_up_to
     smallest_prime_factor_sieve mobius_sieve totient_sieve
     ac_detail::checked_kuma_sieve_bound ac_detail::checked_kuma_sieve_factors
     ac_detail::checked_kuma_prime_input ac_detail::kuma_divisors ac_detail::kuma_divisor_sum
     ac_detail::kuma_divisor_count ac_detail::kuma_euler_phi",
    ),
    ("ac_point.hpp", "Point make_point kuma_fields"),
    ("ac_dp.hpp", "ac_detail::dp DpOptions DpMethod"),
    ("ac_set.hpp", "ac_detail::set_algebra"),
    (
        "ac_text.hpp",
        "ac_detail::text CheckedAhoCorasick CheckedTrie",
    ),
    ("ac_matrix.hpp", "Matrix ac_detail::matrix"),
    (
        "ac_matrix_elimination.hpp",
        "Matrix ac_detail::matrix EPS LinearSystemResult",
    ),
    ("ac_matrix_value.hpp", "Matrix ac_detail::matrix"),
    (
        "ac_graph_path.hpp",
        "ac_graph_detail CheckedBellmanFord CheckedFloydWarshall",
    ),
    (
        "ac_graph_grid.hpp",
        "ac_graph_detail kGrid4 kGrid8 grid_id grid_rc",
    ),
    (
        "ac_graph_algorithms.hpp",
        "DfsResult HeavyLightDecomposition TreeInfo CheckedLowestCommonAncestor TreeDiameterResult",
    ),
    ("ac_rerooting.hpp", "ac_graph_detail"),
    (
        "ac_union_find.hpp",
        "UnionFind CheckedWeightedUnionFind ac_detail::algorithm::CheckedWeightedUnionFindAs",
    ),
    (
        "ac_segment_tree.hpp",
        "SegmentTree ac_detail::algorithm::checked_segment_gcd
     ac_detail::algorithm::checked_segment_sum",
    ),
    (
        "ac_fenwick.hpp",
        "Fenwick RangeFenwick ac_detail::algorithm::checked_fenwick_set
     ac_detail::algorithm::CheckedFenwickInteger ac_detail::algorithm::CheckedFenwick32",
    ),
    (
        "ac_flow.hpp",
        "CheckedMaxFlow CheckedMaxFlowAs CheckedMinCostFlow CheckedMinCostFlowAs",
    ),
];

const RANGE: &[(&str, &str)] = &[
    (
        "ac_imos.hpp",
        "CheckedImos CheckedImos2D ac_detail::algorithm::CheckedIntegralImos
     ac_detail::algorithm::CheckedIntegralImos2D ac_detail::algorithm::ModularImos
     ac_detail::algorithm::ModularImos2D",
    ),
    ("ac_coordinate_compressor.hpp", "CoordinateCompressor"),
    (
        "ac_ordered_subsequences.hpp",
        "inversion_count lis_length lis_indices lis_member_indices",
    ),
    (
        "ac_range.hpp",
        "ac_detail::algorithm::min_k_span ac_detail::algorithm::count_pairs_with_sum
     ac_detail::algorithm::count_equal_pairs sliding_window_min sliding_window_max
     next_greater_indices next_smaller_indices ac_detail::RangeAddRangeExtremum
     RangeAssignRangeMin RangeAssignRangeMinAs RangeAssignRangeSum RangeAssignRangeSumAs
     ac_detail::algorithm::checked_lazy_segment_tree WaveletMatrix WeightedWaveletMatrix
     RangeMinStatic CheckedSparseTable",
    ),
    (
        "ac_range_add_sum.hpp",
        "ac_detail::RangeAddRangeSum ac_detail::algorithm::range_add_tree",
    ),
];

const ADVANCED: &[(&str, &str)] = &[
    ("ac_swag.hpp", "CheckedSlidingWindowAggregation"),
    (
        "ac_advanced.hpp",
        "DisjointSparseTable CheckedIntervalSet CheckedIntervalSetAs
     ac_detail::algorithm::checked_interval_endpoint",
    ),
];

fn builtin(name: &str) -> bool {
    matches!(
        name,
        "std"
            | "atcoder"
            | "kuma_rt"
            | "debug"
            | "kuma_gen_abs"
            | "KumaRectangles"
            | "kuma_gen_make_rectangles"
            | "kuma_gen_axis_sum"
            | "kuma_gen_axis_extreme"
    )
}

// Rewrites index the original UTF-8 by byte, including after native literals.
fn byte_mask(text: &str) -> String {
    let mut bytes = text.as_bytes().to_vec();
    non_code(text, |start, end| bytes[start..end].fill(b' '));
    String::from_utf8(bytes).expect("masking complete tokens preserves UTF-8")
}

fn word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

// Keep just the owner part of a global name. In particular, ::ac_detail::text
// and ::ac_detail::algorithm::X use different depths in the export inventory.
fn globals(mask: &str) -> impl Iterator<Item = (usize, &str)> {
    mask.match_indices("::").filter_map(|(at, _)| {
        let prev = &mask[..at];
        if prev.ends_with([':', '>']) || prev.ends_with(word) {
            return None;
        }
        let tail = &mask[at + 2..];
        for prefix in ["ac_detail::algorithm::", "ac_detail::", ""] {
            if let Some(s) = tail.strip_prefix(prefix) {
                let len = s.find(|c| !word(c)).unwrap_or(s.len());
                if len > 0 {
                    let name = &tail[..prefix.len() + len];
                    return (!builtin(name)).then_some((at, name));
                }
            }
        }
        None
    })
}

const PRIVATE: &str = "::kuma_gen_library";

fn rewrite(text: &str, mut edits: Vec<(usize, usize, &str)>) -> String {
    edits.sort_unstable_by_key(|edit| edit.0);
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (start, end, replacement) in edits {
        out.push_str(&text[last..start]);
        out.push_str(replacement);
        last = end;
    }
    out.push_str(&text[last..]);
    out
}

pub(super) fn qualify_all(body: &str) -> String {
    let masked = byte_mask(body);
    let edits = globals(&masked).map(|(at, _)| (at, at, PRIVATE)).collect();
    rewrite(body, edits)
}

pub(super) fn narrow(generated: &str, libraries: &Names) -> Option<String> {
    if libraries.is_empty() {
        return None;
    }
    let masked = byte_mask(generated);
    let mut edits = Vec::new();
    let mut names = BTreeSet::new();
    for (at, name) in globals(&masked) {
        // A custom lazy tree may refer to a Kuma function's address.
        if !name.starts_with("kuma_gen_fn_") {
            names.insert(name);
            edits.push((at, at, PRIVATE));
        }
    }
    if names.is_empty()
        || (libraries.contains("ac_graph_path.hpp")
            && !masked.contains("kuma_gen_without_negative_paths")
            && !names.contains("CheckedBellmanFord")
            && !names.contains("CheckedFloydWarshall"))
    {
        return None;
    }

    let matches = |exports: &str| {
        exports
            .split_ascii_whitespace()
            .any(|name| names.contains(name))
    };
    let mut owners = BTreeSet::new();
    let mut includes = Vec::new();
    for lib in libraries {
        if let Some(&(_, exports)) = DIRECT.iter().find(|(header, _)| *header == lib) {
            if lib == "ac_segment_tree.hpp"
                && names.contains("ac_detail::RangeAddRangeSum")
                && !matches(exports)
            {
                includes.push((lib, String::new()));
            } else {
                owners.extend(exports.split_ascii_whitespace());
            }
            continue;
        }

        let split = match lib.as_str() {
            "ac_range.hpp" => RANGE,
            "ac_advanced.hpp" => ADVANCED,
            _ => return None,
        };
        // Preserve the reference header order, even if the source mentions
        // the declarations in a different order.
        let mut replacement = String::new();
        for &(header, exports) in split {
            if matches(exports) {
                writeln!(replacement, "#include \"{header}\"").unwrap();
                owners.extend(exports.split_ascii_whitespace());
            }
        }
        if replacement.is_empty() {
            return None;
        }
        includes.push((lib, replacement));
    }
    if !names.is_subset(&owners) {
        return None;
    }

    for (lib, replacement) in &includes {
        let line = format!("#include \"{lib}\"\n");
        for (at, _) in generated.match_indices(&line) {
            if masked.as_bytes()[at] == b'#' {
                edits.push((at, at + line.len(), replacement));
            }
        }
    }
    if libraries.contains("ac_fenwick.hpp") {
        // The wide accumulator specialization must live with the owner.
        let pattern = "namespace ac_detail::algorithm {\ntemplate<>\nstruct FenwickIndexProduct<";
        for (at, _) in masked.match_indices(pattern) {
            let start = at + "namespace ".len();
            edits.push((start, start, "kuma_gen_library::"));
        }
    }
    Some(rewrite(generated, edits))
}
