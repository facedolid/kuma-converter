//! Last-resort diagnostics after checking receiver-specific overloads.
use crate::Diagnostic;

/// Preserve the Python hint before attempting to resolve any arguments.
/// Callers must rule out local bindings first.
pub(super) fn legacy(name: &str, positional: usize) -> Option<Diagnostic> {
    let hint = match name {
        "sz" => "要素数は len(a) または a.size() で取得します。Kumaでは i64 を返します。",
        "Int" => "n := input<i32>()",
        "Long" => "n := input<i64>()",
        "Str" => "s := input<string>()",
        "Chr" => "c := input<char>()",
        "Getline" => "先頭の空白を飛ばす行入力は s := rd_line() です。",
        "VI" => "a := input<i32>(n)",
        "VLL" => "a := input<i64>(n)",
        "VS" => "a := input<string>(n)",
        "VVI" => "a := input<i32>(h, w)",
        "VVLL" => "a := input<i64>(h, w)",
        "ALL_EQ" => "all_equal(a, b, ...)",
        "cont_if" => "if 条件 { continue; }",
        "break_if" => "if 条件 { break; }",
        "ret_if" => "if 条件 { return 値; }",
        _ => return None,
    };
    let hint = if matches!(name, "VI" | "VLL" | "VS") && positional == 1 {
        format!("長さを n := input<i32>() で読んでから {hint} と書きます。")
    } else {
        hint.to_string()
    };
    Some(
        Diagnostic::new(format!("{name} はC++ヘッダのマクロです"))
            .with_code("KUMA_API")
            .with_hint(hint),
    )
}

pub(crate) fn unknown_method(name: &str) -> bool {
    !super::capture::builtin_name(name) && METHOD_NAMES.binary_search(&name).is_err()
}

// v2 member catalogue (order, secondary and types keys in lsp/data/members.json)
// minus the free-call catalogue in capture.rs. Never label a pending standard
// method as unknown solely because it has no Rust implementation yet.
#[rustfmt::skip]
const METHOD_NAMES: &[&str] = &[
    "C", "H", "P", "add", "add_assign", "add_clause", "add_edge", "adj", "adjacent", "all_prod",
    "and_then", "answer", "append", "append_range", "apply", "assign", "assign_range", "at",
    "at_wrap", "back", "begin", "bisect_left", "bisect_right", "bits", "bucket", "bucket_count",
    "bucket_size", "build", "cache_size", "capacity", "catalan", "cbegin", "cend", "change_edge",
    "clear", "cols", "column_count", "combination_indices", "combinations", "compare", "component",
    "component_size", "components", "concat", "consistent", "cost", "crbegin", "crend",
    "cycle_begin", "cycle_length", "depth", "diagonal_sum", "diff", "directed", "discard", "dist",
    "distance", "distance_cost", "distance_edges", "distances", "dot", "edge_flow", "edge_ids",
    "edge_path_to", "edges", "emplace", "emplace_at", "emplace_back", "emplace_front", "empty",
    "end", "entry_time", "equal_range", "erase", "erase_at", "erase_one", "erase_range",
    "exit_time", "expand_at", "extract", "fac", "fact", "failure_link", "find_first_not_of",
    "find_first_of", "find_last_not_of", "find_last_of", "find_subgrid", "first", "flip", "flow",
    "front", "get", "get_edge", "groups", "has_index", "has_negative_cycle", "has_solution",
    "has_value", "height", "id", "idempotent_query", "ifac", "in_range", "index", "indices",
    "init", "insert", "insert_at", "insert_or_assign", "insert_range", "interval_count",
    "intervals", "inv", "inv_fact", "is_ancestor", "is_palindrome", "is_spanning_tree", "jump",
    "jump_table", "keys", "kth", "kth_ancestor", "kth_largest", "kth_largest_by", "kth_smallest",
    "kth_smallest_by", "lca", "leader", "length", "load_factor", "lower_bound",
    "lower_bound_prefix", "match_counts", "max_bucket_count", "max_load_factor", "max_n",
    "max_right", "max_size", "min_cut", "min_left", "mod", "mul_each", "n", "negative", "next",
    "none", "nullspace_basis", "or_else", "or_shift_left", "output_count", "output_link",
    "pad_end", "pad_start", "parent", "parent_edge", "particular", "path", "path_to",
    "pattern_count", "pop", "pop_at", "pop_back", "pop_front", "position", "postorder",
    "potential", "pow", "prefix_count", "preorder", "prepend_range", "prev", "prod", "push",
    "push_back", "push_front", "push_range", "query", "rank", "rbegin", "reachable", "rectangles",
    "rehash", "rend", "repeat", "replace_with_range", "reserve", "reset", "resize", "root",
    "root_distance", "roots", "rot90_left", "rot90_right", "route", "row_count", "rows", "same",
    "satisfiable", "scc", "second", "set_bits", "shrink_to_fit", "slope", "snapshot", "sort_by",
    "splice", "step", "stoi", "stoll", "sub_assign", "submasks", "substr", "subtree", "sum_le",
    "target", "terminal_ids", "test", "to_adjacency_matrix", "to_double", "to_f64",
    "to_graph_from_matrix", "to_int", "to_ll", "to_num", "to_string", "top", "total", "transposed",
    "try_emplace", "try_kth", "try_next", "try_prev", "unite", "up", "upper_bound", "val", "value",
    "value_or", "values", "vertex_at", "well_defined", "whole", "width", "x", "y", "zfill",
];
