//! Definition-time indexing and lexical captures of local arrows.
use super::Result;
use crate::{
    Diagnostic, Location,
    binding::Pattern,
    program::{Clause, Expr, ExprKind as E, Statement, StatementKind as S},
    scope::{Scope, Symbol},
};
use std::collections::BTreeMap;

type Sources<'a> = BTreeMap<(usize, usize), &'a Expr<'a>>;

pub(super) fn sources<'a>(nodes: &'a [Statement<'a>]) -> Sources<'a> {
    let mut walk = Walker::default();
    walk.block(nodes);
    walk.sources
}

// Reuse the syntax traversal for editor-only generic type occurrences.
pub(super) fn typed_calls<'a>(nodes: &'a [Statement<'a>]) -> Vec<&'a Expr<'a>> {
    let mut walk = Walker {
        typed: Some(Vec::new()),
        ..Default::default()
    };
    walk.block(nodes);
    walk.typed.unwrap()
}



// Recursive factories validate captures and acquire modulus guards in first-use order.
pub(super) fn ordered_captures(
    scope: &Scope,
    node: &Expr<'_>,
    records: &[&str],
) -> Result<(BTreeMap<String, Symbol>, Vec<String>)> {
    let mut walk = Walker {
        scope: Some(scope),
        records,
        ..Walker::default()
    };
    walk.expr(node);
    match walk.error {
        Some(error) => Err(error),
        None => Ok((walk.captured, walk.order)),
    }
}

// Both passes follow the same syntactic edges. Indexing has no scope;
// capture resolution keeps the first error in source evaluation order.
#[derive(Default)]
struct Walker<'a, 's> {
    scope: Option<&'s Scope>,
    records: &'s [&'s str],
    sources: Sources<'a>,
    typed: Option<Vec<&'a Expr<'a>>>,
    captured: BTreeMap<String, Symbol>,
    order: Vec<String>,
    locals: Vec<&'a str>,
    error: Option<Diagnostic>,
}

impl<'a> Walker<'a, '_> {
    fn use_name(&mut self, name: &str, at: Location, callee: bool) {
        let Some(scope) = self.scope else { return };
        if self.error.is_some() || self.locals.contains(&name) || self.captured.contains_key(name) {
            return;
        }
        // Record constructors and fixed builtins do not capture a name.
        // Other builtin names may denote a visible local function instead.
        if callee {
            let shadowable = SHADOWABLE.binary_search(&name).is_ok()
                || scope.ac_header && matches!(name, "sz" | "to_string");
            if FIXED.binary_search(&name).is_ok() || (self.records.contains(&name) && !shadowable) {
                return;
            }
            if scope.find(name).is_none() {
                if !shadowable {
                    // Builtin constants are exempt only as values, not callees.
                    self.error = Some(
                        Diagnostic::new(format!(
                            "定義位置から参照できない名前です: {name}。後方参照・再帰は未対応です"
                        ))
                        .at(at),
                    );
                }
                return;
            }
        }
        match scope.capture_value(name) {
            Ok(Some(symbol)) => {
                self.order.push(name.to_owned());
                self.captured.insert(name.to_owned(), symbol.clone());
            }
            Ok(None) => {}
            Err(error) => self.error = Some(error.at(at)),
        }
    }

    fn bind(&mut self, pattern: &Pattern<'a>) {
        match pattern {
            Pattern::Name(name, _) => self.locals.push(name),
            Pattern::Tuple(fields, _) | Pattern::Unpack(fields, _, _) => {
                for child in fields {
                    self.bind(child)
                }
            }
            Pattern::Rest(_) => {}
        }
    }

    fn expr(&mut self, node: &'a Expr<'a>) {
        if self.error.is_some() {
            return;
        }
        let mark = self.locals.len();
        if let Some(calls) = self.typed.as_mut()
            && matches!(&node.kind, E::Call { types, .. } | E::TypedOptions { types, .. } | E::InputOptions { types, .. } if !types.is_empty())
        {
            calls.push(node);
        }
        if node.is_arrow() && self.scope.is_none() {
            self.sources
                .insert((node.site.line, node.site.column), node);
        }
        match &node.kind {
            E::Name(name) => self.use_name(name, node.site, false),
            E::Lambda { params } => self.locals.extend(params),
            E::TypedLambda { params } | E::BlockLambda { params, .. } => {
                self.locals.extend(params.iter().map(|p| p.0));
                if let E::BlockLambda { body, .. } = &node.kind {
                    self.block(body);
                }
            }
            E::PatternLambda { body, .. } => {
                if self.scope.is_some() {
                    self.locals.extend(node.arrow_names());
                }
                if let Some(body) = body {
                    self.block(body);
                }
            }
            E::Comprehension { clauses, .. } => {
                for clause in clauses {
                    match clause {
                        Clause::For {
                            pattern, source, ..
                        } => {
                            self.expr(source);
                            self.bind(pattern);
                        }
                        Clause::If { condition, .. } => self.expr(condition),
                    }
                }
            }
            E::Call {
                name,
                method: false,
                types,
            }
            | E::TypedOptions {
                name,
                method: false,
                types,
                ..
            } => {
                let typed_builtin = !types.is_empty()
                    && (*name == "bitset"
                        || matches!(*name, "Point" | "Point2" | "Point3")
                            && self.scope.is_some_and(|s| s.find(name).is_none()));
                if !typed_builtin {
                    self.use_name(name, node.site, true);
                }
            }
            E::KeywordCall {
                name,
                method: false,
                ..
            } => self.use_name(name, node.site, true),
            E::CallSpread { name, keywords, .. } => {
                self.use_name(name, node.site, true);
                for (_, value) in keywords {
                    self.expr(value);
                }
            }
            E::InputOptions { keywords, .. } => {
                self.use_name("input", node.site, true);
                for (key, value) in keywords {
                    if !(*key == "until" && matches!(value.kind, E::Name("EOF"))) {
                        self.expr(value);
                    }
                }
            }
            E::RangeSum { method: false, .. } => self.use_name("range_sum", node.site, true),
            E::Trace(_) => self.use_name("trace", node.site, true),
            _ => {}
        }
        for arg in &node.args {
            self.expr(arg);
        }
        if let E::KeywordCall {
            name,
            method,
            keywords,
        } = &node.kind
        {
            for (key, value) in keywords {
                if !method
                    && *name == "input"
                    && *key == "until"
                    && matches!(value.kind, E::Name("EOF"))
                {
                    continue;
                }
                self.expr(value);
            }
        }
        self.locals.truncate(mark);
    }

    fn block(&mut self, nodes: &'a [Statement<'a>]) {
        let mark = self.locals.len();
        for node in nodes {
            if self.error.is_some() {
                break;
            }
            self.statement(node);
        }
        self.locals.truncate(mark);
    }

    fn statement(&mut self, node: &'a Statement<'a>) {
        let mark = self.locals.len();
        match &node.kind {
            S::Cpp23 {
                part,
                args,
                body,
                otherwise,
            } => {
                for value in args {
                    self.expr(value);
                }
                for t in part.references().iter().filter_map(|(_, t)| t.as_ref()) {
                    self.use_name(&t.text, Location::token(t.line, t.column, &t.text), false);
                }
                self.locals
                    .extend(part.declarations().iter().map(|t| t.text.as_str()));
                if part.form().is_header() {
                    self.block(body);
                    self.block(otherwise);
                    self.locals.truncate(mark);
                }
                return;
            }
            S::DeclareGroup(items) | S::ControlInitializers(items) => {
                // The next initializer can refer to any earlier declarator.
                for item in items {
                    self.statement(item);
                }
                return;
            }
            // An initializer cannot refer to the variable it introduces.
            S::Declare { names, init, .. } => {
                self.expr(init);
                self.locals.extend(names);
                return;
            }
            S::Reference { pattern, init, .. } => {
                self.expr(init);
                self.bind(pattern);
                return;
            }
            S::Assign { name, op, rhs } => {
                if *op == "="
                    && !self.locals.contains(name)
                    && self.scope.is_some_and(|s| s.find(name).is_none())
                {
                    self.expr(rhs);
                    self.locals.push(name);
                    return;
                }
                self.use_name(name, node.site, false);
                self.expr(rhs);
            }
            S::AssignTarget { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            S::Function { params, body, .. } => {
                self.locals.extend(params.iter().map(|p| p.0));
                self.block(body);
            }
            S::Main(body) | S::CaseBlock(body) => self.block(body),
            S::Expression(expr) => self.expr(expr),
            S::Write(args) | S::Read { targets: args, .. } => {
                for arg in args {
                    self.expr(arg);
                }
            }
            S::Return { value, .. } | S::EntryReturn(value) | S::Throw(value) => {
                if let Some(value) = value {
                    self.expr(value);
                }
            }
            S::If {
                initializer,
                test,
                body,
                ..
            }
            | S::While {
                initializer,
                test,
                body,
                ..
            } => {
                if let Some(init) = initializer {
                    self.statement(init);
                }
                self.expr(test);
                self.block(body);
                if let S::If { otherwise, .. } = &node.kind {
                    self.block(otherwise);
                }
            }
            S::CountedFor {
                initializers,
                condition_declaration,
                test,
                updates,
                body,
            } => {
                for init in initializers {
                    self.statement(init);
                }
                if let Some(decl) = condition_declaration {
                    self.statement(decl);
                }
                if let Some(test) = test {
                    self.expr(test);
                }
                self.block(updates);
                self.block(body);
            }
            S::For {
                pattern,
                source,
                body,
                ..
            }
            | S::ReferenceFor {
                pattern,
                source,
                body,
                ..
            } => {
                self.expr(source);
                self.bind(pattern);
                self.block(body);
            }
            S::Rep { name, count, body } => {
                self.expr(count);
                self.locals.push(name);
                self.block(body);
            }
            S::Try {
                body,
                handlers,
                cleanup,
            } => {
                self.block(body);
                for handler in handlers {
                    if let Some((name, _)) = handler.name {
                        self.locals.push(name);
                    }
                    self.block(&handler.body);
                    self.locals.truncate(mark);
                }
                if let Some((_, body)) = cleanup {
                    self.block(body);
                }
            }
            S::Switch {
                initializer,
                subject,
                labels,
            } => {
                if let Some(init) = initializer {
                    self.statement(init);
                }
                self.expr(subject);
                for label in labels {
                    if let Some(expr) = &label.operand {
                        self.expr(expr);
                    }
                    self.block(&label.body);
                }
            }
            S::Record { .. } | S::Break | S::Continue | S::Unsupported(_) => {}
        }
        self.locals.truncate(mark);
    }
}

pub(super) fn builtin_name(name: &str) -> bool {
    FIXED.binary_search(&name).is_ok() || SHADOWABLE.binary_search(&name).is_ok()
}

// Pure-v2 call names in compiler.py at cbcc10deff. The candidate set is
// BUILTINS, V2_BIT_CALLS, V2_POINT_CALLS, v2_geometry().CALLS, accumulate
// and minmax. Each name was checked by capture_function on a zero-argument
// call first in an empty scope, then with an i64 binding of that name.
// FIXED keys ignore that binding; SHADOWABLE keys capture it.
#[rustfmt::skip]
const FIXED: &[&str] = &[
    "SortedList", "abs", "aho_corasick", "all", "any", "bfs_dist", "bfs_path", "bit_count",
    "bit_ctz", "comb", "contains", "count", "debug", "dict", "dijkstra_dist", "dijkstra_path",
    "discard_line", "double", "dp_options", "dynamic_modint", "enumerate", "enumerate_view",
    "every", "f64", "filter", "frequencies", "has_bit", "heavy_light", "i128", "i32", "i64",
    "imos", "imos2d", "input", "int", "interval_set", "k_smallest_sum", "lazy", "ld", "len", "ll",
    "map", "max", "max_flow", "min", "min_cost_flow", "mint1000000007", "mint998244353", "modint",
    "pair", "prefix2d", "prefix_sum", "prefix_sum2d", "prefix_sum3d", "print", "range",
    "range_add_range_max", "range_add_range_min", "range_add_range_sum", "range_assign_range_min",
    "range_assign_range_sum", "range_min_static", "range_sum", "read_graph", "reduce", "rerooting",
    "reverse", "reversed", "rolling_hash", "scc_graph", "set", "set_mod", "size", "some", "sort",
    "sorted", "subset_sum_counter", "sum", "trie", "try_min_k_span", "two_sat", "u128", "u32",
    "u64", "wavelet_matrix", "weighted_wavelet_matrix", "zip", "zip_view",
];

#[rustfmt::skip]
const SHADOWABLE: &[&str] = &[
    "GETLINE", "NO", "No", "YES", "YN", "Yes", "accumulate", "acos", "acos_deg",
    "adjacent_find_idx", "all_adjacent", "all_equal", "all_of", "all_pairs", "all_rect",
    "all_unique", "angle_between", "angle_between_deg", "anti_diagonal", "any_adjacent",
    "any_equal", "any_of", "any_pair", "any_rect", "apply_transform", "area", "argmax", "argmin",
    "argsort", "argument", "argument_deg", "arith_sum", "array", "asin", "asin_deg", "atan",
    "atan2", "atan2_deg", "atan_deg", "average", "axis_max", "axis_min", "axis_sum",
    "base_convert", "bellman_ford", "bellman_ford_if", "between", "bfs", "bfs_dist_if", "bfs_if",
    "bfs_path_if", "binary_search", "binsearch", "bipartite_coloring", "bipartite_colors",
    "bit_length", "bounded_subset_sum_possible", "bounding_rectangle", "ccw", "ceil_div",
    "centroid", "chmax", "chmin", "chunks", "circle", "circumcircle", "clear_bit", "closest_pair",
    "col_sums", "common_tangents", "compose_transform", "compress", "condensation_graph",
    "connected_component_ids", "connected_components", "contains_point", "contains_subrange",
    "convex_hull", "convolution", "convolution998", "convolution_ll", "convolution_mod",
    "coordinate_compressor", "copy", "copy_backward", "copy_if", "cos", "cos_deg", "count_all",
    "count_by", "count_equal_pairs", "count_if", "count_multiples_union", "count_pairs_with_sum",
    "count_rect", "count_subarrays_with_sum", "cross_product2d", "cross_product3d", "crt", "ctoi",
    "cuboid", "delta_update", "deque", "desc", "dfs", "dfs_forest", "dfs_forest_if", "dfs_if",
    "diagonal", "dijkstra", "dijkstra_dist_if", "dijkstra_if", "dijkstra_path_if",
    "direction_map4_grid", "direction_map4_xy", "directions4", "directions4_grid",
    "disjoint_sparse_table", "divisor_count", "divisor_sum", "divisors", "dot_product",
    "dynamic_bitset", "each_ordered_pair", "each_pair", "each_pair_eq", "edit_distance",
    "ends_with", "eq", "eq_ignore_case", "equal", "equal_range_idx", "erase_if",
    "euclidean_distance", "euclidean_distance_squared", "euler_phi", "euler_trail",
    "exact_nth_root", "extended_gcd", "fast_io", "fenwick", "fill", "fill_range", "fill_rect",
    "filter_adjacent", "filter_vec", "filtered_edges", "find", "find_cycle", "find_end_idx",
    "find_first_of_idx", "find_idx", "find_if_idx", "find_if_not_idx", "find_last_idx",
    "find_last_if_idx", "find_last_if_not_idx", "first_true", "flat_map", "floor_div", "floor_sum",
    "floyd_warshall", "floyd_warshall_if", "fold_left", "fold_left_first",
    "fold_left_first_with_iter", "fold_left_with_iter", "fold_right", "fold_right_last",
    "for_each", "for_rect", "functional_graph_doubling", "functional_graph_info",
    "functional_graph_orbit", "gauss_jordan", "gcd", "gcd_range", "generate", "geom_sum", "get_or",
    "getline_into", "getline_vec", "graph", "graph_from_edges", "graph_from_grid",
    "graphical_print", "grid_bfs", "grid_bfs_dist", "grid_bfs_dist_if", "grid_bfs_if",
    "grid_bounds_if", "grid_from_graph", "grid_id", "grid_passable", "grid_rc", "group_by",
    "grundy_dag", "has_common", "identity_transform", "idx_iter", "in", "in_array", "in_deque",
    "in_grid", "in_list_seq", "in_map", "in_mat", "in_mat3", "in_maxpq", "in_minpq", "in_mmap",
    "in_mset", "in_pq", "in_queue", "in_rows", "in_set", "in_setpq", "in_stack", "in_tuple",
    "in_umap", "in_ummap", "in_umset", "in_uset", "in_vector", "in_vi", "incircle", "includes",
    "inclusion_exclusion_sum", "inplace_merge", "intersection_points", "intersects", "inv_mod",
    "inverse_transform", "inversion_count", "iota", "ipow", "irange", "is_alnum", "is_alpha",
    "is_chars", "is_digit", "is_digits", "is_even", "is_heap", "is_heap_until_idx", "is_hex_digit",
    "is_hex_digits", "is_lower", "is_odd", "is_partitioned", "is_permutation", "is_prime",
    "is_sorted", "is_sorted_until_idx", "is_space", "is_tree", "is_unique", "is_upper", "iter_idx",
    "itoc", "kmp_search", "knapsack01_max_value", "kruskal", "last_true", "law_of_cosines_angle",
    "law_of_cosines_angle_deg", "law_of_cosines_side", "law_of_cosines_side_deg",
    "law_of_sines_angle", "law_of_sines_angle_deg", "law_of_sines_side", "law_of_sines_side_deg",
    "lazy_segment_tree", "lcm", "lcm_bounded", "lcm_bounded_range", "lcp_array", "lcp_array_bytes",
    "lcs_length", "lexicographical_compare", "line", "line_coefficients", "linear_recurrence_nth",
    "lis_indices", "lis_length", "lis_member_indices", "list", "low_link", "lower_bound_idx",
    "lowest_common_ancestor", "make_and_segtree", "make_gcd_segtree", "make_heap",
    "make_max_segtree", "make_min_segtree", "make_or_segtree", "make_point",
    "make_range_add_max_segtree", "make_range_add_min_segtree", "make_range_add_sum_segtree",
    "make_segtree", "make_sum_segtree", "make_vec", "make_xor_segtree", "manhattan_distance",
    "map_char", "map_if", "map_vec", "matrix", "matrix_determinant", "matrix_identity",
    "matrix_inverse", "matrix_power", "matrix_power_sum", "matrix_product", "matrix_rank",
    "matrix_trace", "max_by", "max_element_idx", "max_heap", "memoize", "merge", "merge_intervals",
    "mex", "min_by", "min_cost_to_reach", "min_element_idx", "min_heap", "min_k_span",
    "min_partition_max_sum", "minmax", "minmax_element_idx", "mint_cast", "mint_mod", "mint_raw",
    "mismatch_idx", "mobius_sieve", "move", "move_backward", "mul_mod", "multimap",
    "multiplicative_order_prime", "multiset", "nCr", "nHr", "nPr", "next_greater_indices",
    "next_permutation", "next_smaller_indices", "none_of", "nonempty_subsets", "nth_element",
    "nth_root", "optional", "oriented_angle", "oriented_angle_deg", "out_grid", "pairwise",
    "partial_sort", "partial_sort_copy", "partition", "partition_copy", "partition_point_idx",
    "partition_vec", "perimeter", "point_line_distance", "point_segment_distance",
    "point_shape_distance", "polar_less", "polar_point", "polar_point_deg", "polar_sorted",
    "pop_heap", "popb", "popv", "positions", "pow_mod", "pr", "prefix_function",
    "prefix_lis_query", "prefix_scan", "prev_permutation", "prime_factorize",
    "prime_factorize_with_sieve", "primes_in_range", "primes_up_to", "primitive_root_prime",
    "print_fixed", "println", "product", "product_all", "product_by", "projection_point",
    "push_heap", "queue", "random_engine", "range_fenwick", "range_max", "range_min",
    "range_minmax", "range_span", "rd", "rd_line", "rd_line_raw", "read_edges", "read_tree",
    "read_unweighted_graph", "read_unweighted_tree", "read_weighted_graph", "read_weighted_tree",
    "rectangle", "recur", "recurrence", "reflection_point", "remove", "remove_copy",
    "remove_copy_if", "remove_if", "replace", "replace_copy", "replace_copy_if", "replace_if",
    "reverse_copy", "rfind", "rfind_idx", "rotate", "rotate180", "rotate90", "rotate90_left",
    "rotate_copy", "rotation_transform", "rotation_transform_deg", "row_sums", "run_length_decode",
    "run_length_encode", "same_parity", "sample", "scaling_transform", "scan", "search_idx",
    "search_n_idx", "segment", "segment_length", "segment_tree", "set_bit",
    "set_cartesian_product_of", "set_complement_of", "set_difference", "set_difference_of",
    "set_intersection", "set_intersection_of", "set_is_subset", "set_symmetric_difference",
    "set_symmetric_difference_of", "set_union", "set_union_of", "setpq", "sgn", "shape_distance",
    "shear_transform", "shuffle", "sin", "sin_deg", "sliced", "sliding_window_aggregation",
    "sliding_window_max", "sliding_window_min", "smallest_prime_factor_sieve",
    "solve_linear_system", "sort_by_value", "sort_heap", "sort_unique", "sorted_by", "sorted_copy",
    "sparse_table", "sphere", "split", "split_into", "sqrt", "square", "stable_partition",
    "stable_sort", "stack", "starts_with", "stddev", "strongly_connected_component_groups",
    "strongly_connected_component_ids", "strongly_connected_components", "subset_mobius_transform",
    "subset_sum_max_leq", "subset_sum_possible", "subset_zeta_transform", "subsets",
    "suffix_array", "suffix_array_bytes", "sum_all", "sum_as", "sum_by", "sum_by_key", "sum_cu",
    "sum_sq", "superset_mobius_transform", "superset_zeta_transform", "surface_area", "swap",
    "swap_key_value", "swap_ranges", "tan", "tan_deg", "tangent_points", "to_adjacency_list",
    "to_deg", "to_edge_list", "to_graph", "to_lower", "to_polar", "to_polar_deg", "to_rad",
    "to_set", "to_str", "to_upper", "to_vec", "toggle_bit", "topological_order",
    "topological_sort", "totient_sieve", "trace", "transform", "translation_transform",
    "transpose", "tree_diameter", "tree_info", "try_euler_trail", "try_find_cycle",
    "try_lcm_bounded", "try_lcm_bounded_range", "try_min_cost_to_reach", "try_range_max",
    "try_range_min", "try_range_minmax", "try_range_span", "union_find", "unique", "unique_by",
    "unique_copy", "unique_stable", "unordered_map", "unordered_multimap", "unordered_multiset",
    "unordered_set", "upper_bound_idx", "variance", "vector_norm", "vector_norm_squared", "volume",
    "weighted_union_find", "wide_mul", "windows", "wrap0", "wrap1", "wrap_grid", "write_graph",
    "z_algorithm", "z_algorithm_bytes", "z_function", "zero_one_bfs", "zero_one_bfs_dist",
    "zero_one_bfs_dist_if", "zero_one_bfs_if", "zip_longest", "zip_strict",
];
