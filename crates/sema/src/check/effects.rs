//! Runtime requirements of successfully checked pure Kuma operations.
//! Feature names match RuntimeFeature.name in the reference compiler.
use crate::{Type, value::Value};
use std::collections::BTreeSet;

/// Additional includes required by checked operations and type annotations.
/// The emitter orders includes and applies its provider-specific guards.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HeaderFeature {
    GraphOutput,
    NegativePaths,
    TreeQueries,
    Kruskal,
    AdjacencyTreeCheck,
    Rerooting,
    FunctionalGraph,
    Dfs,
    Matrix,
    MatrixElimination,
    UnsignedElimination,
    Enumeration,
    Hash,
    SegmentTree,
    Dp,
    CoordinateCompressor,
    Advanced,
    RangeAddRangeSum,
    RangeAddRangeMax,
    RangeAddRangeMin,
    RangeAssignRangeMin,
    RangeAssignRangeSum,
    LazySegmentTree,
    TwoSat,
    SccGraph,
    MaxFlow,
    MinCostFlow,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Effects {
    pub header_features: BTreeSet<HeaderFeature>,
    pub features: BTreeSet<&'static str>,
    /// Header and ACL requirements separate from RuntimeFeature.
    pub acl_modints: BTreeSet<String>,
    /// Widths requiring local v2 input specializations.
    pub bitset_inputs: BTreeSet<u64>,
    pub uses_point: bool,
    pub uses_matrix_value: bool,
    pub uses_graph_path: bool,
    pub uses_graph: bool,
    pub uses_graph_grid: bool,
    pub uses_grid_bounds: bool,
    pub geometry_sections: BTreeSet<&'static str>,
    pub uses_text: bool,
    pub uses_set: bool,
    pub uses_union_find: bool,
    pub uses_fenwick: bool,
    pub rolling_windows: bool,
    pub uses_sequence_reorder: bool,
    /// A projection can use the small slice runtime only when every copy is
    /// a signed bracket slice of vec<i64>. Any other copy disqualifies it.
    pub uses_slice_copy: bool,
    pub non_core_slice: bool,
    pub uses_trace: bool,
    pub uses_struct_format: bool,
    pub uses_trace_struct_format: bool,
    pub uses_range: bool,
    pub uses_ordered_subsequences: bool,
    pub uses_math: bool,
    pub uses_acl_floor_sum: bool,
    pub uses_convolution998: bool,
    /// Select the full runtime even if earlier operations used stock helpers.
    pub full_io: bool,
    pub print_kinds: BTreeSet<String>,
    /// One type per positional print operand, in checking order, with repeats.
    pub output_types: Vec<Type>,
}

impl Effects {
    pub fn merge(&mut self, other: &Self) {
        self.header_features.extend(&other.header_features);
        self.features.extend(&other.features);
        self.acl_modints.extend(other.acl_modints.iter().cloned());
        self.bitset_inputs.extend(&other.bitset_inputs);
        self.uses_point |= other.uses_point;
        self.uses_matrix_value |= other.uses_matrix_value;
        self.uses_graph_path |= other.uses_graph_path;
        self.uses_graph |= other.uses_graph;
        self.uses_graph_grid |= other.uses_graph_grid;
        self.uses_grid_bounds |= other.uses_grid_bounds;
        self.geometry_sections.extend(&other.geometry_sections);
        self.uses_text |= other.uses_text;
        self.uses_set |= other.uses_set;
        self.uses_union_find |= other.uses_union_find;
        self.uses_fenwick |= other.uses_fenwick;
        self.rolling_windows |= other.rolling_windows;
        self.uses_sequence_reorder |= other.uses_sequence_reorder;
        self.uses_slice_copy |= other.uses_slice_copy;
        self.non_core_slice |= other.non_core_slice;
        self.uses_trace |= other.uses_trace;
        self.uses_struct_format |= other.uses_struct_format;
        self.uses_trace_struct_format |= other.uses_trace_struct_format;
        self.uses_range |= other.uses_range;
        self.uses_ordered_subsequences |= other.uses_ordered_subsequences;
        self.uses_math |= other.uses_math;
        self.uses_acl_floor_sum |= other.uses_acl_floor_sum;
        self.uses_convolution998 |= other.uses_convolution998;
        self.full_io |= other.full_io;
        self.print_kinds.extend(other.print_kinds.iter().cloned());
        self.output_types.extend_from_slice(&other.output_types);
    }

    pub fn add(&mut self, name: &'static str) {
        self.features.insert(name);
    }

    /// Compiler.parse_type records features even for unused parameter types.
    pub fn annotation(&mut self, ty: &Type) {
        if let Some((_, section)) = ty
            .name
            .strip_prefix("geo:")
            .and_then(super::geometry::shape)
        {
            self.geometry_sections.insert(section);
        }
        if ty.is_modint() {
            self.acl_modints.insert(ty.name.clone());
        }
        use HeaderFeature::*;
        let feature = match ty.name.as_str() {
            "segment_tree" => Some(SegmentTree),
            "coordinate_compressor" => Some(CoordinateCompressor),
            "dp_options" | "subset_sum_counter" => Some(Dp),
            "gauss_jordan_result" | "shaped_gauss_jordan_result" | "linear_system_result" => {
                Some(MatrixElimination)
            }
            "interval_set" | "disjoint_sparse_table" | "sliding_window_aggregation" => {
                Some(Advanced)
            }
            "dfs_result" => Some(Dfs),
            "heavy_light" | "tree_info" | "lowest_common_ancestor" | "tree_diameter_result" => {
                Some(TreeQueries)
            }
            "functional_graph_info" | "functional_graph_orbit" | "functional_graph_doubling" => {
                Some(FunctionalGraph)
            }
            "minimum_spanning_forest" => Some(Kruskal),
            "bellman_ford_result" | "floyd_warshall_result" => Some(NegativePaths),
            "two_sat" => Some(TwoSat),
            "scc_graph" => Some(SccGraph),
            "max_flow" => Some(MaxFlow),
            "min_cost_flow" => Some(MinCostFlow),
            "range_assign_range_sum" => Some(RangeAssignRangeSum),
            "range_assign_range_min" => Some(RangeAssignRangeMin),
            "range_add_range_sum" => Some(RangeAddRangeSum),
            "range_add_range_min" => Some(RangeAddRangeMin),
            "range_add_range_max" => Some(RangeAddRangeMax),
            _ => None,
        };
        if let Some(feature) = feature {
            self.header_features.insert(feature);
        }
        let first = ty.args.first().map(|arg| arg.name.as_str());
        let wide = matches!(first, Some("i128" | "u128"));
        match ty.name.as_str() {
            "range_add_range_sum" | "range_add_range_min" | "range_add_range_max"
                if !matches!(first, None | Some("i32" | "i64")) =>
            {
                self.add("WIDE_RANGE_ADD")
            }
            "fenwick" | "range_fenwick" => {
                self.uses_fenwick = true;
                if wide {
                    self.add("WIDE_FENWICK");
                }
            }
            "union_find" | "weighted_union_find" => self.uses_union_find = true,
            "shortest_path_result" if wide => self.add("WIDE_DIJKSTRA"),
            "Point" => self.uses_point = true,
            "matrix" => self.uses_matrix_value = true,
            "graph" | "shortest_path_result" | "bellman_ford_result" | "floyd_warshall_result" => {
                self.uses_graph_path = true
            }
            "connected_components_result"
            | "strongly_connected_components_result"
            | "euler_trail_result"
            | "graph_cycle_result"
            | "low_link_result" => self.uses_graph = true,
            "grid_bfs_result" => self.uses_graph_grid = true,
            "grid_bounds_result" => self.uses_grid_bounds = true,
            "comb" => self.uses_math = true,
            "sparse_table"
            | "range_min_static"
            | "wavelet_matrix"
            | "weighted_wavelet_matrix"
            | "imos"
            | "imos2d" => self.uses_range = true,
            "trie" | "aho_corasick" => self.uses_text = true,
            "setpq" => self.add("SETPQ"),
            "max_heap" => self.add("HEAP_ORDER"),
            _ => {}
        }
        for child in &ty.args {
            self.annotation(child);
        }
    }

    pub fn print(&mut self, args: &[Value]) {
        self.output_types.extend(args.iter().map(|v| v.ty.clone()));
        // A single non-stock operand selects full I/O for the entire call.
        // Do not change previously recorded print kinds or drop operand types.
        if !args.iter().all(|v| stock_output(&v.ty)) {
            self.full_io = true;
            return;
        }
        self.add("STOCK_PRINT");
        for arg in args {
            let ty = &arg.ty;
            self.print_kinds.insert(ty.name.clone());
            if crate::output::numeric_window(ty).is_some() {
                self.add("STOCK_WINDOW_ROW_PRINT");
            }
            if ty.name == "dict" {
                self.add("STOCK_MAP_PRINT");
            }
            if has_tuple(ty) {
                self.add("STOCK_TUPLE_PRINT");
            }
            if ty.name == "vec" && ty.args.first().is_some_and(|t| t.name == "vec") {
                self.add("STOCK_MATRIX_PRINT");
            }
        }
    }

    /// Input dimensions wrap the checked base type in one vec per dimension.
    /// Use the result so expected-type inference and explicit input agree.
    pub fn input(&mut self, types: &[Type], dims: &[Value], result: &Type) {
        for ty in types {
            self.annotation(ty);
        }
        if let ("set", [key]) = (result.name.as_str(), result.args.as_slice()) {
            if self.input_type(key) {
                self.add("STOCK_ASSOCIATIVE_READ");
                self.add("STOCK_READ");
                self.add("STOCK_INPUT_DIMENSION");
            }
            return;
        }
        let mut base = result;
        for _ in dims {
            let ("vec", [inner]) = (base.name.as_str(), base.args.as_slice()) else {
                self.full_io = true;
                return;
            };
            base = inner;
        }
        if self.input_type(base) || base.name == "bitset" {
            self.add("STOCK_READ");
            if !dims.is_empty() {
                self.add("STOCK_VECTOR");
                self.add("STOCK_INPUT_DIMENSION");
            }
            if dims.len() == 2 {
                self.add("STOCK_MATRIX");
            }
        }
    }

    pub fn split_input(&mut self, types: &[Type], dims: &[Value], count: usize) {
        if !dims.is_empty() {
            // split_shaped_input reads each field in a generated loop. It
            // records input_type effects only, even for checked dimensions.
            for ty in types {
                self.annotation(ty);
                self.input_type(ty);
            }
            return;
        }
        let base = match types {
            [] => Type::new("tuple", vec![Type::named("i64"); count]),
            [ty] if scalar(ty) => Type::new("tuple", vec![ty.clone(); count]),
            [ty] => ty.clone(),
            fields => Type::new("tuple", fields.to_vec()),
        };
        self.input(types, dims, &base);
    }

    /// Return stock_input_type while applying input_type to every field. A
    /// direct bitset has a dedicated reader but is not a stock tuple field.
    pub(super) fn input_type(&mut self, ty: &Type) -> bool {
        let supported = match ty.name.as_str() {
            "bitset" => {
                self.add("STOCK_READ");
                if let [width] = ty.args.as_slice()
                    && let Ok(n) = width.name.parse::<u64>()
                {
                    self.bitset_inputs.insert(n);
                }
                return false;
            }
            "tuple" | "pair" => {
                let mut stock = true;
                for field in &ty.args {
                    stock &= self.input_type(field);
                }
                stock
            }
            "Point" | "array" | "optional" => ty.args.first().is_some_and(|t| self.input_type(t)),
            _ => scalar(ty) || ty.is_modint(),
        };
        if !supported {
            self.full_io = true;
            return false;
        }
        match ty.name.as_str() {
            "pair" => self.add("STOCK_PAIR_READ"),
            "Point" => self.add("STOCK_POINT_READ"),
            "array" => self.add("STOCK_ARRAY_READ"),
            "optional" => self.add("STOCK_OPTIONAL_READ"),
            "u32" | "u64" | "u128" => self.add("STOCK_UNSIGNED_READ"),
            "ld" => self.add("STOCK_LD_READ"),
            _ if ty.modulus().is_some() => self.add("STOCK_FIXED_MODINT_READ"),
            _ => {}
        }
        true
    }
}

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string")
}

fn has_tuple(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "pair" | "tuple") || ty.args.iter().any(has_tuple)
}

fn stock_output(ty: &Type) -> bool {
    fn leaf(ty: &Type) -> bool {
        scalar(ty)
            || ty.name == "Point" && ty.args.first().is_some_and(scalar)
            || matches!(ty.name.as_str(), "tuple" | "pair") && ty.args.iter().all(leaf)
    }
    if crate::output::numeric_window(ty).is_some() {
        return true;
    }
    if matches!(
        ty.name.as_str(),
        "array" | "list" | "deque" | "set" | "multiset" | "unordered_set" | "setpq"
    ) {
        return ty.args.first().is_some_and(leaf);
    }
    if ty.name == "dict" {
        return ty.args.iter().all(scalar);
    }
    if let ("list", [element]) = (ty.name.as_str(), ty.args.as_slice()) {
        return leaf(element);
    }
    let mut inner = ty;
    for _ in 0..2 {
        if let ("vec", [element]) = (inner.name.as_str(), inner.args.as_slice()) {
            inner = element;
        }
    }
    leaf(inner)
}

/// V2 sorts by the type spelling. For example, bitset<40> precedes bitset<4>.
/// Validate the entire token before extraction to avoid leaving high bits
/// for the next read.
pub(super) fn bitset_readers(widths: &BTreeSet<u64>) -> impl Iterator<Item = String> {
    let mut sorted: Vec<_> = widths.iter().copied().collect();
    sorted.sort_by_cached_key(|n| format!("bitset<{n}>"));
    sorted.into_iter().map(|n|format!(
        "namespace kuma_rt {{ template<> inline std::bitset<{n}> read<std::bitset<{n}>>() {{ return \
         ([](const std::string& s) {{ if (s.size() > {n}ULL || s.find_first_not_of(\"01\") != std::string::npos) \
         throw std::invalid_argument(\"bitset: invalid binary string or width\"); \
         return std::bitset<{n}>(s); }}(kuma_rt::read<std::string>())); }} }}"
    ))
}
