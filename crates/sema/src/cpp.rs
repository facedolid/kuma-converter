//! C++ storage spellings for checked Kuma types (compiler.py, Type.cpp).
use crate::Type;

fn atomic(name: &str) -> Option<String> {
    Some(
        match name {
            "i64" => "long long",
            "i32" => "int",
            "i128" => "::i128",
            "u32" => "unsigned int",
            "u64" => "unsigned long long",
            "u128" => "::u128",
            "f64" => "double",
            "ld" => "long double",
            "string" => "std::string",
            "bool" | "char" | "void" => name,
            "random_engine" => "std::mt19937_64",
            "range" => "kuma_rt::Range",
            "union_find" => "::UnionFind",
            // The second field keeps the original size for bounds checks
            // even when ACL's assert() is compiled out with -DNDEBUG.
            "atcoder::dsu" => "::std::pair<::atcoder::dsu, int>",
            "atcoder::modint" => "::atcoder::modint",
            "weighted_union_find" => "::CheckedWeightedUnionFind",
            "k_smallest_sum" => "::ac_detail::algorithm::CheckedKSmallestSum",
            "interval_set" => "::CheckedIntervalSet",
            "dp_options" => "::DpOptions",
            "rolling_hash" => "::ac_detail::algorithm::CheckedRollingHash",
            "trie" => "::CheckedTrie",
            "aho_corasick" => "::CheckedAhoCorasick",
            "functional_graph_info" => "::FunctionalGraphInfo",
            "functional_graph_orbit" => "::FunctionalGraphOrbit",
            "functional_graph_doubling" => "::CheckedFunctionalGraphDoubling",
            "minimum_spanning_forest" => "::MinimumSpanningForest<long long>",
            "shortest_path_result" => "::ac_graph_detail::CheckedShortestPath",
            "grid_bfs_result" => "::ac_graph_detail::CheckedGridBfs",
            "grid_bounds_result" => "::ac_detail::grid::KumaGridBounds",
            "connected_components_result" => "::ac_graph_detail::CheckedConnectedComponents",
            "strongly_connected_components_result" => {
                "::ac_graph_detail::CheckedStronglyConnectedComponents"
            }
            "bellman_ford_result" => "::CheckedBellmanFord",
            "floyd_warshall_result" => "::CheckedFloydWarshall",
            "tree_info" => "::TreeInfo",
            "lowest_common_ancestor" => "::CheckedLowestCommonAncestor",
            "tree_diameter_result" => "::TreeDiameterResult<long long>",
            "euler_trail_result" => "::ac_graph_detail::CheckedEulerTrailResult",
            "graph_cycle_result" => "::ac_graph_detail::CheckedCycleResult",
            "low_link_result" => "::LowLinkResult",
            "graph" => "::ac_graph_detail::CheckedGraph",
            "scc_graph" => "::kuma_rt::CheckedSccGraph",
            "two_sat" => "::kuma_rt::CheckedTwoSat",
            "max_flow" => "::CheckedMaxFlow",
            "min_cost_flow" => "::CheckedMinCostFlow",
            "dynamic_bitset" => "kuma_rt::DynamicBitset",
            "dfs_result" => "::DfsResult",
            "heavy_light" => "::HeavyLightDecomposition",
            "range_assign_range_min" => "::RangeAssignRangeMin",
            "range_assign_range_sum" => "::RangeAssignRangeSum",
            "range_add_range_sum" => "::ac_detail::RangeAddRangeSum",
            "range_add_range_min" => "::ac_detail::RangeAddRangeExtremum<1>",
            "range_add_range_max" => "::ac_detail::RangeAddRangeExtremum<2>",
            "subsets_view" => "std::ranges::iota_view<unsigned long long, unsigned long long>",
            "combination_indices_view" => "kuma_rt::CombinationIndicesView",
            _ => return None,
        }
        .into(),
    )
}

fn integer_arg(t: &Type) -> Option<i64> {
    let value: i64 = t.name.parse().ok()?;
    (t.args.is_empty()
        && t.callbacks.is_empty()
        && t.modulus_guards.is_empty()
        && t.name == value.to_string())
    .then_some(value)
}

fn bind_modulus(element: &Type, cpp: &str, storage: String) -> String {
    if element.name == "dynamic_modint" {
        format!("::kuma_rt::ModulusBound<{cpp}, {storage}>")
    } else {
        storage
    }
}

impl Type {
    pub fn is_iterator(&self) -> bool {
        matches!(
            self.name.as_str(),
            "iterator" | "const_iterator" | "reverse_iterator" | "const_reverse_iterator"
        )
    }
    /// Render canonical semantic types, rejecting unsupported or malformed type trees.
    /// This does not select runtime features or emit provider headers.
    pub fn cpp(&self) -> Option<String> {
        if matches!(
            self.name.as_str(),
            "recur" | "memoize" | "recursive_self" | "memoized_self"
        ) {
            if self.args.is_empty()
                || !self.callbacks.is_empty()
                || (self.name != "memoize" && !self.modulus_guards.is_empty())
            {
                return None;
            }
            let wrapper = match self.name.as_str() {
                "recur" => "Recursive",
                "memoize" if self.args[1..].iter().any(Type::memo_product_key) => "ProductMemoized",
                "memoize" => "Memoized",
                _ => "RecursiveSelf",
            };
            let signature = self
                .args
                .iter()
                .map(Type::cpp)
                .collect::<Option<Vec<_>>>()?
                .join(", ");
            let mut code = format!("::kuma_rt::{wrapper}<{signature}>");
            for mint in &self.modulus_guards {
                code = format!("::kuma_rt::ModulusBound<{}, {code}>", mint.cpp()?);
            }
            return Some(code);
        }
        if self.name == "lazy_segment_tree" && self.args.len() == 2 && self.callbacks.len() == 5 {
            let mut params = self
                .args
                .iter()
                .map(Type::cpp)
                .collect::<Option<Vec<_>>>()?;
            params.extend(self.callbacks.iter().cloned());
            let storage = format!(
                "::ac_detail::algorithm::checked_lazy_segment_tree<{}>",
                params.join(", ")
            );
            if self.modulus_guards.is_empty() {
                return Some(storage);
            }
            let guards = self
                .modulus_guards
                .iter()
                .map(Type::cpp)
                .collect::<Option<Vec<_>>>()?;
            return Some(format!(
                "::kuma_rt::LockedModulusStorage<{storage}, {}>",
                guards.join(", ")
            ));
        }
        if !self.callbacks.is_empty() || !self.modulus_guards.is_empty() {
            return None;
        }
        let name = self.name.as_str();
        let args = self.args.as_slice();
        if let Some(shape) = name.strip_prefix("geo:") {
            return (args.is_empty() && crate::check::geometry::shape(shape).is_some())
                .then(|| format!("kuma_gen_geometry::{shape}"));
        }
        if let Some(record) = name.strip_prefix("record:") {
            return (args.is_empty()
                && record
                    .as_bytes()
                    .first()
                    .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
                && record
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'_'))
            .then(|| format!("kuma_gen_type_{record}"));
        }
        match (name, args) {
            ("mint998244353" | "mint1000000007", []) => {
                return Some(format!("::atcoder::static_modint<{}>", self.modulus()?));
            }
            (_, [owner]) if self.is_iterator() => {
                let qualifiers = match name {
                    "const_iterator" => ", true",
                    "const_reverse_iterator" => ", true, true",
                    "reverse_iterator" => ", false, true",
                    _ => "",
                };
                let storage = match owner.name.as_str() {
                    "matrix" => {
                        Type::new("vec", vec![Type::new("vec", owner.args.clone())]).cpp()?
                    }
                    "Point" => Type::new("array", owner.args.clone()).cpp()?,
                    _ => owner.cpp()?,
                };
                return Some(format!(
                    "::kuma_gen_checked_iterator<{storage}{qualifiers}>"
                ));
            }
            ("subsets_view", [ty]) if ty.name == "u64" => return atomic(name),
            ("combination_indices_view", [_]) => return atomic(name),
            ("combinations_view", [row]) if row.name == "vec" => {
                return Some(format!(
                    "kuma_rt::CombinationsView<{}>",
                    row.args.first()?.cpp()?
                ));
            }
            ("tuple", []) => return Some("std::tuple<>".into()),
            (_, []) => return atomic(name),
            ("modint", [n]) if (1..=i32::MAX as i64).contains(&integer_arg(n)?) => {
                return Some(format!("::atcoder::static_modint<{}>", n.name));
            }
            ("atcoder::dynamic_modint", [n]) if i32::try_from(integer_arg(n)?).is_ok() => {
                return Some(format!("::atcoder::dynamic_modint<{}>", n.name));
            }
            ("dynamic_modint", [n]) if i32::try_from(integer_arg(n)?).is_ok() => {
                return Some(format!("::kuma_rt::DynamicModint<{}>", n.name));
            }
            ("bitset", [n]) if integer_arg(n)? >= 0 => {
                return Some(format!("std::bitset<{}>", n.name));
            }
            ("array", [elem, n])
                if elem.name != "void" && (0..=i32::MAX as i64).contains(&integer_arg(n)?) =>
            {
                return Some(format!("std::array<{}, {}>", elem.cpp()?, n.name));
            }
            ("Point", [elem, n]) if elem.is_numeric() && matches!(integer_arg(n)?, 2 | 3) => {
                return Some(format!("::Point<{}, {}>", elem.cpp()?, n.name));
            }
            _ => {}
        }
        if args.iter().any(|arg| arg.name == "void") {
            return None;
        }
        let mut parts = args.iter().map(Type::cpp).collect::<Option<Vec<_>>>()?;
        let element = &args[0];
        let cpp = &parts[0];
        let family = match (name, args) {
            ("tuple", _) => "std::tuple",
            ("pair", [_, _]) => "std::pair",
            ("dict", [_, _]) => "std::map",
            ("multimap", [_, _]) => "std::multimap",
            ("vec", [_]) => "std::vector",
            ("optional" | "set" | "multiset" | "queue" | "stack" | "deque" | "list", [_]) => {
                return Some(format!("std::{name}<{cpp}>"));
            }
            ("unordered_map" | "unordered_multimap", [_, _])
            | ("unordered_set" | "unordered_multiset", [_]) => {
                if matches!(element.name.as_str(), "i128" | "u128") {
                    parts.push(format!("::kuma_rt::Integer128Hash<{cpp}>"));
                }
                return Some(format!("std::{name}<{}>", parts.join(", ")));
            }
            ("SortedList", [_] | [_, _]) => "kuma_rt::SortedList",
            ("matrix", [_]) => "::Matrix",
            ("prefix2d", [_]) if element.is_numeric() || element.is_modint() => "kuma_rt::Prefix2D",
            ("min_heap" | "max_heap", [_]) => {
                let order = if name == "min_heap" {
                    "std::greater"
                } else {
                    "::kuma_rt::SetPriorityOrder"
                };
                return Some(format!(
                    "std::priority_queue<{cpp}, std::vector<{cpp}>, {order}<{cpp}>>"
                ));
            }
            ("setpq", [_]) => "::kuma_rt::SetPriorityQueue",
            ("coordinate_compressor", [_]) => "::CoordinateCompressor",
            ("wavelet_matrix", [_]) if element.is_integer() => "::WaveletMatrix",
            ("weighted_wavelet_matrix", [_]) if element.is_integer() => "::WeightedWaveletMatrix",
            ("range_min_static", [_]) => "::RangeMinStatic",
            ("graph", [_]) if element.is_numeric() => "::ac_graph_detail::CheckedGraphAs",
            ("minimum_spanning_forest", [_]) if element.is_numeric() => "::MinimumSpanningForest",
            ("max_flow", [_]) if element.is_integer() => "::CheckedMaxFlowAs",
            ("min_cost_flow", [cap, cost])
                if cap.is_integer() && matches!(cost.name.as_str(), "i32" | "i64" | "i128") =>
            {
                "::CheckedMinCostFlowAs"
            }
            ("k_smallest_sum", [_]) if element.is_numeric() => {
                "::ac_detail::algorithm::CheckedKSmallestSumAs"
            }
            ("rolling_hash", [_]) if element.name == "u64" => {
                "::ac_detail::algorithm::CheckedRollingHashAs"
            }
            ("interval_set", [_]) if element.is_integer() => "::CheckedIntervalSetAs",
            ("interval_set", [key, count])
                if key.is_integer() && matches!(count.name.as_str(), "i64" | "u64" | "u128") =>
            {
                "::CheckedIntervalSetAs"
            }
            ("dp_options", [_]) if element.name == "u64" => return atomic(name),
            ("comb", [_]) if element.is_modint() || element.name == "i64" => {
                "::ac_detail::CheckedComb"
            }
            ("gauss_jordan_result", [_]) => "::ac_detail::matrix::KumaGaussJordanResult",
            ("shaped_gauss_jordan_result", [_]) => "::GaussJordanResult",
            ("linear_system_result", [_]) => "::LinearSystemResult",
            ("enumerate_view", [_, _]) => {
                return Some(format!("kuma_rt::EnumerateView<{}, {cpp}>", parts[1]));
            }
            ("zip_view", _) => "kuma_rt::ZipView",
            ("product_view", _) => "kuma_rt::ProductView",
            ("rectangle", [_]) => "::kuma_rt::KumaRectangle",
            ("rectangles_view", [_]) => "::kuma_rt::KumaRectangles",
            ("windows_view", [_]) => "::kuma_rt::WindowsView",
            ("window_row", [_]) => return Some(format!("::kuma_rt::WindowsView<{cpp}>::Row")),
            ("set_bits_view", [_]) => "kuma_rt::SetBitsView",
            ("submasks_view", [_]) => "kuma_rt::SubmasksView",
            ("descending_integral_key", [_]) if element.is_integer() => {
                "ac::descending_integral_key"
            }
            (_, [_]) => return specialized(name, element, cpp),
            _ => return None,
        };
        Some(format!("{family}<{}>", parts.join(", ")))
    }
}

fn specialized(name: &str, element: &Type, cpp: &str) -> Option<String> {
    let ty = element.name.as_str();
    let wide = matches!(ty, "i128" | "u128");
    let storage = match name {
        "shortest_path_result"
        | "tree_diameter_result"
        | "bellman_ford_result"
        | "floyd_warshall_result"
        | "lowest_common_ancestor"
            if wide || matches!(ty, "f64" | "ld") =>
        {
            let exact = if wide {
                "ExactInt128Sum"
            } else {
                "ExactBinaryFloatSum"
            };
            let sum = format!("::ac_detail::algorithm::{exact}<{cpp}>");
            return Some(match name {
                "shortest_path_result" if wide => format!(
                    "::ac_graph_detail::CheckedShortestPathAs<{cpp}, ::kuma_rt::WideIntegerSum>"
                ),
                "shortest_path_result" => {
                    format!("::ac_graph_detail::CheckedShortestPathAs<{cpp}>")
                }
                "tree_diameter_result" => format!("::TreeDiameterResult<{cpp}>"),
                "bellman_ford_result" => {
                    format!("std::pair<::CheckedBellmanFord, std::vector<std::optional<{sum}>>>")
                }
                "floyd_warshall_result" => format!(
                    "std::pair<bool, std::vector<std::vector<std::pair<signed char, {sum}>>>>"
                ),
                _ => format!("std::pair<::CheckedLowestCommonAncestor, std::vector<{sum}>>"),
            });
        }
        "range_add_range_min"
        | "range_add_range_max"
        | "range_add_range_sum"
        | "range_assign_range_min"
        | "range_assign_range_sum"
            if element.is_integer() =>
        {
            if matches!(ty, "i32" | "i64") {
                return atomic(name);
            }
            return Some(match name {
                "range_assign_range_min" => format!("::RangeAssignRangeMinAs<{cpp}>"),
                "range_assign_range_sum" => format!("::RangeAssignRangeSumAs<{cpp}>"),
                _ => {
                    let mode = match name {
                        "range_add_range_min" => 1,
                        "range_add_range_max" => 2,
                        _ => 0,
                    };
                    format!("::kuma_rt::WideRangeAdd<{cpp}, {mode}>")
                }
            });
        }
        "weighted_union_find" if element.is_numeric() || element.is_modint() => {
            format!("::ac_detail::algorithm::CheckedWeightedUnionFindAs<{cpp}>")
        }
        "subset_sum_counter" if element.is_integer() || element.is_modint() => {
            format!("::ac_detail::dp::SubsetSumCounterStorage<{cpp}>")
        }
        "imos" | "imos2d" if element.is_numeric() || element.is_modint() => {
            let suffix = if name == "imos2d" { "2D" } else { "" };
            if ty == "i64" {
                format!("::CheckedImos{suffix}")
            } else if element.is_integer() {
                format!("::ac_detail::algorithm::CheckedIntegralImos{suffix}<{cpp}>")
            } else {
                format!("::ac_detail::algorithm::ModularImos{suffix}<{cpp}>")
            }
        }
        "fenwick" | "range_fenwick" if element.is_numeric() || element.is_modint() => {
            let range = name == "range_fenwick";
            match ty {
                "i128" | "u128" => format!("::kuma_rt::WideFenwick<{cpp}, {range}>"),
                "i32" => format!("::ac_detail::algorithm::CheckedFenwick32<{range}>"),
                "i64" | "u32" | "u64" => {
                    format!("::ac_detail::algorithm::CheckedFenwickInteger<{cpp}, {range}>")
                }
                _ if range => format!("::RangeFenwick<{cpp}>"),
                _ => format!("::Fenwick<{cpp}>"),
            }
        }
        "segment_tree"
        | "disjoint_sparse_table"
        | "sliding_window_aggregation"
        | "sparse_table" => {
            let family = match name {
                "segment_tree" => "SegmentTree",
                "disjoint_sparse_table" => "DisjointSparseTable",
                "sliding_window_aggregation" => "CheckedSlidingWindowAggregation",
                _ => "CheckedSparseTable",
            };
            format!(
                "::kuma_rt::CheckedRangeStorage<::{family}<{cpp}, std::function<{cpp}({cpp}, {cpp})>>>"
            )
        }
        _ => return None,
    };
    Some(bind_modulus(element, cpp, storage))
}
