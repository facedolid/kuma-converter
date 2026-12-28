//! Stable v2 checked header order. The caller supplies typed facts, never
//! header strings, guard identifiers or names extracted from generated C++.
use super::{helpers, CheckedOptions, Diagnostic, LibraryRequirements, ProgramRequirements};
use std::fmt::Write;

/// Optional effects beyond the original [LibraryRequirements] contract.
/// Pass only facts from the current checked lowering. Repeated facts have no
/// effect. The order of includes and ACL diagnostics is compiler-defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

use HeaderFeature::*;

const ACL: &[(HeaderFeature, &str)] = &[
    (RangeAddRangeSum, "range_add_range_sum"),
    (RangeAddRangeMax, "range_add_range_max"),
    (RangeAddRangeMin, "range_add_range_min"),
    (RangeAssignRangeMin, "range_assign_range_min"),
    (RangeAssignRangeSum, "range_assign_range_sum"),
    (LazySegmentTree, "lazy_segment_tree"),
    (TwoSat, "two_sat"),
    (SccGraph, "scc_graph"),
    (MaxFlow, "max_flow"),
    (MinCostFlow, "min_cost_flow"),
];

fn require_acl(out: &mut String, name: &str) {
    writeln!(
        out,
        "#ifndef AC_HAS_ACL\n#error \"Kuma {name} requires AtCoder Library (ACL)\"\n#endif"
    )
    .unwrap();
}

fn guarded(out: &mut String, header: &str, guards: &[&str]) {
    for guard in guards {
        writeln!(out, "#define kuma_gen_{guard}").unwrap();
    }
    writeln!(out, "#include \"ac_{header}.hpp\"").unwrap();
    for guard in guards.iter().rev() {
        writeln!(out, "#undef kuma_gen_{guard}").unwrap();
    }
}

impl LibraryRequirements {
    fn graph(self, out: &mut String, extra: &[HeaderFeature]) {
        let has = |feature| extra.contains(&feature);
        let tree = has(TreeQueries) || has(Kruskal);
        let validation = has(TreeQueries) || has(AdjacencyTreeCheck) || has(Rerooting);
        // Tree, functional graph and DFS each have their own partial
        // header. As soon as two are needed, include the full header once.
        let full = self.uses_graph
            || (tree && (has(FunctionalGraph) || has(Dfs)))
            || (has(FunctionalGraph) && has(Dfs));
        if self.uses_graph_path
            || self.uses_graph_grid
            || full
            || tree
            || has(Dfs)
            || has(Rerooting)
        {
            let mut guards = Vec::new();
            if !has(GraphOutput) {
                guards.push("without_graph_output");
            }
            if !has(NegativePaths) {
                guards.push("without_negative_paths");
            }
            guarded(out, "graph_path", &guards);
        }
        if has(Rerooting) {
            guarded(out, "rerooting", &[]);
        } else if validation && (full || tree) {
            guarded(out, "rerooting", &["without_rerooting"]);
        }
        if self.uses_graph_grid {
            guarded(out, "graph_grid", &[]);
        }
        if full || tree {
            let mut guards = Vec::new();
            if !full {
                guards.push("tree_only");
            }
            if !tree {
                guards.push("without_weighted_tree_queries");
            }
            if !has(TreeQueries) {
                guards.push("without_tree_queries");
            }
            if !validation {
                guards.push("without_tree_validation");
            }
            if full && !has(FunctionalGraph) {
                guards.push("without_functional_graph");
            }
            guarded(out, "graph_algorithms", &guards);
        } else if has(FunctionalGraph) {
            guarded(out, "graph_algorithms", &["functional_graph_only"]);
        } else if has(Dfs) {
            guarded(out, "graph_algorithms", &["dfs_only"]);
        }
    }

    fn after_math(self, out: &mut String, options: &CheckedOptions<'_>, extra: &[HeaderFeature]) {
        let has = |feature| extra.contains(&feature);
        if has(Matrix) {
            guarded(out, "matrix", &[]);
        } else if self.uses_matrix_value && !has(MatrixElimination) {
            guarded(out, "matrix_value", &[]);
        }
        if has(MatrixElimination) {
            let guards: &[&str] = if has(UnsignedElimination) {
                &[]
            } else {
                &["without_unsigned_elimination"]
            };
            guarded(out, "matrix_elimination", guards);
        }
        for (used, header) in [
            (has(Enumeration), "enumeration"),
            (self.uses_set, "set"),
            (has(Hash), "hash"),
            (self.uses_text, "text"),
            (options.uses_union_find, "union_find"),
            (has(SegmentTree), "segment_tree"),
            (options.uses_fenwick, "fenwick"),
            (has(Dp), "dp"),
        ] {
            if used {
                guarded(out, header, &[]);
            }
        }
        let acl_range = extra.iter().any(|feature| {
            matches!(
                feature,
                RangeAddRangeSum
                    | RangeAddRangeMax
                    | RangeAddRangeMin
                    | RangeAssignRangeMin
                    | RangeAssignRangeSum
                    | LazySegmentTree
            )
        });
        if self.uses_range || acl_range {
            guarded(out, "range", &[]);
        } else if self.uses_ordered_subsequences {
            guarded(out, "range", &["ordered_subsequences_only"]);
        } else if has(CoordinateCompressor) {
            guarded(out, "range", &["coordinate_compressor_only"]);
        }
        if has(Advanced) {
            guarded(out, "advanced", &[]);
        }
    }
}

impl ProgramRequirements {
    pub(super) fn render_headers(
        &self,
        options: &CheckedOptions<'_>,
        extra: &[HeaderFeature],
    ) -> Result<String, Diagnostic> {
        let libs = options.libraries;
        let mut out = String::new();
        if self.uses_acl_floor_sum {
            out.push_str(helpers::CPP_FLOOR_SUM);
        }
        if libs.uses_point {
            guarded(&mut out, "point", &[]);
        }
        libs.graph(&mut out, extra);
        if extra.contains(&MaxFlow) || extra.contains(&MinCostFlow) {
            guarded(&mut out, "flow", &[]);
        }
        if self.uses_math {
            out.push_str(crate::runtime::NUMBER_ONLY);
        }
        if self.uses_convolution998 {
            require_acl(&mut out, "convolution998");
        }
        libs.after_math(&mut out, options, extra);
        for name in &self.acl_modints {
            if matches!(name.as_str(), "atcoder::modint" | "atcoder::dynamic_modint") {
                // A direct ACL dynamic value is not Kuma's checked DynamicModint.
                // The explicit provider is selected before final expansion.
                continue;
            }
            if !matches!(
                name.as_str(),
                "dynamic_modint" | "mint1000000007" | "mint998244353" | "modint"
            ) {
                return Err(Diagnostic::error(
                    "KUMA_CODEGEN_INVALID_MODINT",
                    "検査済みのmodint型名が必要です",
                    None,
                ));
            }
            require_acl(&mut out, name);
        }
        for &(feature, name) in ACL {
            if extra.contains(&feature) {
                require_acl(&mut out, name);
            }
        }
        Ok(out)
    }
}
