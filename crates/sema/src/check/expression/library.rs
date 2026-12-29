//! Positional adapters match on both the call spelling and its typed receiver.
//! An unmatched family leaves the operands untouched for the next one.
use super::{Dispatch, PositionalCall, shared};
use crate::{
    Type,
    check::{self, Checker},
    scope::Scope,
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn positional_adapters(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        Some(match name {
            "segment_tree" if !method && n.args.len() < 3 => {
                self.additive_tree(scope, n, types, hint, protected)
            }
            "segment_tree" if !method => self.named_segment_tree(scope, n, types, hint, protected),
            _ if check::local_templates::handles(name, method) => {
                self.local_template(scope, n, hint, protected)
            }
            _ if check::dispatch_rectangles::handles(scope, n) => {
                self.dispatch_rectangles(scope, n, protected)
            }
            "split" | "split_into" | "getline_vec" | "getline_into" => {
                self.split_text(scope, n, protected)
            }
            // The numeric step adapter also recognizes reduce. Let the
            // aggregate checker bind its window fields and tuple patterns.
            _ if (name != "reduce" || !types.is_empty())
                && check::dispatch_steps::handles(scope, n) =>
            {
                self.dispatch_steps(scope, n, protected)
            }
            _ if check::dispatch_predicate::handles(scope, n) => {
                self.dispatch_predicate(scope, n, protected)
            }
            _ if check::dispatch_rank::handles(scope, n) => self.dispatch_rank(scope, n, protected),
            _ if check::dispatch_strings::handles(name, method)
                && (method || !self.records.contains(name)) =>
            {
                self.string_slice(scope, n, name, types.is_empty(), protected)
            }
            _ if check::sequence_dp::handles(scope, n) => {
                self.sequence_dp(scope, n, hint, protected)
            }
            _ if check::dispatch_library::handles(scope, n) => {
                self.dispatch_library(scope, n, hint, protected)
            }
            _ if check::dispatch_sequence::handles(scope, n) => {
                self.dispatch_sequence(scope, n, hint, protected)
            }
            _ if check::dispatch_views::handles(scope, n) => {
                self.dispatch_views(scope, n, protected)
            }
            _ => return None,
        })
    }

    pub(super) fn access_and_iterators(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        Some(match name {
            _ if check::graph_queries::handles(scope, n) => self.graph_query(scope, n, protected),
            _ if check::dispatch_graph::handles(scope, n) => {
                self.dispatch_graph(scope, n, hint, protected)
            }
            _ if check::extra_acl::handles(scope, n, hint) => {
                self.extra_acl(scope, n, hint, protected)
            }
            "get" | "set" | "prod"
                if method
                    && n.args
                        .first()
                        .is_some_and(|a| shared::segment_receiver(scope, a)) =>
            {
                self.segment_access(scope, n, protected)
            }
            _ if check::acl_container::handles(scope, n) => {
                self.acl_container(scope, n, hint, protected)
            }
            "sliced" => self.sliced(scope, n, hint, protected),
            "windows" => self.windows(scope, n, None, protected),
            "chmin" | "chmax" if types.is_empty() => {
                self.window_extremum(scope, n, name, protected)
            }
            "sum_all" | "to_vec" if types.is_empty() => self.row_method(scope, n, name, protected),
            "iter_idx" | "idx_iter" if !method => self.iterator(scope, n, name, protected),
            "begin" | "end" | "cbegin" | "cend" | "rbegin" | "rend" | "crbegin" | "crend"
            | "base"
                if method =>
            {
                self.iterator(scope, n, name, protected)
            }
            _ => return None,
        })
    }

    pub(super) fn library_aliases(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        let args = n.args.as_slice();
        if !method && matches!(name, "unordered_set" | "unordered_multiset") {
            return Some(self.hash_set(scope, n, hint, protected));
        }
        if !method && name == "set_is_subset" {
            return Some(self.subset(scope, n, hint, protected));
        }
        if check::utility::handles(name) {
            return Some(self.utility(scope, n, protected));
        }
        if !method && name == "graph_from_edges" {
            return Some(self.graph_from_edges(scope, n, hint, protected));
        }
        if check::graph_paths::handles(name) {
            return Some(self.path_alias(scope, n, name, protected));
        }
        if !method && check::graph_reader::reader(name) {
            return Some(self.graph_reader(scope, n, hint, protected));
        }
        if !method && matches!(name, "read_tree" | "read_graph") {
            return Some(self.read_adjacency(scope, n, name, protected));
        }
        if method && name == "same" {
            return Some(self.component_same(scope, n, types.is_empty(), protected));
        }
        if check::graph::handles(name) {
            return Some(self.graph(scope, n, hint, protected));
        }
        if !method && name == "accumulate" {
            return Some(self.standard(scope, n, name, protected));
        }
        if (!method
            && (matches!(
                name,
                "modint"
                    | "mint998244353"
                    | "mint1000000007"
                    | "dynamic_modint"
                    | "set_mod"
                    | "mint_mod"
                    | "mint_raw"
                    | "mint_cast"
                    | "mul_mod"
            ) || matches!((name, args.len()), ("inv_mod", 1) | ("pow_mod", 2))))
            || (method && matches!(name, "val" | "mod" | "inv" | "pow"))
        {
            return Some(self.modint(scope, n, name, types, hint, protected));
        }
        if (!method
            && matches!(
                name,
                "pow_mod"
                    | "inv_mod"
                    | "floor_sum"
                    | "crt"
                    | "convolution998"
                    | "convolution_ll"
                    | "z_algorithm"
                    | "suffix_array"
                    | "lcp_array"
            ))
            || matches!(
                name,
                "z_algorithm_bytes" | "suffix_array_bytes" | "lcp_array_bytes"
            )
        {
            return Some(self.acl(scope, n, name, hint, protected));
        }
        None
    }

    pub(super) fn aggregate_or_mapping(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        let args = n.args.as_slice();
        if types.is_empty() && matches!(name, "all" | "any" | "some" | "every") {
            // Keep the original node for name lookup and receiver probes.
            let aggregate = match name {
                "some" => "any",
                "every" => "all",
                _ => name,
            };
            return Some(self.aggregate(scope, n, aggregate, protected));
        }
        if (!method && name == "prefix_sum3d") || (name == "range_sum" && args.len() == 7) {
            return Some(self.prefix3d(scope, n, name, !types.is_empty(), protected));
        }
        if matches!(name, "prefix_sum" | "range_sum")
            || (!method && matches!(name, "prefix_sum2d" | "prefix2d"))
        {
            return Some(self.prefix_lower(scope, n, name, protected));
        }
        if method && matches!(name, "has_value" | "value_or" | "value") {
            return Some(self.optional_member(scope, n, name, protected));
        }
        if matches!(name, "frequencies" | "positions")
            || (!method && (name == "dict" || name == "map" && !types.is_empty()))
            || (method
                && matches!(
                    name,
                    "keys"
                        | "values"
                        | "at"
                        | "get"
                        | "erase"
                        | "insert"
                        | "try_emplace"
                        | "insert_or_assign"
                ))
        {
            return Some(self.dictionary(scope, n, name, types, hint, protected));
        }
        None
    }
}
