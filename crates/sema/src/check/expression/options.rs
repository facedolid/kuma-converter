//! Resolve keyword syntax without evaluating an operand until the selected
//! handler accepts that form. Typed options store keyword values in node.args;
//! plain keyword calls keep those expressions next to their names.
use super::{Dispatch, shared, unsupported_keywords};
use crate::{
    Diagnostic, Type,
    check::{self, Checker},
    program::{Expr, ExprKind as E},
    scope::Scope,
};
use std::collections::BTreeSet;

fn shadowed_option(scope: &mut Scope, n: &Expr<'_>, name: &str) -> Diagnostic {
    let callable = scope.find(name).is_some_and(|s| s.ty.name == "function");
    scope.record_use(name, n.site);
    if callable {
        Diagnostic::new("通常の関数とアロー関数には位置引数だけを渡してください")
    } else {
        Diagnostic::new(format!("{name} は関数として呼び出せません"))
    }
}

impl Checker<'_> {
    // The sorted-list overloads between distinct and removal also handle positional calls.
    pub(super) fn collection_options(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let options = match n.kind {
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                Some((name, method))
            }
            _ => None,
        };
        if let Some((name, method)) = options {
            if check::sequence_dp::handles(scope, n) {
                return Some(self.sequence_dp(scope, n, hint, protected));
            }
            if let Some(result) = self.collection_operation(scope, n, name, method, hint, protected)
            {
                return Some(result);
            }
            if matches!(n.kind, E::KeywordCall { .. })
                && check::distinct::handles(name, method)
                && (method || scope.find(name).is_none())
            {
                return Some(self.distinct(scope, n, name, hint, protected));
            }
        }
        if check::sorted_list::handles(scope, n) {
            return Some(self.sorted_list(scope, n, protected));
        }
        let (name, method) = options?;
        if matches!(n.kind, E::KeywordCall { .. }) && (method || scope.find(name).is_none()) {
            if check::removal::handles(name, method) {
                return Some(self.removal(scope, n, name, hint, protected));
            }
            if matches!(
                name,
                "find" | "rfind" | "find_idx" | "rfind_idx" | "find_last_idx"
            ) {
                return Some(self.search(scope, n, name, protected));
            }
            if shared::is_zip(name, method) {
                return Some(self.zip(scope, n, hint, protected));
            }
            if (matches!(name, "sort" | "stable_sort" | "sorted" | "sorted_by")
                || method && name == "sort_by")
                && !check::dispatch_sequence::handles(scope, n)
            {
                return Some(self.vec_method(scope, n, name, protected));
            }
        }
        if !method && name == "graph_from_edges" && scope.find(name).is_none() {
            return Some(self.graph_from_edges(scope, n, hint, protected));
        }
        if !method && name == "graph" && scope.find(name).is_none() {
            let types = match &n.kind {
                E::TypedOptions { types, .. } => types.as_slice(),
                _ => &[],
            };
            return Some(self.construct_graph(scope, n, types, hint, protected));
        }
        None
    }

    pub(super) fn call_with_options(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        method: bool,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let plain = matches!(n.kind, E::KeywordCall { .. });
        if plain {
            if check::matrix::handles(scope, n) {
                return Some(self.matrix(scope, n, hint, protected));
            }
            if !method && name == "optional" && scope.find(name).is_none() {
                return Some(self.optional(scope, n, hint, protected));
            }
            if method && matches!(name, "has_value" | "value_or" | "value") {
                return Some(self.optional_member(scope, n, name, protected));
            }
            if !method && self.records.contains(name) {
                return Some(self.construct_record(scope, n, name, false, protected));
            }
            if !method && check::dispatch_matrix::operator(name) {
                return Some(Err(self.matrix_option_error(scope, n, name)));
            }
        }
        if matches!(
            name,
            "split" | "split_into" | "getline_into" | "getline_vec"
        ) {
            return Some(self.split_text(scope, n, protected));
        }
        if !method && check::graph_walk::builtin(name) && scope.find(name).is_some() {
            return Some(Err(shadowed_option(scope, n, name)));
        }
        if plain {
            if !method && let Some(error) = self.keyword_binding_error(scope, n, name) {
                return Some(Err(error));
            }
            if let Some(result) = self.keyword_builtin(scope, n, name, method, hint, protected) {
                return Some(result);
            }
        } else if !method && name == "max_heap" && scope.find(name).is_none() {
            return Some(self.adaptor(scope, n, hint, protected));
        } else if let E::TypedOptions { keywords, .. } = &n.kind
            && check::graph_walk::builtin(name)
        {
            let count = n.args.len().saturating_sub(keywords.len());
            return Some(if check::graph_walk::handles(name, method, count) {
                self.graph_walk(scope, n, name, false, &[], protected)
            } else {
                self.graph_analysis(scope, n, name, false, protected)
            });
        }
        if !method && check::graph_reader::reader(name) {
            return Some(self.graph_reader(scope, n, hint, protected));
        }
        if let Some(result) = self.graph_operation(scope, n, hint, protected) {
            return Some(result);
        }
        if let Some(result) = self.math_operation(scope, n, hint, protected) {
            return Some(result);
        }
        if plain && check::graph_queries::handles(scope, n) {
            return Some(self.graph_query(scope, n, protected));
        }
        if check::dispatch_graph::handles(scope, n) {
            return Some(self.dispatch_graph(scope, n, hint, protected));
        }
        if !plain {
            return None;
        }
        self.keyword_algorithms(scope, n, name, method, hint, protected)
    }

    // Binding errors precede keyword validation and argument evaluation.
    fn matrix_option_error(&self, scope: &mut Scope, n: &Expr<'_>, name: &str) -> Diagnostic {
        let Some(symbol) = scope.find(name) else {
            return unsupported_keywords();
        };
        let callable = symbol.ty.name == "function";
        if !self.closures.named.contains_key(&symbol.code) {
            scope.record_use(name, n.site);
        }
        if callable {
            Diagnostic::new("アロー関数は位置引数だけに対応しています")
        } else {
            Diagnostic::new(format!("{name} は関数として呼び出せません"))
        }
    }

    fn keyword_binding_error(
        &self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
    ) -> Option<Diagnostic> {
        if name == "trace" {
            let Some(symbol) = scope.find(name) else {
                return Some(Diagnostic::new("trace(...) は位置引数だけに対応しています"));
            };
            let callable = symbol.ty.name == "function";
            // Named functions reject keywords before binding the call.
            if !callable || self.closures.get(&symbol.code).is_some() {
                scope.record_use(name, n.site);
            }
            return Some(Diagnostic::new(if callable {
                "アロー関数は位置引数だけに対応しています"
            } else {
                "trace は関数として呼び出せません"
            }));
        }
        let symbol = scope.find(name)?;
        if symbol.ty.name == "function" {
            if shared::math_binding(scope, n) {
                scope.record_use(name, n.site);
            }
            return Some(Diagnostic::new("アロー関数は位置引数だけに対応しています"));
        }
        if matches!(
            name,
            "list" | "deque" | "multiset" | "array" | "queue" | "stack" | "min_heap" | "max_heap"
        ) {
            return Some(shadowed_option(scope, n, name));
        }
        None
    }

    fn keyword_builtin(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        method: bool,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        Some(match name {
            _ if !method && check::adaptors::handles(name) => {
                self.adaptor(scope, n, hint, protected)
            }
            "array" | "in_array" if !method => self.array_constructor(scope, n, hint, protected),
            "set" | "multiset" if !method => self.ordered_set(scope, n, hint, protected),
            "list" | "deque" if !method => self.linear(scope, n, hint, protected),
            _ if check::predicate_index::handles(name)
                && (method || scope.find(name).is_none())
                && !check::dispatch_rectangles::handles(scope, n) =>
            {
                self.predicate_index(scope, n, name, protected)
            }
            "partition_vec" | "sum_by_key" if method || scope.find(name).is_none() => {
                self.group_values(scope, n, protected)
            }
            "count_by" | "group_by" | "sum_by" => self.projected_sum_or_group(scope, n, protected),
            "enumerate" | "enumerate_view" => self.enumerate(scope, n, protected),
            "reduce" | "some" | "every" => {
                Err(Diagnostic::new("集約には位置引数を指定してください"))
            }
            _ if check::local_templates::handles(name, method) => {
                self.local_template(scope, n, hint, protected)
            }
            "same" if method => self.component_same(scope, n, false, protected),
            _ if check::dispatch_strings::handles(name, method) => {
                self.string_slice(scope, n, name, false, protected)
            }
            "in_mset" | "in_mmap" if !method => Err(Diagnostic::new(format!(
                "{name} の型引数と引数を確認してください"
            ))),
            _ => return None,
        })
    }

    fn keyword_algorithms(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        method: bool,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        Some(match name {
            _ if check::dispatch_views::handles(scope, n) => {
                self.dispatch_views(scope, n, protected)
            }
            _ if check::dispatch_sequence::handles(scope, n) => {
                self.dispatch_sequence(scope, n, hint, protected)
            }
            _ if check::dispatch_rank::handles(scope, n) => self.dispatch_rank(scope, n, protected),
            _ if check::dispatch_predicate::handles(scope, n) => {
                self.dispatch_predicate(scope, n, protected)
            }
            _ if check::dispatch_rectangles::handles(scope, n) => {
                self.dispatch_rectangles(scope, n, protected)
            }
            "windows" => self.windows(scope, n, None, protected),
            "merge_intervals" | "min_k_span" | "try_min_k_span" if !method => {
                self.span_or_intervals(scope, n, protected)
            }
            _ if check::comprehension::handles(name) && (method || scope.find(name).is_none()) => {
                self.sequence_algorithm(scope, n, protected)
            }
            _ if method && check::api_diagnostic::unknown_method(name)
                || !method && self.unknown_free_call(scope, name) =>
            {
                Err(unsupported_keywords())
            }
            _ => return None,
        })
    }
}
