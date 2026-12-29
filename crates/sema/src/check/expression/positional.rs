//! Resolve names before invoking generic builtins. Some syntax-directed
//! constructors deliberately precede local bindings. A bound value never
//! falls through to the builtin with the same name.
use super::{Dispatch, PositionalCall, shared, unsupported_api};
use crate::{
    Diagnostic, Type, call,
    check::{self, Checker, Result},
    output, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn non_callable(scope: &Scope, call: PositionalCall<'_>) -> Diagnostic {
    let PositionalCall {
        node: n,
        name,
        types,
        ..
    } = call;
    // These handlers diagnose binding errors before checking explicit types.
    if matches!(
        name,
        "split" | "sample" | "shuffle" | "random_engine" | "recur" | "memoize"
    ) || check::delta_ops::handles(scope, n)
        || shared::math_binding(scope, n)
        || check::dispatch_matrix::operator(name)
        || check::graph_analysis::handles(name)
        || check::graph_walk::handles(name, false, n.args.len())
    {
        return Diagnostic::new(format!("{name} は関数として呼び出せません"));
    }
    if !types.is_empty()
        && matches!(
            name,
            "list" | "multiset" | "multimap" | "unordered_map" | "unordered_multimap"
        )
    {
        return Diagnostic::new("この呼び出しの明示型引数は未対応です");
    }
    if matches!(
        name,
        "minmax"
            | "trace"
            | "irange"
            | "list"
            | "deque"
            | "multiset"
            | "multimap"
            | "unordered_map"
            | "unordered_multimap"
            | "array"
            | "queue"
            | "stack"
            | "min_heap"
            | "max_heap"
            | "transpose"
            | "rotate90"
            | "rotate90_left"
            | "rotate180"
            | "diagonal"
            | "anti_diagonal"
    ) {
        return Diagnostic::new(format!("{name} は関数として呼び出せません"));
    }
    unsupported_api(name)
}

impl Checker<'_> {
    pub(super) fn positional_call(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        let args = n.args.as_slice();
        if method
            && let Some(base) = args.first()
            && (matches!(name, "x" | "y" | "z" | "rot90_right" | "rot90_left")
                || matches!(name, "size" | "at" | "empty")
                    && check::coordinates::point_receiver(scope, base))
        {
            return self.point_method(scope, n, name, protected);
        }
        if !method
            && name == "make_point"
            && scope.find(name).is_none()
            && !self.records.contains(name)
        {
            return self.make_point(scope, n, protected);
        }
        if method && name == "what" {
            return self.exception_what(scope, args, !types.is_empty(), protected);
        }
        if !method
            && matches!(name, "min_k_span" | "try_min_k_span" | "merge_intervals")
            && scope.find(name).is_none()
        {
            return self.span_or_intervals(scope, n, protected);
        }
        if check::comprehension::handles(name) && (method || scope.find(name).is_none()) {
            return self.sequence_algorithm(scope, n, protected);
        }
        // A value binding with the same spelling is visible to navigation,
        // but does not hide a constructor. Built-in graph() is checked first.
        if !method && self.records.contains(name) {
            scope.record_use(name, n.site);
            if name == "graph" {
                return self.graph(scope, n, hint, protected);
            }
            return self.construct_record(scope, n, name, false, protected);
        }
        if !method && matches!(name, "Point" | "Point2" | "Point3") && !types.is_empty() {
            let ty = parse_type(&format!("{name}<{}>", types.join(",")))?;
            return self.point(scope, args, ty, protected);
        }
        if check::matrix::handles(scope, n) {
            return self.matrix(scope, n, hint, protected);
        }
        if check::graph_functional::handles(scope, n) {
            return self.graph_functional(scope, n, protected);
        }
        if !method && let Some(result) = self.bound_call(scope, call, protected) {
            return result;
        }
        self.positional_builtin(scope, call, hint, protected)
    }

    // Only unbound free calls and methods reach the general builtin families.
    fn positional_builtin(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        let args = n.args.as_slice();
        if !method && output::alias_name(name) && !types.is_empty() {
            return Err(Diagnostic::new(format!(
                "{name} には位置引数を指定してください"
            )));
        }
        if !method && matches!(name, "rd_line" | "rd_line_raw" | "GETLINE") {
            return self.read_line_alias(scope, n, name, protected);
        }
        if let Some(result) = self.collection_operation(scope, n, name, method, hint, protected) {
            return result;
        }
        if let Some(result) = self.positional_containers(scope, call, hint, protected) {
            return result;
        }
        if let Some(result) = self.math_operation(scope, n, hint, protected) {
            return result;
        }
        if let Some(result) = self.positional_adapters(scope, call, hint, protected) {
            return result;
        }
        if let Some(result) = self.graph_operation(scope, n, hint, protected) {
            return result;
        }
        if let Some(result) = self.access_and_iterators(scope, call, hint, protected) {
            return result;
        }
        // A range-assignment tree has no additive update. Leave
        // add to the ordinary invalid-method diagnostic below,
        // including the normal argument checks before that error.
        let invalid_update = method
            && name == "add"
            && args
                .first()
                .and_then(|source| check::extra_acl::family(scope, source))
                .is_some_and(|kind| kind.starts_with("range_assign_"));
        if !method && name == "aho_corasick"
            || method
                && !invalid_update
                && matches!(
                    name,
                    "add"
                        | "build"
                        | "pattern_count"
                        | "step"
                        | "failure_link"
                        | "output_link"
                        | "terminal_ids"
                        | "output_count"
                        | "match_counts"
                )
        {
            return self.automaton(scope, n, protected);
        }
        if let Some(result) = self.library_aliases(scope, call, hint, protected) {
            return result;
        }
        if let Some(result) = self.aggregate_or_mapping(scope, call, hint, protected) {
            return result;
        }
        if let Some(value) = self.fused_reduction(scope, call, protected)? {
            return Ok(value);
        }
        if let Some(result) = self.sequence_call(scope, call, hint, protected) {
            return result;
        }
        self.eager_call(scope, call, hint, protected, invalid_update)
    }

    fn bound_call(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        let PositionalCall {
            node: n,
            name,
            types,
            ..
        } = call;
        let symbol = scope.find(name)?;
        let callable = symbol.ty.name == "function";
        let closure = self.closures.get(&symbol.code);
        let alias = self.closures.named.get(&symbol.code).copied();
        scope.record_use(name, n.site);
        if !callable {
            return Some(Err(non_callable(scope, call)));
        }
        // A split type parameter belongs to the builtin. When a function
        // shadows it, Python invokes the local signature.
        if !types.is_empty() && name != "split" {
            return Some(Err(Diagnostic::new(
                "通常の関数とアロー関数には位置引数だけを渡してください",
            )));
        }
        Some(if let Some(closure) = closure {
            self.invoke_closure(scope, n.site, &n.args, closure, protected)
        } else {
            self.named_function_call(scope, n, alias.unwrap_or(name), protected)
        })
    }

    fn named_function_call(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = n.args.as_slice();
        let sig = self
            .functions
            .get(name)
            .ok_or_else(|| unsupported(name))?
            .signature
            .clone();
        let values = call::arguments(
            scope,
            &sig,
            args.len(),
            n.site,
            protected,
            |scope, i, expected, guarded| {
                let arg = &args[i];
                Ok(call::Argument {
                    value: self.expr(scope, arg, Some(expected), guarded)?,
                    location: arg.site,
                    is_name: matches!(arg.kind, E::Name(_)),
                })
            },
        )?;
        self.resolve(scope, name)?;
        call::emit(scope, &self.functions[name].signature, values, n.site)
    }

    fn positional_containers(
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
            ..
        } = call;
        Some(match name {
            _ if check::distinct::handles(name, method) => {
                self.distinct(scope, n, name, hint, protected)
            }
            _ if check::removal::handles(name, method) => {
                self.removal(scope, n, name, hint, protected)
            }
            _ if shared::is_zip(name, method) => self.zip(scope, n, hint, protected),
            _ if !method && check::adaptors::handles(name) => {
                self.adaptor(scope, n, hint, protected)
            }
            "set" | "multiset" if !method => self.ordered_set(scope, n, hint, protected),
            "list" | "deque" if !method => self.linear(scope, n, hint, protected),
            "array" | "in_array" if !method => self.array_constructor(scope, n, hint, protected),
            // Rectangle callbacks use the snapshot receiver and a nested predicate.
            _ if check::predicate_index::handles(name)
                && !check::dispatch_rectangles::handles(scope, n) =>
            {
                self.predicate_index(scope, n, name, protected)
            }
            "partition_vec" | "sum_by_key" => self.group_values(scope, n, protected),
            "count_by" | "group_by" | "sum_by" => self.projected_sum_or_group(scope, n, protected),
            "optional" if !method => self.optional(scope, n, hint, protected),
            _ => return None,
        })
    }

    fn fused_reduction(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Option<Value>> {
        let PositionalCall {
            node: n,
            name,
            types,
            ..
        } = call;
        if !self.options.optimize || !types.is_empty() || !matches!(name, "sum" | "len" | "size") {
            return Ok(None);
        }
        let [root] = n.args.as_slice() else {
            return Ok(None);
        };
        let value = self.slice_reduction(scope, n, protected)?;
        if value.is_some() || name != "sum" {
            return Ok(value);
        }
        if matches!(root.kind, E::Comprehension { .. }) {
            self.comprehension_sum(scope, root, protected)
        } else {
            self.map_sum(scope, n, protected)
        }
    }

    fn sequence_call(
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
        let plain = types.is_empty();
        Some(match name {
            "enumerate" | "enumerate_view" if plain => self.enumerate(scope, n, protected),
            "reduce" if plain => self.reduce(scope, n, protected),
            "filter" if plain => self.filter(scope, n, protected),
            "map" if plain => self.map(scope, n, protected),
            "pair" if !method => self.pair(scope, &n.args, types, hint, protected),
            "desc" if !method && plain => self.vec_method(scope, n, name, protected),
            "vec" if !method => self.vector(scope, &n.args, types, hint, protected),
            "sort_by" | "push_back" | "push_front" | "append" | "add_assign" | "sub_assign"
            | "pop_back" | "clear" | "empty" | "reserve" | "capacity" | "max_size"
            | "shrink_to_fit" | "resize" | "assign"
                if plain && method =>
            {
                self.vec_method(scope, n, name, protected)
            }
            "sort" | "stable_sort" | "sorted" | "sorted_by" | "reverse" | "reversed"
            | "contains"
                if plain =>
            {
                self.vec_method(scope, n, name, protected)
            }
            "find" | "rfind" | "find_last_idx" | "find_idx" | "rfind_idx" | "count" if plain => {
                self.search(scope, n, name, protected)
            }
            _ => return None,
        })
    }
}
