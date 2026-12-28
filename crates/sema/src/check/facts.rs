//! Straight-line owner facts for pure v2 (fusion.SequenceFacts). Conditions
//! here are proofs about checked owners, never assumptions from user names.
use super::{CheckedDefinition, Checker};
use crate::{
    Location, Type,
    program::{Expr, ExprKind as E, StatementKind as S},
    scope::{Scope, Symbol},
    sequence::IndexRead,
    value::Value,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fact {
    Ascending,
    Descending,
    Prefix2d,
    Prefix3d,
    Bfs,
}
impl Fact {
    fn reversed(self) -> Option<Self> {
        match self {
            Self::Ascending => Some(Self::Descending),
            Self::Descending => Some(Self::Ascending),
            _ => None,
        }
    }
}

// Only a two-parameter, unannotated comparison with no projection or
// range can establish a fact about the order of the entire sequence.
pub(super) fn comparator_order<'a, 'n>(
    call: &'n Expr<'a>,
) -> Option<(&'n Expr<'a>, &'a str, Fact)> {
    let (source, op, compare) = match (&call.kind, call.args.as_slice()) {
        (E::Call { name, types, .. }, [source, compare]) if types.is_empty() => {
            (source, *name, compare)
        }
        (E::KeywordCall { name, keywords, .. }, [source]) => {
            let [("compare", compare)] = keywords.as_slice() else {
                return None;
            };
            (source, *name, compare)
        }
        _ => return None,
    };
    if !matches!(op, "sort" | "stable_sort" | "sort_unique" | "sorted") {
        return None;
    }
    let E::Lambda { params } = &compare.kind else {
        return None;
    };
    let ([x, y], [body]) = (params.as_slice(), compare.args.as_slice()) else {
        return None;
    };
    let (E::Binary(operator @ ("<" | ">")), [left, right]) = (&body.kind, body.args.as_slice())
    else {
        return None;
    };
    let (E::Name(a), E::Name(b)) = (&left.kind, &right.kind) else {
        return None;
    };
    if x == y || !((a, b) == (x, y) || (a, b) == (y, x)) {
        return None;
    }
    let order = if (a == x) == (*operator == "<") {
        Fact::Ascending
    } else {
        Fact::Descending
    };
    Some((source, op, order))
}

/// A whole-sequence sort whose only comparison is the built-in order.
/// Callers must also check availability, ownership and the element type.
pub(super) fn sorted_source<'a, 'n>(call: &'n Expr<'a>) -> Option<&'n Expr<'a>> {
    match (&call.kind, call.args.as_slice()) {
        (
            E::Call {
                name: "sorted",
                types,
                ..
            },
            [source],
        ) if types.is_empty() => Some(source),
        _ => match comparator_order(call) {
            Some((source, "sorted", _)) => Some(source),
            _ => None,
        },
    }
}

/// Changes sequence proofs only. The enclosing Options::optimize controls
/// ordinary expression optimizations such as borrowing pure print operands.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceMode {
    /// Original, unoptimized or a unit with C++ projections.
    #[default]
    Disabled,
    /// BaseSequences. Keep sorted lookups and two-dimensional sums.
    Base,
    /// PreviousSequences. Extended algorithms without newer refinements.
    Previous,
    /// Optimized and CompactLayout.
    Refined,
}

impl SequenceMode {
    pub fn from_flags(
        sequence_facts: bool,
        base_sequences: bool,
        refine_sequences: bool,
        has_cpp: bool,
    ) -> Self {
        if has_cpp || !sequence_facts {
            Self::Disabled
        } else if base_sequences {
            Self::Base
        } else if !refine_sequences {
            Self::Previous
        } else {
            Self::Refined
        }
    }
}

#[derive(Default)]
pub(super) struct Facts {
    pub(super) mode: SequenceMode,
    pub(super) used_refinements: bool,
    // The Python pass evicts oldest first, retaining at most four.
    entries: Vec<(String, String, Fact)>,
    helpers: BTreeMap<String, String>,
    suspended: bool,
    // While scanning a for-body the loop variable has not yet been bound.
    checking_loop_name: Option<String>,
    // The selected symbol must still be visible after shadowing.
    loop_value: Option<String>,
}

fn owned(s: &Symbol) -> bool {
    s.origins.len() == 1 && s.origins.contains(&s.code) && s.ty.name != "function"
}

fn integer_vector(t: &Type, levels: usize) -> bool {
    let mut ty = t;
    for _ in 0..levels {
        let ("vec", [element]) = (ty.name.as_str(), ty.args.as_slice()) else {
            return false;
        };
        ty = element;
    }
    ty.is_integer()
}

pub(super) fn observes(facts: &mut Facts, scope: &Scope, node: &Expr<'_>, io: &str) -> bool {
    match &node.kind {
        E::Member("first" | "second")
            if facts.extended()
                && matches!(
                    node.args.first().map(|arg| &arg.kind),
                    Some(E::Call {
                        name: "range_min"
                            | "range_max"
                            | "range_minmax"
                            | "range_span"
                            | "minmax"
                            | "equal_range_idx",
                        ..
                    })
                ) =>
        {
            return observes(facts, scope, &node.args[0], "");
        }
        E::Member(_) => return super::graph::index_field(facts, scope, node).is_some(),
        E::Name(name) => {
            let Some(s) = scope.find(name) else {
                return true;
            };
            if s.ty.name == "vec" && !owned(s) {
                return false;
            }
            let mut t = &s.ty;
            while let ("vec", [child]) = (t.name.as_str(), t.args.as_slice()) {
                t = child;
            }
            return t.is_integer() || t.name == "bool";
        }
        E::Call { name: "sorted", .. } | E::KeywordCall { name: "sorted", .. } => {
            return scope.find("sorted").is_none()
                && matches!(sorted_source(node).map(|e| &e.kind), Some(E::Name(n))
                    if scope.independent(n).is_some_and(|s| integer_vector(&s.ty, 1)));
        }
        E::Call { name, .. } | E::KeywordCall { name, .. }
            if super::predicate_index::handles(name) =>
        {
            return super::predicate_index::observes(facts, scope, node);
        }
        E::KeywordCall {
            name: "reversed", ..
        } if facts.refined() && scope.find("reversed").is_none() => {
            facts.used_refinements = true;
            return false;
        }
        E::Call { name, .. } | E::KeywordCall { name, .. }
            if facts.refined()
                && !matches!(&node.kind,E::Call{types,..} if !types.is_empty())
                && super::lookup_extra::bound_query(name)
                && scope.find(name).is_none() =>
        {
            facts.used_refinements = true;
            return node.args.len() == 2
                && matches!(node.args[0].kind,E::Name(n) if scope.independent(n).is_some_and(|s|integer_vector(&s.ty,1)))
                && observes(facts, scope, &node.args[1], "")
                && match &node.kind {
                    E::KeywordCall { keywords, .. } => keywords
                        .iter()
                        .all(|(_, arg)| observes(facts, scope, arg, "")),
                    _ => true,
                };
        }
        E::RangeSum { kwargs: false, .. } if scope.find("range_sum").is_none() => {}
        E::KeywordCall {
            name: "axis_sum",
            keywords,
            method: false,
        } if facts.extended()
            && scope.find("axis_sum").is_none()
            && node.args.len() == 1
            && super::windows::direct(scope, &node.args[0])
            && matches!(keywords.as_slice(), [("axis", _)]) =>
        {
            return observes(facts, scope, &keywords[0].1, "");
        }
        E::KeywordCall { name, keywords, .. }
            if (*name == "sliced" && facts.extended()
                || node.args.len() == 2
                    && (matches!(*name, "find_idx" | "rfind_idx")
                        || matches!(*name, "find_last_idx" | "is_permutation" | "has_common")
                            && facts.extended()))
                && scope.find(name).is_none() =>
        {
            if !keywords
                .iter()
                .all(|(_, arg)| observes(facts, scope, arg, ""))
            {
                return false;
            }
        }
        E::Call {
            name,
            types,
            method,
        } => {
            let arity = node.args.len();
            if scope.find(name).is_some()
                || !(types.is_empty()
                    || (*name == "gcd_range"
                        && facts.extended()
                        && matches!(types.as_slice(), ["u64" | "u128"]))
                    || *name == "input"
                        && types
                            .iter()
                            .all(|t| matches!(*t, "i32" | "i64" | "i128" | "u32" | "u64" | "u128")))
            {
                return false;
            }
            let mode = facts.mode;
            if facts.refined() && matches!(*name, "min" | "max" | "minmax" | "reversed") {
                facts.used_refinements = true;
            }
            match *name {
                "sliced" | "is_unique" | "all_unique" | "unique_stable" | "mex"
                    if facts.extended() => {}
                "front" | "back" if arity == 1 && scope.find("sorted").is_none() => {
                    let sorted = &node.args[0];
                    return matches!(&sorted.kind,E::Call{name:"sorted",types,..} if types.is_empty() && sorted.args.len()==1)
                         .then(|| &sorted.args[0]).or_else(|| comparator_order(sorted).and_then(|(source,op,_)| (op=="sorted").then_some(source)))
                         .is_some_and(|e| matches!(e.kind,E::Name(n) if scope.independent(n).is_some_and(|s|integer_vector(&s.ty,1))));
                }
                "windows" => return super::windows::direct(scope, node),
                "count_all" | "axis_sum"
                    if facts.extended()
                        && !method
                        && arity == 2
                        && super::windows::direct(scope, &node.args[0]) =>
                {
                    return observes(facts, scope, &node.args[1], "");
                }
                "sum_all" | "row_sums"
                    if facts.extended()
                        && !method
                        && arity == 1
                        && super::windows::direct(scope, &node.args[0]) =>
                {
                    return true;
                }
                "map" => return super::windows::observes_map(scope, node, facts.extended()),
                "filter" => return facts.safe_filter(scope, node),
                "all" | "any" | "some" | "every" | "count" | "all_of" | "any_of" | "none_of"
                    if super::threshold::observes(facts, scope, node) =>
                {
                    return true;
                }
                "count"
                    if arity == 2
                        && matches!(node.args[0].kind, E::Call { name: "filter", .. })
                        && facts.predicate(scope, &node.args[1]) =>
                {
                    return observes(facts, scope, &node.args[0], "");
                }
                "find_idx" | "rfind_idx" | "count" if arity == 2 => {}
                "kth_smallest" | "kth_largest" => {}
                "min_k_span"
                | "try_min_k_span"
                | "count_equal_pairs"
                | "count_pairs_with_sum"
                | "gcd_range"
                | "mex"
                | "range_min"
                | "range_max"
                | "range_minmax"
                | "range_span"
                | "try_range_min"
                | "try_range_max"
                | "try_range_minmax"
                | "try_range_span"
                    if facts.extended() => {}
                "find" | "rfind" | "find_last_idx" | "is_permutation" | "has_common"
                    if arity == 2 && facts.extended() => {}
                "min" | "max" | "minmax"
                    if mode == SequenceMode::Refined && arity == 2 && !method => {}
                "reversed"
                    if mode == SequenceMode::Refined
                        && arity == 1
                        && matches!(node.args[0].kind,E::Name(n) if scope.independent(n).is_some_and(|s|integer_vector(&s.ty,1))) =>
                    {}
                "i32" | "i64" | "i128" | "u32" | "u64" | "u128" | "len" | "size" | "sum"
                | "range_sum" | "contains" => {}
                n if n == io => {}
                _ => return false,
            }
        }
        E::Literal { .. }
        | E::Binary(_)
        | E::Unary(_)
        | E::Conditional
        | E::Array
        | E::Index
        | E::Slice(_) => {}
        _ => return false,
    }
    node.args.iter().all(|a| observes(facts, scope, a, ""))
}

/// Suspend optimization through unknown effects and nested control flow.
/// Preserve other facts only for independent whole-vector order changes.
pub(super) struct Step {
    restore: bool,
    clear_at_exit: bool,
    produce: Option<(String, Fact)>,
    outer_loop: Option<String>,
}

impl Facts {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            mode: if enabled {
                SequenceMode::Refined
            } else {
                SequenceMode::Disabled
            },
            ..Self::default()
        }
    }

    pub(super) fn refined(&self) -> bool {
        self.mode == SequenceMode::Refined
    }
    pub(super) fn extended(&self) -> bool {
        matches!(self.mode, SequenceMode::Refined | SequenceMode::Previous)
    }
    pub(super) fn active(&self) -> bool {
        self.mode != SequenceMode::Disabled && !self.suspended
    }
    pub(super) fn bind_loop(&mut self, item: &str, ty: &Type) {
        if self.active()
            && self.extended()
            && ty.is_integer()
            && (self.refined() || matches!(ty.name.as_str(), "i32" | "i64"))
        {
            self.loop_value = Some(item.to_owned());
        }
    }

    pub(super) fn invariant<'a>(&self, scope: &'a Scope, name: &str) -> Option<&'a Symbol> {
        let symbol = scope.find(name)?;
        if self.loop_value.as_deref() == Some(symbol.code.as_str()) {
            Some(symbol)
        } else {
            scope.independent(name)
        }
    }

    /// Restrict interleaved predicates to observations with no side effects
    /// or exceptional exits. A type check alone does not establish this.
    pub(super) fn predicate(&self, scope: &Scope, arrow: &Expr<'_>) -> bool {
        let (E::Lambda { params }, [body]) = (&arrow.kind, arrow.args.as_slice()) else {
            return false;
        };
        let [param] = params.as_slice() else {
            return false;
        };
        fn safe(facts: &Facts, scope: &Scope, param: &str, expr: &Expr<'_>) -> bool {
            let recurse = |node| safe(facts, scope, param, node);
            match (&expr.kind, expr.args.as_slice()) {
                (E::Name(n), []) => {
                    *n == param
                        || facts.checking_loop_name.as_deref() == Some(*n)
                        || facts.invariant(scope, n).is_some_and(|s| s.ty.is_integer())
                }
                (
                    E::Literal {
                        ty: "i64" | "bool", ..
                    },
                    [],
                ) => true,
                (E::Binary("%"), [left, right]) => {
                    recurse(left)
                        && matches!(
                            right.kind, E::Literal { ty: "i64", raw } if raw.bytes().all(|b|b.is_ascii_digit())
                                && raw.bytes().any(|b|b!=b'0')
                        )
                }
                (
                    E::Binary(
                        "<" | ">" | "<=" | ">=" | "==" | "!=" | "&&" | "||" | "&" | "|" | "^",
                    ),
                    [left, right],
                ) => recurse(left) && recurse(right),
                _ => false,
            }
        }
        safe(self, scope, param, body)
    }

    pub(super) fn safe_filter(&self, scope: &Scope, node: &Expr<'_>) -> bool {
        let [source, callback] = node.args.as_slice() else {
            return false;
        };
        matches!(source.kind,E::Name(name) if scope.independent(name).is_some_and(|s|integer_vector(&s.ty,1)))
            && self.predicate(scope, callback)
    }

    pub(super) fn known(&self, scope: &Scope, name: &str) -> Option<Fact> {
        if !self.active() {
            return None;
        }
        let sym = scope.independent(name)?;
        self.entries
            .iter()
            .find(|(n, code, _)| n == name && *code == sym.code)
            .map(|e| e.2)
    }
    fn producer(&mut self, scope: &Scope, s: &S<'_>) -> Option<(String, Fact)> {
        let (name, call) = match s {
            S::Declare {
                names,
                annotation: None | Some("auto"),
                init,
                ..
            } if names.len() == 1 => (Some(names[0]), init),
            S::Expression(expr) => (None, expr),
            _ => return None,
        };
        if let Some((source, op, order)) = comparator_order(call) {
            if scope.find(op).is_some() {
                return None;
            }
            return match (name, op, &source.kind) {
                (Some(n), "sorted", _) if observes(self, scope, source, "input") => {
                    Some((n.to_owned(), order))
                }
                (None, "sort" | "stable_sort" | "sort_unique", E::Name(n)) => {
                    Some(((*n).to_owned(), order))
                }
                _ => None,
            };
        }
        let E::Call {
            name: op,
            types,
            method,
        } = &call.kind
        else {
            return None;
        };
        if !types.is_empty() || scope.find(op).is_some() {
            return None;
        }
        if self.extended()
            && let (Some(n), "bfs", [graph, sources]) = (name, *op, call.args.as_slice())
            && let E::Name(g) = graph.kind
            && scope.independent(g).is_some_and(|s| s.ty.name == "graph")
            && observes(self, scope, sources, "input")
        {
            return Some((n.to_owned(), Fact::Bfs));
        }
        let [source] = call.args.as_slice() else {
            return None;
        };
        let order = match (name, *op) {
            (Some(n), "prefix_sum2d") if !method && observes(self, scope, source, "input") => {
                (n, Fact::Prefix2d)
            }
            (Some(n), "prefix_sum3d")
                if self.extended() && !method && observes(self, scope, source, "input") =>
            {
                (n, Fact::Prefix3d)
            }
            (Some(n), "sorted") if observes(self, scope, source, "input") => (n, Fact::Ascending),
            (None, "sort" | "stable_sort" | "sort_unique" | "reverse") => {
                let E::Name(n) = source.kind else { return None };
                (
                    n,
                    if *op == "reverse" {
                        self.known(scope, n)?.reversed()?
                    } else {
                        Fact::Ascending
                    },
                )
            }
            _ => return None,
        };
        Some((order.0.to_owned(), order.1))
    }

    fn inherit(&self, scope: &Scope, s: &S<'_>) -> Option<(String, Fact)> {
        if !self.refined() || self.entries.len() >= 4 {
            return None;
        }
        let S::Declare {
            names,
            annotation: None | Some("auto"),
            init,
            ..
        } = s
        else {
            return None;
        };
        let [name] = names.as_slice() else {
            return None;
        };
        let (owner, reverse) = match (&init.kind, init.args.as_slice()) {
            (E::Name(n), _) => (*n, false),
            (
                E::Slice([_, _, false]),
                [
                    Expr {
                        kind: E::Name(n), ..
                    },
                    ..,
                ],
            ) => (*n, false),
            (
                E::Call {
                    name: "unique_stable" | "sliced" | "filter",
                    ..
                },
                [
                    Expr {
                        kind: E::Name(n), ..
                    },
                    rest @ ..,
                ],
            ) if rest.len() <= 2 => (*n, false),
            (
                E::KeywordCall {
                    name: "sliced",
                    keywords,
                    ..
                },
                [
                    Expr {
                        kind: E::Name(n), ..
                    },
                    rest @ ..,
                ],
            ) if rest.len() <= 2 && !keywords.iter().any(|(name, _)| *name == "step") => {
                (*n, false)
            }
            (
                E::Call {
                    name: "reversed", ..
                },
                [
                    Expr {
                        kind: E::Name(n), ..
                    },
                ],
            ) => (*n, true),
            _ => return None,
        };
        let order = self.known(scope, owner)?;
        if matches!(order, Fact::Prefix2d | Fact::Prefix3d) {
            return None;
        }
        Some((
            name.to_string(),
            if reverse { order.reversed()? } else { order },
        ))
    }

    fn read_statement(&mut self, scope: &Scope, s: &S<'_>) -> bool {
        match s {
            S::Declare { init, .. } => observes(self, scope, init, "input"),
            S::Expression(expr) => observes(self, scope, expr, "print"),
            S::Assign { name, rhs, .. } => {
                scope
                    .find(name)
                    .is_some_and(|t| owned(t) && t.ty.is_integer())
                    && observes(self, scope, rhs, "")
            }
            _ => false,
        }
    }

    pub(super) fn enter(&mut self, scope: &Scope, s: &S<'_>, enabled: bool) -> Step {
        let restore = self.suspended;
        let mut step = Step {
            restore,
            clear_at_exit: false,
            produce: None,
            outer_loop: self.loop_value.clone(),
        };
        if !enabled || !self.active() {
            self.suspended = true;
            return step;
        }
        // A write on the last iteration can precede a read on the next.
        // Keep entering facts only if every statement is a proven read,
        // and never export facts from a loop that might not execute.
        let body = match s {
            S::Rep { count, body, .. } if observes(self, scope, count, "") => Some(body),
            S::For {
                pattern: crate::binding::Pattern::Name(..),
                source,
                body,
                ..
            } if observes(self, scope, source, "") => Some(body),
            _ => None,
        };
        if let Some(body) = body {
            if self.extended()
                && let S::For {
                    pattern: crate::binding::Pattern::Name(name, _),
                    ..
                } = s
            {
                self.checking_loop_name = Some((*name).to_owned());
            }
            if !body
                .iter()
                .all(|node| self.read_statement(scope, &node.kind))
            {
                self.entries.clear();
            }
            self.checking_loop_name = None;
            step.clear_at_exit = true;
            return step;
        }
        if matches!(s, S::Main(_)) {
            self.entries.clear();
            step.clear_at_exit = true;
            return step;
        }
        let producer = self.producer(scope, s);
        let read = producer.is_none() && self.read_statement(scope, s);
        if read {
            step.produce = self.inherit(scope, s);
            self.used_refinements |= step.produce.is_some();
            return step;
        }
        let keep = self.extended()
            && producer
                .as_ref()
                .is_some_and(|(_, fact)| matches!(fact, Fact::Ascending | Fact::Descending))
            && match s {
                S::Expression(e) | S::Declare { init: e, .. } => {
                    matches!(e.args.first().map(|a|&a.kind),Some(E::Name(n)) if scope.independent(n).is_some_and(|s|integer_vector(&s.ty,1)))
                }
                _ => false,
            };
        if !keep {
            self.entries.clear()
        }
        self.suspended = true;
        step.produce = producer;
        step
    }
    pub(super) fn finish(&mut self, scope: &Scope, step: Step) {
        self.suspended = step.restore;
        self.loop_value = step.outer_loop;
        if step.clear_at_exit {
            self.entries.clear();
        }
        let Some((name, fact)) = step.produce else {
            return;
        };
        let Some(sym) = scope.independent(&name) else {
            return;
        };
        let valid = match fact {
            Fact::Bfs => sym.ty.name == "shortest_path_result" && sym.ty.args.is_empty(),
            Fact::Prefix2d => integer_vector(&sym.ty, 2),
            Fact::Prefix3d => integer_vector(&sym.ty, 3),
            _ => integer_vector(&sym.ty, 1),
        };
        if !valid {
            return;
        }
        self.entries.retain(|(n, ..)| n != &name);
        if self.entries.len() == 4 {
            self.entries.remove(0);
        }
        self.entries.push((name, sym.code.clone(), fact));
    }

    pub(super) fn get(&self, scope: &Scope, node: &Expr<'_>, value: &Value) -> Option<Fact> {
        let E::Name(n) = node.kind else { return None };
        let sym = scope.find(n)?;
        if value.code != sym.code || value.ty != sym.ty {
            return None;
        }
        self.known(scope, n)
    }

    pub(super) fn order(
        &self,
        scope: &Scope,
        node: &Expr<'_>,
        value: &Value,
    ) -> Option<&'static str> {
        match self.get(scope, node, value)? {
            Fact::Ascending => Some("less"),
            Fact::Descending => Some("greater"),
            Fact::Prefix2d | Fact::Prefix3d | Fact::Bfs => None,
        }
    }
}

impl Checker<'_> {
    pub(super) fn helper(
        &mut self,
        scope: &mut Scope,
        site: Location,
        key: impl Into<String>,
        suffix: &str,
        emit: impl FnOnce(&str) -> String,
    ) -> String {
        let key = key.into();
        if let Some(name) = self.facts.helpers.get(&key) {
            return name.clone();
        }
        let name = scope.fresh(suffix);
        self.define_helper(site, key, name, emit)
    }

    pub(super) fn define_helper(
        &mut self,
        site: Location,
        key: String,
        name: String,
        emit: impl FnOnce(&str) -> String,
    ) -> String {
        if let Some(name) = self.facts.helpers.get(&key) {
            return name.clone();
        }
        self.definitions.push(emit(&name));
        self.definition_info.push(CheckedDefinition {
            name: name.clone(),
            site,
            generated_helper: true,
            source: None,
            source_extent: None,
            statements: vec![],
            effects: Default::default(),
        });
        self.facts.helpers.insert(key, name.clone());
        name
    }

    /// A disposable whole sort of independent integers. Check both expressions
    /// first, then select without ever exposing a reference into the owner.
    pub(super) fn sorted_subscript(
        &mut self,
        scope: &Scope,
        sorted: &Expr<'_>,
        sequence: &Value,
        subscript: &Expr<'_>,
        index: &Value,
    ) -> Option<IndexRead> {
        if !self.facts.active()
            || !integer_vector(&sequence.ty, 1)
            || !index.ty.is_integer()
            || scope.find("sorted").is_some()
            || self.records.contains("sorted")
            || self.functions.contains_key("sorted")
        {
            return None;
        }
        let (source, order) = match (&sorted.kind, sorted.args.as_slice()) {
            (
                E::Call {
                    name: "sorted",
                    types,
                    ..
                },
                [arg],
            ) if types.is_empty() => (arg, Fact::Ascending),
            _ => {
                let (arg, "sorted", order) = comparator_order(sorted)? else {
                    return None;
                };
                (arg, order)
            }
        };
        let E::Name(name) = source.kind else {
            return None;
        };
        let symbol = scope.independent(name)?;
        if symbol.ty != sequence.ty || symbol.iterator_owner.is_some() {
            return None;
        }
        let literal = match (&subscript.kind, subscript.args.as_slice()) {
            (E::Name(_), _) => None,
            (E::Literal { ty: "i64", .. }, _) => index.integer,
            (E::Unary("+" | "-"), [arg]) if matches!(arg.kind, E::Literal { ty: "i64", .. }) => {
                index.integer
            }
            _ => return None,
        };
        let element = sequence.ty.args.first()?;
        let cpp = element.cpp()?;
        let owner = &symbol.code;
        let position = &index.code;
        let (body, stock_index) = if self.facts.refined()
            && let Some(known @ (Fact::Ascending | Fact::Descending)) =
                self.facts.known(scope, name)
        {
            self.facts.used_refinements = true;
            // Normalize before reversing, including i64::MIN and u128 offsets.
            let slot = format!("kuma_rt::checked_index({owner}, {position})");
            let read = if order == known {
                format!("return {slot};")
            } else {
                format!(
                    "const auto& slot = {slot}; return {owner}[{owner}.size() - 1 - (&slot - {owner}.data())];"
                )
            };
            (read, true)
        } else if matches!(literal, Some(0 | -1)) {
            let op = if (order == Fact::Descending) != (literal == Some(-1)) {
                "max_element"
            } else {
                "min_element"
            };
            (
                format!(
                    r#"if ({owner}.empty()) throw std::runtime_error("index out of range"); return *std::ranges::{op}({owner});"#
                ),
                false,
            )
        } else {
            let cmp = if order == Fact::Descending {
                "greater"
            } else {
                "less"
            };
            (
                format!(
                    "auto copy = {owner}; auto& slot = kuma_rt::checked_index(copy, {position}); std::ranges::nth_element(copy, copy.begin() + (&slot - copy.data()), std::{cmp}<>{{}}); return slot;"
                ),
                true,
            )
        };
        Some(IndexRead {
            value: Value::new(format!("([&]() -> {cpp} {{ {body} }}())"), element.clone()),
            stock_index,
            vector_slot: false,
        })
    }

    pub(super) fn ordered_search(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        sequence: &Value,
        name: &str,
        actual: &str,
        needle: &str,
    ) -> Option<String> {
        let order = self.facts.order(scope, node.args.first()?, sequence)?;
        let cmp = format!("std::{order}<>{{}}");
        if name == "count" {
            return Some(format!(
                "static_cast<long long>(std::ranges::equal_range({actual}, {needle}, {cmp}).size())"
            ));
        }
        let last = name == "rfind_idx";
        let helper=self.helper(scope,node.site,if last {"last"}else{"first"},"sorted_index",|name|{
            let (bound,found)=if last{("upper_bound","it != a.begin() && *--it == x")}else{("lower_bound","it != a.end() && *it == x")};
            format!("int {name}(const auto& a, const auto& x, auto cmp) {{\n    auto it = std::ranges::{bound}(a, x, cmp);\n    const bool found = {found};\n    return ::ac_detail::checked_range_index((found ? it : a.end()) - a.begin());\n}}")
        });
        Some(format!("{helper}({actual}, {needle}, {cmp})"))
    }
}
