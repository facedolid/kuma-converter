//! High-priority families run on the parser's original node. Some accept
//! ordinary calls and keywords but decline typed options. Keep this distinction
//! until a handler has accepted the call.
use super::{Dispatch, unsupported_keywords};
use crate::{
    Diagnostic, Type,
    check::{self, Checker, Result},
    output,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::Value,
};
use std::collections::BTreeSet;

pub(super) fn ordinary_call<'a>(kind: &E<'a>) -> Option<(&'a str, bool)> {
    match *kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => Some((name, method)),
        _ => None,
    }
}

impl Checker<'_> {
    pub(super) fn specialized_receiver(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if check::qualified_acl::handles(scope, n, hint) {
            return Some(self.qualified_acl(scope, n, hint, protected));
        }
        if check::recursion::handles(scope, n, &self.records) {
            return Some(self.recursive_call(scope, n, protected));
        }
        if check::pair_pipeline::handles(scope, n) {
            return Some(self.pair_pipeline(scope, n, protected));
        }
        if check::swag::handles(scope, n) {
            return Some(self.swag(scope, n, hint, protected));
        }
        if let E::Call {
            name: "bitset",
            method: false,
            types,
        }
        | E::TypedOptions {
            name: "bitset",
            method: false,
            types,
            ..
        } = &n.kind
            && !types.is_empty()
        {
            return Some(self.bitset_constructor(scope, n, types, protected));
        }
        if let Some((name, probes)) = check::bitset::method(n)
            && let Some(source) = n.args.first()
            && self.bitset_source(scope, source)
        {
            return Some(
                self.receiver_with_probes(scope, n, source, protected, probes)
                    .and_then(|owner| self.fixed_bitset_method(scope, n, name, owner, protected)),
            );
        }
        let call = ordinary_call(&n.kind);
        if check::compressor::handles(scope, n)
            && !matches!(call,Some((name,false)) if self.records.contains(name))
        {
            return Some(self.compressor(scope, n, hint, protected));
        }
        let with_typed = match n.kind {
            E::TypedOptions { name, method, .. } => Some((name, method)),
            _ => call,
        };
        if let Some(("swap", method)) = with_typed
            && (method || scope.find("swap").is_none() && !self.records.contains("swap"))
        {
            return Some(self.swap_values(scope, n, method, protected));
        }
        if let Some((name, method)) = call
            && check::sequence_write::handles(name, method)
            && (method || scope.find(name).is_none())
        {
            return Some(self.write_sequence(scope, n, name, protected));
        }
        if let Some(("insert", true)) = call {
            // Iterator-aware operands (including discarded results) are
            // handled before ordinary value calls. Keep the new brace
            // syntax out of unrelated key/value and byte-offset overloads.
            if self.is_iterator_insert(scope, n) {
                return Some(Err(check::iterator::binding_only("insert")));
            }
            if let Some(arg) = n.args.get(2)
                && matches!(arg.kind, E::DirectInit { braced: true })
            {
                return Some(Err(Diagnostic::new(
                    "insert で値を波括弧に並べるときは、最初に同じ列のイテレータを指定してください",
                )
                .at(arg.site)));
            }
        }
        if check::map_entries::handles(scope, n) {
            return Some(self.map_entries(scope, n, hint, protected));
        }
        if let Some((
            name @ ("capacity" | "max_size" | "resize" | "assign" | "shrink_to_fit" | "reserve"),
            true,
        )) = call
            && !check::extra_acl::handles(scope, n, hint)
            && !check::range_tables::handles(scope, n)
        {
            return Some(self.vec_method(scope, n, name, protected));
        }
        if let Some((name, false)) = with_typed
            && check::read_extra::handles(name)
            && scope.find(name).is_none_or(|s| s.ty.name != "function")
        {
            return Some(self.read_extra(scope, n, protected));
        }
        if check::storage::handles(scope, n) {
            return Some(self.storage(scope, n, hint, copy_type, protected));
        }
        None
    }

    pub(super) fn sequence_overloads(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if check::deque_ends::handles(scope, n)
            && !check::sequence_text::handles(scope, n)
            && !check::interval_ops::handles(scope, n)
            && !check::graph_queries::handles(scope, n)
            && !check::range_tables::handles(scope, n)
        {
            return Some(self.deque_end(scope, n, protected));
        }
        let call = ordinary_call(&n.kind);
        if let Some(("chunks", method)) = call
            && (method || scope.find("chunks").is_none())
        {
            return Some(self.windows(scope, n, None, protected));
        }
        if let Some((name, false)) = call
            && scope.find(name).is_none()
        {
            if matches!(name, "sum_as" | "product_all" | "product_by") {
                return Some(self.projected_sum_or_group(scope, n, protected));
            }
            if matches!(name, "sum_all" | "count_all") {
                if matches!(n.kind, E::KeywordCall { .. }) {
                    return Some(Err(unsupported_keywords()));
                }
                if matches!(&n.kind,E::Call{types,..} if !types.is_empty()) {
                    return Some(Err(Diagnostic::new(format!(
                        "{name} の集約元と引数を確認してください"
                    ))));
                }
                return Some(self.row_method(scope, n, name, protected));
            }
        }
        if matches!(
            n.kind,
            E::KeywordCall {
                name: "map",
                method: true,
                ..
            }
        ) {
            return Some(Err(Diagnostic::new(
                "map は配列・文字列と1引数の関数を指定してください",
            )));
        }
        if let Some((name, method)) = call
            && (name == "between" || !method && matches!(name, "all_equal" | "any_equal"))
            && (method || scope.find(name).is_none() && !self.records.contains(name))
        {
            return Some(self.compare_values(scope, n, name, protected));
        }
        if let Some((name, true)) = call
            && check::search::character_search(name)
        {
            return Some(self.search(scope, n, name, protected));
        }
        if check::lookup_extra::handles(scope, n) {
            return Some(self.lookup_extra(scope, n, hint, protected));
        }
        if check::reduce_extra::handles(scope, n) {
            return Some(self.reduce_extra(scope, n, hint, protected));
        }
        if let E::Call {
            name,
            method: false,
            ref types,
        } = n.kind
            && scope.ac_header
            && types.is_empty()
            && scope.find(name).is_none()
            && !self.functions.contains_key(name)
            && !self.records.contains(name)
        {
            match name {
                "to_string" => return Some(self.graph_reroot(scope, n, protected)),
                "sz" => {
                    return Some((|| {
                        let values = self.expression_values(scope, &n.args, protected)?;
                        let len = crate::builtin::reduction(scope, "size", &values)?;
                        Self::explicit_numeric(scope, "i32", len)
                    })());
                }
                _ => {}
            }
        }
        if let Some((name, false)) = call
            && let Some(diagnostic) = check::api_diagnostic::legacy(name, n.args.len())
            && scope.find(name).is_none()
            && !self.functions.contains_key(name)
            && !self.records.contains(name)
        {
            return Some(Err(diagnostic));
        }
        None
    }

    pub(super) fn scalar_and_ordering(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        kind: &E<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if matches!(
            kind,
            E::KeywordCall {
                name: "aho_corasick",
                method: false,
                ..
            }
        ) && scope.find("aho_corasick").is_none()
        {
            return Some(self.automaton(scope, n, protected));
        }
        let call = ordinary_call(kind);
        if let Some((
            name @ ("to_int" | "to_ll" | "to_double" | "to_f64" | "stoi" | "stoll" | "to_num"
            | "to_string"),
            true,
        )) = call
        {
            return Some(self.scalar_method(scope, n, name, protected));
        }
        if let Some(("sort_by_value", false)) = call
            && scope.find("sort_by_value").is_none()
        {
            return Some(self.sort_by_value(scope, n, protected));
        }
        if check::sequence_math::handles(scope, n) {
            return Some(self.sequence_math(scope, n, protected));
        }
        if check::sequence_text::handles(scope, n) {
            return Some(self.sequence_text(scope, n, hint, protected));
        }
        let (name, method) = call?;
        Some(match name {
            // In pure v2 bit_ctz is a reserved builtin even if a local
            // declaration uses the same spelling. Subsets and arithmetic
            // functions still resolve user-defined bindings first.
            "bit_ctz" if !method => self.math_extra_with_hint(scope, n, hint, protected),
            _ if method && check::rank_value::handles(name) => self.rank_value(scope, n, protected),
            _ if check::partition::handles(name) && (method || scope.find(name).is_none()) => {
                self.partition(scope, n, name, protected)
            }
            _ if check::collect_values::handles(name) && (method || scope.find(name).is_none()) => {
                self.collect_values(scope, n, protected)
            }
            _ if check::two_sequences::handles(name)
                && (method || scope.find(name).is_none_or(|s| s.ty.name != "function")) =>
            {
                self.two_sequences(scope, n, hint, protected)
            }
            _ if check::reorder::handles(name)
                && (name != "merge"
                    || (!method && matches!(n.kind, E::Call { .. }) && n.args.len() <= 3))
                && (method || scope.find(name).is_none()) =>
            {
                self.reorder(scope, n, protected)
            }
            "argsort" if method || scope.find("argsort").is_none() => {
                self.argsort(scope, n, protected)
            }
            _ => return None,
        })
    }

    pub(super) fn io_and_edits(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        kind: &E<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        match (kind, n.args.first()) {
            (E::CallSpread { name, .. }, _) => {
                return Some(self.spread_args(scope, n, name, protected));
            }
            (E::InputOptions { .. }, _) => return Some(self.read_options(scope, n, hint)),
            (
                E::KeywordCall {
                    name,
                    method: false,
                    keywords,
                },
                _,
            ) if scope.find(name).is_none() => match *name {
                "print" | "debug" => {
                    return Some(self.print_options(
                        scope,
                        n,
                        *name == "debug",
                        keywords,
                        protected,
                    ));
                }
                "rd_line" | "rd_line_raw" | "GETLINE" => return Some(Err(unsupported_keywords())),
                _ if output::alias_name(name) => {
                    return Some(Err(Diagnostic::new(format!(
                        "{name} には位置引数を指定してください"
                    ))));
                }
                "popv" | "popb" => {
                    return Some(Err(Diagnostic::new(format!(
                        "{name}(変更可能なコンテナ) と書いてください"
                    ))));
                }
                _ => {}
            },
            (
                E::KeywordCall {
                    name, method: true, ..
                },
                Some(base),
            ) => match *name {
                "get" | "set" | "prod" if super::shared::segment_receiver(scope, base) => {
                    return Some(self.segment_access(scope, n, protected));
                }
                "front" | "back" | "pop_front" | "pop_back" | "popv" | "popb" => {
                    let extra = u64::from(matches!(*name, "front" | "back" | "popv"));
                    return Some(
                        self.receiver_with_probes(scope, n, base, protected, extra)
                            .and_then(|receiver| self.list_end(scope, n, &receiver, protected)),
                    );
                }
                _ => {}
            },
            _ => {}
        }
        let call = ordinary_call(kind);
        if let Some((name, true)) = call
            && check::edit::range_method(name)
        {
            return Some(self.range_edit(scope, n, name, protected));
        }
        if let E::KeywordCall {
            name: "sliced",
            method,
            ..
        } = kind
            && (*method || scope.find("sliced").is_none())
        {
            return Some(self.sliced(scope, n, hint, protected));
        }
        if let Some((name, true)) = call
            && check::edit::indexed(name)
            && !check::sequence_index::handles(scope, n)
        {
            return Some(self.indexed_edit(scope, n, name, protected));
        }
        if check::sequence_index::handles(scope, n) {
            return Some(self.sequence_index(scope, n, hint, protected));
        }
        None
    }

    pub(super) fn receiver_mutation(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        base: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let receiver = self.receiver(scope, n, base, protected)?;
        if name == "push" {
            return if check::adaptors::handles(&receiver.ty.name) {
                self.adaptor_method(scope, n, &receiver, protected)
            } else {
                Err(crate::value::unsupported("method"))
            };
        }
        if receiver.ty.name == "optional" {
            return self.optional_mutation(scope, n, name, receiver, protected);
        }
        if name == "reset" && receiver.ty.name == "bitset" {
            return self.bitset_reset(scope, n, receiver, protected);
        }
        if name == "emplace" && check::adaptors::handles(&receiver.ty.name) {
            return self.adaptor_method(scope, n, &receiver, protected);
        }
        if matches!(n.kind, E::KeywordCall { .. }) {
            return Err(unsupported_keywords());
        }
        for arg in &n.args[1..] {
            self.expr(scope, arg, None, protected)?.ty.owned(false)?;
        }
        Err(super::unsupported_api(name))
    }
}
