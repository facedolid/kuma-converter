//! Handlers shared by positional calls and calls with options. The caller
//! chooses when these families run relative to user bindings and constructors.
use super::Dispatch;
use crate::{
    Type,
    check::{self, Checker},
    program::{Expr, ExprKind as E},
    scope::Scope,
};
use std::collections::BTreeSet;

pub(super) fn is_zip(name: &str, method: bool) -> bool {
    matches!(name, "zip" | "zip_view")
        || !method && matches!(name, "zip_strict" | "zip_longest" | "product")
}

pub(super) fn segment_receiver(scope: &Scope, receiver: &Expr<'_>) -> bool {
    matches!(
        check::extra_acl::family(scope, receiver),
        Some("segment_tree" | "make_sum_segtree")
    )
}

pub(super) fn math_binding(scope: &Scope, n: &Expr<'_>) -> bool {
    check::math_call::handles(scope, n)
        || check::math_fold::handles(scope, n)
        || check::math_extra::handles(scope, n)
        || check::math_geometry::handles(scope, n)
        || check::grid_rect::handles(scope, n)
}

impl Checker<'_> {
    pub(super) fn collection_operation(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        method: bool,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if check::delta_ops::handles(scope, n) {
            return Some(self.delta_ops(scope, n, protected));
        }
        if check::random_ops::handles(scope, n) {
            return Some(self.random_ops(scope, n, protected));
        }
        if !method && check::pair_counts::handles(name) {
            return Some(self.pair_counts(scope, n, protected));
        }
        if check::interval_ops::handles(scope, n) {
            return Some(self.interval_ops(scope, n, hint, protected));
        }
        if check::list_transfer::handles(scope, n) {
            return Some(self.list_transfer(scope, n, protected));
        }
        if check::matrix_ops::handles(scope, n) {
            return Some(self.matrix_ops(scope, n, protected));
        }
        None
    }

    pub(super) fn graph_operation(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if check::graph_reroot::handles(scope, n) {
            return Some(self.graph_reroot(scope, n, protected));
        }
        if check::graph_conversion::handles(scope, n) {
            return Some(self.graph_conversion(scope, n, hint, protected));
        }
        // Positional functional-graph calls take precedence over local bindings.
        if matches!(n.kind, E::KeywordCall { .. } | E::TypedOptions { .. })
            && check::graph_functional::handles(scope, n)
        {
            return Some(self.graph_functional(scope, n, protected));
        }
        if check::graph_tree::handles(scope, n) {
            return Some(self.graph_tree(scope, n, protected));
        }
        if check::graph_hld::handles(scope, n) {
            return Some(self.graph_hld(scope, n, protected));
        }
        None
    }

    pub(super) fn math_operation(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Dispatch {
        if check::math_call::handles(scope, n) {
            return Some(self.math_call(scope, n, hint, protected));
        }
        if check::grid_rect::handles(scope, n) {
            return Some(self.grid_rect(scope, n, protected));
        }
        if check::math_extra::handles(scope, n) {
            return Some(match n.kind {
                E::KeywordCall { .. } | E::TypedOptions { .. } => {
                    self.math_extra(scope, n, protected)
                }
                _ => self.math_extra_with_hint(scope, n, hint, protected),
            });
        }
        if check::range_tables::handles(scope, n) {
            return Some(self.range_tables(scope, n, hint, protected));
        }
        if !matches!(n.kind, E::TypedOptions { .. }) && check::math_geometry::handles(scope, n) {
            return Some(self.math_geometry(scope, n, protected));
        }
        if check::math_fold::handles(scope, n) {
            return Some(self.math_fold(scope, n, hint, protected));
        }
        None
    }
}
