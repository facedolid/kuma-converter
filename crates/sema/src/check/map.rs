//! Direct expression callbacks for sequence maps, predicates and projections.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn map(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [source, callback] = node.args.as_slice() else {
            return Err(Diagnostic::new(
                "map は配列・文字列と1引数の関数を指定してください",
            ));
        };
        let sequence = self.expr(scope, source, None, protected)?;
        let method = match sequence.ty.name.as_str() {
            "windows_view" => return self.window_callback(scope, node, sequence, protected),
            "vec" => "map",
            "string" => "cpp_map",
            "dict" | "range" if matches!(node.kind, E::Call { method: true, .. }) => "cpp_map",
            "dict" | "range" | "bool" | "char" | "i32" | "i64" | "f64" => {
                return Err(Diagnostic::new(
                    "map は配列・文字列に対応しています（辞書・整数範囲・windowsにはメンバ記法を使ってください）",
                ));
            }
            _ => return Err(unsupported(&format!("{}.map", sequence.ty))),
        };
        let element = sequence.ty.iter_element()?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let (arrow, result) = if self.is_local_arrow(scope, callback) {
            self.expression_callback(scope, callback, &element, &guarded, false)?
        } else {
            if self.expr(scope, callback, None, protected)?.ty.name != "function" {
                return Err(Diagnostic::new("map の第2引数はアロー関数にしてください"));
            }
            self.search_callback(scope, callback, &element)?
        };
        result.owned(false)?;
        let source = scope.fresh("source");
        // Map entries expose a value pair, not the map's pair<const K, V>.
        let items = if sequence.ty.name == "dict" {
            format!(
                "::kuma_rt::forward_values<{}>({source})",
                super::graph::cpp(&element)?
            )
        } else {
            source.clone()
        };
        let code = format!(
            "([&]() {{ auto&& {source} = {}; return kuma_rt::{method}({items}, {arrow}); }}())",
            sequence.code
        );
        Ok(Value::new(code, Type::new("vec", vec![result])))
    }

    /// Lower a direct arrow which takes one sequence item.
    /// The caller includes the borrowed receiver's origins in protected.
    pub(super) fn expression_callback(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        element: &Type,
        protected: &BTreeSet<String>,
        observe: bool,
    ) -> Result<(String, Type)> {
        self.arrow_callback(
            scope,
            callback,
            std::slice::from_ref(element),
            protected,
            observe,
        )
    }
}
