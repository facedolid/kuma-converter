//! Each successful expression is recorded at its original source site. Probe
//! values, speculative overloads and errors must stay out of that record.
mod eager;
mod initializers;
mod library;
mod options;
mod positional;
mod routing;
mod shared;
mod values;

use super::{Checker, ExpressionInfo, Result};
use crate::{
    Diagnostic, Type, output,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::Value,
};
use std::collections::BTreeSet;

// Only None allows another overload family to run. A matched handler's
// diagnostic is final, just like a successful value.
type Dispatch = Option<Result<Value>>;

// Keep the original node for receiver probes and source sites. A shadowed
// trace has positional arguments even though the parser retained its labels.
#[derive(Clone, Copy)]
struct PositionalCall<'a> {
    node: &'a Expr<'a>,
    name: &'a str,
    method: bool,
    types: &'a [&'a str],
}

fn unsupported_keywords() -> Diagnostic {
    Diagnostic::new("この組み込み関数は名前付き引数に対応していません")
}

fn unsupported_api(name: &str) -> Diagnostic {
    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}")).with_code("KUMA_API")
}

impl Checker<'_> {
    pub(super) fn expr(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.expr_with_copy(scope, node, hint, None, protected)
    }

    // A single direct initializer can be either the first field or a copy of
    // the complete aggregate. Only conditional branches inherit this choice.
    pub(super) fn expr_with_copy(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let E::Resolved(v) = &node.kind {
            return Ok(v.0.as_ref().clone());
        }
        let value = self
            .checked(scope, node, hint, copy_type, protected)
            .map_err(|e| e.at(node.site))?;
        // A container can be produced by a declaration, a typed constructor
        // or an expression with an inferred element type. Validate the actual
        // storage type once it is known, even if there are no elements.
        if !value.lvalue && !value.ty.args.is_empty() {
            value
                .ty
                .check_hash_containers()
                .map_err(|e| e.at(node.site))?;
        }
        self.record(node, &value);
        Ok(value)
    }

    pub(super) fn record(&mut self, node: &Expr<'_>, value: &Value) {
        if self.probing {
            return;
        }
        let callee = match &node.kind {
            E::Trace(_) => Some(
                self.functions
                    .get("trace")
                    .map_or_else(|| "trace".to_owned(), |f| f.signature.code.clone()),
            ),
            E::Acl { name, .. } => Some(format!("atcoder::{name}")),
            E::StandardInit { ty, .. } => Some(format!("std::{ty}")),
            E::Standard(name) | E::StandardTemplate { name, .. } => Some(format!("std::{name}")),
            E::CallSpread { name, .. }
            | E::KeywordCall { name, .. }
            | E::TypedOptions { name, .. } => Some((*name).to_owned()),
            E::InputOptions { .. } => Some("input".to_owned()),
            E::RangeSum { .. } => Some("range_sum".to_owned()),
            E::Call {
                name,
                method: false,
                ..
            } => Some(
                self.functions
                    .get(name)
                    .map_or_else(|| (*name).to_owned(), |f| f.signature.code.clone()),
            ),
            E::Call {
                name, method: true, ..
            } => Some((*name).to_owned()),
            _ => None,
        };
        self.expressions.push(ExpressionInfo {
            site: node.site,
            ty: value.ty.clone(),
            lvalue: value.lvalue,
            readonly: value.readonly,
            origins: value.origins.clone(),
            callee,
        });
    }

    // Only free calls can use the global built-in catalogue. Methods
    // require a receiver-specific overload table.
    fn unknown_free_call(&self, scope: &Scope, name: &str) -> bool {
        scope.find(name).is_none()
            && !self.records.contains(name)
            && !self.functions.contains_key(name)
            && !super::capture::builtin_name(name)
    }

    fn checked(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let Some(result) = self.specialized_receiver(scope, n, hint, copy_type, protected) {
            return result;
        }
        if let Some(result) = self.sequence_overloads(scope, n, hint, protected) {
            return result;
        }
        let args = n.args.as_slice();
        // The parser preserves source labels before names are bound. A visible
        // function or constructor must use the ordinary call path instead.
        let kind = match &n.kind {
            E::Trace(_) if self.records.contains("trace") || scope.find("trace").is_some() => {
                &E::Call {
                    name: "trace",
                    method: false,
                    types: vec![],
                }
            }
            kind => kind,
        };
        if let Some(result) = self.scalar_and_ordering(scope, n, kind, hint, protected) {
            return result;
        }
        if let Some(result) = self.io_and_edits(scope, n, kind, hint, protected) {
            return result;
        }
        if let Some(result) = self.collection_options(scope, n, hint, protected) {
            return result;
        }
        if let Some((name, true)) = routing::ordinary_call(kind)
            && let Some(base) = args.first()
            && (matches!(name, "reset" | "emplace")
                || name == "push" && matches!(kind, E::KeywordCall { .. }))
        {
            return self.receiver_mutation(scope, n, name, base, protected);
        }
        if super::dispatch_imos::handles(self, scope, n) {
            return self.dispatch_imos(scope, n, hint, protected);
        }
        if let E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } = kind
            && let Some(result) = self.call_with_options(scope, n, name, *method, hint, protected)
        {
            return result;
        }

        match kind {
            E::Call {
                name: "graphical_print",
                method: false,
                types,
            } if scope.find("graphical_print").is_none()
                && !self.records.contains("graphical_print") =>
            {
                if !types.is_empty() || args.is_empty() {
                    return Err(Diagnostic::new(
                        "graphical_print には描画する値を位置引数で指定してください",
                    ));
                }
                let values = self.expression_values(scope, args, protected)?;
                output::graphical(scope, args, values)
            }
            E::Trace(labels) => self.trace_values(scope, n, labels, protected),
            E::Interpolated(parts) => {
                let values = self.expression_values(scope, args, protected)?;
                parts.emit(&values, &mut scope.effects)
            }
            E::Call {
                name: "input",
                method: false,
                types,
            }
            | E::TypedOptions {
                name: "input",
                method: false,
                types,
                ..
            } if matches!(types.as_slice(), [t] if t.starts_with("set<")) => {
                self.set_input(scope, n, types[0], protected)
            }
            E::Call {
                name,
                method,
                types,
            } => {
                let call = PositionalCall {
                    node: n,
                    name,
                    method: *method,
                    types,
                };
                self.positional_call(scope, call, hint, protected)
            }
            _ => self.value_expression(scope, n, hint, copy_type, protected),
        }
    }

    pub(super) fn expression_values(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Vec<Value>> {
        args.iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect()
    }

    fn trace_values(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        labels: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = n.args.as_slice();
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let v = self.expr(scope, arg, None, protected)?;
            values.push(output::summary(scope, v, true).map_err(|e| e.at(arg.site))?);
        }
        let result = output::trace(
            scope,
            &values,
            labels,
            self.options.filename,
            n.site.line,
            args.iter().all(Expr::pure),
        )?;
        scope.effects.uses_trace = true;
        scope.effects.uses_trace_struct_format |=
            values.iter().any(|v| self.records.describes(&v.ty, true));
        Ok(result)
    }
}
