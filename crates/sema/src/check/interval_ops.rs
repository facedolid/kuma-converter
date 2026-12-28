//! Interval-set overloads preserve the endpoint width independently from
//! the count type. Both endpoint expressions are checked before narrowing.
use super::{
    Checker, Result,
    graph::{cpp, vector},
    utility::{declared_type, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const SET: &str = "interval_set";

pub(super) fn handles(scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = n.kind
    else {
        return false;
    };
    if !method {
        return name == SET && scope.find(name).is_none();
    }
    matches!(
        name,
        "insert"
            | "erase"
            | "clear"
            | "empty"
            | "size"
            | "interval_count"
            | "contains"
            | "intersects"
            | "mex"
            | "next"
            | "prev"
            | "try_next"
            | "try_prev"
            | "intervals"
    ) && n.args.first().is_some_and(|source| {
        declared_type(scope, source).is_some_and(|ty| ty.name == SET)
            || matches!(
                source.kind,
                E::Call {
                    name: SET,
                    method: false,
                    ..
                } | E::KeywordCall {
                    name: SET,
                    method: false,
                    ..
                } | E::TypedOptions {
                    name: SET,
                    method: false,
                    ..
                }
            )
    })
}

// Candidate visits before the interval-set overload wins. The language
// service includes each receiver reference, even on an arity error.
fn probes(name: &str) -> u64 {
    match name {
        "size" => 12,
        "empty" => 5,
        "erase" => 3,
        "clear" | "insert" | "contains" => 2,
        _ => 0,
    }
}

fn result(set: &Type, name: &str, endpoint: &Type) -> Type {
    match name {
        "clear" => Type::named("void"),
        "empty" | "contains" | "intersects" => Type::named("bool"),
        "mex" => endpoint.clone(),
        "next" | "prev" => Type::new("pair", vec![Type::named("bool"), endpoint.clone()]),
        "try_next" | "try_prev" => Type::new("optional", vec![endpoint.clone()]),
        "intervals" => vector(Type::new("pair", vec![endpoint.clone(); 2])),
        _ => set
            .args
            .get(1)
            .cloned()
            .unwrap_or_else(|| Type::named("i64")),
    }
}

impl Checker<'_> {
    pub(super) fn interval_ops(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, plain) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.is_empty()),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                (*name, *method, false)
            }
            _ => return Err(unsupported(SET)),
        };
        if !method {
            if !matches!(node.kind, E::Call { .. }) {
                return Err(Diagnostic::new(
                    "interval_set<T[, Count]>() と書いてください",
                ));
            }
            // Preserve the constructor's existing type-hint normalization and
            // Advanced header registration.
            return self.dispatch_library(scope, node, hint, protected);
        }
        let Some((source, args)) = node.args.split_first() else {
            return Err(unsupported(SET));
        };
        let owner = self.receiver_with_probes(scope, node, source, protected, probes(name))?;
        if owner.ty.name != SET {
            return Err(unsupported(name));
        }
        let valid = match name {
            "insert" | "erase" | "intersects" => args.len() == 2,
            "contains" => matches!(args.len(), 1 | 2),
            "mex" => args.len() <= 1,
            "next" | "prev" | "try_next" | "try_prev" => args.len() == 1,
            _ => args.is_empty(),
        };
        if !plain || !valid {
            return Err(Diagnostic::new(format!(
                "interval_set の {name} の引数を確認してください"
            )));
        }
        if matches!(name, "insert" | "erase" | "clear") {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let endpoints = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if endpoints.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new("interval_set の端点は整数にしてください"));
        }
        let endpoint = owner
            .ty
            .args
            .first()
            .cloned()
            .unwrap_or_else(|| Type::named("i64"));
        let ty = result(&owner.ty, name, &endpoint);
        let mut values = vec![owner];
        for (arg, value) in args.iter().zip(endpoints) {
            // The frontend diagnoses signed narrow literals here. All other
            // mismatched widths use the checked C++ endpoint conversion.
            if matches!(value.ty.name.as_str(), "i32" | "i64")
                && let Some(n) = value.integer
                && match endpoint.name.as_str() {
                    "i32" => i32::try_from(n).is_err(),
                    "u32" => u32::try_from(n).is_err(),
                    "u64" => u64::try_from(n).is_err(),
                    _ => false,
                }
            {
                return Err(Diagnostic::new(format!(
                    "interval_set の端点が {endpoint} の範囲外です"
                ))
                .at(arg.site));
            }
            values.push(snapshot(value)?);
        }
        let target = cpp(&endpoint)?;
        ordered_with_borrow(scope, &values, ty, true, |ns| {
            let args = values[1..]
                .iter()
                .zip(&ns[1..])
                .map(|(value, n)| {
                    if value.ty == endpoint {
                        n.clone()
                    } else {
                        format!("::ac_detail::algorithm::checked_interval_endpoint<{target}>({n})")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}.{name}({args})", ns[0])
        })
    }
}
