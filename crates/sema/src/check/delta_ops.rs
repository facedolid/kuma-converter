//! Checked total updates, periodic indices, parity and sign.
use super::{Checker, Result, graph::cpp, utility::snapshot};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(_scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call { name, .. } | E::KeywordCall { name, .. } | E::TypedOptions { name, .. }) =
        n.kind
    else {
        return false;
    };
    matches!(
        name,
        "delta_update" | "wrap0" | "wrap1" | "same_parity" | "sgn"
    )
}

impl Checker<'_> {
    pub(super) fn delta_ops(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { .. } | E::TypedOptions { .. } => {
                return Err(super::math_call::keyword(scope, node));
            }
            _ => return Err(unsupported("number helper")),
        };
        let args = &node.args;
        let valid = match name {
            "delta_update" => args.len() == 3,
            "wrap0" | "wrap1" => args.len() == 2,
            "same_parity" => !args.is_empty(),
            "sgn" => matches!(args.len(), 1 | 2),
            _ => return Err(unsupported(name)),
        };
        if typed || !valid {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        }
        if name == "delta_update" {
            let total = self.expr(scope, &args[0], None, protected)?;
            total.writable_in(scope, protected)?;
            let mut guarded = protected.clone();
            guarded.extend(total.origins.iter().cloned());
            // Both expressions are checked before either conversion, and the
            // destination remains borrowed until the second value is read.
            let old = self.expr(scope, &args[1], None, &guarded)?;
            let new = self.expr(scope, &args[2], None, &guarded)?;
            if !total.ty.is_numeric() && !total.ty.is_modint() {
                return Err(
                    Diagnostic::new("delta_update の合計は数値またはmodintにしてください")
                        .at(args[0].site),
                );
            }
            let dynamic = total.ty.name == "dynamic_modint";
            let old = snapshot(old.convert(&total.ty, Context::Implicit)?)?;
            let new = snapshot(new.convert(&total.ty, Context::Implicit)?)?;
            return ordered_with_borrow(
                scope,
                &[total, old, new],
                Type::named("void"),
                true,
                |ns| {
                    let call = format!("::ac_detail::kuma_delta_update({})", ns.join(", "));
                    if !dynamic {
                        return call;
                    }
                    // Either expression can change the current dynamic modulus.
                    let checks = ns
                        .iter()
                        .map(|n| format!("::kuma_rt::validate_current_modints({n}); "))
                        .collect::<String>();
                    format!("([&]() {{ {checks}return {call}; }}())")
                },
            );
        }
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        if name == "sgn" {
            if !values[0].ty.is_numeric() {
                return Err(Diagnostic::new(
                    "sgn の値は数値か同じ型の比較可能な値にしてください",
                ));
            }
            if values.get(1).is_some_and(|v| !v.ty.is_numeric()) {
                return Err(Diagnostic::new("sgn の許容誤差は数値にしてください").at(args[1].site));
            }
            return snapshots(scope, &values, Type::named("i32"), |ns| {
                let call = format!("::sgn({})", ns.join(", "));
                if values[0].ty.is_integer() {
                    return call;
                }
                let mut test = format!("!std::isfinite({})", ns[0]);
                if let Some(tolerance) = ns.get(1) {
                    let eps = format!("static_cast<long double>({tolerance})");
                    test.push_str(&format!(" || (!std::isfinite({eps}) || {eps} < 0)"));
                }
                format!(
                    "([&]() {{ if ({test}) throw std::invalid_argument(\"sgn: expected finite values and nonnegative tolerance\"); return {call}; }}())"
                )
            });
        }
        if values.iter().any(|value| !value.ty.is_integer()) {
            return Err(Diagnostic::new(format!("{name} には整数を渡してください")));
        }
        if name == "same_parity" {
            return snapshots(scope, &values, Type::named("bool"), |ns| {
                format!("::same_parity({})", ns.join(", "))
            });
        }
        // The period alone determines the return width.
        let period = &values[1].ty;
        let result = match period.name.as_str() {
            "i32" | "i64" | "u32" => Type::named("i64"),
            _ => period.clone(),
        };
        let ty = cpp(&result)?;
        let one_based = name == "wrap1";
        snapshots(scope, &values, result, |ns| {
            format!(
                "::ac_detail::kuma_wrap<{one_based}, {ty}>({})",
                ns.join(", ")
            )
        })
    }
}
