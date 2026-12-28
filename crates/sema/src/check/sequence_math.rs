//! Arithmetic on two vectors. Like vector + and -, these methods use the
//! narrow NUMBER family and preserve the caller's observing mode.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    infer::common_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(_scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call {
        name, method: true, ..
    }
    | E::KeywordCall {
        name, method: true, ..
    }
    | E::TypedOptions {
        name, method: true, ..
    }) = n.kind
    else {
        return false;
    };
    // utility already handles ordinary repeat calls, including snapshots.
    matches!(name, "dot" | "mul_each" | "concat")
        || (name == "repeat" && !matches!(n.kind, E::Call { .. }))
}

fn numeric_element(ty: &Type) -> Option<&Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("vec", [item]) if item.is_number() => Some(item),
        _ => None,
    }
}

impl Checker<'_> {
    pub(super) fn sequence_math(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = match &node.kind {
            E::Call { name, types, .. } if types.is_empty() && node.args.len() == 2 => *name,
            E::Call { name, .. } | E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => {
                return Err(Diagnostic::new(format!(
                    "{name} の引数を1個指定してください"
                )));
            }
            _ => return Err(unsupported("sequence arithmetic")),
        };
        let left = self.expr(scope, &node.args[0], None, protected)?;
        // Only concatenation supplies an expected type to an empty RHS.
        let hint = (name == "concat").then_some(&left.ty);
        let right = self.expr(scope, &node.args[1], hint, protected)?;
        let result = if name == "concat" {
            if left.ty.name != "vec" || left.ty != right.ty {
                return Err(Diagnostic::new(
                    "concat には要素型が同じ配列を指定してください",
                ));
            }
            left.ty.clone()
        } else {
            let (Some(a), Some(b)) = (numeric_element(&left.ty), numeric_element(&right.ty)) else {
                return Err(Diagnostic::new(format!(
                    "{name} は数値配列同士に使ってください"
                )));
            };
            let element = common_type(&[a.clone(), b.clone()])?;
            if name == "dot" {
                element
            } else {
                Type::new("vec", vec![element])
            }
        };
        ordered(scope, &[left, right], result, |ns| {
            format!("kuma_rt::vector_{name}({}, {})", ns[0], ns[1])
        })
    }
}
