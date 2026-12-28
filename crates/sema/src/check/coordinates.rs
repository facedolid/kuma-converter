//! Explicitly typed points snapshot coordinates, including copies from arrays.
use super::{Checker, Result};
use crate::{
    Diagnostic, Location, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn copy_coordinates(
        &mut self,
        scope: &mut Scope,
        value: Value,
        result: Type,
        site: Location,
    ) -> Result<Value> {
        let [scalar, extent] = result.args.as_slice() else {
            return Err(unsupported("coordinate type"));
        };
        let count = extent
            .name
            .parse::<usize>()
            .map_err(|_| unsupported("coordinate extent"))?;
        let types = match (value.ty.name.as_str(), value.ty.args.as_slice()) {
            ("array" | "Point", [element, n]) if n == extent => vec![element.clone(); count],
            _ => value.ty.binding_fields(),
        };
        if types.len() != count {
            return Err(
                Diagnostic::new(format!("座標数は {result} の次元と同じ数にしてください")).at(site),
            );
        }
        value.ty.owned(false).map_err(|e| e.at(site))?;
        let conversions = types
            .iter()
            .map(|t| infer::coerce(t, scalar, None, Context::Implicit).map_err(|e| e.at(site)))
            .collect::<Result<Vec<_>>>()?;
        let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
        let tuple = matches!(value.ty.name.as_str(), "pair" | "tuple");
        let array = result.name == "array";
        snapshots(scope, &[value], result, |ns| {
            let listed = conversions
                .iter()
                .enumerate()
                .map(|(i, plan)| {
                    let source = if tuple {
                        format!("std::get<{i}>({})", ns[0])
                    } else {
                        format!("{}[{i}]", ns[0])
                    };
                    plan.cpp(&source)
                })
                .collect::<Vec<_>>()
                .join(", ");
            if array {
                format!("{cpp}{{{{{listed}}}}}")
            } else {
                format!("{cpp}{{{listed}}}")
            }
        })
    }

    pub(super) fn point(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        ty: Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [scalar, extent] = ty.args.as_slice() else {
            return Err(unsupported("point type"));
        };
        let n = extent
            .name
            .parse::<usize>()
            .map_err(|_| unsupported("point dimension"))?;
        scope.effects.annotation(&ty);
        if let [arg] = args {
            let hint = match arg.kind {
                E::Array => Some(Type::new("array", ty.args.clone())),
                E::Tuple if arg.args.len() == n => {
                    Some(Type::new("tuple", vec![scalar.clone(); n]))
                }
                _ => None,
            };
            let value = self.expr(scope, arg, hint.as_ref(), protected)?;
            if value.ty == ty {
                return Ok(value);
            }
            if matches!(value.ty.name.as_str(), "array" | "Point" | "tuple" | "pair") {
                return self.copy_coordinates(scope, value, ty, arg.site);
            }
        }
        if !args.is_empty() && args.len() != n {
            return Err(Diagnostic::new(format!(
                "{ty} には引数なし、または次元と同じ数の座標を指定してください"
            )));
        }
        let values = args
            .iter()
            .map(|arg| {
                self.expr(scope, arg, None, protected)?
                    .convert(scalar, Context::Implicit)
                    .map_err(|e| e.at(arg.site))
            })
            .collect::<Result<Vec<_>>>()?;
        let cpp = ty.cpp().ok_or_else(|| unsupported("point type"))?;
        snapshots(scope, &values, ty, |ns| {
            format!("{cpp}{{{}}}", ns.join(", "))
        })
    }
}

pub(super) fn coordinate(point: Value, name: &str) -> Result<Value> {
    let i = match name {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        _ => {
            return Err(Diagnostic::new(format!(
                "構造体のフィールドがありません: {name}"
            )));
        }
    };
    let [scalar, extent] = point.ty.args.as_slice() else {
        return Err(unsupported("point type"));
    };
    if extent.name.parse::<usize>().is_ok_and(|n| i >= n) {
        return Err(Diagnostic::new(format!(
            "{} に {name} 座標はありません",
            point.ty
        )));
    }
    let cpp = scalar.cpp().ok_or_else(|| unsupported("coordinate"))?;
    Ok(Value::new(
        format!("static_cast<{cpp}>(({}).{name}())", point.code),
        scalar.clone(),
    ))
}
