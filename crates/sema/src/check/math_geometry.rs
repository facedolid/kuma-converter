//! Scalar comparisons, trigonometry and dispatch to typed geometry operations.
use super::{Checker, Result, projections::check_key_work, records::Records, search::comparable};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn forward_angle(name: &str) -> bool {
    matches!(
        name,
        "to_deg" | "to_rad" | "sin" | "cos" | "tan" | "sin_deg" | "cos_deg" | "tan_deg"
    )
}

fn inverse_angle(name: &str) -> bool {
    matches!(
        name.strip_suffix("_deg").unwrap_or(name),
        "asin" | "acos" | "atan" | "atan2"
    )
}

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => {
            name == "eq"
                || matches!(name, "to_rad" | "to_deg")
                || !method
                    && (forward_angle(name)
                        || super::point_math::handles(name)
                        || inverse_angle(name)
                        || super::geometry::signature(name).is_some())
        }
        _ => false,
    }
}

// Search accepts optional elements, whereas eq uses the stricter owned-value
// equality predicate, including for fields nested inside records.
fn has_optional(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().any(|f| has_optional(records, &f.ty)));
    }
    ty.name == "optional" || ty.args.iter().any(|t| has_optional(records, t))
}

fn comparison(values: &[Value], names: &[String]) -> String {
    if values[..2].iter().all(|v| v.ty.is_integer()) {
        if values[..2].iter().any(|v| v.ty.name == "u128") {
            return format!(
                "::kuma_rt::compare_u128_integers({}, {}) == 0",
                names[0], names[1]
            );
        }
        return format!(
            "static_cast<::i128>({}) == static_cast<::i128>({})",
            names[0], names[1]
        );
    }
    let call = format!("::eq({})", names.join(", "));
    let mut checks = values[..2]
        .iter()
        .zip(names)
        .filter(|(v, _)| matches!(v.ty.name.as_str(), "f64" | "ld"))
        .map(|(_, n)| format!("!std::isfinite({n})"))
        .collect::<Vec<_>>();
    if checks.is_empty() {
        return call;
    }
    if let Some(eps) = names.get(2) {
        let e = format!("static_cast<long double>({eps})");
        checks.push(format!("(!std::isfinite({e}) || {e} < 0)"));
    }
    format!(
        "([&]() {{ if ({}) throw std::invalid_argument(\"eq: expected finite values and nonnegative tolerance\"); return {call}; }}())",
        checks.join(" || ")
    )
}

impl Checker<'_> {
    // Keep scalar angle ratios local until ordinary binary expressions accept
    // ld. Resolve names through the same scope as expr, including shadowing.
    fn geometry_argument(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (E::Binary("/"), [left, right]) = (&arg.kind, arg.args.as_slice()) else {
            return self.expr(scope, arg, None, protected);
        };
        let scalar = |part: &Expr<'_>| match part.kind {
            E::Name(name) => scope
                .find(name)
                .map(|s| s.ty.clone())
                .or_else(|| scope.v2_constant(name).map(|c| c.ty)),
            E::Literal { ty, .. } => Some(Type::named(ty)),
            _ => None,
        };
        if let (Some(a), Some(b)) = (scalar(left), scalar(right))
            && (a.name == "ld" || b.name == "ld")
            && a.is_numeric()
            && b.is_numeric()
        {
            let ty = Type::named("ld");
            let a = self.expr(scope, left, None, protected)?;
            let b = self.expr(scope, right, None, protected)?;
            let values = [
                a.convert(&ty, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?,
                b.convert(&ty, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?,
            ];
            let ratio = snapshots(scope, &values, ty, |ns| format!("({} / {})", ns[0], ns[1]))?;
            self.record(arg, &ratio);
            return Ok(ratio);
        }
        self.expr(scope, arg, None, protected)
    }

    pub(super) fn math_geometry(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, typed, keywords) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty(), false),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (*name, *method, false, !keywords.is_empty()),
            _ => return Err(unsupported("geometry call")),
        };
        let args = &node.args;
        if super::point_math::handles(name) {
            return self.point_math(scope, node, name, protected);
        }
        if let Some((usage, _)) = super::geometry::signature(name) {
            if keywords {
                return Err(Diagnostic::new(format!(
                    "{usage} の順に位置引数で指定してください"
                )));
            }
            let values = args
                .iter()
                .map(|arg| self.geometry_argument(scope, arg, protected))
                .collect::<Result<Vec<_>>>()?;
            return super::geometry::lower(scope, name, &values);
        }
        if inverse_angle(name) {
            let base = name.strip_suffix("_deg").unwrap_or(name);
            let two = base == "atan2";
            if method || typed || keywords || args.len() != 1 + usize::from(two) {
                let signature = if two { "(y, x)" } else { "(x)" };
                return Err(Diagnostic::new(format!(
                    "{name}{signature} の形式で指定してください"
                )));
            }
            let values = args
                .iter()
                .map(|a| self.geometry_argument(scope, a, protected))
                .collect::<Result<Vec<_>>>()?;
            if values.iter().any(|v| !v.ty.is_numeric()) {
                return Err(Diagnostic::new(format!(
                    "{name} の引数には整数か実数を指定してください"
                )));
            }
            return snapshots(scope, &values, Type::named("ld"), |ns| {
                let angles = ns
                    .iter()
                    .map(|n| format!("static_cast<long double>({n})"))
                    .collect::<Vec<_>>();
                let mut check = angles
                    .iter()
                    .map(|a| format!("!std::isfinite({a})"))
                    .collect::<Vec<_>>()
                    .join(" || ");
                if matches!(base, "asin" | "acos") {
                    let a = &angles[0];
                    check.push_str(&format!(" || {a} < -1.0L || {a} > 1.0L"));
                }
                let scale = if base == name {
                    ""
                } else {
                    " * (180.0L / ::PI)"
                };
                format!(
                    "([&]() {{ if ({check}) throw std::domain_error(\"{name}: argument outside finite domain\"); return std::{base}({}){scale}; }}())",
                    angles.join(", ")
                )
            });
        }
        if forward_angle(name) {
            if keywords {
                return Err(super::math_call::keyword(scope, node));
            }
            if method || typed || args.len() != 1 {
                return Err(Diagnostic::new(format!(
                    "{name} には角度を1つ指定してください"
                )));
            }
            let value = self.geometry_argument(scope, &args[0], protected)?;
            if !value.ty.is_numeric() {
                return Err(Diagnostic::new(format!(
                    "{name} の角度には整数か実数を指定してください"
                )));
            }
            let formula = match name {
                "to_deg" => "angle * (180.0L / ::PI)".into(),
                "to_rad" => "angle * (::PI / 180.0L)".into(),
                "sin" | "cos" | "tan" => format!("std::{name}(angle)"),
                _ => format!(
                    "std::{}(angle * (::PI / 180.0L))",
                    name.trim_end_matches("_deg")
                ),
            };
            return snapshots(scope, &[value], Type::named("ld"), |names| {
                format!(
                    "([&]() {{ const auto angle = static_cast<long double>({}); \
                 if (!std::isfinite(angle)) throw std::domain_error(\"{name}: angle must be finite\"); \
                 const auto result = {formula}; \
                 if (!std::isfinite(result)) throw std::overflow_error(\"{name}: result out of range\"); return result; }}())",
                    names[0]
                )
            });
        }
        if name != "eq" {
            return Err(unsupported(name));
        }
        if keywords {
            return Err(super::math_call::keyword(scope, node));
        }
        if typed || !matches!(args.len(), 2 | 3) {
            return Err(Diagnostic::new("eq の引数を確認してください"));
        }
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let numeric = values[..2].iter().all(|v| v.ty.is_numeric());
        if !numeric {
            let ty = &values[0].ty;
            check_key_work(&self.records, ty)?;
            if *ty != values[1].ty
                || !comparable(&self.records, ty, false)
                || has_optional(&self.records, ty)
            {
                return Err(Diagnostic::new(
                    "eq の値は数値か同じ型の比較可能な値にしてください",
                ));
            }
        }
        if values.get(2).is_some_and(|eps| !eps.ty.is_numeric()) {
            return Err(Diagnostic::new("eq の許容誤差は数値にしてください").at(args[2].site));
        }
        let build = |names: &[String]| comparison(&values, names);
        if numeric {
            snapshots(scope, &values, Type::named("bool"), build)
        } else {
            ordered(scope, &values, Type::named("bool"), build)
        }
    }
}
