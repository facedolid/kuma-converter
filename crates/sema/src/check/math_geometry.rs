//! Pure-v2 triangle rules and scalar comparisons. The C++ fragments below
//! preserve the section text and order of v2_geometry.hpp at cbcc10deff.
use super::{Checker, Result, projections::check_key_work, records::Records, search::comparable};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn rule(name: &str) -> Option<(&'static str, &'static str)> {
    let base = name.strip_suffix("_deg");
    let (cosine, signature) = match base.unwrap_or(name) {
        "law_of_cosines_side" => (true, "(a, b, C)"),
        "law_of_cosines_angle" => (true, "(a, b, c)"),
        "law_of_sines_side" => (false, "(a, A, B)"),
        "law_of_sines_angle" => (false, "(a, b, A)"),
        _ => return None,
    };
    let section = match (cosine, base.is_some()) {
        (true, false) => "cosine_rule",
        (true, true) => "cosine_rule_deg",
        (false, false) => "sine_rule",
        (false, true) => "sine_rule_deg",
    };
    Some((section, signature))
}

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => {
            matches!(name, "eq" | "to_rad" | "to_deg") || !method && rule(name).is_some()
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
        if let Some((section, signature)) = rule(name) {
            if keywords {
                return Err(Diagnostic::new(format!(
                    "{name}{signature} の順に位置引数で指定してください"
                )));
            }
            let values = args
                .iter()
                .map(|arg| self.geometry_argument(scope, arg, protected))
                .collect::<Result<Vec<_>>>()?;
            if values.len() != 3 || values.iter().any(|v| !v.ty.is_numeric()) {
                let types = values
                    .iter()
                    .map(|v| v.ty.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Diagnostic::new(format!(
                    "{name}{signature} の引数を確認してください。受け取った型は ({types}) です"
                )));
            }
            scope.effects.geometry_sections.insert(section);
            return snapshots(scope, &values, Type::named("ld"), |names| {
                let params = names
                    .iter()
                    .map(|n| format!("kuma_gen_geometry::number({n})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("kuma_gen_geometry::{name}({params})")
            });
        }
        if matches!(name, "to_deg" | "to_rad") {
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
            let scale = if name == "to_deg" {
                "180.0L / ::PI"
            } else {
                "::PI / 180.0L"
            };
            return snapshots(scope, &[value], Type::named("ld"), |names| {
                format!(
                    "([&]() {{ const auto angle = static_cast<long double>({}); \
                 if (!std::isfinite(angle)) throw std::domain_error(\"{name}: angle must be finite\"); \
                 const auto result = angle * ({scale}); \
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

/// The degree wrappers call the radian functions. Keep the source order even
/// when the degree form is encountered before the other rule's radian form.
pub(crate) fn render(selected: &BTreeSet<&'static str>) -> String {
    if selected.is_empty() {
        return String::new();
    }
    let cosine_deg = selected.contains("cosine_rule_deg");
    let sine_deg = selected.contains("sine_rule_deg");
    let mut fragments = vec!["namespace kuma_gen_geometry {", SCALAR];
    if cosine_deg || selected.contains("cosine_rule") {
        fragments.push(COSINE_RULE);
    }
    if sine_deg || selected.contains("sine_rule") {
        fragments.push(SINE_RULE);
    }
    if cosine_deg {
        fragments.push(COSINE_RULE_DEG);
    }
    if sine_deg {
        fragments.push(SINE_RULE_DEG);
    }
    fragments.push("}");
    fragments.join("\n")
}

const SCALAR: &str = r#"using R = long double;
inline R number(R value) {
    if (!std::isfinite(value)) throw std::domain_error("geometry: values must be finite");
    return value;
}
inline R checked(R value) {
    if (!std::isfinite(value)) throw std::overflow_error("geometry: result out of range");
    return value;
}
inline R tolerance(R scale) {
    return ::EPS * std::min(1.0L, scale) + (8 * std::numeric_limits<R>::epsilon()) * scale;
}
inline R radius_value(R value) {
    if (value < 0) throw std::domain_error("geometry: radius must be nonnegative");
    return number(value);
}"#;

const COSINE_RULE: &str = r#"inline R law_of_cosines_side(R a, R b, R angle) {
    if (a < 0 || b < 0 || angle < 0 || angle > ::PI)
        throw std::domain_error("law_of_cosines_side: invalid side or angle");
    const R m = std::max(a,b);
    if (m == 0) return 0;
    // The half-angle form retains small differences at narrow openings.
    const R h = 2*std::sqrt(a/m)*std::sqrt(b/m)*std::sin(angle/2);
    return checked(m*std::hypot((a-b)/m,h));
}
inline R law_of_cosines_angle(R a, R b, R c) {
    const R m = std::max({a,b,c});
    if (a <= 0 || b <= 0 || c < 0)
        throw std::domain_error("law_of_cosines_angle: invalid side");
    const R u = std::max(a,b)/m, v = std::min(a,b)/m, w = c/m;
    const R gap = w-u, eps = 8*std::numeric_limits<R>::epsilon();
    if (std::abs(gap)-v > eps)
        throw std::domain_error("law_of_cosines_angle: triangle inequality");
    const R y = std::sqrt(std::max(0.0L,v+gap))*std::sqrt(w+(u-v));
    const R x = std::sqrt(std::max(0.0L,v-gap))*std::sqrt(w+u+v);
    return 2*std::atan2(y,x);
}"#;

const SINE_RULE: &str = r#"inline R law_of_sines_side(R a, R A, R B) {
    if (a <= 0 || A <= 0 || A >= ::PI || B < 0 || B > ::PI-A+::EPS)
        throw std::domain_error("law_of_sines_side: invalid side or angle");
    return checked(a*std::sin(B)/std::sin(A));
}
inline R law_of_sines_angle(R a, R b, R A) {
    if (a <= 0 || b < 0 || A <= 0 || A >= ::PI)
        throw std::domain_error("law_of_sines_angle: invalid side or angle");
    const R t = b*std::sin(A)/a;
    if (t > 1+::EPS) throw std::domain_error("law_of_sines_angle: no such triangle");
    const R B = std::asin(std::min(1.0L,t));
    if (A+B > ::PI+::EPS) throw std::domain_error("law_of_sines_angle: no such triangle");
    return B;
}"#;

const COSINE_RULE_DEG: &str = r#"inline R law_of_cosines_side_deg(R a, R b, R C) {
    return law_of_cosines_side(a,b,C*(::PI/180));
}
inline R law_of_cosines_angle_deg(R a, R b, R c) {
    return law_of_cosines_angle(a,b,c)*(180/::PI);
}"#;

const SINE_RULE_DEG: &str = r#"inline R law_of_sines_side_deg(R a, R A, R B) {
    return law_of_sines_side(a,A*(::PI/180),B*(::PI/180));
}
inline R law_of_sines_angle_deg(R a, R b, R A) {
    return law_of_sines_angle(a,b,A*(::PI/180))*(180/::PI);
}"#;
