//! Integer reductions. Bind the inputs before allocating helpers so the
//! emitted order and the single evaluation of borrowed arguments agree.
use super::{
    Checker, Result,
    dictionary::ordered_keys,
    graph::{cpp, vector},
    math_call::{ordinary, u128_gcd},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(_: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call {
        name,
        method: false,
        ..
    }
    | E::KeywordCall {
        name,
        method: false,
        ..
    }
    | E::TypedOptions {
        name,
        method: false,
        ..
    }) = n.kind
    else {
        return false;
    };
    matches!(
        name,
        "gcd_range"
            | "lcm_bounded"
            | "lcm_bounded_range"
            | "try_lcm_bounded"
            | "try_lcm_bounded_range"
    )
}

const VECTOR_GCD: &str = r#"unsigned long long HELPER(const auto& values) {
    unsigned long long result = 0;
    for (auto x : values) {
        auto magnitude = static_cast<unsigned long long>(x);
        if constexpr (std::is_signed_v<decltype(x)>)
            if (x < 0) magnitude = 0ULL - magnitude;
        result = std::gcd(result, magnitude);
        if (result == 1) break;
    }
    return result;
}"#;

fn wide_lcm_definition(name: &str, gcd: &str) -> String {
    format!(
        r#"static std::optional<::u128> {name}(
        ::u128 a, ::u128 b, ::u128 limit) {{
    const auto reduced = a / {gcd}(a, b);
    if (reduced > limit / b) return std::nullopt;
    return reduced * b;
}}"#
    )
}
fn bounded_call(
    ns: &[String],
    source: &str,
    operation: &str,
    ty: &str,
    signed: bool,
    target: &str,
) -> String {
    let limit = &ns[ns.len() - 1];
    let negative = if signed {
        format!(
            "if ({limit} < 0) throw std::invalid_argument(\"{target}: limit must be non-negative\"); "
        )
    } else {
        String::new()
    };
    let setup = format!("{negative}const auto ceiling = static_cast<::u128>({limit}); ");
    if ns.len() == 2 {
        format!(
            "([&]() -> std::optional<{ty}> {{ {setup}::u128 current = 1; for (const auto& item : {source}) {{ if (item <= 0) throw std::invalid_argument(\"lcm_bounded_range: values must be positive\"); const auto next = {operation}(current, static_cast<::u128>(item), ceiling); if (!next) return std::nullopt; current = *next; }} if (current > ceiling) return std::nullopt; return static_cast<{ty}>(current); }}())"
        )
    } else {
        let (a, b) = (&ns[0], &ns[1]);
        format!(
            "([&]() -> std::optional<{ty}> {{ if ({a} <= 0 || {b} <= 0) throw std::invalid_argument(\"lcm_bounded: a and b must be positive\"); {setup}const auto result = {operation}(static_cast<::u128>({a}), static_cast<::u128>({b}), ceiling); if (!result) return std::nullopt; return static_cast<{ty}>(*result); }}())"
        )
    }
}
impl Checker<'_> {
    pub(super) fn math_fold(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice()),
            E::KeywordCall { .. } | E::TypedOptions { .. } => {
                return Err(super::math_call::keyword(scope, node));
            }
            _ => return Err(unsupported("integer fold")),
        };
        let target = name.strip_prefix("try_").unwrap_or(name);
        let optional = target != name;
        let ranged = target != "lcm_bounded";
        let gcd = name == "gcd_range";
        let (arity, signature) = if gcd {
            (1, "a")
        } else if ranged {
            (2, "a, limit")
        } else {
            (3, "a, b, limit")
        };
        if node.args.len() != arity || types.len() > usize::from(gcd) {
            return Err(Diagnostic::new(format!(
                "{name}({signature}) と書いてください"
            )));
        }
        let mut out = Type::named("i64");
        if let [raw] = types {
            out = parse_type(raw)?;
            if !matches!(out.name.as_str(), "u64" | "u128") {
                return Err(Diagnostic::new(
                    "gcd_range の型引数は u64 または u128 にしてください",
                ));
            }
        }
        let mut values = Vec::with_capacity(arity);
        let mut guard = protected.clone();
        let mut elem = Type::named("void");
        let empty = vector(Type::named("i64"));
        for (i, arg) in node.args.iter().enumerate() {
            let seq = i == 0 && ranged;
            let mut v = self.expr(
                scope,
                arg,
                (seq && empty_array(arg)).then_some(&empty),
                &guard,
            )?;
            if seq {
                if matches!(
                    v.ty.name.as_str(),
                    "vec"
                        | "array"
                        | "deque"
                        | "list"
                        | "set"
                        | "multiset"
                        | "SortedList"
                        | "Point"
                        | "range"
                        | "window_row"
                        | "unordered_set"
                        | "unordered_multiset"
                ) {
                    elem = v.ty.loop_element().map_err(|e| e.at(arg.site))?;
                }
                if !elem.is_integer() {
                    return Err(
                        Diagnostic::new(format!("{name} には整数の列を渡してください"))
                            .at(arg.site),
                    );
                }
            } else {
                if !v.ty.is_integer() {
                    return Err(
                        Diagnostic::new(format!("{name} の上限や値は整数にしてください"))
                            .at(arg.site),
                    );
                }
                v = snapshot(v)?;
            }
            guard.extend(v.origins.iter().cloned());
            values.push(v);
        }
        if gcd
            && types.is_empty()
            && hint.is_some_and(|t| t.name == "u64")
            && matches!(elem.name.as_str(), "u32" | "u64" | "u128")
        {
            out = Type::named("u64");
        }
        let direct = gcd
            && self.facts.active()
            && matches!(node.args[0].kind,E::Name(k) if scope.independent(k).is_some_and(|s|s.ty.name=="vec"&&s.ty.args.first().is_some_and(Type::is_integer)));
        let wide_gcd = gcd && matches!(elem.name.as_str(), "i128" | "u128");
        let wide_lcm = !gcd
            && ((ranged && !ordinary(&elem))
                || values[usize::from(ranged)..]
                    .iter()
                    .any(|v| !ordinary(&v.ty)));
        if !wide_gcd && !wide_lcm && !direct {
            scope.effects.uses_math = true;
        }
        let limit = &values[arity - 1].ty;
        if !gcd && !ordinary(limit) {
            out = limit.clone();
        }
        let ty = cpp(&out)?;
        let result = if gcd {
            out.clone()
        } else if optional {
            Type::new("optional", vec![out.clone()])
        } else {
            Type::new("pair", vec![Type::named("bool"), out.clone()])
        };
        ordered_keys(scope, &values, result, true, |scope, ns| {
            let kind = values[0].ty.name.as_str();
            let mut source = ns[0].clone();
            if kind == "SortedList" {
                source.push_str(".snapshot()");
            }
            if wide_gcd {
                let abs = if elem.name == "i128" {
                    "item < 0 ? ::u128{} - static_cast<::u128>(item) : static_cast<::u128>(item)"
                } else {
                    "static_cast<::u128>(item)"
                };
                let compute = self.helper(scope, node.site, "gcd_u128", "gcd_u128", u128_gcd);
                let check = if out.name == "u128" {
                    String::new()
                } else {
                    format!(
                        "if (result > std::numeric_limits<{ty}>::max()) throw std::overflow_error(\"gcd_range: result does not fit in {out}\"); "
                    )
                };
                let stop = if direct {
                    "if (result == 1) break; "
                } else {
                    ""
                };
                return format!(
                    "([&]() {{ ::u128 result = 0; for (const auto& item : {source}) {{ result = {compute}(result, {abs}); {stop}}} {check}return static_cast<{ty}>(result); }}())"
                );
            }
            if gcd {
                let call = if direct {
                    let helper =
                        self.helper(scope, node.site, "vector_gcd", "vector_gcd", |name| {
                            VECTOR_GCD.replace("HELPER", name)
                        });
                    format!("{helper}({source})")
                } else if kind == "range" {
                    format!(
                        "([&]() {{ const auto count = ::kuma_rt::sequence_length({source}); return ::gcd_range(std::array{{count ? {source}.first : 0LL, count > 1 ? {source}.step : 0LL}}); }}())"
                    )
                } else {
                    format!("::gcd_range({source})")
                };
                return match out.name.as_str() {
                    "u128" => format!("static_cast<::u128>({call})"),
                    "u64" => call,
                    _ => format!("::ac_detail::checked_ll({call}, \"gcd_range\")"),
                };
            }
            let call = if wide_lcm {
                let gcd = self.helper(scope, node.site, "gcd_u128", "gcd_u128", u128_gcd);
                let operation = self.helper(
                    scope,
                    node.site,
                    "lcm_bounded_u128",
                    "lcm_bounded_u128",
                    |name| wide_lcm_definition(name, &gcd),
                );
                bounded_call(
                    ns,
                    &source,
                    &operation,
                    &ty,
                    ordinary(limit) || limit.name == "i128",
                    target,
                )
            } else {
                format!("::{target}({source}, {})", ns[1..].join(", "))
            };
            if optional {
                call
            } else {
                format!(
                    "([&]() {{ const auto result = {call}; return std::pair{{result.has_value(), result.value_or(0)}}; }}())"
                )
            }
        })
    }
}
