//! Lexicographic hulls, exact polar order, and closest-pair sweeps.
use super::{
    BTreeSet, Checker, E, Expr, Result, Scope, Type, Value, cpp, measures, ordered_with_borrow,
    snapshots,
};
use crate::Diagnostic;

#[path = "point_order_runtime.rs"]
mod kernel;

pub(super) fn handles(n: &str) -> bool {
    matches!(
        n,
        "closest_pair" | "convex_hull" | "polar_less" | "polar_sorted"
    )
}

pub(super) fn coordinates(ty: &Type) -> Option<[&Type; 2]> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("pair" | "tuple", [a, b]) => Some([a, b]),
        ("array" | "Point", [t, n]) if n.name == "2" => Some([t, t]),
        ("vec", [t]) => Some([t, t]),
        _ => None,
    }
}

pub(super) fn access(ty: &Type, var: &str) -> [String; 2] {
    if matches!(ty.name.as_str(), "tuple" | "pair") {
        [format!("std::get<0>({var})"), format!("std::get<1>({var})")]
    } else {
        [format!("{var}[0]"), format!("{var}[1]")]
    }
}

impl Checker<'_> {
    pub(super) fn point_order(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let compare = name == "polar_less";
        let hull = name == "convex_hull";
        let mut args = node.args.iter().collect::<Vec<_>>();
        if let E::KeywordCall { keywords, .. } = &node.kind {
            if hull
                && args.len() == 1
                && keywords.len() == 1
                && keywords[0].0 == "include_collinear"
            {
                args.push(&keywords[0].1);
            } else {
                return Err(usage(name));
            }
        }
        if !(args.len() == 1 + usize::from(compare) || hull && args.len() == 2) {
            return Err(usage(name));
        }
        let mut values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let source = values[0].ty.clone();
        if compare && values[1].ty != source {
            return Err(Diagnostic::new(
                "polar_less には同じ型の点を2つ渡してください",
            ));
        }
        if !compare && source.name != "vec" {
            return Err(Diagnostic::new(format!(
                "{name} には点の配列を渡してください"
            )));
        }
        let point = if compare { &source } else { &source.args[0] };
        let coords = coordinates(point)
            .filter(|ts| ts.iter().all(|t| t.is_numeric()))
            .ok_or_else(|| {
                Diagnostic::new(format!("{name} の点には2次元の数値座標を使ってください"))
            })?;
        let real = coords.iter().any(|t| !t.is_integer());
        if real && matches!(name, "polar_less" | "polar_sorted") {
            return Err(Diagnostic::new(format!(
                "{name} の点には2次元の整数座標を使ってください"
            )));
        }
        if hull {
            if values.len() == 1 {
                values.push(Value::new("false", Type::named("bool")));
            } else if values[1].ty.name != "bool" {
                return Err(
                    Diagnostic::new("include_collinear は bool にしてください").at(args[1].site)
                );
            }
        }
        let [x, y] = access(point, "p");
        let mut difference = None;
        let mut helper = String::new();
        let key = if real {
            let mut key = format!(
                "const auto key = [](const auto& p) {{ return std::tuple{{{x}, {y}}}; }}; "
            );
            difference = Some(if coords.iter().any(|t| t.is_integer()) {
                self.point_difference(scope, node.site)
            } else {
                key.push_str(
                    "const auto difference = [](long double a, long double b) { return a - b; }; ",
                );
                "difference".into()
            });
            key
        } else {
            helper = self.point_product(scope, node.site);
            format!(
                "using Exact = {helper}; const auto key = [](const auto& p) {{ return std::pair{{Exact::coordinate({x}), Exact::coordinate({y})}}; }}; "
            )
        };
        let storage = cpp(&source)?;
        let emit = |ns: &[String]| {
            let n = &ns[0];
            let mut start = String::from("([&]() { ");
            if point.name == "vec" {
                let test = if compare {
                    format!("if ({n}.size() != 2 || {}.size() != 2)", ns[1])
                } else {
                    format!("for (const auto& p : {n}) if (p.size() != 2)")
                };
                start += &format!(
                    "{test} throw std::invalid_argument(\"{name}: expected two coordinates\"); "
                );
            }
            if real {
                start += &format!(
                    "for (const auto& p : {n}) if (!std::isfinite(static_cast<long double>({x})) || !std::isfinite(static_cast<long double>({y}))) throw std::domain_error(\"{name}: coordinates must be finite\"); "
                );
            }
            start += &key;
            match name {
                "closest_pair" => {
                    let metric = difference
                        .as_deref()
                        .map_or_else(|| kernel::CLOSE_INTEGER.into(), kernel::close_real);
                    format!(
                        "{start}const auto& points = {n}; {metric}{}",
                        kernel::CLOSE_SWEEP
                    )
                }
                "polar_less" => {
                    format!("{start}{}return less({n}, {}); }}())", kernel::POLAR, ns[1])
                }
                "polar_sorted" => format!(
                    "{start}{}std::sort({n}.begin(), {n}.end(), less); return std::move({n}); }}())",
                    kernel::POLAR
                ),
                _ => {
                    let terms = if let Some(d) = &difference {
                        kernel::turn_real(d)
                    } else {
                        let mut terms = Vec::new();
                        measures::orientation(
                            &mut terms,
                            &helper,
                            "cross",
                            true,
                            (0, 1),
                            |k, i| [["ax", "ay"], ["bx", "by"], ["cx", "cy"]][k][i].into(),
                        );
                        terms.push("return cross.sign();".into());
                        terms.join(" ")
                    };
                    start + &kernel::hull(n, &ns[1], &storage, &terms)
                }
            }
        };
        let ty = if name == "closest_pair" {
            Type::new(
                "optional",
                vec![Type::new(
                    "tuple",
                    vec![Type::named("ld"), Type::named("i64"), Type::named("i64")],
                )],
            )
        } else if compare {
            Type::named("bool")
        } else {
            source.clone()
        };
        if name == "closest_pair" && values[0].lvalue {
            ordered_with_borrow(scope, &values, ty, true, emit)
        } else {
            snapshots(scope, &values, ty, emit)
        }
    }
}

fn usage(n: &str) -> Diagnostic {
    let s = match n {
        "convex_hull" => "points[, include_collinear]",
        "polar_less" => "a, b",
        _ => "points",
    };
    Diagnostic::new(format!("{n}({s}) と書いてください"))
}
