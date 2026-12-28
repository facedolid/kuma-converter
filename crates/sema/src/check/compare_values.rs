//! Mixed-width comparisons evaluate every argument before testing equality.
use super::{Checker, Result, projections::has_dynamic, spread::equality};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn numeric(x: &str, y: &str, left: &Type, right: &Type, op: &str) -> String {
    if !left.is_integer() || !right.is_integer() {
        format!("{x} {op} {y}")
    } else if left.name == "u128" || right.name == "u128" {
        format!("::kuma_rt::compare_u128_integers({x}, {y}) {op} 0")
    } else {
        format!("static_cast<::i128>({x}) {op} static_cast<::i128>({y})")
    }
}

impl Checker<'_> {
    pub(super) fn compare_values(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let options = match &n.kind {
            E::Call { types, .. } => Some(types.as_slice()),
            E::KeywordCall { .. } => None,
            _ => return Err(unsupported(name)),
        };
        let between = name == "between";
        if !between && options.is_none() {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        let any = name == "any_equal";
        if between {
            if !options.is_some_and(|opts| {
                opts.is_empty()
                    || opts.len() == 2 && opts.iter().all(|o| matches!(*o, "true" | "false"))
            }) {
                return Err(Diagnostic::new(
                    "between(lo, hi) の引数は位置指定で渡してください",
                ));
            }
            if n.args.len() != 3 {
                return Err(Diagnostic::new(
                    "between(x, lo, hi) または x.between(lo, hi) と書いてください",
                ));
            }
        } else if !options.is_some_and(|opts| opts.is_empty()) || any && n.args.is_empty() {
            return Err(Diagnostic::new(format!(
                "{name} の比較する値を確認してください"
            )));
        }
        let values = n
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let boolean = Type::named("bool");
        let all_numeric = values.iter().all(|v| v.ty.is_numeric());
        let narrow = values.iter().all(|v| v.ty.is_number());
        if between {
            let edges = options.unwrap_or_default();
            if narrow
                || matches!(values[0].ty.name.as_str(), "string" | "char")
                    && values.iter().all(|v| v.ty == values[0].ty)
            {
                let template = if edges.is_empty() {
                    String::new()
                } else {
                    format!("<{}>", edges.join(", "))
                };
                return ordered(scope, &values, boolean, |ns| {
                    format!("::between{template}({})", ns.join(", "))
                });
            }
            if !all_numeric {
                return Err(Diagnostic::new("between の3つの値はすべて数値、すべて char、またはすべて string にしてください").with_code("KUMA_API"));
            }
            return snapshots(scope, &values, boolean, |ns| {
                let test = |i: usize, j: usize, endpoint: usize| {
                    numeric(
                        &ns[i],
                        &ns[j],
                        &values[i].ty,
                        &values[j].ty,
                        if edges.get(endpoint) == Some(&"false") {
                            "<"
                        } else {
                            "<="
                        },
                    )
                };
                format!("{} && {}", test(1, 0, 0), test(0, 2, 1))
            });
        }
        for v in &values {
            v.ty.owned(false)?;
            super::projections::check_key_work(&self.records, &v.ty)?;
        }
        if values.len() > 1 && all_numeric && !narrow {
            return snapshots(scope, &values, boolean, |ns| {
                (1..ns.len())
                    .map(|i| numeric(&ns[0], &ns[i], &values[0].ty, &values[i].ty, "=="))
                    .collect::<Vec<_>>()
                    .join(if any { " || " } else { " && " })
            });
        }
        if !narrow && let Some(base) = values.first() {
            for (arg, item) in n.args.iter().zip(&values).skip(1) {
                if !(base.ty == item.ty && equality(&self.records, &base.ty, false)
                    || base.ty.is_number() && item.ty.is_number())
                {
                    return Err(Diagnostic::new(format!(
                        "{name} には等価比較できる値を指定してください"
                    ))
                    .at(arg.site));
                }
            }
        }
        ordered(scope, &values, boolean, |ns| {
            let call = format!("::{name}({})", ns.join(", "));
            let checks = ns
                .iter()
                .zip(&values)
                .filter(|(_, v)| has_dynamic(&v.ty))
                .map(|(arg, _)| format!("::kuma_rt::validate_current_modints({arg}); "))
                .collect::<String>();
            if checks.is_empty() {
                call
            } else {
                format!("([&]() {{ {checks}return {call}; }}())")
            }
        })
    }
}

/// Expanded tuples contribute individual fields. A vector or fixed array
/// remains a single chunk until the first nonempty range is found.
pub(super) type Chunk = (String, Type, bool);
fn item(ty: &Type, many: bool) -> &Type {
    if many { &ty.args[0] } else { ty }
}
impl Checker<'_> {
    pub(super) fn equality_spread(
        &self,
        scope: &mut Scope,
        name: &str,
        mut steps: Vec<String>,
        chunks: Vec<Chunk>,
    ) -> Result<Value> {
        let any = name == "any_equal";
        if any && chunks.is_empty() {
            return Err(Diagnostic::new("any_equal の比較する値を確認してください"));
        }
        let first = scope.fresh("equality_first");
        let cursor = scope.fresh("equality_item");
        for (code, ty, _) in &chunks {
            super::projections::check_key_work(&self.records, ty)?;
            if has_dynamic(ty) {
                steps.push(format!("::kuma_rt::validate_current_modints({code});"));
            }
        }
        let done = if any { "return false;" } else { "return true;" };
        let mut needs_empty = true;
        for (i, (source, ty, many)) in chunks.iter().enumerate() {
            let base = item(ty, *many);
            let compare = |right: &Type, code: &str| -> Result<String> {
                let test = if base.is_numeric() && right.is_numeric() {
                    numeric(&first, code, base, right, "==")
                } else if base == right && equality(&self.records, base, false) {
                    format!("{first} == {code}")
                } else {
                    return Err(Diagnostic::new(format!(
                        "{name} には等価比較できる値を指定してください"
                    )));
                };
                Ok(if any {
                    format!("if ({test}) return true;")
                } else {
                    format!("if (!({test})) return false;")
                })
            };
            let may_be_empty = *many && ty.name == "vec";
            if may_be_empty {
                steps.push(format!("if (!{source}.empty()) {{"));
            }
            let initial = if *many {
                format!("*std::as_const({source}).begin()")
            } else {
                source.clone()
            };
            steps.push(format!("[[maybe_unused]] const auto& {first} = {initial};"));
            if *many && (may_be_empty || ty.args[1].name != "1") {
                let test = compare(base, &format!("*{cursor}"))?;
                steps.push(format!("for (auto {cursor} = std::next(std::as_const({source}).begin()); {cursor} != std::as_const({source}).end(); ++{cursor}) {{ {test} }}"));
            }
            for (other, t, repeat) in &chunks[i + 1..] {
                if *repeat {
                    let test = compare(&t.args[0], &cursor)?;
                    steps.push(format!(
                        "for (const auto& {cursor} : std::as_const({other})) {{ {test} }}"
                    ));
                } else {
                    steps.push(compare(t, other)?);
                }
            }
            steps.push(done.into());
            if !may_be_empty {
                needs_empty = false;
                break;
            }
            steps.push("}".into());
        }
        if needs_empty {
            steps.push(
                if any {
                    r#"throw std::invalid_argument("any_equal: at least one value is required");"#
                } else {
                    done
                }
                .into(),
            );
        }
        Ok(Value::new(
            format!("([&]() {{ {} }}())", steps.join(" ")),
            Type::named("bool"),
        ))
    }
}
