//! String construction, substring and comparison share the checked subview
//! contract. Bind position and count before any later argument mutates them.
use super::{
    Checker, Result, dictionary::ordered_keys, linear, utility::snapshot, vector::element_cast,
};
use crate::{Diagnostic, Type, program::Expr, scope::Scope, value::Value};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str, method: bool) -> bool {
    matches!(
        (name, method),
        ("string", false) | ("substr" | "compare", true)
    )
}

fn subview(scope: &mut Scope, name: &str, names: &[String], values: &[Value]) -> String {
    let owner = &names[0];
    let view = format!("std::string_view({owner})");
    let Some(start) = names.get(1) else {
        return view;
    };
    let checked = format!(
        "::kuma_rt::checked_vector_index({start}, {owner}.size(), true, \"{name}: position out of range\")"
    );
    let Some(count) = names.get(2) else {
        return format!("{view}.substr({checked})");
    };
    let pos = scope.fresh("position");
    let guard = if matches!(values[2].ty.name.as_str(), "u32" | "u64" | "u128") {
        String::new()
    } else {
        format!("if ({count} < 0) throw std::out_of_range(\"{name}: negative count\"); ")
    };
    format!(
        "([&]() {{ const auto {pos} = {checked}; {guard}return {view}.substr({pos}, static_cast<std::size_t>(std::min<::u128>({count}, std::string_view::npos))); }}())"
    )
}

impl Checker<'_> {
    pub(super) fn string_append_or_assign(
        &mut self,
        scope: &mut Scope,
        name: &str,
        receiver: Value,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !(1..=3).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "文字列の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let mut guard = protected.clone();
        guard.extend(receiver.origins.iter().cloned());
        let first = self.expr(scope, &args[0], None, &guard)?;
        if first.ty.name == "string" {
            guard.extend(first.origins.iter().cloned());
        }
        let mut tail = args[1..]
            .iter()
            .map(|a| self.expr(scope, a, None, &guard))
            .collect::<Result<Vec<_>>>()?;
        let void = Type::named("void");
        let append = name == "append";
        if append && first.ty.name == "char" && tail.is_empty() {
            return ordered_keys(scope, &[receiver, first], void, true, |_, ns| {
                format!("{}.push_back({})", ns[0], ns[1])
            });
        }
        if first.ty.is_integer() && tail.len() == 1 && tail[0].ty.name == "char" {
            scope.effects.add("STOCK_VECTOR_INDEX");
            let values = [receiver, snapshot(first)?, tail.remove(0)];
            return ordered_keys(scope, &values, void, true, |_, ns| {
                let owner = &ns[0];
                let (capacity, reason) = if append {
                    (
                        format!("{owner}.max_size() - {owner}.size()"),
                        "append: count out of range",
                    )
                } else {
                    (
                        format!("{owner}.max_size()"),
                        "assign: size must be in 0..max_size",
                    )
                };
                let count = format!(
                    "::kuma_rt::checked_vector_index({}, {capacity}, true, \"{reason}\")",
                    ns[1]
                );
                if append {
                    format!("{owner}.append({count}, {})", ns[2])
                } else {
                    format!("{owner} = std::string({count}, {})", ns[2])
                }
            });
        }
        if first.ty.name != "string" || tail.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "s.{name}(文字列[, 位置[, 長さ]]) または s.{name}(個数, char) と書いてください"
            )));
        }
        let mut values = vec![receiver, first];
        for bound in tail {
            scope.effects.add("STOCK_VECTOR_INDEX");
            values.push(snapshot(bound)?);
        }
        ordered_keys(scope, &values, void, true, |scope, ns| {
            let view = subview(scope, name, &ns[1..], &values[1..]);
            format!("{}.{name}({view})", ns[0])
        })
    }

    pub(super) fn string_slice(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let size = args.len();
        let string = Type::named("string");
        let compare = name == "compare";
        if name == "string" {
            if !plain || size > 3 {
                return Err(Diagnostic::new(
                    "string([文字列[, 位置[, 長さ]]]) または string(個数, char) と書いてください",
                ));
            }
            if size == 0 {
                return Ok(Value::new("std::string{}", string));
            }
        }
        if !plain
            || if compare {
                !matches!(size, 2 | 4..=6)
            } else {
                !(1..=3).contains(&size)
            }
        {
            return Err(Diagnostic::new(format!(
                "文字列の {name} の引数を確認してください"
            )));
        }
        let split = if !compare {
            size
        } else if size == 2 {
            1
        } else {
            3
        };
        let mut guarded = protected.clone();
        let mut values = Vec::with_capacity(size);
        for (index, arg) in args.iter().enumerate() {
            let val = self.expr(scope, arg, None, &guarded)?;
            if index == 0 && name == "string" && size == 2 && val.ty.is_integer() {
                let arg = &args[1];
                let ch = Type::named("char");
                let fill = self.expr(scope, arg, Some(&ch), protected)?;
                fill.ty.owned(false).map_err(|e| e.at(arg.site))?;
                let fill = element_cast(scope, fill, &ch).map_err(|e| e.at(arg.site))?;
                return linear::counted(scope, &[val, fill], string);
            }
            if index == 0 || index == split {
                if val.ty != string {
                    return Err(
                        Diagnostic::new(format!("{name} には文字列を指定してください"))
                            .at(arg.site),
                    );
                }
                guarded.extend(val.origins.iter().cloned());
                values.push(val);
            } else {
                if !val.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} の位置と長さは整数にしてください"
                    ))
                    .at(arg.site));
                }
                scope.effects.add("STOCK_VECTOR_INDEX");
                values.push(snapshot(val)?);
            }
        }
        let ty = if compare { Type::named("i32") } else { string };
        ordered_keys(scope, &values, ty, true, |scope, ns| {
            let left = subview(scope, name, &ns[..split], &values[..split]);
            if compare {
                let right = subview(scope, name, &ns[split..], &values[split..]);
                format!("{left}.compare({right})")
            } else {
                format!("std::string({left})")
            }
        })
    }
}
