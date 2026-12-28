//! Partition algorithms evaluate the destination and the range endpoints
//! while keeping every previous source protected. The callback observes items.
use super::{
    Checker, Result,
    dictionary::{ordered_keys, source_type},
    predicate_index::PredicateUse,
    projections::{has_dynamic, map_or_index_view},
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "partition" | "stable_partition" | "is_partitioned" | "partition_copy"
    )
}

fn mutable_sequence(t: &Type) -> bool {
    matches!(
        t.name.as_str(),
        "vec" | "array" | "deque" | "list" | "matrix" | "string"
    )
}
fn output_element(v: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !mutable_sequence(&v.ty) {
        return Err(Diagnostic::new(
            "partition_copy の書き込み先には変更可能な列を指定してください",
        )
        .at(arg.site));
    }
    v.ty.iter_element().map_err(|e| e.at(arg.site))
}
fn index(mut v: Value, arg: &Expr<'_>, msg: &str) -> Result<Value> {
    if !v.ty.is_integer() {
        return Err(Diagnostic::new(msg).at(arg.site));
    }
    let cpp =
        v.ty.cpp()
            .ok_or_else(|| unsupported("partition index type"))?;
    v.code = format!("static_cast<{cpp}>({})", v.code);
    Ok(v)
}
impl Checker<'_> {
    pub(super) fn partition(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (typed, kw) = match &node.kind {
            E::Call { types, .. } => (!types.is_empty(), &[][..]),
            E::KeywordCall { keywords, .. } => (false, keywords.as_slice()),
            _ => return Err(unsupported(name)),
        };
        let args = &node.args;
        let copy = name == "partition_copy";
        if copy && !kw.is_empty() {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        let writing = copy && matches!(args.len(), 6 | 7);
        let inplace = matches!(name, "partition" | "stable_partition");
        if typed
            || (!writing && !matches!(args.len(), 2 | 3))
            || kw
                .iter()
                .any(|(k, _)| copy || !matches!(*k, "start" | "end"))
        {
            return Err(Diagnostic::new(format!(
                "{name}(列, 述語[, 射影]) と書いてください"
            )));
        }
        let empty = empty_array(&args[0]);
        let mut first = if writing && empty {
            Some(self.expr(scope, &args[1], None, protected)?)
        } else {
            None
        };
        let hint = if let Some(v) = &first {
            output_element(v, &args[1])?
        } else {
            Type::named("i64")
        };
        let hint = empty.then(|| Type::new("vec", vec![hint]));
        let src = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        if inplace {
            if !mutable_sequence(&src.ty) {
                return Err(
                    Diagnostic::new(format!("{name} は変更可能な列に使ってください"))
                        .at(args[0].site),
                );
            }
            src.writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
        }
        if !source_type(&src.ty) {
            return Err(
                Diagnostic::new(format!("{name} には対応する列を渡してください")).at(args[0].site),
            );
        }
        let element = match (src.ty.name.as_str(), src.ty.args.as_slice()) {
            ("SortedList" | "deque", [t, ..]) => t.clone(),
            _ => src.ty.iter_element().map_err(|e| e.at(args[0].site))?,
        };
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported("partition element"))?;
        let mut guarded = protected.clone();
        guarded.extend(src.origins.iter().cloned());
        let mut operands = vec![src];
        if writing {
            for i in [1, 3] {
                let dest = match first.take() {
                    Some(v) => v,
                    None => self.expr(scope, &args[i], None, &guarded)?,
                };
                dest.writable_in(scope, protected)
                    .map_err(|e| e.at(args[i].site))?;
                let target = output_element(&dest, &args[i])?;
                Value::new("", element.clone())
                    .convert(&target, Context::Implicit)
                    .map_err(|e| e.at(args[i].site))?;
                guarded.extend(dest.origins.iter().cloned());
                operands.push(dest);
                let position = self.expr(scope, &args[i + 1], None, &guarded)?;
                operands.push(index(
                    position,
                    &args[i + 1],
                    "partition_copy の書き込み位置は整数にしてください",
                )?);
            }
        }
        let (mut start, mut end) = (None, None);
        let mut bounds: Vec<_> = kw.iter().collect();
        bounds.sort_by_key(|(_, e)| (e.site.line, e.site.column));
        for (label, arg) in bounds {
            let v = self.expr(scope, arg, None, &guarded)?;
            if *label == "start" {
                start = Some(operands.len());
            } else {
                end = Some(operands.len());
            }
            operands.push(index(
                v,
                arg,
                &format!("{name} の端点は整数にしてください"),
            )?);
        }
        // For writes, pass a slice with the last offset in the unused
        // receiver slot so predicate and projection positions stay 1 and 2.
        let args = if writing { &args[4..] } else { &args[..] };
        let (mut callbacks, project) =
            self.predicate_callbacks(scope, args, &element, PredicateUse::Count, &guarded)?;
        if let Some(p) = project {
            callbacks.push_str(", ");
            callbacks.push_str(&p);
        }
        let result = if writing {
            Type::new("pair", vec![Type::named("i64"); 2])
        } else if copy {
            Type::new("pair", vec![Type::new("vec", vec![element.clone()]); 2])
        } else if inplace {
            Type::named("i64")
        } else {
            Type::named("bool")
        };
        scope.effects.uses_sequence_reorder |= !kw.is_empty();
        let ty = &operands[0].ty;
        ordered_keys(scope, &operands, result, true, |scope, ns| {
            let source = &ns[0];
            let start = start.map_or("0", |i| ns[i].as_str());
            if inplace {
                let stable = name == "stable_partition";
                if !kw.is_empty() {
                    let end = end.map_or_else(|| format!("{source}.size()"), |i| ns[i].clone());
                    let check = if has_dynamic(&element) {
                        "[](const auto& interval) { ::kuma_rt::validate_current_modints(interval); }"
                    } else {
                        "nullptr"
                    };
                    return format!(
                        "::kuma_rt::sequence_partition<{stable}>({source}, {start}, {end}, {check}, {callbacks})"
                    );
                }
                let call =
                    format!("::kuma_rt::sequence_partition<{stable}>({source}, {callbacks})");
                return if has_dynamic(ty) {
                    format!(
                        "([&]() {{ ::kuma_rt::validate_current_modints({source}); return {call}; }}())"
                    )
                } else {
                    call
                };
            }
            let adapt = map_or_index_view(ty) || ty.name == "product_view";
            if !kw.is_empty() {
                let end = end.map_or("std::nullopt", |i| ns[i].as_str());
                let actual = if adapt {
                    format!("::kuma_rt::forward_values<{cpp}>({source})")
                } else if ty.name == "SortedList" {
                    format!("{source}.values_view()")
                } else {
                    source.clone()
                };
                let interval = scope.fresh("partition_interval");
                return format!(
                    "([&]() {{ const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {end}); return ::is_partitioned(::kuma_rt::sequence_algorithm_range({interval}), {callbacks}); }}())"
                );
            }
            let actual = if adapt || ty.name == "range" {
                format!("::kuma_rt::forward_values<{cpp}>({source})")
            } else if ty.name == "SortedList" {
                format!("{source}.snapshot()")
            } else {
                format!("std::as_const({source})")
            };
            if !copy {
                return format!("::is_partitioned({actual}, {callbacks})");
            }
            let call = format!("::kuma_rt::sequence_partition_copy<{cpp}>({actual}, {callbacks})");
            if writing {
                format!(
                    "::kuma_rt::sequence_partition_write({call}, {})",
                    ns[1..].join(", ")
                )
            } else {
                call
            }
        })
    }
}
