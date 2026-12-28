//! Typed search operations. Numeric endpoint search specializes a unary
//! predicate; collection searches borrow the inputs while checking callbacks.
use super::{
    Checker, Result,
    dictionary::{source_type, try_ordered_keys},
    distinct::floating,
    projections::{KeyOrder, accepts_key, check_key_work, map_or_index_view, projection_guard},
    spread,
    two_sequences::Bounds,
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, snapshots, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn bound_query(name: &str) -> bool {
    matches!(
        name,
        "lower_bound_idx" | "upper_bound_idx" | "equal_range_idx" | "binary_search"
    )
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if !method && scope.find(name).is_some() {
        return false;
    }
    bound_query(name)
        || matches!(
            name,
            "search_idx" | "find_end_idx" | "find_first_of_idx" | "mismatch_idx" | "search_n_idx"
        )
        || (!method && matches!(name, "binsearch" | "first_true" | "last_true"))
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn narrow(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

impl Checker<'_> {
    pub(super) fn lookup_extra(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        _hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed, options) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, false, keywords.as_slice()),
            _ => return Err(unsupported("lookup")),
        };
        match name {
            "binsearch" | "first_true" | "last_true" => {
                if !options.is_empty() {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                }
                if typed || node.args.len() != 3 {
                    let names = if name == "binsearch" {
                        "ok, ng"
                    } else {
                        "l, r"
                    };
                    return Err(Diagnostic::new(format!(
                        "{name}({names}, predicate) と書いてください"
                    )));
                }
                self.numeric_boundary(scope, node, name, protected)
            }
            _ if bound_query(name) => {
                if typed
                    || !(2..=4).contains(&node.args.len())
                    || options.iter().any(|(k, _)| !valid_option(k, false))
                {
                    return Err(Diagnostic::new(format!(
                        "{name}(列, 値[, 比較[, 射影]]) と書いてください"
                    )));
                }
                self.lookup_bound(scope, node, name, options, protected)
            }
            _ => {
                let repeated = name == "search_n_idx";
                if typed || options.iter().any(|(k, _)| !valid_option(k, !repeated)) {
                    return Err(Diagnostic::new(format!(
                        "{name} には位置引数を指定してください"
                    )));
                }
                let required = if repeated { 3 } else { 2 };
                if !(required..=5).contains(&node.args.len()) {
                    return Err(Diagnostic::new(format!(
                        "{name} の列と比較条件の引数を確認してください"
                    )));
                }
                self.lookup_pattern(scope, node, name, options, protected)
            }
        }
    }

    fn numeric_boundary(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [left, right, predicate] = node.args.as_slice() else {
            return Err(unsupported(name));
        };
        let inputs = [
            self.expr(scope, left, None, protected)?,
            self.expr(scope, right, None, protected)?,
        ];
        if inputs.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の端点は整数にしてください"
            )));
        }
        let kind = if inputs.iter().all(|v| narrow(&v.ty)) {
            "i64"
        } else if inputs.iter().any(|v| v.ty.name == "u128") {
            "u128"
        } else if inputs
            .iter()
            .all(|v| matches!(v.ty.name.as_str(), "u32" | "u64"))
        {
            "u64"
        } else {
            "i128"
        };
        let ty = Type::named(kind);
        let (callback, result) = self.order_callback(
            scope,
            predicate,
            std::slice::from_ref(&ty),
            protected,
            false,
            Diagnostic::new(format!("{name} の述語には1引数の関数を指定してください"))
                .at(predicate.site),
        )?;
        if result.name != "bool" {
            return Err(
                Diagnostic::new(format!("{name} の述語は bool を返してください"))
                    .at(predicate.site),
            );
        }
        if kind == "i64" {
            return ordered(scope, &inputs, ty, |ns| {
                format!("::{name}({}, {}, {callback})", ns[0], ns[1])
            });
        }
        let cpp = cpp(&ty)?;
        let routine = if name == "binsearch" {
            format!("::ac_detail::binsearch_endpoints<{cpp}>")
        } else {
            format!(
                "::ac_detail::find_boundary<{}, {cpp}>",
                name == "first_true"
            )
        };
        snapshots(scope, &inputs, ty, |ns| {
            let endpoint = |i: usize| {
                let value = &ns[i];
                if kind == "u128" && matches!(inputs[i].ty.name.as_str(), "i32" | "i64" | "i128") {
                    format!(
                        "::kuma_rt::checked_unsigned_cast<::u128>(static_cast<::i128>({value}))"
                    )
                } else {
                    format!("static_cast<{cpp}>({value})")
                }
            };
            format!("{routine}({}, {}, {callback})", endpoint(0), endpoint(1))
        })
    }
}

fn cast(mut value: Value) -> Result<Value> {
    let cpp = cpp(&value.ty)?;
    value.code = format!("static_cast<{cpp}>({})", value.code);
    value.origins.clear();
    value.readonly = false;
    value.lvalue = false;
    Ok(value)
}

fn index_type(pair: bool) -> Type {
    if pair {
        Type::new("pair", vec![Type::named("i32"); 2])
    } else {
        Type::named("i32")
    }
}

fn absolute(start: &str, relative: &str) -> String {
    format!("::ac_detail::checked_range_index(static_cast<::i128>({start}) + {relative})")
}

fn valid_option(key: &str, paired: bool) -> bool {
    matches!(key, "start" | "end") || paired && matches!(key, "other_start" | "other_end")
}

fn lookup_element(name: &str, source: &Value, site: &Expr<'_>) -> Result<Type> {
    if !source_type(&source.ty) {
        let kind = if bound_query(name) {
            "整列済みの列"
        } else {
            "列"
        };
        return Err(
            Diagnostic::new(format!("{name} には対応する{kind}を渡してください")).at(site.site),
        );
    }
    source.ty.loop_element().map_err(|e| e.at(site.site))
}

fn invalid_comparator() -> Diagnostic {
    Diagnostic::new("比較には bool を返す2引数の関数を指定してください")
}

impl Checker<'_> {
    /// Endpoints may have side effects. Keep their spelling order and make
    /// snapshots even though both sequences are borrowed.
    fn lookup_bounds(
        &mut self,
        scope: &mut Scope,
        name: &str,
        options: &[(&str, Expr<'_>)],
        values: &mut Vec<Value>,
        guarded: &BTreeSet<String>,
    ) -> Result<[Bounds; 2]> {
        let mut bounds = [Bounds::default(); 2];
        let mut ordered = options.iter().collect::<Vec<_>>();
        ordered.sort_by_key(|(_, e)| (e.site.line, e.site.column));
        for (key, arg) in ordered {
            let value = self.expr(scope, arg, None, guarded)?;
            if !value.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(arg.site),
                );
            }
            let range = &mut bounds[usize::from(key.starts_with("other_"))];
            let slot = if key.ends_with("start") {
                &mut range.start
            } else {
                &mut range.end
            };
            *slot = Some(values.len());
            values.push(cast(value)?);
        }
        Ok(bounds)
    }

    fn lookup_projection(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        key: &mut Type,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let (code, ty) = self.order_callback(
            scope,
            arg,
            std::slice::from_ref(key),
            protected,
            true,
            Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site),
        )?;
        ty.owned(false).map_err(|e| e.at(arg.site))?;
        *key = ty;
        Ok(code)
    }

    // Lookup precedes projection inference, but specialization uses the
    // projected types. Do not resolve the callback or its captures twice.
    fn lookup_compare(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        value: &Value,
        keys: &[Type; 2],
        guarded: &BTreeSet<String>,
        what: &str,
    ) -> Result<String> {
        if value.ty.name != "function" {
            return Err(invalid_comparator().at(arg.site));
        }
        let (code, result) = if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, value)?;
            self.apply_callback(scope, &closure, keys, guarded, Some(0))?
        } else {
            self.named_callback(scope, arg, keys)?
        };
        if result.name != "bool" {
            return Err(Diagnostic::new(format!("{what}は bool を返してください")).at(arg.site));
        }
        Ok(code)
    }

    fn lookup_bound(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        options: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let empty = empty_array(&args[0]);
        let early = if empty {
            Some(self.expr(scope, &args[1], None, protected)?)
        } else {
            None
        };
        let hint = early.as_ref().map(|v| Type::new("vec", vec![v.ty.clone()]));
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let element = lookup_element(name, &source, &args[0])?;
        let mut key = element.clone();
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let mut target = match early {
            Some(v) => v,
            None => self.expr(scope, &args[1], None, &guarded)?,
        };
        if target.ty.is_number() || matches!(target.ty.name.as_str(), "bool" | "char") {
            target = cast(target)?;
        }
        guarded.extend(target.origins.iter().cloned());
        let mut values = vec![source, target];
        let [bound, _] = self.lookup_bounds(scope, name, options, &mut values, &guarded)?;
        let membership = name == "binary_search";
        let pair = name == "equal_range_idx";
        let mut operations = Vec::new();
        let mut check_target = false;
        if let Some(arg) = args.get(2) {
            let cmp = self.expr(scope, arg, None, &guarded)?;
            if cmp.ty.name != "function" {
                return Err(invalid_comparator().at(arg.site));
            }
            if let Some(projection) = args.get(3) {
                operations.push(self.lookup_projection(scope, projection, &mut key, &guarded)?);
            }
            let widened =
                membership && key != values[1].ty && narrow(&key) && narrow(&values[1].ty);
            let ty = if widened {
                Type::named("i64")
            } else {
                key.clone()
            };
            let mut code =
                self.lookup_compare(scope, arg, &cmp, &[ty.clone(), ty], &guarded, "比較関数")?;
            if widened {
                code = format!(
                    "[compare = {code}](const auto& a, const auto& b) {{ return std::invoke(compare, static_cast<long long>(a), static_cast<long long>(b)); }}"
                );
            }
            operations.insert(0, code);
        } else {
            check_key_work(&self.records, &key)?;
            if !self.can_order(&key) {
                return Err(Diagnostic::new(format!(
                    "{name} には要素を順序づける比較関数を指定してください"
                )));
            }
            fn record(ty: &Type) -> bool {
                ty.name.starts_with("record:") || ty.args.iter().any(record)
            }
            let floats = floating(&self.records, &key);
            check_target = floats
                && (!accepts_key(&self.records, &key, KeyOrder::Plain)
                    || record(&key) && !membership);
            if floats && (membership || check_target) {
                let mut checks = projection_guard(&self.records, scope, &key, "a")?;
                checks.push_str(&projection_guard(&self.records, scope, &key, "b")?);
                operations.push(format!(
                    "[](const auto& a, const auto& b) {{ {checks}return a < b; }}"
                ));
            } else if membership {
                operations.push("std::less<>{}".into());
            }
        }
        if !(membership && narrow(&key) && narrow(&values[1].ty)) {
            values[1] = values[1].clone().convert(&key, Context::Implicit)?;
        }
        let ty = if membership {
            Type::named("bool")
        } else {
            index_type(pair)
        };
        let source = &values[0].ty;
        let kind = source.name.as_str();
        let view = matches!(
            kind,
            "range" | "zip_view" | "enumerate_view" | "product_view"
        );
        let map = matches!(
            kind,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        );
        let routine = if view || map && operations.len() < 2 {
            if operations.len() < 2 {
                if operations.is_empty() {
                    operations.push("std::less<>{}".into());
                }
                operations.push(format!(
                    "[](const auto& value) {{ return static_cast<{}>(value); }}",
                    cpp(&key)?
                ));
            }
            if membership {
                "::kuma_rt::checked_view_contains".into()
            } else {
                let mode = match name {
                    "lower_bound_idx" => "Lower",
                    "upper_bound_idx" => "Upper",
                    _ => "Equal",
                };
                format!("::kuma_rt::checked_view_bound<::kuma_rt::BoundKind::{mode}>")
            }
        } else {
            format!("::{name}")
        };
        let bounded = !options.is_empty();
        scope.effects.uses_sequence_reorder |= bounded;
        try_ordered_keys(scope, &values, ty, true, |scope, names| {
            let owner = &names[0];
            let target = &names[1];
            // Retain the existing whole-list specialization only after
            // checking the receiver, key and target in evaluation order.
            if !bounded
                && args.len() == 2
                && let Some(query) =
                    self.facts
                        .sorted_query(name, source, &values[1].ty, owner, target)
            {
                return Ok(query);
            }
            let start = bound.offset(names);
            let mut setup = String::new();
            let mut actual = if kind == "SortedList" {
                if bounded {
                    format!("{owner}.values_view()")
                } else {
                    format!("{owner}.snapshot()")
                }
            } else if bounded && (map || view && kind != "range") {
                format!("::kuma_rt::forward_values<{}>({owner})", cpp(&element)?)
            } else {
                format!("std::as_const({owner})")
            };
            if bounded {
                let end = bound.end.map_or("std::nullopt", |i| names[i].as_str());
                let interval = scope.fresh("search_interval");
                setup = format!(
                    "const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {end}); "
                );
                actual = interval;
            }
            let mut args = vec![actual, target.clone()];
            args.extend(operations);
            let mut call = format!("{routine}({})", args.join(", "));
            if bounded {
                if !membership {
                    let relative = scope.fresh("relative_index");
                    write!(setup, "const auto {relative} = {call}; ").unwrap();
                    call = if pair {
                        format!(
                            "std::pair{{{}, {}}}",
                            absolute(start, &format!("{relative}.first")),
                            absolute(start, &format!("{relative}.second"))
                        )
                    } else {
                        absolute(start, &relative)
                    };
                }
                call = format!("([&]() {{ {setup}return {call}; }}())");
            }
            if check_target {
                let check = projection_guard(&self.records, scope, &key, target)?;
                call = format!("([&]() {{ {check}return {call}; }}())");
            }
            Ok(call)
        })
    }
}

// search_n_idx takes a count and a single value instead of a second sequence.
// It keeps the checked interval object so that a range with no concrete
// sentinel still has an exact length.
fn repeated_input(
    scope: &mut Scope,
    body: &mut String,
    names: &[String],
    bounds: &Bounds,
    ty: &Type,
    element: &Type,
) -> Result<String> {
    let bounded = bounds.start.is_some() || bounds.end.is_some();
    let owner = &names[0];
    let input = match ty.name.as_str() {
        "range" => owner.clone(),
        "SortedList" if bounded => format!("{owner}.values_view()"),
        "SortedList" => format!("{owner}.snapshot()"),
        _ if map_or_index_view(ty) || ty.name == "product_view" => {
            format!("::kuma_rt::forward_values<{}>({owner})", cpp(element)?)
        }
        _ => format!("std::as_const({owner})"),
    };
    if !bounded {
        return Ok(input);
    }
    let interval = scope.fresh("search_interval");
    let start = bounds.offset(names);
    let end = bounds.end.map_or("std::nullopt", |i| names[i].as_str());
    write!(
        body,
        "const auto {interval} = ::kuma_rt::checked_search_interval({input}, {start}, {end}); "
    )
    .unwrap();
    Ok(interval)
}

impl Checker<'_> {
    fn lookup_pattern(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        options: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let repeated = name == "search_n_idx";
        let pair = name == "mismatch_idx";
        let args = &node.args;
        let required = if repeated { 3 } else { 2 };
        let left = &args[0];
        let right = &args[required - 1];
        let mut guarded = protected.clone();
        let mut first_item = Type::named("i64");
        let mut early = None;
        if empty_array(left) && !empty_array(right) {
            let other = self.expr(scope, right, None, protected)?;
            first_item = if repeated {
                other.ty.clone()
            } else {
                lookup_element(name, &other, right)?
            };
            early = Some(other);
        }
        let hint = empty_array(left).then(|| Type::new("vec", vec![first_item]));
        let source = self.expr(scope, left, hint.as_ref(), protected)?;
        guarded.extend(source.origins.iter().cloned());
        let mut values = vec![source];
        if repeated {
            let count = self.expr(scope, &args[1], None, &guarded)?;
            if !count.ty.is_integer() {
                return Err(
                    Diagnostic::new("search_n_idx の個数は整数にしてください").at(args[1].site)
                );
            }
            values.push(cast(count)?);
        }
        let first = lookup_element(name, &values[0], left)?;
        let mut other = if let Some(checked) = early {
            checked
        } else {
            let hint = empty_array(right).then(|| {
                if repeated {
                    first.clone()
                } else {
                    Type::new("vec", vec![first.clone()])
                }
            });
            self.expr(scope, right, hint.as_ref(), &guarded)?
        };
        let second = if repeated {
            other.ty.owned(false).map_err(|e| e.at(right.site))?;
            if !options.is_empty()
                || other.ty.is_number()
                || matches!(other.ty.name.as_str(), "bool" | "char")
            {
                other = cast(other)?;
            }
            other.ty.clone()
        } else {
            lookup_element(name, &other, right)?
        };
        guarded.extend(other.origins.iter().cloned());
        values.push(other);
        let elements = [first, second];
        let mut keys = elements.clone();
        let predicate = args
            .get(required)
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .transpose()?;
        let bounds = self.lookup_bounds(scope, name, options, &mut values, &guarded)?;
        let mut callbacks = Vec::new();
        for (arg, key) in args.iter().skip(required + 1).zip(&mut keys) {
            callbacks.push(self.lookup_projection(scope, arg, key, &guarded)?);
        }
        if let Some(value) = predicate {
            let cmp =
                self.lookup_compare(scope, &args[required], &value, &keys, &guarded, "比較述語")?;
            callbacks.insert(0, cmp);
        } else {
            check_key_work(&self.records, &keys[0])?;
            if !(keys.iter().all(narrow)
                || keys[0] == keys[1] && spread::equality(&self.records, &keys[0], false))
            {
                return Err(Diagnostic::new(
                    "要素型を揃えるか、2引数の比較述語を指定してください",
                ));
            }
        }
        let bounded = !options.is_empty();
        scope.effects.uses_sequence_reorder |= bounded;
        try_ordered_keys(scope, &values, index_type(pair), true, |scope, names| {
            let mut setup = String::new();
            let (routine, mut operands) = if repeated {
                let source = repeated_input(
                    scope,
                    &mut setup,
                    names,
                    &bounds[0],
                    &values[0].ty,
                    &elements[0],
                )?;
                (
                    format!("::kuma_rt::sequence_{name}"),
                    vec![source, names[1].clone(), names[2].clone()],
                )
            } else {
                let mut operands = Vec::new();
                for (i, bound) in bounds.iter().enumerate() {
                    let (operand, _) =
                        bound.operand(scope, &mut setup, names, i, &values[i].ty, &elements[i])?;
                    operands.push(operand);
                }
                (format!("::{name}"), operands)
            };
            operands.extend(callbacks);
            let call = format!("{routine}({})", operands.join(", "));
            if !bounded {
                return Ok(call);
            }
            let answer = if pair {
                let relative = scope.fresh("relative_indices");
                write!(setup, "const auto {relative} = {call}; ").unwrap();
                let first = absolute(bounds[0].offset(names), &format!("{relative}.first"));
                let second = absolute(bounds[1].offset(names), &format!("{relative}.second"));
                format!("std::pair{{{first}, {second}}}")
            } else {
                absolute(bounds[0].offset(names), &call)
            };
            Ok(format!("([&]() {{ {setup}return {answer}; }}())"))
        })
    }
}
