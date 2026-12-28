//! Distinctness checks, stable first occurrences and adjacent deduplication.
//! A list's member unique erases nodes and counts removals. Free unique
//! only compacts the sequence and returns its new logical end.
use super::{
    Checker, Result, dictionary,
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
    records::Records,
    spread::equality,
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str, _method: bool) -> bool {
    matches!(
        name,
        "unique"
            | "unique_copy"
            | "unique_stable"
            | "all_unique"
            | "unique_by"
            | "is_unique"
            | "sort_unique"
    )
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn has_type(ty: &Type, name: &str) -> bool {
    ty.name == name || ty.args.iter().any(|t| has_type(t, name))
}

// Callers bound record expansion with check_key_work before walking fields.
pub(super) fn floating(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().any(|f| floating(records, &f.ty)));
    }
    matches!(ty.name.as_str(), "f64" | "ld") || ty.args.iter().any(|t| floating(records, t))
}

fn comparable(records: &Records<'_>, ty: &Type) -> bool {
    accepts_key(records, ty, KeyOrder::Optional) || accepts_key(records, ty, KeyOrder::Collection)
}

fn index_view(kind: &str) -> bool {
    matches!(
        kind,
        "range" | "enumerate_view" | "zip_view" | "product_view"
    )
}

fn forward(kind: &str, source: &str, element: &Type) -> Result<String> {
    if index_view(kind)
        || matches!(
            kind,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        )
    {
        Ok(format!(
            "::kuma_rt::forward_values<{}>({source})",
            cpp(element)?
        ))
    } else {
        Ok(source.to_owned())
    }
}

// Some ordered expressions allocate names or a helper inside the callback.
// Bind the source first so a checked key never moves ahead of its source.
pub(super) fn borrow(
    scope: &mut Scope,
    source: &Value,
    result: Type,
    action: impl FnOnce(&mut Scope, &str) -> Result<String>,
) -> Result<Value> {
    let owner = scope.fresh("tmp");
    let expression = action(scope, &owner)?;
    Ok(Value::new(
        format!(
            "([&]() {{ auto&& {owner} = {}; return {expression}; }}())",
            source.code
        ),
        result,
    ))
}

fn sorted_helper(name: &str) -> String {
    format!(
        "auto {name}(const auto& values) {{
    // Keep exactly the same output growth and capacity as unique_by.
    std::remove_cvref_t<decltype(values)> out;
    for (auto value : values)
        if (out.empty() || out.back() != value) out.push_back(value);
    return out;
}}"
    )
}

fn empty_hint(arg: &Expr<'_>, expected: Option<&Type>) -> Option<Type> {
    super::utility::empty_array(arg).then(|| {
        expected
            .filter(|t| t.name == "vec")
            .cloned()
            .unwrap_or_else(|| Type::new("vec", vec![Type::named("i64")]))
    })
}

fn destination_element(value: &Value, node: &Expr<'_>) -> Result<Type> {
    if !matches!(
        value.ty.name.as_str(),
        "vec" | "array" | "list" | "deque" | "string" | "matrix"
    ) {
        return Err(
            Diagnostic::new("unique_copy の書き込み先には変更可能な列を指定してください")
                .at(node.site),
        );
    }
    value.ty.loop_element().map_err(|e| e.at(node.site))
}

impl Checker<'_> {
    pub(super) fn distinct(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (method, invalid) = match &n.kind {
            E::Call { method, types, .. } => (*method, !types.is_empty()),
            E::KeywordCall { method, .. } => (*method, true),
            _ => return Err(unsupported(name)),
        };
        let args = &n.args;
        // A list member is resolved before the generic named-argument
        // rejection. The other overloads do not evaluate their operands.
        if matches!(n.kind, E::KeywordCall { .. }) {
            if method
                && name == "unique"
                && let Some(source) = args.first()
            {
                let value = self.expr(scope, source, None, protected)?;
                if value.ty.name == "list" {
                    return self.list_unique(scope, n, value, protected);
                }
            }
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if method && matches!(name, "is_unique" | "sort_unique") {
            // Unsupported member spellings still type-check the operands
            // before reporting the API diagnostic at the member token.
            let values = args
                .iter()
                .map(|arg| self.expr(scope, arg, None, protected))
                .collect::<Result<Vec<_>>>()?;
            for value in values {
                value.ty.owned(false)?;
            }
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        }
        if matches!(name, "unique" | "unique_copy") {
            return self.adjacent_unique(scope, n, name, hint, protected);
        }
        let valid = match name {
            "sort_unique" => (1..=2).contains(&args.len()),
            "unique_by" => args.len() == 2,
            _ => args.len() == 1,
        };
        if invalid || !valid {
            return Err(Diagnostic::new(match name {
                "unique_stable" => {
                    "unique_stable(a) または a.unique_stable() と書いてください".to_owned()
                }
                "sort_unique" => "sort_unique(配列[, 比較関数]) と書いてください".to_owned(),
                "unique_by" => "unique_by の列と関数の引数を確認してください".to_owned(),
                _ => format!("{name}(列) と書いてください"),
            }));
        }
        if name == "sort_unique" {
            return self.sort_unique(scope, n, protected);
        }
        let source = &args[0];
        let expected = empty_hint(source, hint.filter(|_| name == "unique_stable"));
        let sequence = self.expr(scope, source, expected.as_ref(), protected)?;
        let kind = sequence.ty.name.as_str();
        if !dictionary::source_type(&sequence.ty) || name == "unique_by" && kind == "window_row" {
            return Err(match name {
                "unique_stable" => Diagnostic::new("unique_stable は対応する列に使ってください"),
                "unique_by" => Diagnostic::new(
                    "unique_by には対応する所有コレクション、整数範囲、または列を表すビューを使ってください"
                ).at(source.site),
                _ => Diagnostic::new(format!("{name} には比較できる要素の列を使ってください")),
            });
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(source.site))?;
        if name == "unique_by" {
            return self.unique_by(scope, &sequence, element, &args[1], protected);
        }
        check_key_work(&self.records, &element)?;
        let sorted = self.facts.order(scope, source, &sequence).is_some();
        if name == "unique_stable" {
            if !comparable(&self.records, &element) {
                return Err(Diagnostic::new(
                    "unique_stable の要素は順序づけられる所有値にしてください",
                ));
            }
            let result = Type::new("vec", vec![element.clone()]);
            return borrow(scope, &sequence, result, |scope, owner| {
                if sorted {
                    let function = self.helper(
                        scope,
                        n.site,
                        "sorted_unique",
                        "sorted_unique",
                        sorted_helper,
                    );
                    return Ok(format!("{function}({owner})"));
                }
                let actual = if kind == "SortedList" {
                    format!("{owner}.snapshot()")
                } else {
                    forward(kind, owner, &element)?
                };
                if !accepts_key(&self.records, &element, KeyOrder::Plain)
                    && floating(&self.records, &element)
                {
                    let item = scope.fresh("unique_key");
                    let check = projection_guard(&self.records, scope, &element, &item)?;
                    return Ok(format!(
                        "::unique_by({actual}, [](const auto& {item}) {{ {check}return static_cast<{}>({item}); }})",
                        cpp(&element)?
                    ));
                }
                Ok(format!("::unique_stable({actual})"))
            });
        }
        if !comparable(&self.records, &element) {
            return Err(Diagnostic::new(format!(
                "{name} は対応する順序付き所有値に使ってください"
            )));
        }
        let check = if accepts_key(&self.records, &element, KeyOrder::Plain) {
            String::new()
        } else {
            projection_guard(&self.records, scope, &element, "item")?
        };
        borrow(scope, &sequence, Type::named("bool"), |_, owner| {
            if kind == "range" {
                return Ok("true".into());
            }
            if sorted {
                return Ok(format!(
                    "(std::ranges::adjacent_find({owner}) == {owner}.end())"
                ));
            }
            let mut actual = if kind == "SortedList" {
                format!("{owner}.values_view()")
            } else if index_view(kind) {
                forward(kind, owner, &element)?
            } else {
                owner.to_owned()
            };
            if !check.is_empty() {
                let signature = if index_view(kind) {
                    "[](auto item)"
                } else {
                    "[](const auto& item) -> const auto&"
                };
                actual = format!(
                    "std::views::transform({actual}, {signature} {{ {check}return item; }})"
                );
            }
            Ok(format!("::is_unique({actual})"))
        })
    }

    // The disambiguating second argument of unique_copy is evaluated before
    // its projection. Reuse the value rather than recording the reference twice.
    fn distinct_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        value: &Value,
        types: &[Type],
        guard: &BTreeSet<String>,
        error: &str,
    ) -> Result<(String, Type)> {
        if value.ty.name != "function" {
            return Err(Diagnostic::new(error).at(arg.site));
        }
        if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, value)?;
            self.apply_callback(scope, &closure, types, guard, Some(0))
        } else {
            self.named_callback(scope, arg, types)
        }
    }

    fn unique_by(
        &mut self,
        scope: &mut Scope,
        sequence: &Value,
        element: Type,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut guard = protected.clone();
        guard.extend(sequence.origins.iter().cloned());
        let value = self.expr(scope, arg, None, &guard)?;
        let (code, key) = self.distinct_callback(
            scope,
            arg,
            &value,
            std::slice::from_ref(&element),
            &guard,
            "変換には1引数の関数を指定してください",
        )?;
        key.owned(false).map_err(|e| e.at(arg.site))?;
        check_key_work(&self.records, &key)?;
        if !comparable(&self.records, &key) && !equality(&self.records, &key, true) {
            return Err(Diagnostic::new(
                "unique_by には順序づけられる値を使ってください",
            ));
        }
        element.owned(false)?;
        let result = Type::new("vec", vec![element]);
        let output = cpp(&result)?;
        borrow(scope, sequence, result, |scope, owner| {
            let owner = if sequence.ty.name == "SortedList" {
                format!("{owner}.snapshot()")
            } else {
                owner.to_owned()
            };
            let check = projection_guard(&self.records, scope, &key, "key")?;
            Ok(format!(
                "([&]() {{ {output} output; auto project = {code}; std::set<{}> seen; for (const auto& item : {owner}) {{ auto key = project(item); {check} if (!seen.insert(std::move(key)).second) continue; output.emplace_back(item); }} return output; }}())",
                cpp(&key)?
            ))
        })
    }

    fn sort_unique(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let sequence = self.expr(scope, &args[0], None, protected)?;
        let invalid = || Diagnostic::new("sort_unique は等価比較できる要素の配列に使ってください");
        let ("vec", [element]) = (sequence.ty.name.as_str(), sequence.ty.args.as_slice()) else {
            return Err(invalid());
        };
        check_key_work(&self.records, element)?;
        if !equality(&self.records, element, false)
            && (has_type(element, "descending_integral_key") || !comparable(&self.records, element))
        {
            return Err(invalid());
        }
        sequence.writable_in(scope, protected)?;
        let compare = if let Some(arg) = args.get(1) {
            let mut guard = protected.clone();
            guard.extend(sequence.origins.iter().cloned());
            let value = self.expr(scope, arg, None, &guard)?;
            let (code, result) = self.distinct_callback(
                scope,
                arg,
                &value,
                &[element.clone(), element.clone()],
                &guard,
                "sort_unique には2引数の比較関数を指定してください",
            )?;
            if result.name != "bool" {
                return Err(
                    Diagnostic::new("sort_unique の比較関数は bool を返してください").at(arg.site),
                );
            }
            Some(code)
        } else {
            if !comparable(&self.records, element) {
                return Err(
                    Diagnostic::new("sort_unique には要素の比較関数を指定してください")
                        .at(args[0].site),
                );
            }
            None
        };
        borrow(scope, &sequence, Type::named("bool"), |scope, owner| {
            if let Some(compare) = compare {
                let call = format!("::sort_unique({owner}, {compare})");
                return Ok(if has_type(element, "dynamic_modint") {
                    format!(
                        "([&]() {{ ::kuma_rt::validate_current_modints({owner}); return {call}; }}())"
                    )
                } else {
                    call
                });
            }
            if floating(&self.records, element) {
                let item = scope.fresh("sort_value");
                let check = projection_guard(&self.records, scope, element, &item)?;
                return Ok(format!(
                    "([&]() {{ for (const auto& {item} : {owner}) {{ {check} }} return ::sort_unique({owner}); }}())"
                ));
            }
            Ok(format!("::sort_unique({owner})"))
        })
    }

    fn list_unique(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        list: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if n.args.len() > 2 || !matches!(&n.kind,E::Call{types,..} if types.is_empty()) {
            return Err(Diagnostic::new("list の unique の引数を確認してください"));
        }
        list.writable_in(scope, protected)?;
        let element = &list.ty.args[0];
        let compare = if let Some(arg) = n.args.get(1) {
            let mut guard = protected.clone();
            guard.extend(list.origins.iter().cloned());
            let value = self.expr(scope, arg, None, &guard)?;
            let (code, result) = self.distinct_callback(
                scope,
                arg,
                &value,
                &[element.clone(), element.clone()],
                &guard,
                "unique には bool を返す述語を使ってください",
            )?;
            if result.name != "bool" {
                return Err(
                    Diagnostic::new("unique の述語の戻り値は bool にしてください").at(arg.site),
                );
            }
            code
        } else {
            check_key_work(&self.records, element)?;
            if !equality(&self.records, element, false) {
                return Err(Diagnostic::new(
                    "unique には等価比較できる値または述語を使ってください",
                ));
            }
            String::new()
        };
        borrow(scope, &list, Type::named("i64"), |_, owner| {
            let call = format!(
                "([&]() {{ const auto n = {owner}.unique({compare}); if (!std::in_range<long long>(n)) throw std::length_error(\"unique: count exceeds i64\"); return static_cast<long long>(n); }}())"
            );
            Ok(if has_type(element, "dynamic_modint") {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({owner}); return {call}; }}())"
                )
            } else {
                call
            })
        })
    }

    fn adjacent_unique(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let copy = name == "unique_copy";
        let args = &n.args;
        let bad_call = || {
            Diagnostic::new(format!(
                "{name} の列、比較述語、射影の引数を確認してください"
            ))
        };
        let Some(source_node) = args.first() else {
            return Err(bad_call());
        };
        let valid = args.len() <= if copy { 5 } else { 3 }
            && matches!(&n.kind,E::Call{types,..} if types.is_empty());
        let method = matches!(n.kind, E::Call { method: true, .. });
        // list.unique is selected before the ordinary sequence candidates.
        let mut second = None;
        let source = if method && !copy {
            let value = self.receiver_with_probes(
                scope,
                n,
                source_node,
                protected,
                if valid { 2 } else { 1 },
            )?;
            if value.ty.name == "list" {
                return self.list_unique(scope, n, value, protected);
            }
            if value.ty.name == "linear_system_result" {
                return Err(unsupported("linear_system_result.unique"));
            }
            if !valid {
                return Err(bad_call());
            }
            value
        } else {
            if !valid {
                return Err(bad_call());
            }
            let mut initial = empty_hint(source_node, hint.filter(|_| copy));
            if copy && initial.is_some() && args.len() >= 3 {
                let candidate = self.expr(scope, &args[1], None, protected)?;
                if candidate.ty.name != "function" {
                    initial = Some(Type::new(
                        "vec",
                        vec![destination_element(&candidate, &args[1])?],
                    ));
                }
                second = Some(candidate);
            }
            self.expr(scope, source_node, initial.as_ref(), protected)?
        };
        let kind = source.ty.name.as_str();
        let preserve_shape = kind == "matrix";
        let snapshot = copy && kind == "SortedList";
        if copy {
            if !dictionary::source_type(&source.ty) {
                return Err(
                    Diagnostic::new("unique_copy には対応する列を渡してください")
                        .at(source_node.site),
                );
            }
        } else {
            if !matches!(
                kind,
                "vec" | "array" | "list" | "deque" | "string" | "matrix"
            ) {
                return Err(
                    Diagnostic::new("unique は変更可能な列に使ってください").at(source_node.site)
                );
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(source_node.site))?;
        }
        let element = source
            .ty
            .loop_element()
            .map_err(|e| e.at(source_node.site))?;
        let mut guard = protected.clone();
        guard.extend(source.origins.iter().cloned());
        if second.is_none()
            && let Some(arg) = args.get(1)
        {
            second = Some(self.expr(scope, arg, None, &guard)?);
        }
        let writing =
            copy && args.len() >= 3 && second.as_ref().is_some_and(|v| v.ty.name != "function");
        let predicate_index = if writing { 3 } else { 1 };
        if args.len() > predicate_index + 2 {
            return Err(bad_call());
        }
        let adapted = copy
            && ((index_view(kind) && kind != "range")
                || matches!(
                    kind,
                    "dict" | "multimap" | "unordered_map" | "unordered_multimap"
                ));
        let mut values = vec![source];
        if writing {
            let target = second.take().ok_or_else(bad_call)?;
            target
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[1].site))?;
            let output = destination_element(&target, &args[1])?;
            infer::coerce(&element, &output, None, Context::Implicit)
                .map_err(|e| e.at(source_node.site))?;
            guard.extend(target.origins.iter().cloned());
            let start = self.expr(scope, &args[2], None, &guard)?;
            if !start.ty.is_integer() {
                return Err(
                    Diagnostic::new("unique_copy の書き込み位置は整数にしてください")
                        .at(args[2].site),
                );
            }
            values.push(target);
            values.push(Value::new(
                format!("static_cast<{}>({})", cpp(&start.ty)?, start.code),
                start.ty,
            ));
        }
        let mut callbacks = Vec::new();
        let key = if let Some(projection) = args.get(predicate_index + 1) {
            let value = self.expr(scope, projection, None, &guard)?;
            let (code, key) = self.distinct_callback(
                scope,
                projection,
                &value,
                std::slice::from_ref(&element),
                &guard,
                "射影には1引数の関数を指定してください",
            )?;
            key.owned(false).map_err(|e| e.at(projection.site))?;
            callbacks.push(code);
            key
        } else {
            element.clone()
        };
        if let Some(arg) = args.get(predicate_index) {
            let value = if writing {
                self.expr(scope, arg, None, &guard)?
            } else {
                second.ok_or_else(bad_call)?
            };
            let (code, result) = self.distinct_callback(
                scope,
                arg,
                &value,
                &[key.clone(), key],
                &guard,
                "比較には2引数の述語を指定してください",
            )?;
            if result.name != "bool" {
                return Err(Diagnostic::new("比較述語は bool を返してください").at(arg.site));
            }
            callbacks.insert(0, code);
        } else {
            check_key_work(&self.records, &key)?;
            if !equality(&self.records, &key, false) {
                return Err(Diagnostic::new(format!(
                    "{name} には等価比較できる要素か比較述語を指定してください"
                ))
                .at(source_node.site));
            }
        }
        let ty = cpp(&element)?;
        let result = if copy && !writing {
            Type::new("vec", vec![element])
        } else {
            Type::named("i64")
        };
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let actual = if snapshot {
                format!("{}.snapshot()", ns[0])
            } else if adapted {
                format!("::kuma_rt::forward_values<{ty}>({})", ns[0])
            } else {
                ns[0].clone()
            };
            callbacks.insert(0, actual);
            let params = callbacks.join(", ");
            if !copy {
                return format!("::kuma_rt::sequence_unique<{preserve_shape}>({params})");
            }
            let call = format!("::kuma_rt::sequence_unique_copy<{ty}>({params})");
            if writing {
                format!(
                    "::kuma_rt::sequence_copy_to<false>({call}, {}, {})",
                    ns[1], ns[2]
                )
            } else {
                call
            }
        })
    }
}
