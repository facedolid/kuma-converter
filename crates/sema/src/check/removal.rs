//! Matching updates on borrowed sequences. A list's member remove physically
//! erases nodes, whereas the free algorithm returns a logical end position.
use super::{
    Checker, Result, dictionary::source_type, projections::check_key_work, records::Records,
    search::comparable, utility::empty_array,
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
        "remove"
            | "remove_if"
            | "remove_copy"
            | "remove_copy_if"
            | "erase_if"
            | "replace"
            | "replace_if"
            | "replace_copy"
            | "replace_copy_if"
    )
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn mutable_sequence(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "vec" | "array" | "deque" | "list" | "string" | "matrix"
    )
}

fn associative(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "set"
            | "dict"
            | "multiset"
            | "multimap"
            | "unordered_set"
            | "unordered_multiset"
            | "unordered_map"
            | "unordered_multimap"
    )
}

// Equality only needs the directly stored types. erase_if also checks any
// dynamic modints reached through fields of records in a collection.
fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

fn deep_dynamic<'a>(ty: &'a Type, records: &'a Records<'_>) -> Result<bool> {
    if dynamic(ty) {
        return Ok(true);
    }
    let mut pending = vec![ty];
    let mut seen = BTreeSet::new();
    while let Some(t) = pending.pop() {
        if t.name == "dynamic_modint" {
            return Ok(true);
        }
        if let Some(name) = t.name.strip_prefix("record:") {
            if seen.insert(name) {
                pending.extend(records.get(name)?.fields.iter().map(|f| &f.ty));
            }
        } else if associative(t)
            || matches!(
                t.name.as_str(),
                "pair" | "tuple" | "optional" | "vec" | "array" | "deque" | "list"
            )
        {
            pending.extend(&t.args);
        }
    }
    Ok(false)
}

fn snapshot(value: Value, target: &Type) -> Result<Value> {
    let converted = value.convert(target, Context::Implicit)?;
    Ok(Value::new(
        format!("static_cast<{}>({})", cpp(target)?, converted.code),
        target.clone(),
    ))
}

fn destination_element(name: &str, value: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !mutable_sequence(&value.ty) {
        return Err(Diagnostic::new(format!(
            "{name} の書き込み先には変更可能な列を指定してください"
        ))
        .at(arg.site));
    }
    value.ty.loop_element().map_err(|e| e.at(arg.site))
}

impl Checker<'_> {
    fn match_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        item: &Type,
        guarded: &BTreeSet<String>,
        invalid: Diagnostic,
    ) -> Result<(String, Type)> {
        if self.is_local_arrow(scope, arg) {
            self.expression_callback(scope, arg, item, guarded, true)
        } else {
            if self.expr(scope, arg, None, guarded)?.ty.name != "function" {
                return Err(invalid.at(arg.site));
            }
            self.search_callback(scope, arg, item)
        }
    }

    fn erase_matching(
        &mut self,
        scope: &mut Scope,
        name: &str,
        source: Value,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let item = source.ty.loop_element()?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let erase = name == "erase_if";
        let mut values = vec![source];
        let callback = if name == "remove" {
            check_key_work(&self.records, &item)?;
            if !comparable(&self.records, &item, false) {
                return Err(Diagnostic::new(
                    "remove には等価比較できる値または述語を使ってください",
                ));
            }
            let old = self.expr(scope, arg, Some(&item), &guarded)?;
            values.push(snapshot(old, &item).map_err(|e| e.at(arg.site))?);
            None
        } else {
            let invalid = if erase {
                "erase_if の述語には1引数の関数を指定してください"
            } else {
                "remove_if には bool を返す述語を使ってください"
            };
            let (code, result) =
                self.match_callback(scope, arg, &item, &guarded, Diagnostic::new(invalid))?;
            if result.name != "bool" {
                return Err(Diagnostic::new(if erase {
                    "erase_if の述語は bool を返してください"
                } else {
                    "remove_if の述語の戻り値は bool にしてください"
                })
                .at(arg.site));
            }
            Some(code)
        };
        let entry = cpp(&item)?;
        let check_source = if erase {
            deep_dynamic(&values[0].ty, &self.records)?
        } else {
            dynamic(&values[0].ty)
        };
        ordered_with_borrow(scope, &values, Type::named("i64"), true, |ns| {
            let target = &ns[0];
            let operand = callback.as_ref().unwrap_or_else(|| &ns[1]);
            let call = if erase {
                format!("::kuma_rt::checked_erase_if<{entry}>({target}, {operand})")
            } else {
                format!(
                    "([&]() {{ const auto n = {target}.{name}({operand}); if (!std::in_range<long long>(n)) throw std::length_error(\"{name}: count exceeds i64\"); return static_cast<long long>(n); }}())"
                )
            };
            let mut checks = String::new();
            for (i, value) in values.iter().enumerate() {
                if (i == 0 && check_source) || (i > 0 && dynamic(&value.ty)) {
                    checks.push_str(&format!("::kuma_rt::validate_current_modints({}); ", ns[i]));
                }
            }
            if checks.is_empty() {
                call
            } else {
                format!("([&]() {{ {checks}return {call}; }}())")
            }
        })
    }

    pub(super) fn removal(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (method, typed, kwargs) = match &n.kind {
            E::Call { method, types, .. } => (*method, !types.is_empty(), false),
            E::KeywordCall { method, .. } => (*method, false, true),
            _ => return Err(unsupported(name)),
        };
        let args = &n.args;
        let mut receiver = None;
        if method && matches!(name, "remove" | "remove_if") {
            let owner = args.first().ok_or_else(|| unsupported(name))?;
            // Both names try list first. remove also tries SortedList.
            // Invalid calls stop before the generic sequence overload.
            let generic = !typed && !kwargs && matches!(args.len(), 2 | 3);
            let extra = u64::from(name == "remove") + u64::from(generic);
            let value = self.receiver_with_probes(scope, n, owner, protected, extra)?;
            if value.ty.name == "list" {
                if args.len() != 2 || typed || kwargs {
                    return Err(Diagnostic::new(format!(
                        "list の {name} の引数を確認してください"
                    )));
                }
                value.writable_in(scope, protected)?;
                return self.erase_matching(scope, name, value, &args[1], protected);
            }
            if name == "remove" && value.ty.name == "SortedList" {
                return Err(unsupported("SortedList.remove"));
            }
            receiver = Some(value);
        }
        if kwargs {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if name == "erase_if" {
            if args.len() != 2 || typed {
                return Err(Diagnostic::new("erase_if(コンテナ, 述語) と書いてください"));
            }
            let source = self.expr(scope, &args[0], None, protected)?;
            if !associative(&source.ty)
                && !matches!(source.ty.name.as_str(), "vec" | "deque" | "list" | "string")
            {
                return Err(Diagnostic::new(
                    "erase_if には要素を削除できるコンテナを指定してください",
                )
                .at(args[0].site));
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
            return self.erase_matching(scope, name, source, &args[1], protected);
        }

        let removing = name.starts_with("remove");
        let copy = name.contains("_copy");
        let conditional = name.ends_with("_if");
        let required = if removing { 2 } else { 3 };
        let writing = copy && (required + 2..=required + 3).contains(&args.len());
        // A string with a numeric position is a distinct replacement overload.
        if method
            && name == "replace"
            && (4..=6).contains(&args.len())
            && !typed
            && !matches!(args[0].kind, E::Array)
        {
            let value = self.expr(scope, &args[0], None, protected)?;
            if value.ty.name == "string" {
                let projection = &args[3];
                let named = matches!(projection.kind, E::Name(label)
                    if scope.find(label).is_some_and(|s| s.ty.name == "function"));
                if args.len() > 4 || !(named || self.is_local_arrow(scope, projection)) {
                    return self.string_position_edit(scope, name, value, &args[1..], protected);
                }
            }
            receiver = Some(value);
        }
        if typed || !writing && !(required..=required + 1).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "{name} の列、値または述語、射影の引数を確認してください"
            )));
        }
        let offset = if writing { 2 } else { 0 };
        let matcher = &args[1 + offset];
        let replacement_arg = (!removing).then(|| &args[2 + offset]);
        let mut destination = None;
        let mut replacement = None;
        let expected = if empty_array(&args[0]) {
            let mut item = Type::named("i64");
            if copy {
                if writing {
                    let dest = self.expr(scope, &args[1], None, protected)?;
                    item = destination_element(name, &dest, &args[1])?;
                    destination = Some(dest);
                } else if let Some(ty) = hint
                    .filter(|x| x.name == "vec")
                    .and_then(|x| x.args.first())
                {
                    item = ty.clone();
                } else if let Some(arg) = replacement_arg {
                    let value = self.expr(scope, arg, None, protected)?;
                    item = value.ty.clone();
                    replacement = Some(value);
                } else if !conditional && args.len() == required {
                    item = self.expr(scope, matcher, None, protected)?.ty;
                }
            }
            Some(Type::new("vec", vec![item]))
        } else {
            None
        };
        let source = match receiver {
            Some(v) => v,
            None => self.expr(scope, &args[0], expected.as_ref(), protected)?,
        };
        if copy {
            if !source_type(&source.ty) {
                return Err(
                    Diagnostic::new(format!("{name} には対応する列を渡してください"))
                        .at(args[0].site),
                );
            }
        } else {
            if !mutable_sequence(&source.ty) {
                return Err(
                    Diagnostic::new(format!("{name} は変更可能な列に使ってください"))
                        .at(args[0].site),
                );
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
        }
        let item = source.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let mut values = vec![source];
        if writing {
            let dest = match destination {
                Some(v) => v,
                None => self.expr(scope, &args[1], None, &guarded)?,
            };
            dest.writable_in(scope, protected)
                .map_err(|e| e.at(args[1].site))?;
            let output = destination_element(name, &dest, &args[1])?;
            infer::coerce(&item, &output, None, Context::Implicit)
                .map_err(|e| e.at(args[0].site))?;
            guarded.extend(dest.origins.iter().cloned());
            let position = self.expr(scope, &args[2], None, &guarded)?;
            if !position.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の書き込み位置は整数にしてください"))
                        .at(args[2].site),
                );
            }
            let pos_type = position.ty.clone();
            values.extend([dest, snapshot(position, &pos_type)?]);
        }

        let (projection, key) = if let Some(arg) = args.get(required + offset) {
            let (code, ty) = self.match_callback(
                scope,
                arg,
                &item,
                &guarded,
                Diagnostic::new("射影には1引数の関数を指定してください"),
            )?;
            ty.owned(false).map_err(|e| e.at(arg.site))?;
            (Some(code), ty)
        } else {
            (None, item.clone())
        };
        let predicate = if conditional {
            let (code, returned) = self.match_callback(
                scope,
                matcher,
                &key,
                &guarded,
                Diagnostic::new("述語には1引数の関数を指定してください"),
            )?;
            if returned.name != "bool" {
                return Err(Diagnostic::new("述語は bool を返してください").at(matcher.site));
            }
            Some(code)
        } else {
            check_key_work(&self.records, &key)?;
            if !comparable(&self.records, &key, false) {
                return Err(Diagnostic::new(format!(
                    "{name} の検索値には等価比較できる型を使ってください"
                ))
                .at(matcher.site));
            }
            let old = self.expr(scope, matcher, Some(&key), &guarded)?;
            values.push(snapshot(old, &key).map_err(|e| e.at(matcher.site))?);
            None
        };
        if let Some(arg) = replacement_arg {
            let value = match replacement {
                Some(value) => value,
                None => self.expr(scope, arg, Some(&item), &guarded)?,
            };
            values.push(snapshot(value, &item).map_err(|e| e.at(arg.site))?);
        }
        let entry = cpp(&item)?;
        let result = if writing || !copy && removing {
            Type::named("i64")
        } else if copy {
            Type::new("vec", vec![item])
        } else {
            Type::named("void")
        };
        let kind = values[0].ty.name.as_str();
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let source = &ns[0];
            let callback = predicate.unwrap_or_else(|| {
                format!(
                    "[&old = {}](const auto& item) {{ return item == old; }}",
                    ns[1 + offset]
                )
            });
            let actual = if copy && kind == "SortedList" {
                format!("{source}.snapshot()")
            } else if copy
                && matches!(
                    kind,
                    "enumerate_view"
                        | "zip_view"
                        | "product_view"
                        | "dict"
                        | "multimap"
                        | "unordered_map"
                        | "unordered_multimap"
                )
            {
                format!("::kuma_rt::forward_values<{entry}>({source})")
            } else {
                source.clone()
            };
            let rest = projection.map(|p| format!(", {p}")).unwrap_or_default();
            let replacement = &ns[ns.len() - 1];
            let call = if removing {
                if !copy {
                    return format!(
                        "::kuma_rt::sequence_remove<{}>({actual}, {callback}{rest})",
                        kind == "matrix"
                    );
                }
                format!("::kuma_rt::sequence_remove_copy<{entry}>({actual}, {callback}{rest})")
            } else {
                let routine = if copy {
                    format!("::kuma_rt::sequence_replace_copy<{entry}>")
                } else {
                    "::replace_if".to_owned()
                };
                format!("{routine}({actual}, {callback}, {replacement}{rest})")
            };
            if writing {
                let (dest, start) = (&ns[1], &ns[2]);
                let write = format!("::kuma_rt::sequence_copy_to<false>({call}, {dest}, {start})");
                if removing {
                    return write;
                }
                return format!(
                    "([&]() {{ ::kuma_rt::validate_sized_copy_capacity({dest}, {start}, {source}); return {write}; }}())"
                );
            }
            if !copy && kind == "matrix" {
                return format!(
                    "([&]() {{ if ({replacement}.size() != static_cast<std::size_t>({source}.column_count())) throw std::invalid_argument(\"replace: row width must match matrix columns\"); {call}; }}())"
                );
            }
            call
        })
    }
}
