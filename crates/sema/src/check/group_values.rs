//! Stable two-way partitioning and numeric reduction by projected key.
use super::{
    Checker, Result, dictionary,
    projections::{
        KeyOrder, accepts_key, check_key_work, has_dynamic, map_or_index_view, projection_guard,
    },
    records::Records,
};
use crate::{
    Diagnostic, Type, infer,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn nested_items(ty: &Type) -> Option<&[Type]> {
    match ty.name.as_str() {
        "array" => ty.args.get(..1),
        "pair" | "tuple" | "optional" | "vec" | "deque" | "list" | "set" | "dict" | "multiset"
        | "multimap" | "unordered_set" | "unordered_multiset" | "unordered_map"
        | "unordered_multimap" => Some(&ty.args),
        _ => None,
    }
}

// The projection API accepts records as whole values. Sequence adaptors
// support partitioning too, but do not expose any contained moduli.
pub(super) fn projectable(ty: &Type) -> bool {
    ty.is_numeric()
        || ty.is_modint()
        || ty.name.starts_with("record:")
        || matches!(ty.name.as_str(), "char" | "string" | "bool")
        || match ty.name.as_str() {
            "queue" | "stack" => ty.args.iter().all(projectable),
            _ => nested_items(ty).is_some_and(|items| items.iter().all(projectable)),
        }
}

// The reference traverses record fields and collection types left-to-right.
// Keep the first occurrence of each modulus without expanding a shared
// record more than once. Lock order determines the generated names.
pub(super) fn partition_moduli(records: &Records<'_>, element: &Type) -> Result<Vec<String>> {
    let mut pending = vec![element];
    let mut visited = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut moduli = Vec::new();
    while let Some(ty) = pending.pop() {
        if ty.name == "dynamic_modint" {
            let name = cpp(ty)?;
            if seen.insert(name.clone()) {
                moduli.push(name);
            }
        } else if let Some(record) = ty.name.strip_prefix("record:") {
            if visited.insert(record) {
                pending.extend(
                    records
                        .get(record)?
                        .fields
                        .iter()
                        .rev()
                        .map(|field| &field.ty),
                );
            }
        } else if let Some(items) = nested_items(ty) {
            pending.extend(items.iter().rev());
        }
    }
    Ok(moduli)
}

// Index views and maps produce proxies whose concrete C++ type can differ
// from the type promised to a callback. Materialize those items on demand.
fn adapt(ty: &Type, element: &Type) -> Result<Option<String>> {
    (map_or_index_view(ty) || matches!(ty.name.as_str(), "range" | "product_view"))
        .then(|| cpp(element))
        .transpose()
}

fn actual_source(owner: &str, adapted: Option<&str>) -> String {
    match adapted {
        Some(ty) => format!("::kuma_rt::forward_values<{ty}>({owner})"),
        None => owner.to_owned(),
    }
}

impl Checker<'_> {
    pub(super) fn group_values(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, invalid) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, .. } => (*name, true),
            _ => return Err(unsupported("grouping")),
        };
        let partition = name == "partition_vec";
        let args = &node.args;
        if invalid || args.len() != if partition { 2 } else { 3 } {
            return Err(Diagnostic::new(if partition {
                "partition_vec(列, 条件) または 列.partition_vec(条件) と書いてください"
            } else {
                "sum_by_key(a, key, value) と書いてください"
            }));
        }
        let hint = super::utility::empty_array(&args[0])
            .then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let kind = sequence.ty.name.as_str();
        if !dictionary::source_type(&sequence.ty) || !partition && kind == "window_row" {
            return Err(if partition {
                Diagnostic::new("partition_vec は走査できる列に使ってください")
            } else {
                Diagnostic::new("sum_by_key は対応する列に使ってください").at(args[0].site)
            });
        }
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        if partition {
            let element = sequence.ty.loop_element()?;
            if !projectable(&element) {
                return Err(Diagnostic::new(
                    "partition_vec の要素には対応する所有値を使ってください",
                ));
            }
            let arg = &args[1];
            let (code, result) = if self.is_local_arrow(scope, arg) {
                self.expression_callback(scope, arg, &element, &guarded, false)?
            } else {
                if self.expr(scope, arg, None, protected)?.ty.name != "function" {
                    return Err(Diagnostic::new(
                        "partition_vec の条件には1引数の関数を指定してください",
                    ));
                }
                self.search_callback(scope, arg, &element)?
            };
            infer::condition(&result)?;
            return partition_items(&self.records, scope, sequence, element, code);
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        element.owned(false)?;
        let (mut key_code, key) =
            self.group_projection(scope, &args[1], &element, &guarded, "キー")?;
        check_key_work(&self.records, &key)?;
        if !accepts_key(&self.records, &key, KeyOrder::Plain) {
            if !accepts_key(&self.records, &key, KeyOrder::Optional)
                && !accepts_key(&self.records, &key, KeyOrder::Collection)
            {
                return Err(Diagnostic::new(
                    "sum_by_key のキーは対応する順序付き所有値にしてください",
                )
                .at(args[1].site));
            }
            let check = projection_guard(&self.records, scope, &key, "projected")?;
            if !check.is_empty() {
                key_code = format!(
                    "[project = {key_code}](auto&& value) mutable {{ auto projected = project(std::forward<decltype(value)>(value)); {check}return projected; }}"
                );
            }
        }
        let (value_code, value) =
            self.group_projection(scope, &args[2], &element, &guarded, "値")?;
        if !value.is_numeric() {
            return Err(
                Diagnostic::new("sum_by_key の値は整数・f64・ld にしてください").at(args[2].site),
            );
        }
        let output = Type::new("dict", vec![key, value]);
        let source = scope.fresh("sum_by_key_source");
        let actual = if kind == "SortedList" {
            format!("{source}.snapshot()")
        } else {
            actual_source(&source, adapt(&sequence.ty, &element)?.as_deref())
        };
        let prefix = format!("([&]() {{ const auto& {source} = {}; ", sequence.code);
        let code = if has_dynamic(&element) {
            let key_name = scope.fresh("sum_by_key_callback");
            let value_name = scope.fresh("sum_by_key_callback");
            let item = scope.fresh("sum_by_key_item");
            let check = format!("::kuma_rt::validate_current_modints({item}); ");
            let checked = |name: &str| {
                format!(
                    "[&](const auto& {item}) {{ {check}auto result = {name}({item}); {check}return result; }}"
                )
            };
            format!(
                "{prefix}auto {key_name} = {key_code}; auto {value_name} = {value_code}; return ::sum_by_key({actual}, {}, {}); }}())",
                checked(&key_name),
                checked(&value_name)
            )
        } else {
            format!("{prefix}return ::sum_by_key({actual}, {key_code}, {value_code}); }}())")
        };
        Ok(Value::new(code, output))
    }

    fn group_projection(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        element: &Type,
        guarded: &BTreeSet<String>,
        role: &str,
    ) -> Result<(String, Type)> {
        if self.is_local_arrow(scope, arg) {
            return self.expression_callback(scope, arg, element, guarded, true);
        }
        if self.expr(scope, arg, None, guarded)?.ty.name != "function" {
            return Err(Diagnostic::new(format!(
                "sum_by_key の{role}には1引数の関数を指定してください"
            ))
            .at(arg.site));
        }
        self.search_callback(scope, arg, element)
    }
}

fn partition_items(
    records: &Records<'_>,
    scope: &mut Scope,
    sequence: Value,
    element: Type,
    code: String,
) -> Result<Value> {
    let sorted_list = sequence.ty.name == "SortedList";
    let adapted = adapt(&sequence.ty, &element)?;
    let moduli = partition_moduli(records, &element)?;
    let part = Type::new("vec", vec![element]);
    let output = Type::new("pair", vec![part.clone(), part]);
    dictionary::ordered_keys(scope, &[sequence], output, true, |scope, names| {
        let source = if sorted_list {
            format!("({}).values_view()", names[0])
        } else {
            actual_source(&names[0], adapted.as_deref())
        };
        if moduli.is_empty() {
            return format!("::partition_vec({source}, {code})");
        }
        let mut locks = String::new();
        for mint in moduli {
            let name = scope.fresh("partition_lock");
            write!(locks, "{mint}::ModulusLock {name}(\"partition_vec\"); ").unwrap();
        }
        format!(
            "([&]() {{ {locks}auto predicate = {code}; return ::partition_vec({source}, [&](const auto& item) {{ ::kuma_rt::validate_current_modints(item); return predicate(item); }}); }}())"
        )
    })
}
