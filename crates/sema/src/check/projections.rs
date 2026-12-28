//! Unary projection callbacks. Method sum_by visits immediate items, while
//! the free function visits the leaves of recursively nested containers.
use super::{Checker, Result, dictionary, records::Records};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

pub(super) fn has_dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(has_dynamic)
}

pub(super) fn map_or_index_view(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "dict"
            | "multimap"
            | "unordered_map"
            | "unordered_multimap"
            | "enumerate_view"
            | "zip_view"
    )
}

pub(super) fn leaf_type(source: &Type) -> Result<(Type, bool)> {
    let mut item = source.clone();
    while matches!(
        item.name.as_str(),
        "vec"
            | "array"
            | "deque"
            | "list"
            | "set"
            | "multiset"
            | "unordered_set"
            | "unordered_multiset"
            | "matrix"
            | "windows_view"
            | "window_row"
    ) {
        item = item.loop_element()?;
    }
    let adapted = map_or_index_view(&item);
    if adapted || matches!(item.name.as_str(), "range" | "product_view") {
        item = item.iter_element()?;
    }
    Ok((item, adapted))
}

impl Checker<'_> {
    pub(super) fn projected_sum_or_group(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, type_args, keywords) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } => (*name, *method, &[][..], true),
            _ => return Err(unsupported("projection")),
        };
        let args = &node.args;
        let product = matches!(name, "product_all" | "product_by");
        let cast = name == "sum_as";
        let sum = product || cast || name == "sum_by";
        let recursive = sum && !method;
        let arity_ok = if matches!(name, "product_all" | "sum_as") {
            args.len() == 1
        } else {
            args.len() == 2 || recursive && args.len() == 1
        };
        if recursive && keywords {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if type_args.len() != usize::from(cast) || keywords || !arity_ok {
            return Err(Diagnostic::new(if recursive {
                format!("{name} の集約元と引数を確認してください")
            } else if sum {
                "配列・文字列・辞書のいずれかに .sum_by(関数) と書いてください".to_owned()
            } else {
                format!("{name}(配列または文字列, 関数) または 対象.{name}(関数) と書いてください")
            }));
        }
        let explicit = if cast {
            Some(crate::annotation::parse_type_with_records(
                type_args[0],
                self.records.names(),
            )?)
        } else {
            None
        };
        let source = &args[0];
        let hint = (matches!(source.kind, E::Array) && source.args.is_empty()).then(|| {
            Type::new(
                "vec",
                vec![explicit.clone().unwrap_or_else(|| Type::named("i64"))],
            )
        });
        let sequence = self.expr(scope, source, hint.as_ref(), protected)?;
        let ty = &sequence.ty;
        let (element, adapted) = if recursive {
            if ty.name != "range" {
                ty.owned(false).map_err(|e| e.at(source.site))?;
            }
            leaf_type(ty).map_err(|e| e.at(source.site))?
        } else if sum {
            if !matches!(ty.name.as_str(), "vec" | "string" | "dict") {
                return Err(Diagnostic::new(
                    "純Kumaの sum_by は配列・文字列・辞書のいずれかに使ってください",
                ));
            }
            (ty.iter_element()?, false)
        } else {
            if !dictionary::source_type(ty) || ty.name == "window_row" {
                return Err(Diagnostic::new(format!(
                    "{name} は対応する列に使ってください"
                )));
            }
            let element = ty.loop_element().map_err(|e| e.at(source.site))?;
            element.owned(false)?;
            (element, false)
        };

        let (mut projection, result) = if let Some(target) = explicit {
            if element != target {
                if target.name == "string" {
                    return Err(
                        Diagnostic::new("sum_as<string> の葉には文字列を使ってください")
                            .at(source.site),
                    );
                }
                if !(if target.is_modint() {
                    element.is_integer()
                } else {
                    element.is_numeric()
                }) {
                    return Err(Diagnostic::new(
                        "sum_as の葉は指定の型へ変換できる数値にしてください",
                    )
                    .at(source.site));
                }
            }
            (
                format!(
                    "[](const auto& leaf) {{ return ::ac_detail::nested_sum::kuma_sum_cast<{}>(leaf); }}",
                    cpp(&target)?
                ),
                target,
            )
        } else if let Some(arg) = args.get(1) {
            let mut guarded = protected.clone();
            guarded.extend(sequence.origins.iter().cloned());
            if self.is_local_arrow(scope, arg) {
                self.expression_callback(scope, arg, &element, &guarded, sum)?
            } else {
                let guard = if sum && method { protected } else { &guarded };
                if self.expr(scope, arg, None, guard)?.ty.name != "function" {
                    return Err(if recursive {
                        Diagnostic::new("射影には葉を1つ受け取る関数を指定してください")
                            .at(arg.site)
                    } else if sum {
                        Diagnostic::new("sum_by には1引数の関数を指定してください")
                    } else {
                        Diagnostic::new(format!("{name} のキーには1引数の関数を指定してください"))
                    });
                }
                self.search_callback(scope, arg, &element)?
            }
        } else {
            ("std::identity{}".into(), element.clone())
        };

        if recursive {
            if adapted && args.len() == 2 {
                projection = format!(
                    "[project = {projection}](const auto& entry) {{ return std::invoke(project, {}(entry)); }}",
                    cpp(&element)?
                );
            }
            if result.is_modint() {
                scope.effects.acl_modints.insert(result.name.clone());
            } else if !result.is_numeric() && (product || result.name != "string") {
                let types = if product {
                    "数値またはmodint"
                } else {
                    "数値・modint・文字列"
                };
                return Err(Diagnostic::new(format!(
                    "{name} には{types}の葉や射影結果を使ってください"
                )));
            }
            let target = cpp(&result)?;
            let dynamic = has_dynamic(ty);
            return ordered_with_borrow(scope, &[sequence], result, true, |names| {
                let source = &names[0];
                let reduce = format!(
                    "::ac_detail::nested_sum::kuma_reduce<{product}, {target}>({source}, {projection}, \"{name}\")"
                );
                if dynamic {
                    format!(
                        "([&]() {{ ::kuma_rt::validate_current_modints({source}); return {reduce}; }}())"
                    )
                } else {
                    reduce
                }
            });
        }
        if sum {
            return sum_items(scope, &sequence, projection, result);
        }
        group_items(
            &self.records,
            scope,
            name,
            &sequence,
            element,
            projection,
            result,
        )
    }
}

fn sum_items(scope: &mut Scope, sequence: &Value, code: String, result: Type) -> Result<Value> {
    if !result.is_numeric() {
        return Err(Diagnostic::new("sum_by の変換結果は数値にしてください"));
    }
    let source = scope.fresh("sum_by_source");
    let prefix = format!("([&]() {{ const auto& {source} = {}; ", sequence.code);
    let target = cpp(&result)?;
    let body = if sequence.ty.name == "dict" {
        format!(
            "{prefix}return ::ac_detail::nested_sum::kuma_reduce<false, {target}>({source}, {code}, \"sum_by\"); }}())"
        )
    } else {
        let project = scope.fresh("sum_by_project");
        let total = scope.fresh("sum_by_total");
        let item = scope.fresh("sum_by_item");
        format!(
            "{prefix}const auto& {project} = {code}; {target} {total}{{}}; for (const auto& {item} : {source}) ::ac_detail::nested_sum::kuma_accumulate<false>({total}, {project}({item}), \"sum_by\"); return {total}; }}())"
        )
    };
    Ok(Value::new(body, result))
}

// A record compares like the product of its fields. Plain keys are already
// checked in the library. Only optional or collection projections may need
// the additional finite-value wrapper.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum KeyOrder {
    Plain,
    Optional,
    Collection,
}

// A record can refer to the same earlier record through many fields.
// Check the expanded shape before recursively validating or spelling paths.
// Over-limit keys stay unsupported; never drop a required finite check.
pub(super) fn check_key_work(records: &Records<'_>, key: &Type) -> Result<()> {
    let mut pending = vec![(key, 0usize, 0usize)];
    let mut visits = 65_536usize;
    let mut bytes = 16 * 1024 * 1024usize;
    let limit = || unsupported("ordered key expansion limit");
    while let Some((ty, depth, path)) = pending.pop() {
        if depth > 128 {
            return Err(limit());
        }
        bytes = bytes.checked_sub(path).ok_or_else(limit)?;
        if let Some(name) = ty.name.strip_prefix("record:") {
            let fields = &records.get(name)?.fields;
            visits = visits.checked_sub(fields.len()).ok_or_else(limit)?;
            pending.extend(
                fields
                    .iter()
                    .map(|f| (&f.ty, depth + 1, path + f.cpp.len() + 3)),
            );
        } else {
            visits = visits.checked_sub(ty.args.len()).ok_or_else(limit)?;
            pending.extend(ty.args.iter().map(|t| (t, depth + 1, path + 24)));
        }
    }
    Ok(())
}

pub(super) fn accepts_key(records: &Records<'_>, ty: &Type, order: KeyOrder) -> bool {
    let child = |t: &Type| accepts_key(records, t, order);
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().all(|f| child(&f.ty)));
    }
    match ty.name.as_str() {
        "tuple" | "pair" => ty.args.iter().all(child),
        "optional" => order != KeyOrder::Plain && ty.args.first().is_some_and(child),
        "dict" | "multimap" => order == KeyOrder::Collection && ty.args.iter().all(child),
        "vec" | "array" | "deque" | "list" | "set" | "multiset" => {
            order == KeyOrder::Collection && ty.args.first().is_some_and(child)
        }
        "Point" | "descending_integral_key" => {
            order != KeyOrder::Collection && dictionary::key_supported(ty)
        }
        _ => dictionary::key_supported(ty),
    }
}

pub(super) fn projection_guard(
    records: &Records<'_>,
    scope: &mut Scope,
    ty: &Type,
    value: &str,
) -> Result<String> {
    fn has_record(ty: &Type) -> bool {
        ty.name.starts_with("record:") || ty.args.iter().any(has_record)
    }
    if !has_record(ty) {
        return Ok(dictionary::nested_check(scope, ty, value));
    }
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)?
            .fields
            .iter()
            .map(|f| projection_guard(records, scope, &f.ty, &format!("({value}).{}", f.cpp)))
            .collect();
    }
    match ty.name.as_str() {
        "tuple" | "pair" => ty
            .args
            .iter()
            .enumerate()
            .map(|(i, t)| projection_guard(records, scope, t, &format!("std::get<{i}>({value})")))
            .collect(),
        "optional" => {
            let body = projection_guard(records, scope, &ty.args[0], &format!("(*({value}))"))?;
            Ok(if body.is_empty() {
                body
            } else {
                format!("if (({value}).has_value()) {{ {body} }} ")
            })
        }
        _ => {
            let name = scope.fresh("key_element");
            let body = projection_guard(records, scope, &ty.loop_element()?, &name)?;
            Ok(if body.is_empty() {
                body
            } else {
                format!("for (const auto& {name} : {value}) {{ {body} }} ")
            })
        }
    }
}

fn group_items(
    records: &Records<'_>,
    scope: &mut Scope,
    name: &str,
    sequence: &Value,
    element: Type,
    mut code: String,
    key: Type,
) -> Result<Value> {
    check_key_work(records, &key)?;
    let plain = accepts_key(records, &key, KeyOrder::Plain);
    if !plain
        && !accepts_key(records, &key, KeyOrder::Optional)
        && !accepts_key(records, &key, KeyOrder::Collection)
    {
        return Err(Diagnostic::new(format!(
            "{name} のキーは対応する順序付き所有値にしてください"
        )));
    }
    if !plain {
        let check = projection_guard(records, scope, &key, "projected")?;
        if !check.is_empty() {
            code = format!(
                "[project = {code}](auto&& value) mutable {{ auto projected = project(std::forward<decltype(value)>(value)); {check}return projected; }}"
            );
        }
    }
    let source = scope.fresh(&format!("{name}_source"));
    let actual = if sequence.ty.name == "SortedList" {
        format!("{source}.snapshot()")
    } else if map_or_index_view(&sequence.ty)
        || matches!(sequence.ty.name.as_str(), "range" | "product_view")
    {
        format!("::kuma_rt::forward_values<{}>({source})", cpp(&element)?)
    } else {
        source.clone()
    };
    let prefix = format!("([&]() {{ auto&& {source} = {}; ", sequence.code);
    let body = if has_dynamic(&element) {
        let project = scope.fresh(&format!("{name}_key"));
        let item = scope.fresh(&format!("{name}_item"));
        let check = format!("::kuma_rt::validate_current_modints({item}); ");
        let call = format!(
            "::{name}({actual}, [&](const auto& {item}) {{ {check}auto key = {project}({item}); {check}return key; }})"
        );
        let prefix = format!("{prefix}auto {project} = {code}; ");
        if name == "count_by" {
            format!("{prefix}return {call}; }}())")
        } else {
            let result = scope.fresh("group_by_result");
            format!(
                "{prefix}auto {result} = {call}; ::kuma_rt::validate_current_modints({result}); return {result}; }}())"
            )
        }
    } else {
        format!("{prefix}return ::{name}({actual}, {code}); }}())")
    };
    let value = if name == "count_by" {
        Type::named("i64")
    } else {
        Type::new("vec", vec![element])
    };
    Ok(Value::new(body, Type::new("dict", vec![key, value])))
}
