//! Stable projection ordering and comparator-based sequence sorting.
//! The receiver stays protected while binding either callback. A sorted
//! copy owns its source before comparison; sort_by replaces it atomically.
use super::{
    Checker, Result, dictionary,
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;
use std::fmt::Write;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

fn has_modint(ty: &Type) -> bool {
    ty.is_modint() || ty.args.iter().any(has_modint)
}

impl Checker<'_> {
    pub(super) fn descending_key(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() != 1 || matches!(node.kind, E::KeywordCall { .. }) {
            return Err(Diagnostic::new("desc(値) と書いてください"));
        }
        let value = self.expr(scope, &node.args[0], None, protected)?;
        if !value.ty.is_integer() {
            return Err(Diagnostic::new("desc の引数は整数にしてください"));
        }
        let result = Type::new("descending_integral_key", vec![value.ty.clone()]);
        ordered(scope, &[value], result, |ns| {
            format!("::ac::desc({})", ns[0])
        })
    }

    pub(super) fn order_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        params: &[Type],
        protected: &BTreeSet<String>,
        observe: bool,
        invalid: Diagnostic,
    ) -> Result<(String, Type)> {
        if let [first, second] = params
            && first == second
            && matches!(
                arg.kind,
                E::StandardTemplate {
                    name: "less" | "greater",
                    ..
                } | E::Standard("less" | "greater")
            )
        {
            return Ok((
                super::standard::comparator(arg, first, false)?,
                Type::named("bool"),
            ));
        }
        if self.is_local_arrow(scope, arg) {
            self.arrow_callback(scope, arg, params, protected, observe)
        } else {
            if self.expr(scope, arg, None, protected)?.ty.name != "function" {
                return Err(invalid);
            }
            self.named_callback(scope, arg, params)
        }
    }

    pub(super) fn can_order(&self, key: &Type) -> bool {
        accepts_key(&self.records, key, KeyOrder::Optional)
            || accepts_key(&self.records, key, KeyOrder::Collection)
    }

    pub(super) fn sort_by_value(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid = || Diagnostic::new("sort_by_value(d[, compare]) と書いてください");
        let (source, comparator) = match (&node.kind, node.args.as_slice()) {
            (E::Call { types, .. }, [d, rest @ ..]) if types.is_empty() && rest.len() <= 1 => {
                (d, rest.first())
            }
            (E::KeywordCall { keywords, .. }, [d]) => match keywords.as_slice() {
                [("compare", c)] => (d, Some(c)),
                _ => return Err(invalid()),
            },
            _ => return Err(invalid()),
        };
        let data = self.expr(scope, source, None, protected)?;
        let map = data.ty.name.as_str();
        if !matches!(
            map,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        ) {
            return Err(Diagnostic::new("sort_by_value には辞書を渡してください").at(source.site));
        }
        let item = &data.ty.args[1];
        let compare = if let Some(cmp) = comparator {
            let mut guard = protected.clone();
            guard.extend(data.origins.iter().cloned());
            let (callback, ret) = self.order_callback(
                scope,
                cmp,
                &[item.clone(), item.clone()],
                &guard,
                false,
                Diagnostic::new("sort_by_value の比較関数は2引数の関数にしてください"),
            )?;
            if ret.name != "bool" {
                return Err(Diagnostic::new(
                    "sort_by_value の比較関数は bool を返してください",
                ));
            }
            callback
        } else {
            check_key_work(&self.records, item)?;
            if !self.can_order(item) {
                return Err(Diagnostic::new(
                    "sort_by_value の値には対応する順序付き所有値を使ってください",
                )
                .at(source.site));
            }
            "std::less<>{}".to_owned()
        };
        let result = Type::new("vec", vec![Type::new("pair", data.ty.args.clone())]);
        let routine = if map == "dict" {
            "::sort_by_value"
        } else {
            "::kuma_rt::stable_sort_by_mapped_value"
        };
        dictionary::ordered_keys(
            scope,
            std::slice::from_ref(&data),
            result,
            true,
            |scope, ns| {
                let source = &ns[0];
                let call = format!("{routine}({source}, {compare})");
                if comparator.is_some() || !super::distinct::floating(&self.records, item) {
                    return call;
                }
                let entry = scope.fresh("dictionary_item");
                let check =
                    dictionary::key_check(&self.records, scope, item, &format!("{entry}.second"));
                format!(
                    "([&]() {{ for (const auto& {entry} : {source}) {{ {check} }} return {call}; }}())"
                )
            },
        )
    }

    pub(super) fn sort_by_key(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let updating = name == "sort_by";
        if !matches!(&node.kind, E::Call { types, .. } if types.is_empty()) || node.args.len() != 2
        {
            return Err(Diagnostic::new(if updating {
                "列.sort_by(キー関数) と書いてください"
            } else {
                "sorted_by(列, キー関数) または 列.sorted_by(キー関数) と書いてください"
            }));
        }
        let source = &node.args[0];
        let hint =
            super::utility::empty_array(source).then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, source, hint.as_ref(), protected)?;
        if updating {
            if sequence.ty.name != "vec" {
                return Err(
                    Diagnostic::new("sort_by は変更できる配列に使ってください").at(source.site)
                );
            }
            sequence.writable_in(scope, protected)?;
        }
        if !dictionary::source_type(&sequence.ty) {
            return Err(Diagnostic::new("sorted_by は対応する列に使ってください"));
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(source.site))?;
        element.owned(false)?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let (mut code, key) = self.order_callback(
            scope,
            &node.args[1],
            std::slice::from_ref(&element),
            &guarded,
            false,
            Diagnostic::new(format!("{name} のキーには1引数の関数を指定してください")),
        )?;
        check_key_work(&self.records, &key)?;
        if !self.can_order(&key) {
            return Err(Diagnostic::new(format!(
                "{name} のキーは対応する順序付き所有値にしてください"
            )));
        }
        if !accepts_key(&self.records, &key, KeyOrder::Plain) {
            let check = projection_guard(&self.records, scope, &key, "projected")?;
            if !check.is_empty() {
                code = format!(
                    "[project = {code}](auto&& value) mutable {{ auto projected = project(std::forward<decltype(value)>(value)); {check}return projected; }}"
                );
            }
        }
        let owner = scope.fresh("sorted_by_source");
        let actual = match sequence.ty.name.as_str() {
            "SortedList" => format!("{owner}.snapshot()"),
            "range" | "enumerate_view" | "zip_view" | "product_view" | "dict" | "multimap"
            | "unordered_map" | "unordered_multimap" => {
                format!("::kuma_rt::forward_values<{}>({owner})", cpp(&element)?)
            }
            _ => owner.clone(),
        };
        let operation = if dynamic(&element) {
            let key = scope.fresh("sorted_by_key");
            let item = scope.fresh("sorted_by_item");
            let result = scope.fresh("sorted_by_result");
            format!(
                "([&]() {{ auto {key} = {code}; auto {result} = ::sorted_by({actual}, [&](const auto& {item}) {{ ::kuma_rt::validate_current_modints({item}); auto key = {key}({item}); ::kuma_rt::validate_current_modints({item}); return key; }}); ::kuma_rt::validate_current_modints({result}); return {result}; }}())"
            )
        } else {
            format!("::sorted_by({actual}, {code})")
        };
        let (action, result) = if updating {
            (format!("{owner} = {operation}"), Type::named("void"))
        } else {
            (
                format!("return {operation}"),
                Type::new("vec", vec![element]),
            )
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {action}; }}())",
                sequence.code
            ),
            result,
        ))
    }

    pub(super) fn sort_call(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let kwargs = match &node.kind {
            E::KeywordCall { keywords, .. } => keywords.as_slice(),
            _ => &[][..],
        };
        if !(1..=3).contains(&args.len())
            || kwargs
                .iter()
                .any(|(k, _)| !matches!(*k, "start" | "end" | "compare" | "projection"))
        {
            return Err(Diagnostic::new(format!(
                "{name} の列・添字範囲・関数の引数を確認してください"
            )));
        }
        let keyword = |key: &str| kwargs.iter().find_map(|(k, v)| (*k == key).then_some(v));
        if args.len() >= 2 && keyword("compare").is_some() {
            return Err(Diagnostic::new(
                "比較関数は位置引数かcompareのどちらかで1回指定してください",
            ));
        }
        if args.len() == 3 && keyword("projection").is_some() {
            return Err(Diagnostic::new(
                "射影は位置引数かprojectionのどちらかで1回指定してください",
            ));
        }
        let sequence = self.expr(scope, &args[0], None, protected)?;
        let kind = sequence.ty.name.as_str();
        let stable = name == "stable_sort";
        let inplace = stable || name == "sort";
        let linked = kind == "list";
        let materialize = !matches!(
            kind,
            "vec" | "array" | "list" | "deque" | "string" | "matrix"
        );
        if materialize && (inplace || !dictionary::source_type(&sequence.ty)) {
            return Err(Diagnostic::new("この操作には対応する列を指定してください"));
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        if inplace {
            sequence.writable_in(scope, protected)?;
        }
        let projection = args.get(2).or_else(|| keyword("projection"));
        let comparator = args.get(1).or_else(|| keyword("compare"));
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        // Syntax stores named arguments by name. Evaluate range bounds in
        // source order before lowering either callback.
        let mut indices: Vec<_> = kwargs
            .iter()
            .filter(|(k, _)| matches!(*k, "start" | "end"))
            .collect();
        indices.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
        let mut bounds = Vec::new();
        for (k, arg) in indices {
            let value = self.expr(scope, arg, None, &guarded)?;
            if !value.ty.is_integer() {
                return Err(Diagnostic::new("start/endは整数の添字にしてください"));
            }
            bounds.push((*k, value));
        }
        let mut extended = stable
            || matches!(kind, "deque" | "matrix")
            || materialize
            || projection.is_some()
            || kind == "array"
            || linked && !bounds.is_empty();
        let (project, key) = if let Some(arg) = projection {
            let (code, ty) = self.order_callback(
                scope,
                arg,
                std::slice::from_ref(&element),
                &guarded,
                true,
                Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site),
            )?;
            ty.owned(false).map_err(|e| e.at(arg.site))?;
            (Some(code), ty)
        } else {
            (None, element.clone())
        };
        let mut compare = if let Some(arg) = comparator {
            let (code, result) = self.order_callback(
                scope,
                arg,
                &[key.clone(), key.clone()],
                &guarded,
                linked || extended,
                Diagnostic::new("比較関数は2引数の関数にしてください"),
            )?;
            if result.name != "bool" {
                return Err(Diagnostic::new(
                    "比較関数はboolを返してください。a < bのように書きます",
                ));
            }
            Some(code)
        } else {
            None
        };
        if compare.is_none() {
            check_key_work(&self.records, &key)?;
            if !extended {
                if has_modint(&key) {
                    return Err(Diagnostic::new(
                        "modint を含む列の整列には比較関数か .val() を使う射影を指定してください",
                    ));
                }
                extended =
                    !accepts_key(&self.records, &key, KeyOrder::Plain) && self.can_order(&key);
            }
        }
        let owner = scope.fresh("sort_source");
        let result = if inplace {
            Type::named("void")
        } else if materialize {
            Type::new("vec", vec![element.clone()])
        } else {
            sequence.ty.clone()
        };
        let qualifier = if inplace {
            "auto&".to_owned()
        } else {
            cpp(&result)?
        };
        let initial = if kind == "SortedList" {
            format!("({}).snapshot()", sequence.code)
        } else if materialize {
            format!(
                "::kuma_rt::sequence_copy<{}>({})",
                cpp(&element)?,
                sequence.code
            )
        } else {
            sequence.code
        };
        let mut body = format!("{qualifier} {owner} = {initial}; ");
        let (start, end) = bound_names(scope, &mut body, &bounds)?;
        if extended {
            let mut validate = if dynamic(&element) {
                "::kuma_rt::validate_current_modints(item); ".to_owned()
            } else {
                String::new()
            };
            if compare.is_none() {
                if !self.can_order(&key) {
                    return Err(Diagnostic::new(
                        "順序のない値には比較関数または射影を指定してください",
                    ));
                }
                if project.is_none() {
                    validate.push_str(&projection_guard(&self.records, scope, &key, "item")?);
                } else {
                    let mut checks = projection_guard(&self.records, scope, &key, "a")?;
                    checks.push_str(&projection_guard(&self.records, scope, &key, "b")?);
                    if !checks.is_empty() {
                        compare = Some(format!(
                            "[](const auto& a, const auto& b) {{ {checks}return a < b; }}"
                        ));
                    }
                }
            }
            let check = if validate.is_empty() {
                "nullptr".to_owned()
            } else {
                format!("[](const auto& item) {{ {validate}}}")
            };
            let compare = compare.as_deref().unwrap_or("std::less<>{}");
            let project = project.as_deref().unwrap_or("std::identity{}");
            write!(body,"::kuma_rt::sequence_sort<{stable}>({owner}, {start}, {end}, {check}, {compare}, {project});").unwrap();
        } else if linked {
            if compare.is_none() {
                if !accepts_key(&self.records, &key, KeyOrder::Plain) {
                    return Err(Diagnostic::new(
                        "list.sort には要素の比較関数を指定してください",
                    ));
                }
                if !projection_guard(&self.records, scope, &key, "x")?.is_empty() {
                    write!(
                        body,
                        "for (const auto& x : {owner}) ::ac_detail::validate_ordered_finite(x); "
                    )
                    .unwrap();
                }
            }
            let call = format!("{owner}.sort({})", compare.as_deref().unwrap_or(""));
            if dynamic(&element) {
                write!(
                    body,
                    "([&]() {{ ::kuma_rt::validate_current_modints({owner}); return {call}; }}());"
                )
                .unwrap();
            } else {
                write!(body, "{call};").unwrap();
            }
        } else {
            if compare.is_none() && !accepts_key(&self.records, &key, KeyOrder::Plain) {
                return Err(unsupported("sort key"));
            }
            if compare.is_none() && matches!(element.name.as_str(), "f64" | "ld") {
                let first = scope.fresh("sort_first");
                let last = scope.fresh("sort_last");
                let item = scope.fresh("sort_item");
                write!(body,"auto [{first}, {last}] = kuma_rt::algorithm_bounds({owner}, {start}, {end}); for (auto {item} = {first}; {item} != {last}; ++{item}) ").unwrap();
                if element.name == "f64" {
                    write!(body,r#"if (std::isnan(*{item})) throw std::invalid_argument("sort: NaN in range"); "#).unwrap();
                } else {
                    write!(body, "::ac_detail::validate_ordered_finite(*{item}); ").unwrap();
                }
            }
            let (op, mut params) = if !bounds.is_empty() {
                ("sort_range", vec![owner.clone(), start, end])
            } else if kind == "string" {
                ("cpp_sort", vec![owner.clone()])
            } else {
                ("sort", vec![owner.clone()])
            };
            params.extend(compare);
            write!(body, "kuma_rt::{op}({});", params.join(", ")).unwrap();
        }
        if !inplace {
            write!(body, " return {owner};").unwrap();
        }
        Ok(Value::new(format!("([&]() {{ {body} }}())"), result))
    }
}

// Evaluate in argument order, then convert wide indices in the same order.
pub(super) fn bound_names(
    scope: &mut Scope,
    body: &mut String,
    bounds: &[(&str, Value)],
) -> Result<(String, String)> {
    let mut start = "0LL".to_owned();
    let mut end = "std::nullopt".to_owned();
    for (key, value) in bounds {
        let name = scope.fresh(key);
        write!(body, "{} {name} = {}; ", cpp(&value.ty)?, value.code).unwrap();
        if *key == "start" {
            start = name;
        } else {
            end = name;
        }
    }
    for (key, value) in bounds {
        if matches!(value.ty.name.as_str(), "i32" | "i64") {
            continue;
        }
        let name = if *key == "start" {
            &mut start
        } else {
            &mut end
        };
        let checked = scope.fresh("checked_bound");
        write!(
            body,
            "long long {checked} = ::kuma_rt::checked_algorithm_index({name}); "
        )
        .unwrap();
        *name = checked;
    }
    Ok((start, end))
}
