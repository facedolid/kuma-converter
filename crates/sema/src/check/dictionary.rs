//! Ordered maps, their projections and sequence histograms in pure v2.
use super::{Checker, Result, records::Records};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    sequence::IndexRead,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

pub(super) fn source_type(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "vec"
            | "array"
            | "list"
            | "matrix"
            | "deque"
            | "SortedList"
            | "set"
            | "dict"
            | "string"
            | "window_row"
            | "multiset"
            | "multimap"
            | "unordered_set"
            | "unordered_multiset"
            | "unordered_map"
            | "unordered_multimap"
            | "range"
            | "enumerate_view"
            | "zip_view"
            | "product_view"
    )
}

pub(super) fn noninteger_point(ty: &Type) -> bool {
    if ty.name == "Point" {
        return !ty.args.first().is_some_and(Type::is_integer);
    }
    ty.args.iter().any(noninteger_point)
}

// Without record declarations there is no implicit expansion through fields.
// Preserve the dictionary's existing fast path for explicit nested vector keys.
pub(super) fn check_key_work(records: &Records<'_>, key: &Type) -> Result<()> {
    if records.info.is_empty() {
        return Ok(());
    }
    super::projections::check_key_work(records, key)
}

// Keep the plain-type predicate available to the independent ordered-set
// checker. Walk declarations only for the additional fields it cannot see.
pub(super) fn invalid_key_point(records: &Records<'_>, ty: &Type) -> bool {
    noninteger_point(ty) || invalid_record_point(records, ty)
}

fn invalid_record_point(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records.get(name).is_ok_and(|record| {
            record.fields.iter().any(|field| {
                noninteger_point(&field.ty) || invalid_record_point(records, &field.ty)
            })
        });
    }
    ty.args
        .iter()
        .any(|child| invalid_record_point(records, child))
}

pub(super) fn key_supported(ty: &Type) -> bool {
    supports_key(None, ty)
}

pub(super) fn accepts_key(
    records: Option<&Records<'_>>,
    ty: &Type,
    collections: bool,
    optional: bool,
) -> bool {
    let child = |t: &Type| accepts_key(records, t, collections, optional);
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .and_then(|r| r.get(name).ok())
            .is_some_and(|record| record.fields.iter().all(|field| child(&field.ty)));
    }
    match ty.name.as_str() {
        "char" | "string" | "bool" => true,
        "Point" | "descending_integral_key" => {
            !collections && ty.args.first().is_some_and(Type::is_integer)
        }
        "optional" if optional => ty.args.iter().all(child),
        "pair" | "tuple" => ty.args.iter().all(child),
        "dict" | "multimap" => collections && ty.args.iter().all(child),
        "vec" | "array" | "deque" | "list" | "set" | "multiset" => {
            collections && ty.args.first().is_some_and(child)
        }
        _ => ty.is_numeric(),
    }
}

// A coordinate key can contain ordered collections, but an integral Point
// is accepted only as a plain value or as a field of an ordinary product.
// Records only refer to earlier declarations, so the field graph is acyclic.
pub(super) fn supports_key(records: Option<&Records<'_>>, ty: &Type) -> bool {
    accepts_key(records, ty, false, true) || accepts_key(records, ty, true, true)
}

pub(super) fn key_check(records: &Records<'_>, scope: &mut Scope, ty: &Type, key: &str) -> String {
    if supports_key(Some(records), ty) {
        finite_checks(Some(records), scope, ty, key)
    } else {
        String::new()
    }
}

pub(super) fn nested_check(scope: &mut Scope, ty: &Type, key: &str) -> String {
    finite_checks(None, scope, ty, key)
}

fn finite_checks(records: Option<&Records<'_>>, scope: &mut Scope, ty: &Type, key: &str) -> String {
    nested_check_with(
        records,
        scope,
        ty,
        key,
        "::ac_detail::validate_ordered_finite",
    )
}

pub(super) fn nested_check_with(
    records: Option<&Records<'_>>,
    scope: &mut Scope,
    ty: &Type,
    key: &str,
    validator: &str,
) -> String {
    if let Some(name) = ty.name.strip_prefix("record:") {
        let Some(record) = records.and_then(|r| r.get(name).ok()) else {
            return String::new();
        };
        // Field selection adds no temporaries. Nested containers still reserve
        // their iteration variables, even when the final check is empty.
        return record
            .fields
            .iter()
            .map(|field| {
                nested_check_with(
                    records,
                    scope,
                    &field.ty,
                    &format!("({key}).{}", field.cpp),
                    validator,
                )
            })
            .collect();
    }
    match ty.name.as_str() {
        "f64" | "ld" => format!("{validator}({key}); "),
        "pair" | "tuple" => ty
            .args
            .iter()
            .enumerate()
            .map(|(i, field)| {
                nested_check_with(
                    records,
                    scope,
                    field,
                    &format!("std::get<{i}>({key})"),
                    validator,
                )
            })
            .collect(),
        "optional" => {
            let body = nested_check_with(
                records,
                scope,
                &ty.args[0],
                &format!("(*({key}))"),
                validator,
            );
            if body.is_empty() {
                body
            } else {
                format!("if (({key}).has_value()) {{ {body} }} ")
            }
        }
        kind @ ("vec" | "array" | "deque" | "list" | "set" | "multiset" | "dict" | "multimap"
        | "queue" | "stack" | "unordered_set" | "unordered_multiset" | "unordered_map"
        | "unordered_multimap") => {
            let entry = scope.fresh("key_element");
            let item = if matches!(
                kind,
                "dict" | "multimap" | "unordered_map" | "unordered_multimap"
            ) {
                Type::new("pair", ty.args.clone())
            } else {
                ty.args[0].clone()
            };
            let body = nested_check_with(records, scope, &item, &entry, validator);
            if body.is_empty() {
                body
            } else {
                let source = if matches!(kind, "queue" | "stack") {
                    format!("::kuma_rt::adaptor_contents({key})")
                } else {
                    key.to_owned()
                };
                format!("for (const auto& {entry} : {source}) {{ {body} }} ")
            }
        }
        _ => String::new(),
    }
}

// Validation may allocate loop variables. Allocate these only after all
// operand names, just as in the compiler's ordered callback.
pub(super) fn ordered_keys(
    scope: &mut Scope,
    args: &[Value],
    result: Type,
    borrow: bool,
    build: impl FnOnce(&mut Scope, &[String]) -> String,
) -> Result<Value> {
    try_ordered_keys(scope, args, result, borrow, |scope, names| {
        Ok(build(scope, names))
    })
}

pub(super) fn try_ordered_keys(
    scope: &mut Scope,
    args: &[Value],
    result: Type,
    borrow: bool,
    build: impl FnOnce(&mut Scope, &[String]) -> Result<String>,
) -> Result<Value> {
    let mut code = String::from("([&]() { ");
    let mut names = Vec::with_capacity(args.len());
    for arg in args {
        let name = scope.fresh("tmp");
        let kind = if borrow {
            "auto&&".to_owned()
        } else {
            cpp(&arg.ty)?
        };
        write!(code, "{kind} {name} = {}; ", arg.code).unwrap();
        names.push(name);
    }
    if result.name != "void" {
        code.push_str("return ");
    }
    code.push_str(&build(scope, &names)?);
    code.push_str("; }())");
    Ok(Value::new(code, result))
}

impl Checker<'_> {
    pub(super) fn dictionary(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let fields = hint.filter(|t| t.name == "dict");
        match name {
            "dict" | "map" => self.construct_dict(scope, node, types, fields, protected),
            "frequencies" | "positions" => {
                let positions = name == "positions";
                if !types.is_empty()
                    || !(1..=if positions { 2 } else { 1 }).contains(&node.args.len())
                {
                    let tail = if positions { "[, 開始位置]" } else { "" };
                    return Err(Diagnostic::new(format!(
                        "{name}(列{tail}) の引数を確認してください"
                    )));
                }
                let source = &node.args[0];
                let hint = (matches!(source.kind, E::Array) && source.args.is_empty()).then(|| {
                    Type::new(
                        "vec",
                        vec![
                            fields
                                .and_then(|t| t.args.first())
                                .cloned()
                                .unwrap_or_else(|| Type::named("i64")),
                        ],
                    )
                });
                let values = self.expr(scope, source, hint.as_ref(), protected)?;
                if !source_type(&values.ty) {
                    return Err(Diagnostic::new(format!(
                        "{name} は対応する列に使ってください"
                    )));
                }
                let key = values.ty.loop_element().map_err(|e| e.at(source.site))?;
                check_key_work(&self.records, &key)?;
                if !supports_key(Some(&self.records), &key) {
                    return Err(Diagnostic::new(format!(
                        "{name} の要素は所有できる順序付き値にしてください"
                    )));
                }
                let mut operands = vec![values];
                if positions {
                    let start = if let Some(start) = node.args.get(1) {
                        let mut guarded = protected.clone();
                        guarded.extend(operands[0].origins.iter().cloned());
                        self.expr(scope, start, None, &guarded)?
                    } else {
                        Value::new("0LL", Type::named("i64"))
                    };
                    if !start.ty.is_integer() {
                        return Err(Diagnostic::new("positions の開始位置は整数にしてください"));
                    }
                    operands.push(start);
                }
                histogram(&self.records, scope, name, &operands, key)
            }
            _ => {
                let Some(source) = node.args.first() else {
                    return Err(Diagnostic::new("この操作には位置引数を指定してください"));
                };
                let receiver = self.receiver(scope, node, source, protected)?;
                if name == "values" && receiver.ty.name == "coordinate_compressor" {
                    return self.compressor_member(scope, node, receiver, protected);
                }
                // An arbitrary receiver (for example a closure call) may only
                // reveal its concrete associative type after evaluation.
                if super::map_entries::extra(&receiver.ty.name)
                    && matches!(name, "values" | "get" | "insert" | "at" | "erase")
                {
                    return self.associative_method(scope, node, name, receiver, protected);
                }
                match name {
                    "get" if matches!(receiver.ty.name.as_str(), "pair" | "tuple") => {
                        let [_, arg] = node.args.as_slice() else {
                            return Err(Diagnostic::new(
                                "tuple・pair.get(i) の i は0以上の整数リテラルにしてください",
                            ));
                        };
                        if !types.is_empty() || !matches!(arg.kind, E::Literal { ty: "i64", .. }) {
                            return Err(Diagnostic::new(
                                "tuple・pair.get(i) の i は0以上の整数リテラルにしてください",
                            ));
                        }
                        let index = self.expr(scope, arg, None, protected)?;
                        receiver.tuple_index(scope, &index, false)
                    }
                    "values" if receiver.ty.name == "coordinate_compressor" => {
                        // The projection probe discovered a temporary receiver whose
                        // type was unknown during static dispatch (e.g. a lambda call).
                        self.dispatch_library(scope, node, None, protected)
                    }
                    "values"
                        if matches!(
                            receiver.ty.name.as_str(),
                            "multimap" | "unordered_multimap"
                        ) =>
                    {
                        let invalid = || {
                            Diagnostic::new(format!(
                                "{} の values の引数を確認してください",
                                receiver.ty.name
                            ))
                        };
                        let [_, arg] = node.args.as_slice() else {
                            return Err(invalid());
                        };
                        if !types.is_empty() {
                            return Err(invalid());
                        }
                        let key = &receiver.ty.args[0];
                        let mut guarded = protected.clone();
                        guarded.extend(receiver.origins.iter().cloned());
                        let x = self
                            .expr(scope, arg, Some(key), &guarded)?
                            .convert(key, Context::Implicit)
                            .map_err(|e| e.at(arg.site))?;
                        let ty = Type::new("vec", vec![receiver.ty.args[1].clone()]);
                        let storage = cpp(&ty)?;
                        let nested = receiver.ty.name == "multimap"
                            && !accepts_key(Some(&self.records), key, false, false);
                        let key = key.clone();
                        ordered_keys(
                            scope,
                            &[receiver, super::utility::snapshot(x)?],
                            ty,
                            true,
                            |scope, ns| {
                                let (owner, key_name) = (&ns[0], &ns[1]);
                                let check = if nested {
                                    finite_checks(Some(&self.records), scope, &key, key_name)
                                } else {
                                    format!("::ac_detail::validate_ordered_finite({key_name}); ")
                                };
                                format!(
                                    "([&]() {{ {check}auto [first, last] = {owner}.equal_range({key_name}); {storage} result; for (; first != last; ++first) result.push_back(first->second); return result; }}())"
                                )
                            },
                        )
                    }
                    "keys" | "values" => {
                        projection(receiver, name, node.args.len() != 1 || !types.is_empty())
                    }
                    "try_emplace" | "insert_or_assign" => {
                        self.dictionary_update(scope, node, name, receiver, protected)
                    }
                    "at" => self.dictionary_at(scope, node, receiver, false, protected),
                    _ if types.is_empty() => {
                        self.dictionary_method(scope, node, name, receiver, protected)
                    }
                    _ => Err(unsupported(name)),
                }
            }
        }
    }

    fn construct_dict(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut fields = Vec::new();
        for spelling in types {
            let ty = parse_type_with_records(spelling, self.records.names())?;
            scope.effects.annotation(&ty);
            fields.push(ty);
        }
        if !fields.is_empty() && fields.len() != 2 {
            return Err(Diagnostic::new(
                "コンテナ型の型引数・引数を確認してください",
            ));
        }
        if fields.is_empty()
            && let Some(t) = hint
        {
            fields.clone_from(&t.args);
        }
        let mut rows = Vec::new();
        for arg in &node.args {
            let expected = (!fields.is_empty()
                && node.args.len() == 1
                && matches!(arg.kind, E::Array)
                && arg.args.is_empty())
            .then(|| Type::new("vec", vec![Type::new("tuple", fields.clone())]));
            rows.push(self.expr(scope, arg, expected.as_ref(), protected)?);
        }
        if let Some(source) = rows.first() {
            if rows.len() != 1 || !source_type(&source.ty) {
                return Err(Diagnostic::new(
                    "dict の構築には走査できる列を1つ指定してください",
                ));
            }
            let site = node.args[0].site;
            let row = source.ty.loop_element().map_err(|e| e.at(site))?;
            row.owned(false).map_err(|e| e.at(site))?;
            if !matches!(row.name.as_str(), "pair" | "tuple") || row.args.len() != 2 {
                return Err(Diagnostic::new(
                    "dictの各行は (key, value) の2要素にしてください",
                ));
            }
            if fields.is_empty() {
                fields.clone_from(&row.args);
            }
            for (actual, target) in row.args.into_iter().zip(&fields) {
                Value::new("", actual).convert(target, Context::Implicit)?;
            }
        }
        if fields.len() != 2 || fields.iter().any(|t| t.name == "void") {
            return Err(Diagnostic::new(
                "空コンテナには set<i64>() / dict<string,i64>() などの型が必要です",
            ));
        }
        check_key_work(&self.records, &fields[0])?;
        if invalid_key_point(&self.records, &fields[0]) {
            return Err(Diagnostic::new(
                "辞書・集合のキーにする Point の座標は整数にしてください",
            ));
        }
        let result = Type::new("dict", fields);
        let ty = cpp(&result)?;
        let Some(source) = rows.first() else {
            return ordered(scope, &[], result, |_| format!("{ty}{{}}"));
        };
        let key = &result.args[0];
        if source.ty.name != "vec" {
            let check = key_check(&self.records, scope, key, "key");
            let suffix = if source.ty.name == "SortedList" {
                ".values_view()"
            } else {
                ""
            };
            return ordered_with_borrow(scope, &rows, result, true, |ns| {
                format!(
                    "::kuma_rt::associative_from_rows<{ty}>({}{suffix}, [](const auto& key) {{ {check} }})",
                    ns[0]
                )
            });
        }
        let row = scope.fresh("dict_row");
        let check = key_check(&self.records, scope, key, &format!("std::get<0>({row})"));
        let types = format!("{}, {}", cpp(key)?, cpp(&result.args[1])?);
        ordered(scope, &rows, result, |ns| {
            let call = format!("kuma_rt::dict_from_rows<{types}>({})", ns[0]);
            if check.is_empty() {
                call
            } else {
                format!(
                    "([&]() {{ for (const auto& {row} : {}) {{ {check} }} return {call}; }}())",
                    ns[0]
                )
            }
        })
    }

    // Both updates return whether a new key was inserted. Materialize all
    // arguments before moving them, including values aliased by the receiver.
    fn dictionary_update(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let hashed = receiver.ty.name == "unordered_map";
        if !hashed && receiver.ty.name != "dict"
            || args.len() < 2
            || (name == "insert_or_assign" && args.len() != 3)
            || matches!(&node.kind,E::Call{types,..} if !types.is_empty())
        {
            return Err(Diagnostic::new(format!(
                "{name} は一意キーの辞書にキーと値の引数を指定してください"
            )));
        }
        receiver
            .writable_in(scope, protected)
            .map_err(|e| e.at(args[0].site))?;
        let [key, mapped] = receiver.ty.args.as_slice() else {
            return Err(unsupported("dictionary fields"));
        };
        if mapped.name.starts_with("record:") {
            return Err(unsupported("dictionary record update"));
        }
        let parameters = if name == "try_emplace" && args.len() == 2 {
            &[][..]
        } else if name == "try_emplace"
            && args.len() != 3
            && matches!(mapped.name.as_str(), "pair" | "tuple")
        {
            mapped.args.as_slice()
        } else {
            std::slice::from_ref(mapped)
        };
        if args.len() != parameters.len() + 2 {
            return Err(Diagnostic::new(format!(
                "{name} の値の構築には {} 個の引数が必要です",
                parameters.len()
            )));
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = Vec::with_capacity(args.len() - 1);
        for (arg, ty) in args[1..].iter().zip(std::iter::once(key).chain(parameters)) {
            let value = self.expr(scope, arg, Some(ty), &guarded)?;
            values.push(
                value
                    .convert(ty, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?,
            );
        }
        for value in &values {
            value.ty.owned(false)?;
        }
        check_key_work(&self.records, key)?;
        let owner = scope.fresh("tmp");
        let tail = ordered_keys(scope, &values, Type::named("bool"), false, |scope, ns| {
            let mut check = finite_checks(Some(&self.records), scope, key, &ns[0]);
            if hashed {
                check.push_str(&hash_growth(scope, &owner, &ns[0], true));
            }
            let moved = ns
                .iter()
                .map(|n| format!("std::move({n})"))
                .collect::<Vec<_>>()
                .join(", ");
            let call = format!("{owner}.{name}({moved}).second");
            if check.is_empty() {
                call
            } else {
                format!("([&]() {{ {check}return {call}; }}())")
            }
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; return {}; }}())",
                receiver.code, tail.code
            ),
            tail.ty,
        ))
    }

    pub(super) fn dictionary_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if receiver.ty.name == "string" && matches!(name, "insert" | "erase") {
            return self.string_position_edit(scope, name, receiver, &node.args[1..], protected);
        }
        let is_set = receiver.ty.name == "set";
        let (key, element) = match (receiver.ty.name.as_str(), receiver.ty.args.as_slice()) {
            ("dict", [key, element]) => (key, element),
            ("set", [key])
                if matches!(name, "insert" | "erase" | "contains" | "empty" | "clear") =>
            {
                (key, key)
            }
            ("vec" | "deque" | "list", [_]) if name == "insert" => {
                return Err(Diagnostic::new("insert の位置には順方向イテレータを指定してください").with_hint(
                    "添字を使うときは a.insert_at(i, 値)、同じ列のイテレータを使うときは a.insert(a.begin(), 値) のように書いてください。",
                ));
            }
            _ => return Err(unsupported(&format!("{}.{name}", receiver.ty))),
        };
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut args = Vec::new();
        for arg in node.args.iter().skip(1) {
            args.push(self.expr(scope, arg, None, &guarded)?);
        }
        for arg in &args {
            arg.ty.owned(false)?;
        }
        let result = match name {
            "clear" | "empty" => {
                if !args.is_empty() {
                    return Err(Diagnostic::new(format!("{name} の引数は不要です")));
                }
                Type::named(if name == "empty" { "bool" } else { "void" })
            }
            "get" => {
                if args.len() != 2 {
                    return Err(Diagnostic::new("dict.get(key, default) と書いてください"));
                }
                element.clone()
            }
            "contains" | "erase" | "insert" => {
                if args.len() != 1 {
                    return Err(Diagnostic::new(format!("{name} の引数は1個です")));
                }
                Type::named(if name == "erase" { "i64" } else { "bool" })
            }
            _ => return Err(unsupported(name)),
        };
        let args = args
            .into_iter()
            .zip([key, element])
            .map(|(arg, target)| arg.convert(target, Context::Implicit))
            .collect::<Result<Vec<_>>>()?;
        if matches!(name, "clear" | "erase" | "insert") {
            receiver.writable_in(scope, protected)?;
            if name == "insert" && !is_set {
                return Err(Diagnostic::new("dict の insert は未対応です"));
            }
        }
        if is_set || !args.is_empty() {
            check_key_work(&self.records, key)?;
        }
        let wrapped = is_set
            && super::projections::accepts_key(
                &self.records,
                key,
                super::projections::KeyOrder::Plain,
            )
            && super::ordered_set::contains(&self.records, key, |t| {
                matches!(t.name.as_str(), "f64" | "ld")
            });
        let owner = scope.fresh("receiver");
        let tail = ordered_keys(scope, &args, result, false, |scope, ns| {
            let operand = || {
                if wrapped {
                    format!("kuma_rt::checked_ordered_value({})", ns[0])
                } else {
                    ns[0].clone()
                }
            };
            let call = match name {
                "contains" => format!("{owner}.contains({})", operand()),
                "insert" => format!("{owner}.insert({}).second", operand()),
                "erase" => format!("static_cast<long long>({owner}.erase({}))", operand()),
                "get" => format!("kuma_rt::dict_get({owner}, {}, {})", ns[0], ns[1]),
                _ => return format!("{owner}.{name}()"),
            };
            if wrapped {
                return call;
            }
            let check = key_check(&self.records, scope, key, &ns[0]);
            if check.is_empty() {
                call
            } else {
                format!("([&]() {{ {check}return {call}; }}())")
            }
        })?;
        let ret = if tail.ty.name == "void" {
            ""
        } else {
            "return "
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {ret}{}; }}())",
                receiver.code, tail.code
            ),
            tail.ty,
        ))
    }

    pub(super) fn dictionary_at(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        assign: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let kind = receiver.ty.name.as_str();
        if matches!(kind, "vec" | "array" | "string" | "deque") {
            return self.sequence_at(scope, node, receiver, assign, protected);
        }
        if kind == "list" {
            return Err(Diagnostic::new("この操作はコンテナに使ってください"));
        }
        let ("dict" | "unordered_map", [key, element]) = (kind, receiver.ty.args.as_slice()) else {
            return Err(unsupported(&format!("{}.at", receiver.ty)));
        };
        if node.args.len() != 2
            || matches!(&node.kind,E::Call{types,..} if !types.is_empty())
            || matches!(node.kind, E::KeywordCall { .. })
        {
            return Err(Diagnostic::new(format!("{kind}.at(key) と書いてください")));
        }
        if assign {
            receiver.writable_in(scope, protected)?;
        }
        let arg = &node.args[1];
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let hint = (kind == "unordered_map").then_some(key);
        let value = self.expr(scope, arg, hint, &guarded)?;
        value.ty.owned(false).map_err(|e| e.at(arg.site))?;
        let value = value
            .convert(key, Context::Implicit)
            .map_err(|e| e.at(arg.site))?;
        let owner = scope.fresh(kind);
        check_key_work(&self.records, key)?;
        let needle = scope.fresh("key");
        let check = if kind == "unordered_map" {
            format!("::ac_detail::validate_ordered_finite({needle}); ")
        } else {
            key_check(&self.records, scope, key, &needle)
        };
        let (reference, qualifier) = if assign {
            ("&", "auto&")
        } else {
            ("", "const auto&")
        };
        let code = format!(
            "([&]() -> {}{reference} {{ {qualifier} {owner} = {}; const auto {needle} = {}; {check}return {owner}.at({needle}); }}())",
            cpp(element)?,
            receiver.code,
            value.code
        );
        let mut out = Value::new(code, element.clone());
        if assign {
            out.lvalue = true;
            out.origins = receiver.origins;
        }
        Ok(out)
    }
}

fn histogram(
    records: &Records<'_>,
    scope: &mut Scope,
    name: &str,
    operands: &[Value],
    key: Type,
) -> Result<Value> {
    let value = if name == "positions" {
        Type::new("vec", vec![Type::named("i64")])
    } else {
        Type::named("i64")
    };
    let result = Type::new("dict", vec![key.clone(), value]);
    let kind = operands[0].ty.name.as_str();
    let key_cpp = cpp(&key)?;
    ordered_keys(scope, operands, result, true, |scope, names| {
        let mut args = names.to_vec();
        if let Some(start) = operands.get(1) {
            args[1] = match start.ty.name.as_str() {
                "i32" | "i64" => names[1].clone(),
                "u128" => format!("::kuma_rt::checked_u128_to_signed<long long>({})", names[1]),
                _ => format!(
                    "::ac_detail::checked_ll(static_cast<::i128>({}), \"positions: start\")",
                    names[1]
                ),
            };
        }
        match kind {
            "SortedList" => args[0].push_str(".snapshot()"),
            "range" | "enumerate_view" | "zip_view" | "product_view" | "dict" | "multimap"
            | "unordered_map" | "unordered_multimap" => {
                args[0] = format!("::kuma_rt::forward_values<{key_cpp}>({})", names[0])
            }
            _ => {}
        }
        let field = scope.fresh("ordered_key");
        let check = key_check(records, scope, &key, &field);
        let routine = if check.is_empty() {
            format!("::{name}")
        } else {
            args.push(format!("[](const auto& {field}) {{ {check}}}"));
            format!("::ac_detail::{name}_impl")
        };
        format!("{routine}({})", args.join(", "))
    })
}

pub(super) fn projection(receiver: Value, name: &str, has_args: bool) -> Result<Value> {
    let ("dict" | "unordered_map", [key, value]) =
        (receiver.ty.name.as_str(), receiver.ty.args.as_slice())
    else {
        return Err(if name == "keys" {
            Diagnostic::new("keys() は dict または unordered_map に使ってください")
        } else {
            Diagnostic::new("現在は未対応の関数・メソッドです: values").with_code("KUMA_API")
        });
    };
    if has_args {
        return Err(Diagnostic::new(format!(
            "{} の {name}() は引数を取りません",
            receiver.ty.name
        )));
    }
    let (field, element) = if name == "keys" {
        ("first", key)
    } else {
        ("second", value)
    };
    element.owned(false)?;
    let result = Type::new("vec", vec![element.clone()]);
    Ok(Value::new(
        format!(
            "([](const auto& d) {{ {} out; out.reserve(d.size()); for (const auto& entry : d) out.push_back(entry.{field}); return out; }}({}))",
            cpp(&result)?,
            receiver.code
        ),
        result,
    ))
}

pub(super) fn hash_growth(scope: &mut Scope, owner: &str, key: &str, unique: bool) -> String {
    scope
        .effects
        .header_features
        .insert(super::HeaderFeature::Hash);
    format!("::ac_detail::algorithm::check_hash_key_growth<{unique}>({owner}, {key}); ")
}

// dict[key] and unordered_map[key] insert even when the value is only read.
pub(super) fn index(
    records: &Records<'_>,
    scope: &mut Scope,
    receiver: Value,
    key: Value,
    protected: &BTreeSet<String>,
    read: bool,
) -> Result<IndexRead> {
    let ("dict" | "unordered_map", [target, element]) =
        (receiver.ty.name.as_str(), receiver.ty.args.as_slice())
    else {
        return Err(unsupported("dictionary index"));
    };
    // std::map::operator[] can insert on a read. Insertion preserves
    // existing positions into this same map. Keep traversals, hash-table
    // rehashing, replacements and projections of a different depth guarded.
    if read && receiver.ty.name == "dict" && receiver.iterator_owner.is_none() {
        receiver.writable_with_owner(scope, protected, Some(&receiver.iterator_origin()))?;
    } else {
        receiver.writable_in(scope, protected)?;
    }
    let key = key.convert(target, Context::Implicit)?;
    let owner = scope.fresh("tmp");
    let needle = scope.fresh("tmp");
    check_key_work(records, target)?;
    let mut check = key_check(records, scope, target, &needle);
    if receiver.ty.name == "unordered_map" {
        check.push_str(&hash_growth(scope, &owner, &needle, true));
    }
    let code = format!(
        "([&]() -> {}& {{ auto& {owner} = {}; auto {needle} = {}; {check}return {owner}[{needle}]; }}())",
        cpp(element)?,
        receiver.code,
        key.code
    );
    let mut value = Value::new(code, element.clone());
    value.lvalue = true;
    value.origins = receiver.origins;
    value.iterator_owner = receiver.iterator_owner;
    Ok(IndexRead {
        value,
        stock_index: false,
        vector_slot: false,
    })
}
