//! Checked hash-set construction and binary subset tests.
use super::{
    Checker, Result, dictionary,
    dictionary::{key_supported, nested_check, ordered_keys, source_type},
    records::Records,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    input, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

// Resolve only fields reachable from the input type. Even with full I/O,
// unsigned and long-double fields enable independent reader checks.
fn input_fields(records: &Records<'_>, ty: &Type, mut visit: impl FnMut(&Type)) -> Result<bool> {
    let mut todo = vec![ty];
    let mut simple = true;
    let mut ordered = true;
    let mut has_point = false;
    while let Some(t) = todo.pop() {
        if let Some(name) = t.name.strip_prefix("record:") {
            todo.extend(records.get(name)?.fields.iter().rev().map(|f| &f.ty));
        } else {
            match (t.name.as_str(), t.args.as_slice()) {
                ("optional", [element]) | ("array", [element, _]) => {
                    simple = false;
                    todo.push(element);
                }
                ("pair" | "tuple", fields) => todo.extend(fields.iter().rev()),
                _ if input::readable(t)? => {
                    // Only a plain product can include an integral Point.
                    // Keep looking for shape failures before diagnosing order.
                    has_point |= t.name == "Point";
                    ordered &= key_supported(t);
                    visit(t);
                }
                _ => {
                    return Err(Diagnostic::new(
                        "input<set<T>> の要素型には入力できる固定形状の型を使ってください",
                    ));
                }
            }
        }
    }
    if !ordered || (!simple && has_point) {
        return Err(Diagnostic::new(
            "input<set<T>> の要素またはキーには対応する所有値を使ってください",
        ));
    }
    Ok(simple)
}

fn set_key<'a>(
    records: &Records<'_>,
    ty: &'a Type,
    arity: usize,
    visit: impl FnMut(&Type),
) -> Result<(&'a Type, bool)> {
    let [key] = ty.args.as_slice() else {
        return Err(unsupported("set key"));
    };
    dictionary::check_key_work(records, key)?;
    if dictionary::invalid_key_point(records, key) {
        return Err(
            Diagnostic::new("辞書・集合のキーにする Point の座標は整数にしてください")
                .with_code("KUMA_SYNTAX"),
        );
    }
    if arity != 1 {
        return Err(Diagnostic::new(
            "input<set<T>> には読み取る個数を1つ指定してください",
        ));
    }
    let simple = input_fields(records, key, visit)?;
    Ok((key, simple))
}

fn validator(scope: &mut Scope, records: &Records<'_>, key: &Type, simple: bool) -> String {
    if !simple {
        let check = dictionary::key_check(records, scope, key, "value");
        if !check.is_empty() {
            return format!(", [](const auto& value) {{ {check} }}");
        }
    }
    String::new()
}

// Public input_call is also used without a source declaration environment.
pub(crate) fn input_set_validator(scope: &mut Scope, ty: &Type, arity: usize) -> Result<String> {
    let records = Records::default();
    let (key, simple) = set_key(&records, ty, arity, |_| {})?;
    Ok(validator(scope, &records, key, simple))
}

impl Checker<'_> {
    pub(super) fn set_input(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        spelling: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let ty = parse_type_with_records(spelling, self.records.names())?;
        if ty.name != "set" {
            return Err(unsupported("counted input"));
        }
        let arity = if matches!(node.kind, E::TypedOptions { .. }) {
            0
        } else {
            node.args.len()
        };
        let (key, simple) = set_key(&self.records, &ty, arity, |field| {
            scope.effects.input_type(field);
        })?;
        let arg = &node.args[0];
        let count = self.expr(scope, arg, None, protected)?;
        let validate = validator(scope, &self.records, key, simple);
        let value = input::read_set(
            self.options.filename,
            node.site,
            &ty,
            &count,
            arg.site,
            validate,
        )?;
        scope
            .effects
            .input(std::slice::from_ref(&ty), &[count], &ty);
        Ok(value)
    }
}

pub(super) fn hashable(ty: &Type) -> bool {
    ty.is_numeric()
        || matches!(ty.name.as_str(), "char" | "bool" | "string")
        || ty.name == "Point"
            && ty
                .args
                .first()
                .is_some_and(|t| matches!(t.name.as_str(), "i32" | "i64" | "u32" | "u64"))
}
fn floating(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "f64" | "ld") || ty.args.iter().any(floating)
}
fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    pub(super) fn hash_set(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { name, types, .. } = &node.kind else {
            unreachable!()
        };
        if node.args.len() > 1 || types.len() > 1 {
            return Err(Diagnostic::new(format!(
                "{name} の型引数と引数を確認してください"
            )));
        }
        let mut key = types.first().map(|s| parse_type(s)).transpose()?;
        if let Some(ty) = &key {
            scope.effects.annotation(ty);
        } else {
            key = hint
                .filter(|t| t.name == *name)
                .and_then(|t| t.args.first())
                .cloned();
        }
        let source = if let Some(arg) = node.args.first() {
            let row_hint = key.as_ref().map(|t| Type::new("vec", vec![t.clone()]));
            let value = self.expr(scope, arg, row_hint.as_ref(), protected)?;
            if !source_type(&value.ty) {
                return Err(
                    Diagnostic::new(format!("{name} には走査できる列を渡してください"))
                        .at(arg.site),
                );
            }
            let item = value.ty.loop_element()?;
            item.owned(false).map_err(|e| e.at(arg.site))?;
            if key.as_ref().is_some_and(|k| *k != item) {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数と列の要素型を揃えてください"
                ))
                .at(arg.site));
            }
            key = Some(item);
            Some(value)
        } else {
            None
        };
        let key = key
            .ok_or_else(|| Diagnostic::new(format!("空の {name} には型引数を指定してください")))?;
        if !hashable(&key) {
            return Err(Diagnostic::new(format!(
                "{name} のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください"
            )));
        }
        let ty = Type::new(*name, vec![key]);
        let container = cpp(&ty)?;
        let Some(source) = source else {
            return Ok(Value::new(format!("{container}{{}}"), ty));
        };
        super::ordered_set::from_sequence(scope, source, ty, "")
    }

    pub(super) fn subset(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() != 2 || !matches!(&node.kind,E::Call{types,..} if types.is_empty()) {
            return Err(Diagnostic::new("set_is_subset(a, b) と書いてください"));
        }
        let empty = |e: &Expr<'_>| matches!(e.kind, E::Array) && e.args.is_empty();
        let mut guarded = protected.clone();
        let mut values = Vec::new();
        let mut keys = Vec::new();
        let mut expected = hint
            .filter(|t| t.name == "set")
            .and_then(|t| t.args.first())
            .cloned()
            .unwrap_or_else(|| Type::named("i64"));
        for arg in &node.args {
            let hint = empty(arg).then(|| Type::new("vec", vec![expected]));
            let value = self.expr(scope, arg, hint.as_ref(), &guarded)?;
            if !source_type(&value.ty) {
                return Err(
                    Diagnostic::new("set_is_subset は対応する列に使ってください").at(arg.site),
                );
            }
            expected = value.ty.loop_element()?;
            keys.push(expected.clone());
            guarded.extend(value.origins.iter().cloned());
            values.push(value);
        }
        if empty(&node.args[0]) && !empty(&node.args[1]) {
            keys[0] = keys[1].clone();
            values[0] = Value::new(
                format!("std::vector<{}>{{}}", cpp(&keys[0])?),
                Type::new("vec", vec![keys[0].clone()]),
            );
        }
        if !keys.iter().all(key_supported) {
            return Err(Diagnostic::new(
                "set_is_subset の要素は対応する順序付き所有値にしてください",
            ));
        }
        if keys[0] != keys[1]
            && !keys
                .iter()
                .all(|k| matches!(k.name.as_str(), "i32" | "i64"))
        {
            return Err(Diagnostic::new(
                "set_is_subset の要素型は同じ型か i32・i64 にしてください",
            ));
        }
        let types = keys.iter().map(cpp).collect::<Result<Vec<_>>>()?;
        scope.effects.uses_set = true;
        ordered_keys(scope, &values, Type::named("bool"), true, |scope, ns| {
            let mut setup = String::new();
            let mut parts = Vec::new();
            for (i, owner) in ns.iter().enumerate() {
                let kind = values[i].ty.name.as_str();
                let mut operand = owner.clone();
                if kind == "SortedList" {
                    operand = scope.fresh("set_source");
                    setup.push_str(&format!("const auto {operand} = {owner}.snapshot(); "));
                }
                if floating(&keys[i]) {
                    let item = scope.fresh("set_value");
                    let check = nested_check(scope, &keys[i], &item);
                    setup.push_str(&format!(
                        "for (const auto& {item} : {operand}) {{ {check} }} "
                    ));
                }
                if matches!(
                    kind,
                    "range"
                        | "enumerate_view"
                        | "product_view"
                        | "zip_view"
                        | "dict"
                        | "multimap"
                        | "unordered_map"
                        | "unordered_multimap"
                ) {
                    operand = format!("::kuma_rt::forward_values<{}>({operand})", types[i]);
                }
                parts.push(operand);
            }
            let call = format!(
                "::ac_detail::set_algebra::set_is_subset({})",
                parts.join(", ")
            );
            if setup.is_empty() {
                call
            } else {
                format!("([&]() {{ {setup}return {call}; }}())")
            }
        })
    }
}

// The counted multiset/map spelling takes element types, not a complete
// container type. Its diagnostics and its source locations differ from input.
impl Checker<'_> {
    pub(super) fn multi_input(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (kind, arity) = if name == "in_mset" {
            ("multiset", 1)
        } else {
            ("multimap", 2)
        };
        if node.args.len() > 1 || (!types.is_empty() && types.len() != arity) {
            return Err(Diagnostic::new(format!(
                "{name} の型引数と引数を確認してください"
            )));
        }
        let mut elements = Vec::new();
        for spelling in types {
            let element = parse_type_with_records(spelling, self.records.names())?;
            scope.effects.annotation(&element);
            elements.push(element);
        }
        if elements.len() != arity || node.args.len() != 1 {
            return Err(Diagnostic::new(format!(
                "{name} には要素型と読み取る件数を指定してください"
            )));
        }
        let arg = &node.args[0];
        let count = self.expr(scope, arg, None, protected)?;
        let invalid = || {
            Diagnostic::new(format!(
                "{name} には入力できる要素型と整数の件数を使ってください"
            ))
        };
        if !count.ty.is_integer() {
            return Err(invalid());
        }
        for element in &elements {
            if !input::readable(element)? {
                return Err(invalid());
            }
        }
        let key = &elements[0];
        if !dictionary::supports_key(Some(&self.records), key) {
            return Err(Diagnostic::new(format!(
                "{kind} のキー型には比較できる所有値を使ってください"
            )));
        }
        let mut check = String::new();
        if !dictionary::accepts_key(Some(&self.records), key, false, false) {
            let body = dictionary::key_check(&self.records, scope, key, "key");
            if !body.is_empty() {
                check = format!(", [](const auto& key) {{ {body} }}");
            }
        }
        for element in &elements {
            scope.effects.input_type(element);
        }
        for feature in [
            "STOCK_ASSOCIATIVE_READ",
            "STOCK_READ",
            "STOCK_INPUT_DIMENSION",
        ] {
            scope.effects.add(feature);
        }
        let ty = Type::new(kind, elements);
        input::read_set(
            self.options.filename,
            node.site,
            &ty,
            &count,
            arg.site,
            check,
        )
    }
}
