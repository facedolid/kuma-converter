//! Queue, stack and priority-container construction and operations.
use super::{Checker, Result, dictionary, records::Records, vector::element_cast};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(kind: &str) -> bool {
    matches!(kind, "queue" | "stack" | "min_heap" | "max_heap")
}

fn heap(kind: &str) -> bool {
    matches!(kind, "min_heap" | "max_heap")
}

fn adaptor_shape(kind: &str) -> Diagnostic {
    Diagnostic::new(if heap(kind) {
        format!("{kind}<T>([列]) と書いてください")
    } else {
        format!("{kind}([列]) または {kind}<T>([列]) と書いてください")
    })
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn length(scope: &mut Scope, ty: &Type, rows: &str, limit: &str) -> String {
    match ty.name.as_str() {
        "range" => format!("{rows}.length()"),
        "enumerate_view" | "zip_view" | "product_view" => {
            scope.effects.add("VIEW_LENGTH");
            format!("::kuma_rt::bounded_sequence_length({rows}, static_cast<::i128>({limit}) + 1)")
        }
        _ => format!("{rows}.size()"),
    }
}

fn rows(source: &Value) -> String {
    if source.ty.name == "SortedList" {
        format!("({}).snapshot()", source.code)
    } else {
        source.code.clone()
    }
}

pub(super) fn finite(records: &Records<'_>, scope: &mut Scope, ty: &Type, key: &str) -> String {
    match ty.name.as_str() {
        "Point" if matches!(ty.args[0].name.as_str(), "f64" | "ld") => {
            (0..ty.args[1].name.parse::<usize>().unwrap_or_default())
                .map(|i| format!("::ac_detail::validate_ordered_finite(({key})[{i}]); "))
                .collect()
        }
        "tuple" | "pair" => ty
            .args
            .iter()
            .enumerate()
            .map(|(i, t)| finite(records, scope, t, &format!("std::get<{i}>({key})")))
            .collect(),
        "optional" => {
            let body = finite(records, scope, &ty.args[0], &format!("(*({key}))"));
            if body.is_empty() {
                body
            } else {
                format!("if (({key}).has_value()) {{ {body} }} ")
            }
        }
        "vec" | "array" | "deque" | "list" | "set" | "multiset" | "dict" | "multimap" => {
            let entry = scope.fresh("key_element");
            let item = if matches!(ty.name.as_str(), "dict" | "multimap") {
                Type::new("pair", ty.args.clone())
            } else {
                ty.args[0].clone()
            };
            let body = finite(records, scope, &item, &entry);
            if body.is_empty() {
                body
            } else {
                format!("for (const auto& {entry} : {key}) {{ {body} }} ")
            }
        }
        name if name.starts_with("record:") => records
            .get(&name["record:".len()..])
            .into_iter()
            .flat_map(|record| &record.fields)
            .map(|field| finite(records, scope, &field.ty, &format!("({key}).{}", field.cpp)))
            .collect(),
        _ => dictionary::nested_check(scope, ty, key),
    }
}

pub(super) fn priority_array(
    scope: &mut Scope,
    source: &Type,
    incoming: Type,
    result: &Type,
    owner: &str,
) -> Result<String> {
    let kind = &result.name;
    let element = &result.args[0];
    let ty = cpp(element)?;
    let array = if source.name == "vec" && &incoming == element {
        owner.to_owned()
    } else {
        let limit = scope.fresh("limit");
        let count = scope.fresh("count");
        let rows = if source.name == "SortedList" {
            format!("{owner}.values_view()")
        } else if &incoming == element {
            format!("std::as_const({owner})")
        } else {
            owner.to_owned()
        };
        let size = length(scope, source, owner, &limit);
        let output = scope.fresh("converted_values");
        let item = scope.fresh("element");
        let cast = element_cast(scope, Value::new(&item, incoming), element)?.code;
        format!(
            "([&]() {{ const auto {limit} = std::vector<{ty}>{{}}.max_size(); const auto {count} = {size}; if ({count} > {limit}) throw std::length_error(\"{kind}: sequence exceeds max_size\"); return ([&]() {{ std::vector<{ty}> {output}; {output}.reserve(static_cast<std::size_t>({count})); for (const auto& {item} : {rows}) {output}.emplace_back({cast}); return {output}; }}()); }}())"
        )
    };
    Ok(array)
}

fn heap_initial(
    records: &Records<'_>,
    scope: &mut Scope,
    result: &Type,
    array: &str,
) -> Result<String> {
    let element = &result.args[0];
    let ty = cpp(element)?;
    let target = cpp(result)?;
    let item = scope.fresh("heap_element");
    let check = finite(records, scope, element, &item);
    let construct = format!("{target}({target}::value_compare{{}}, ");
    let init = if check.is_empty() {
        format!("{construct}std::vector<{ty}>({array}))")
    } else {
        let values = scope.fresh("heap_values");
        format!(
            "([&]() {{ std::vector<{ty}> {values} = {array}; for (const auto& {item} : {values}) {{ {check} }} return {construct}std::move({values})); }}())"
        )
    };
    Ok(init)
}

fn initial(
    records: &Records<'_>,
    scope: &mut Scope,
    source: &Value,
    incoming: Type,
    result: Type,
) -> Result<Value> {
    let kind = &result.name;
    let element = &result.args[0];
    let target = cpp(&result)?;
    let ty = cpp(element)?;
    let code = if heap(kind) {
        let owner = scope.fresh("tmp");
        let array = priority_array(scope, &source.ty, incoming, &result, &owner)?;
        let init = heap_initial(records, scope, &result, &array)?;
        format!(
            "([&]() {{ auto&& {owner} = {}; return {init}; }}())",
            source.code
        )
    } else {
        let storage = scope.fresh("adaptor_storage");
        let item = scope.fresh("element");
        let actual = rows(source);
        let cast = element_cast(scope, Value::new(&item, incoming), element)?.code;
        let rows = scope.fresh("adaptor_rows");
        let limit = scope.fresh("limit");
        let size = length(scope, &source.ty, &rows, &limit);
        format!(
            "([&]() {{ std::deque<{ty}> {storage}; const auto& {rows} = {actual}; const auto {limit} = {storage}.max_size(); if ({size} > {limit}) throw std::length_error(\"{kind}: sequence exceeds max_size\"); for (const auto& {item} : {rows}) {storage}.emplace_back({cast}); return {target}(std::move({storage})); }}())"
        )
    };
    Ok(Value::new(code, result))
}

impl Checker<'_> {
    pub(super) fn checked_integer_literal(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut entries = Vec::with_capacity(arg.args.len());
        for item in &arg.args {
            let value = self.expr(scope, item, Some(element), protected)?;
            entries.push(element_cast(scope, value, element).map_err(|e| e.at(item.site))?);
        }
        let array = Type::new("vec", vec![element.clone()]);
        let storage = cpp(&array)?;
        let value = snapshots(scope, &entries, array, |ns| {
            format!("{storage}{{{}}}", ns.join(", "))
        })?;
        self.record(arg, &value);
        Ok(value)
    }

    pub(super) fn listed_sequence(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let element = &ty.args[0];
        let kind = ty.name.as_str();
        let copy = (node.args.len() == 1).then_some(ty);
        let mut values = Vec::new();
        for arg in &node.args {
            let value = if matches!(arg.kind, E::DirectInit { .. })
                && (matches!(element.name.as_str(), "Point" | "pair" | "tuple")
                    || element.name.starts_with("record:"))
            {
                self.emplace_value(scope, arg, ty, protected)?
            } else {
                let v = self.expr_with_copy(scope, arg, Some(element), copy, protected)?;
                if copy == Some(&v.ty) {
                    v.ty.owned(false).map_err(|e| e.at(arg.site))?;
                    return Ok(v);
                }
                element_cast(scope, v, element).map_err(|e| e.at(arg.site))?
            };
            value.ty.owned(false).map_err(|e| e.at(arg.site))?;
            values.push(value.code);
        }
        // A braced list snapshots each value before evaluating the next one.
        let storage = match kind {
            "queue" | "stack" => Type::new("deque", ty.args.clone()),
            "max_heap" | "min_heap" | "setpq" => Type::new("vec", ty.args.clone()),
            _ => ty.clone(),
        };
        let list = format!("{}{{{}}}", cpp(&storage)?, values.join(", "));
        let code = match kind {
            "queue" | "stack" => format!("{}({list})", cpp(ty)?),
            "max_heap" | "min_heap" => heap_initial(&self.records, scope, ty, &list)?,
            "setpq" => {
                let call = Expr {
                    site: node.site,
                    kind: E::Call {
                        name: "setpq",
                        types: vec![],
                        method: false,
                    },
                    args: vec![super::reference::resolved(
                        node.site,
                        Value::new(list, storage),
                    )],
                };
                return self.storage(scope, &call, Some(ty), None, protected);
            }
            _ => list,
        };
        Ok(Value::new(code, ty.clone()))
    }

    pub(super) fn adaptor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let direct = matches!(node.kind, E::DefaultInit | E::DirectInit { .. });
        let args = node.args.as_slice();
        let (kind, types, args, comparison) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), args, None),
            E::KeywordCall {
                name: "max_heap",
                keywords,
                ..
            } if keywords.len() == 1 && keywords[0].0 == "compare" => {
                ("max_heap", &[][..], args, Some(&keywords[0].1))
            }
            E::TypedOptions {
                name: "max_heap",
                types,
                keywords,
                ..
            } if keywords == &["compare"] && !args.is_empty() => {
                let (comparison, positional) = args.split_last().unwrap();
                ("max_heap", types.as_slice(), positional, Some(comparison))
            }
            E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => {
                return Err(adaptor_shape(name));
            }
            E::DefaultInit | E::DirectInit { .. } => (
                hint.ok_or_else(|| unsupported("adaptor type"))?
                    .name
                    .as_str(),
                &[][..],
                args,
                None,
            ),
            _ => return Err(unsupported("adaptor constructor")),
        };
        if types.len() > 1 || args.len() > 1 {
            return Err(adaptor_shape(kind));
        }
        let mut element = if let Some(raw) = types.first() {
            let ty = if heap(kind) {
                parse_type_with_records(raw, self.records.names())?
            } else {
                parse_type_with_records(&format!("{kind}<{raw}>"), self.records.names())?
                    .args
                    .remove(0)
            };
            if !heap(kind) && !self.deque_payload(&ty)? {
                return Err(
                    Diagnostic::new(format!("{kind} には対応する所有値を使ってください"))
                        .with_code("KUMA_SYNTAX"),
                );
            }
            scope.effects.annotation(&ty);
            Some(ty)
        } else {
            hint.filter(|t| t.name == kind)
                .and_then(|t| t.args.first())
                .cloned()
        };
        let mut input = None;
        if let Some(arg) = args.first() {
            let source = if matches!(arg.kind, E::Array)
                && let Some(ty) = element.as_ref().filter(|ty| ty.is_integer())
            {
                self.checked_integer_literal(scope, arg, ty, protected)?
            } else {
                let initial = element
                    .as_ref()
                    .filter(|ty| {
                        heap(kind)
                            || matches!(arg.kind, E::Array)
                            || (kind == "queue"
                                && (direct || !types.is_empty())
                                && matches!(ty.name.as_str(), "f64" | "ld")
                                && matches!(arg.kind, E::Comprehension { .. }))
                    })
                    .cloned()
                    .or_else(|| super::utility::empty_array(arg).then(|| Type::named("i64")))
                    .map(|ty| Type::new("vec", vec![ty]));
                self.expr_with_copy(
                    scope,
                    arg,
                    initial.as_ref(),
                    hint.filter(|_| direct && heap(kind)),
                    protected,
                )?
            };
            if direct && Some(&source.ty) == hint {
                source.ty.owned(false).map_err(|e| e.at(arg.site))?;
                return Ok(source);
            }
            if !dictionary::source_type(&source.ty) {
                return Err(Diagnostic::new(if heap(kind) {
                    format!("{kind} の構築には走査できる列を使ってください")
                } else {
                    format!("{kind} には走査できる列を渡してください")
                })
                .at(arg.site));
            }
            let incoming = source.ty.loop_element().map_err(|e| e.at(arg.site))?;
            let ty = element.get_or_insert_with(|| {
                if heap(kind) && incoming.name == "i32" {
                    Type::named("i64")
                } else {
                    incoming.clone()
                }
            });
            if !heap(kind) && !self.deque_payload(ty)? {
                return Err(Diagnostic::new(format!(
                    "{kind} の要素には対応する所有値を使ってください"
                ))
                .at(arg.site));
            }
            if incoming != *ty && !(incoming.is_integer() && ty.is_integer()) {
                return Err(Diagnostic::new(if heap(kind) {
                    format!("{kind} の列とヒープの要素型を揃えてください")
                } else {
                    format!("{kind} の型引数と列の要素型を揃えてください")
                })
                .at(arg.site));
            }
            input = Some((source, incoming));
        }
        let ty = element.unwrap_or_else(|| Type::named("i64"));
        if heap(kind)
            && !crate::annotation::heap_key(&ty, |record| {
                self.records
                    .get(record)
                    .ok()
                    .map(|info| info.fields.iter().map(|f| &f.ty).collect())
            })
        {
            return Err(Diagnostic::new(format!(
                "{kind} は比較できる所有値を使ってください"
            )));
        }
        if kind == "max_heap" {
            scope.effects.add("HEAP_ORDER");
        }
        let result = Type::new(kind, vec![ty]);
        if let Some(compare) = comparison {
            let element = &result.args[0];
            let (source, incoming) = if let Some(pair) = input {
                pair
            } else {
                let ty = Type::new("vec", vec![element.clone()]);
                (
                    Value::new(format!("{}{{}}", cpp(&ty)?), ty),
                    element.clone(),
                )
            };
            let mut guarded = protected.clone();
            guarded.extend(source.origins.iter().cloned());
            let order = self.input_order(scope, compare, element, kind, &guarded)?;
            // Bind the source before capturing the comparator. The heap owns
            // the comparison and all the values after this expression exits.
            let rows = scope.fresh("tmp");
            let cmp = scope.fresh("tmp");
            let array = priority_array(scope, &source.ty, incoming, &result, &rows)?;
            let check = finite(&self.records, scope, element, "value");
            let validate = if check.is_empty() {
                String::new()
            } else {
                format!("for (const auto& value : values) {{ {check} }} ")
            };
            let code = format!(
                "([&]() {{ auto&& {rows} = {}; auto&& {cmp} = {}; return ([&]() {{ auto values = {array}; {validate}return {}({cmp}, std::move(values)); }}()); }}())",
                source.code,
                order.code,
                cpp(&result)?
            );
            return Ok(Value::new(code, result));
        }
        if let Some((source, incoming)) = input {
            initial(&self.records, scope, &source, incoming, result)
        } else if matches!(node.kind, E::DefaultInit) {
            // In a braced declaration the type is already on the left.
            Ok(Value::new("{}", result))
        } else {
            Ok(Value::new(format!("{}{{}}", cpp(&result)?), result))
        }
    }

    pub(super) fn emplace_value(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        container: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let kind = &container.name;
        let element = &container.args[0];
        let (name, args) = if matches!(node.kind, E::DirectInit { .. }) {
            if !matches!(element.name.as_str(), "pair" | "tuple" | "Point")
                && !element.name.starts_with("record:")
            {
                return Err(Diagnostic::new(format!(
                    "{kind}.push({{...}}) は pair・tuple・Point・構造体の要素に使ってください"
                ))
                .at(node.site));
            }
            ("push", node.args.as_slice())
        } else if let E::Call { name, .. } = node.kind {
            let start = if name == "emplace_at" { 2 } else { 1 };
            (name, &node.args[start..])
        } else {
            return Err(unsupported("emplace arguments"));
        };
        let ty = cpp(element)?;
        if args.is_empty() {
            return Ok(Value::new(
                format!("std::type_identity_t<{ty}>{{}}"),
                element.clone(),
            ));
        }
        let fields = if let Some(record) = element.name.strip_prefix("record:") {
            let info = self.records.get(record)?;
            if args.len() != info.fields.len() {
                return Err(Diagnostic::new(format!(
                    "{record}には宣言順に{}個の値が必要です",
                    info.fields.len()
                ))
                .at(node.site));
            }
            // No constructor token is present at the emplace or push site.
            info.fields.iter().map(|field| field.ty.clone()).collect()
        } else if element.name == "Point" && (args.len() != 1 || name == "push") {
            vec![
                element.args[0].clone();
                element.args[1]
                    .name
                    .parse()
                    .map_err(|_| unsupported("Point size"))?
            ]
        } else if matches!(element.name.as_str(), "pair" | "tuple") {
            element.args.clone()
        } else {
            let [arg] = args else {
                return Err(Diagnostic::new(format!(
                    "{kind} の {name} には要素の値を1つ渡してください"
                ))
                .at(node.site));
            };
            let value = self.expr(scope, arg, Some(element), protected)?;
            return element_cast(scope, value, element).map_err(|e| e.at(arg.site));
        };
        if args.len() != fields.len() {
            return Err(Diagnostic::new(format!(
                "{kind} の {name} には要素を構成する {} 個の値が必要です",
                fields.len()
            ))
            .at(node.site));
        }
        let mut parts = Vec::with_capacity(fields.len());
        for (arg, field) in args.iter().zip(fields) {
            let value = self.expr(scope, arg, Some(&field), protected)?;
            parts.push(element_cast(scope, value, &field).map_err(|e| e.at(arg.site))?);
        }
        snapshots(scope, &parts, element.clone(), |ns| {
            format!("{ty}{{{}}}", ns.join(", "))
        })
    }

    pub(super) fn adaptor_range(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        receiver.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let protected = &guarded;
        let native_heap = receiver.ty.name == kuma_syntax::cpp23::OPAQUE_TYPE;
        let kind = if native_heap {
            "priority_queue"
        } else {
            &receiver.ty.name
        };
        let priority = native_heap || heap(kind);
        let source = if native_heap {
            let view = self.expr(scope, arg, None, protected)?;
            if !matches!(
                view.ty.name.as_str(),
                "enumerate_view" | "zip_view" | "product_view"
            ) {
                return Err(Diagnostic::new("Kumaのビューを指定してください").at(arg.site));
            }
            view
        } else {
            let element = &receiver.ty.args[0];
            if !priority && element.is_integer() && matches!(arg.kind, E::Array) {
                self.checked_integer_literal(scope, arg, element, protected)?
            } else {
                let hint = (matches!(arg.kind, E::Array)
                    && (arg.args.is_empty() || !element.is_integer()))
                .then(|| Type::new("vec", vec![element.clone()]));
                self.expr(scope, arg, hint.as_ref(), protected)?
            }
        };
        if !dictionary::source_type(&source.ty) {
            return Err(Diagnostic::new(format!(
                "{kind}.push_range には走査できる列を渡してください"
            ))
            .at(arg.site));
        }
        let recv = scope.fresh(kind);
        let item = scope.fresh("element");
        let incoming = source.ty.loop_element().map_err(|e| e.at(arg.site))?;
        let element = receiver.ty.args.first().unwrap_or(&incoming);
        let batch_conversion =
            incoming.is_integer() && element.is_integer() && &incoming != element;
        let cast = element_cast(scope, Value::new(&item, incoming.clone()), element)
            .map_err(|e| e.at(arg.site))?
            .code;
        let actual = rows(&source);
        let body = if !priority && !batch_conversion {
            format!("for (const auto& {item} : ({actual})) {recv}.push({cast});")
        } else {
            let batch = scope.fresh("adaptor_batch");
            let copied = scope.fresh("adaptor_element");
            let (check, append) = if priority {
                scope.effects.add("HEAP_BATCH");
                (
                    finite(&self.records, scope, element, &copied),
                    format!("::kuma_rt::append_checked_heap({recv}, {batch});"),
                )
            } else {
                (
                    String::new(),
                    format!("for (const auto& {item} : {batch}) {recv}.push({item});"),
                )
            };
            let ty = cpp(element)?;
            format!(
                "std::vector<{ty}> {batch}; for (const auto& {item} : ({actual})) {{ {ty} {copied} = {cast}; {check}{batch}.push_back(std::move({copied})); }} {append}"
            )
        };
        let call = if native_heap {
            // The real queue (including its comparator) stays in C++.
            // append_checked_heap accepts only its exact value_type.
            let params = scope.fresh("heap_types");
            format!(
                "([&]<class... {params}>(::std::priority_queue<{params}...>& {recv}) {{ {body} }}({}))",
                receiver.code
            )
        } else {
            format!("([&]() {{ auto&& {recv} = {}; {body} }}())", receiver.code)
        };
        Ok(Value::new(call, Type::named("void")))
    }

    pub(super) fn adaptor_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, named) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, .. } => (*name, true),
            _ => return Err(unsupported("adaptor method")),
        };
        let args = node
            .args
            .get(1..)
            .ok_or_else(|| unsupported("adaptor receiver"))?;
        let kind = receiver.ty.name.as_str();
        if name == "clear" {
            return Err(Diagnostic::new("この操作はコンテナに使ってください"));
        }
        if name == "push_range" {
            if args.len() != 1 || named {
                return Err(Diagnostic::new(format!(
                    "{kind}.push_range(列) と書いてください"
                )));
            }
            return self.adaptor_range(scope, &args[0], receiver, protected);
        }
        let element = &receiver.ty.args[0];
        if heap(kind) && name == "popv" {
            if !args.is_empty() || named {
                return Err(Diagnostic::new(format!(
                    "{kind} の popv は引数を取りません"
                )));
            }
            receiver.writable_in(scope, protected)?;
            return ordered_with_borrow(
                scope,
                std::slice::from_ref(receiver),
                element.clone(),
                true,
                |ns| {
                    format!(
                        "([&]() {{ if ({0}.empty()) throw std::out_of_range(\"popv: empty\"); return ::popv({0}); }}())",
                        ns[0]
                    )
                },
            );
        }
        let wrong_arity = named || (name != "emplace" && args.len() != usize::from(name == "push"));
        let invalid_read = match name {
            "top" => kind == "queue",
            "front" | "back" => kind != "queue",
            _ => false,
        };
        if !matches!(
            name,
            "size" | "empty" | "top" | "front" | "back" | "pop" | "popv" | "push" | "emplace"
        ) || heap(kind) && invalid_read
        {
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        }
        if wrong_arity || invalid_read {
            return Err(Diagnostic::new(if heap(kind) {
                format!("{kind} の {name} の引数を確認してください")
            } else {
                format!("{kind} の {name} の呼び出しを確認してください")
            }));
        }
        let recv = (!heap(kind)).then(|| scope.fresh(kind));
        if matches!(name, "push" | "emplace" | "pop" | "popv") {
            receiver.writable_in(scope, protected)?;
        }
        let builds =
            name == "emplace" || name == "push" && matches!(args[0].kind, E::DirectInit { .. });
        let mut values = Vec::new();
        if matches!(name, "push" | "emplace") {
            let mut guarded = protected.clone();
            guarded.extend(receiver.origins.iter().cloned());
            let value = if builds {
                self.emplace_value(
                    scope,
                    if name == "push" { &args[0] } else { node },
                    &receiver.ty,
                    &guarded,
                )?
            } else {
                let arg = &args[0];
                let value = self.expr(scope, arg, (!heap(kind)).then_some(element), &guarded)?;
                element_cast(scope, value, element).map_err(|e| e.at(arg.site))?
            };
            values.push(value);
        }
        let result = match name {
            "push" | "emplace" | "pop" => Type::named("void"),
            "empty" => Type::named("bool"),
            "size" => Type::named("i64"),
            _ => element.clone(),
        };
        let recv = recv.unwrap_or_else(|| scope.fresh(kind));
        let check = if matches!(name, "pop" | "popv" | "front" | "back" | "top") {
            format!("if ({recv}.empty()) throw std::out_of_range(\"{kind}: empty\"); ")
        } else {
            String::new()
        };
        let code = if heap(kind) {
            let prefix = if result.name == "void" { "" } else { "return " };
            let tail = dictionary::ordered_keys(
                scope,
                &values,
                result.clone(),
                scope.observing && !builds,
                |scope, ns| {
                    if name == "size" {
                        return format!(
                            "([&]() {{ if ({recv}.size() > static_cast<size_t>(std::numeric_limits<long long>::max())) throw std::length_error(\"{kind}: size too large\"); return static_cast<long long>({recv}.size()); }}())"
                        );
                    }
                    let check = if let Some(key) = ns.first() {
                        finite(&self.records, scope, element, key)
                    } else {
                        check
                    };
                    let call = if builds {
                        format!("{recv}.push(std::move({}))", ns[0])
                    } else {
                        format!("{recv}.{name}({})", ns.join(", "))
                    };
                    format!("([&]() {{ {check}{prefix}{call}; }}())")
                },
            )?;
            format!(
                "([&]() {{ auto&& {recv} = {}; {prefix}{}; }}())",
                receiver.code, tail.code
            )
        } else {
            let body = match name {
                "push" | "emplace" => {
                    let arg = scope.fresh("element");
                    format!(
                        "{} {arg} = {}; {recv}.push(std::move({arg}));",
                        cpp(element)?,
                        values[0].code
                    )
                }
                "pop" => format!("{recv}.pop();"),
                "popv" => {
                    let out = scope.fresh("element");
                    let peek = if kind == "queue" { "front" } else { "top" };
                    format!(
                        "{} {out} = {recv}.{peek}(); {recv}.pop(); return {out};",
                        cpp(element)?
                    )
                }
                "size" => format!(
                    "if (std::cmp_greater({recv}.size(), std::numeric_limits<long long>::max())) throw std::length_error(\"{kind}: size too large\"); return static_cast<long long>({recv}.size());"
                ),
                _ => format!("return {recv}.{name}();"),
            };
            format!(
                "([&]() -> {} {{ auto&& {recv} = {}; {check}{body} }}())",
                cpp(&result)?,
                receiver.code
            )
        };
        Ok(Value::new(code, result))
    }
}
