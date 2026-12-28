//! Shaped, container and line-extraction readers.
use super::{
    Checker, Result, adaptors,
    projections::{KeyOrder, accepts_key, check_key_work},
    reads::ReadType,
};
use crate::{
    Diagnostic, Location, Type,
    annotation::{heap_key, parse_type_with_records},
    input,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

enum Reader {
    Shaped(usize),
    Container(&'static str),
    Extra(&'static str),
    Priority,
    Line,
}

fn reader(name: &str) -> Option<Reader> {
    use Reader::*;
    Some(match name {
        "in_vector" | "in_vi" | "in_rows" => Shaped(1),
        "in_mat" => Shaped(2),
        "in_mat3" => Shaped(3),
        "in_deque" => Container("deque"),
        "in_queue" => Container("queue"),
        "in_stack" => Container("stack"),
        "in_minpq" => Container("min_heap"),
        "in_maxpq" | "in_pq" => Container("max_heap"),
        "in_set" => Container("set"),
        "in_map" => Container("dict"),
        "in_list_seq" => Container("list"),
        "in_uset" => Extra("unordered_set"),
        "in_umset" => Extra("unordered_multiset"),
        "in_umap" => Extra("unordered_map"),
        "in_ummap" => Extra("unordered_multimap"),
        "in_mset" => Extra("multiset"),
        "in_mmap" => Extra("multimap"),
        "in_setpq" => Priority,
        "getline_vec" | "getline_into" => Line,
        _ => return None,
    })
}

pub(crate) fn handles(name: &str) -> bool {
    reader(name).is_some()
}

struct ReadCall<'a> {
    name: &'a str,
    site: Location,
    args: &'a [Expr<'a>],
    types: &'a [&'a str],
    options: Vec<(&'a str, &'a Expr<'a>)>,
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn dimension(code: &str) -> String {
    format!("::kuma_rt::checked_input_dimension({code})")
}

fn stock_reader(scope: &mut Scope, feature: &'static str) {
    scope.effects.add(feature);
    scope.effects.add("STOCK_READ");
    scope.effects.add("STOCK_INPUT_DIMENSION");
}

impl Checker<'_> {
    pub(super) fn read_extra(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let site = node.site;
        let args = node.args.as_slice();
        let call = match &node.kind {
            E::Call { name, types, .. } => ReadCall {
                name,
                site,
                args,
                types,
                options: vec![],
            },
            E::KeywordCall { name, keywords, .. } => ReadCall {
                name,
                site,
                args,
                types: &[],
                options: keywords.iter().map(|(k, v)| (*k, v)).collect(),
            },
            E::TypedOptions {
                name,
                types,
                keywords,
                ..
            } => {
                let n = args
                    .len()
                    .checked_sub(keywords.len())
                    .ok_or_else(|| unsupported("input keyword arity"))?;
                let (args, values) = args.split_at(n);
                ReadCall {
                    name,
                    site,
                    args,
                    types,
                    options: keywords.iter().copied().zip(values).collect(),
                }
            }
            _ => return Err(unsupported("reader")),
        };
        let kind = reader(call.name).ok_or_else(|| unsupported(call.name))?;
        if scope
            .find(call.name)
            .is_some_and(|s| s.ty.name != "function")
        {
            scope.record_use(call.name, node.site);
            if !call.types.is_empty() && matches!(kind, Reader::Priority | Reader::Extra(_)) {
                return Err(Diagnostic::new("この呼び出しの明示型引数は未対応です"));
            }
            return Err(Diagnostic::new(format!(
                "{} は関数として呼び出せません",
                call.name
            )));
        }
        if !call.options.is_empty()
            && !matches!(
                kind,
                Reader::Priority | Reader::Extra(_) | Reader::Container("max_heap")
            )
        {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        let mut value = match kind {
            Reader::Line => return self.getline_split(scope, &call, protected),
            Reader::Shaped(rank) => self.read_shaped(scope, &call, rank, protected)?,
            Reader::Container(kind) => self.read_container(scope, &call, kind, false, protected)?,
            Reader::Extra(kind) => self.read_container(scope, &call, kind, true, protected)?,
            Reader::Priority => self.read_priority(scope, &call, protected)?,
        };
        value.code = input::guard(self.options.filename, site, &value.code);
        Ok(value)
    }

    fn read_types(&self, scope: &mut Scope, types: &[&str]) -> Result<Vec<Type>> {
        types
            .iter()
            .map(|text| {
                let ty = parse_type_with_records(text, self.records.names())?;
                // Compiler annotations check nested key contracts before the
                // outer reader checks whether it accepts this container.
                let mut pending = vec![&ty];
                while let Some(t) = pending.pop() {
                    match t.name.as_str() {
                        "setpq" => {
                            check_key_work(&self.records, &t.args[0])?;
                            if !self.can_order(&t.args[0]) {
                                return Err(Diagnostic::new(
                                    "setpq の要素型には比較できる所有値を使ってください",
                                )
                                .with_code("KUMA_SYNTAX"));
                            }
                        }
                        "multiset" | "multimap" | "unordered_set" | "unordered_multiset"
                        | "unordered_map" | "unordered_multimap" => {
                            self.extra_input_key(&t.name, &t.args[0])?;
                        }
                        _ => {}
                    }
                    pending.extend(t.args.iter().rev());
                }
                scope.effects.annotation(&ty);
                Ok(ty)
            })
            .collect()
    }

    fn read_shaped(
        &mut self,
        scope: &mut Scope,
        call: &ReadCall<'_>,
        rank: usize,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, args, types) = (call.name, call.args, call.types);
        let element = match name {
            "in_vi" => {
                if !types.is_empty() || args.len() != 1 {
                    return Err(Diagnostic::new("in_vi(n) と書いてください"));
                }
                Type::named("i32")
            }
            "in_rows" => {
                if args.len() != 1 {
                    return Err(Diagnostic::new("in_rows<Ts...>(n) と書いてください"));
                }
                Type::new("tuple", self.read_types(scope, types)?)
            }
            _ => {
                if types.len() != 1 || !(rank..=rank + 1).contains(&args.len()) {
                    let hint = ["n", "n, m", "n, m, k"][rank - 1];
                    return Err(Diagnostic::new(format!(
                        "{name}<T>({hint}[, base]) と書いてください"
                    )));
                }
                self.read_types(scope, types)?.remove(0)
            }
        };
        let mode = self.read_type(scope, &element)?;
        if matches!(mode, ReadType::Invalid | ReadType::Existing) {
            return Err(Diagnostic::new(format!(
                "{name} の要素型には入力できる固定形状の型を使ってください"
            )));
        }
        if mode == ReadType::Stock {
            scope.effects.add("STOCK_READ");
            scope.effects.add("STOCK_INPUT_DIMENSION");
            if rank <= 2 {
                scope.effects.add("STOCK_VECTOR");
            }
            if rank == 2 {
                scope.effects.add("STOCK_MATRIX");
            }
        }
        let dims = args
            .iter()
            .map(|a| self.expr(scope, a, None, protected))
            .collect::<Result<Vec<_>>>()?;
        if dims.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の寸法には整数を渡してください"
            )));
        }
        let ty = cpp(&element)?;
        let result = (0..rank).fold(element, |t, _| Type::new("vec", vec![t]));
        snapshots(scope, &dims, result, |names| {
            let mut sizes = names[..rank]
                .iter()
                .map(|n| dimension(n))
                .collect::<Vec<_>>();
            if let Some(base) = names.get(rank) {
                sizes.push(format!("::kuma_rt::checked_input_padding({base})"));
            }
            let read = ["read_vec", "read_mat", "read_mat3"][rank - 1];
            format!("::kuma_rt::{read}<{ty}>({})", sizes.join(", "))
        })
    }

    fn getline_split(
        &mut self,
        scope: &mut Scope,
        call: &ReadCall<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = call.name;
        let into = name == "getline_into";
        if call.args.len() > 1 || call.types.len() > 1 || (into && call.types.is_empty()) {
            let t = if into { "C" } else { "T" };
            return Err(Diagnostic::new(format!(
                "{name}<{t}>([区切り文字]) と書いてください"
            )));
        }
        let specified = self
            .read_types(scope, call.types)?
            .pop()
            .unwrap_or_else(|| Type::named("string"));
        let result = if into {
            specified
        } else {
            Type::new("vec", vec![specified])
        };
        let kind = result.name.as_str();
        let item = match kind {
            "string" => Type::named("char"),
            "vec" | "deque" | "list" | "set" | "multiset" | "min_heap" | "max_heap" | "setpq"
            | "unordered_set" | "unordered_multiset" | "queue" | "stack" => result.args[0].clone(),
            _ => {
                return Err(Diagnostic::new(format!(
                    "{name} の出力型には文字列・配列・deque・list・集合・キュー・スタック・ヒープを使ってください"
                )));
            }
        };
        if !item.is_number()
            && !matches!(item.name.as_str(), "bool" | "char" | "string")
            && !item.is_modint()
        {
            return Err(Diagnostic::new(format!(
                "{name} の要素型にはスカラーまたはmodintを使ってください"
            )));
        }
        if item.is_modint() && !matches!(kind, "vec" | "list" | "deque" | "queue" | "stack") {
            return Err(Diagnostic::new(format!(
                "{name} でmodintを受け取る出力型には配列・list・deque・キュー・スタックを使ってください"
            )));
        }
        let mut values = Vec::new();
        if let Some(arg) = call.args.first() {
            let value = self.expr(scope, arg, None, protected)?;
            if value.ty.name != "char" {
                return Err(Diagnostic::new(format!(
                    "{name} のこの引数には char を指定してください"
                ))
                .at(arg.site));
            }
            values.push(value);
        }
        let line = input::guard(
            self.options.filename,
            call.site,
            "::kuma_rt::read_line_after_whitespace()",
        );
        let out = cpp(&result)?;
        let element = cpp(&item)?;
        snapshots(scope, &values, result.clone(), |ns| {
            let args = if let Some(sep) = ns.first() {
                format!("{line}, {sep}")
            } else {
                line
            };
            if item.is_modint() {
                let converted = if matches!(kind, "queue" | "stack") {
                    format!("{out}(std::deque<{element}>(integers.begin(), integers.end()))")
                } else {
                    format!("{out}(integers.begin(), integers.end())")
                };
                return format!(
                    "([&]() {{ auto integers = ::split<long long>({args}); return {converted}; }}())"
                );
            }
            if item.name == "f64" {
                match kind {
                    "min_heap" | "max_heap" => {
                        return format!(
                            "::kuma_rt::make_checked_heap<{out}>(::split<double>({args}))"
                        );
                    }
                    "setpq" => {
                        return format!(
                            "::kuma_rt::make_setpq<double>(::split<double>({args}), {{}})"
                        );
                    }
                    "set" | "multiset" | "unordered_set" | "unordered_multiset" => {
                        return format!(
                            "([&]() {{ auto values = ::split<double>({args}); for (const double value : values) ::ac_detail::validate_ordered_finite(value); return {out}(values.begin(), values.end()); }}())"
                        );
                    }
                    _ => {}
                }
            }
            format!("::split_into<{out}>({args})")
        })
    }

    /// A priority queue keeps its comparator after expression evaluation.
    /// Captured values therefore become immutable snapshots. The usual
    /// immediate-call callback would retain references to caller locals.
    pub(super) fn input_order(
        &mut self,
        scope: &mut Scope,
        comparison: &Expr<'_>,
        element: &Type,
        owner: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let params = [element.clone(), element.clone()];
        let invalid =
            Diagnostic::new("compare には2引数の比較関数を使ってください").at(comparison.site);
        let (code, returned) = if self.is_local_arrow(scope, comparison) {
            let closure = if comparison.is_arrow() {
                let closure = self.validate_arrow(scope, comparison)?;
                self.record(comparison, &Value::new("", Type::named("function")));
                closure
            } else {
                let value = self.expr(scope, comparison, None, protected)?;
                self.local_value(scope, comparison, &value)?
            };
            let mut snapshot = (*closure).clone();
            let mut initializers = Vec::new();
            for symbol in snapshot.captures.values_mut() {
                if symbol.ty.name == "function" && self.closures.get(&symbol.code).is_none() {
                    continue;
                }
                check_key_work(&self.records, &symbol.ty)?;
                if !super::spread::equality(&self.records, &symbol.ty, false)
                    || self.transient_capture(&symbol.ty)
                {
                    return Err(Diagnostic::new(format!(
                        "{owner} の比較関数は法変更に依存しない所有値を捕捉してください"
                    ))
                    .at(comparison.site));
                }
                let copied = scope.fresh("comparison_capture");
                initializers.push(format!("{copied} = {}", symbol.code));
                symbol.code = copied;
                symbol.definition = None;
                symbol.origins.clear();
                symbol.readonly = true;
                symbol.iterator_owner = None;
                symbol.case_constant = None;
                symbol.dictionary_entry = false;
            }
            // The common capture table currently discards source visitation
            // order. Never silently number several snapshots in lexical order.
            if initializers.len() > 1 {
                return Err(unsupported("multiple input comparator snapshots").at(comparison.site));
            }
            let (code, result) =
                self.apply_callback(scope, &snapshot, &params, protected, Some(0))?;
            let body = code
                .strip_prefix("[&]")
                .ok_or_else(|| unsupported("input comparison lambda"))?;
            (format!("[{}]{body}", initializers.join(", ")), result)
        } else {
            self.order_callback(scope, comparison, &params, protected, true, invalid)?
        };
        if returned.name != "bool" {
            return Err(
                Diagnostic::new(format!("{owner} の比較関数は bool を返してください"))
                    .at(comparison.site),
            );
        }
        let ty = cpp(element)?;
        Ok(Value::new(
            format!("::kuma_rt::SetPriorityOrder<{ty}>{{false, {code}}}"),
            Type::named("function"),
        ))
    }

    fn transient_capture(&self, ty: &Type) -> bool {
        if let Some(record) = ty.name.strip_prefix("record:") {
            return self
                .records
                .get(record)
                .is_ok_and(|r| r.fields.iter().any(|f| self.transient_capture(&f.ty)));
        }
        matches!(ty.name.as_str(), "dynamic_modint" | "optional")
            || ty.args.iter().any(|t| self.transient_capture(t))
    }

    fn extra_input_key(&self, kind: &str, key: &Type) -> Result<()> {
        if kind.starts_with("unordered_") {
            let point = key.name == "Point"
                && matches!(key.args[0].name.as_str(), "i32" | "i64" | "u32" | "u64");
            if !(point
                || key.is_numeric()
                || matches!(key.name.as_str(), "string" | "char" | "bool"))
            {
                return Err(Diagnostic::new(format!(
                    "{kind} のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください"
                )));
            }
        } else {
            check_key_work(&self.records, key)?;
            if !self.can_order(key) {
                return Err(Diagnostic::new(format!(
                    "{kind} のキー型には比較できる所有値を使ってください"
                )));
            }
        }
        Ok(())
    }

    fn read_container(
        &mut self,
        scope: &mut Scope,
        call: &ReadCall<'_>,
        kind: &str,
        extra: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = call.name;
        let arity = if matches!(
            kind,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        ) {
            2
        } else {
            1
        };
        let compare = matches!(call.options.as_slice(), [("compare", _)]) && kind == "max_heap";
        if extra {
            if !call.options.is_empty()
                || call.args.len() > 1
                || (!call.types.is_empty() && call.types.len() != arity)
            {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数と引数を確認してください"
                )));
            }
        } else if call.types.len() != arity
            || call.args.len() != 1
            || (!call.options.is_empty() && !compare)
        {
            let params = if arity == 2 { "K, V" } else { "T" };
            return Err(Diagnostic::new(format!(
                "{name}<{params}>(n) と書いてください"
            )));
        }
        let elements = self.read_types(scope, call.types)?;
        if elements.len() != arity || call.args.len() != 1 {
            return Err(Diagnostic::new(format!(
                "{name} には要素型と読み取る件数を指定してください"
            )));
        }
        let arg = &call.args[0];
        // The extra associative aliases evaluate the count before validating
        // the payload. Ordinary aliases check the key and payload first.
        let count = if extra {
            Some(self.expr(scope, arg, None, protected)?)
        } else {
            None
        };
        let mut stock = true;
        let bad_extra = || {
            Diagnostic::new(format!(
                "{name} には入力できる要素型と整数の件数を使ってください"
            ))
        };
        if count.as_ref().is_some_and(|v| !v.ty.is_integer()) {
            return Err(bad_extra());
        }
        for ty in &elements {
            match self.read_type(scope, ty)? {
                ReadType::Stock => {}
                ReadType::Fixed => stock = false,
                _ if extra => return Err(bad_extra()),
                _ => {
                    return Err(Diagnostic::new(format!(
                        "{name} の要素型には入力できる固定形状の型を使ってください"
                    )));
                }
            }
        }
        let result = Type::new(kind, elements);
        let key = &result.args[0];
        let heap = matches!(kind, "max_heap" | "min_heap");
        let associative = extra || matches!(kind, "set" | "dict");
        if extra {
            self.extra_input_key(kind, key)?;
        } else if heap || associative {
            check_key_work(&self.records, key)?;
            let valid = if heap {
                heap_key(key, |record| {
                    self.records
                        .get(record)
                        .ok()
                        .map(|r| r.fields.iter().map(|f| &f.ty).collect())
                })
            } else {
                accepts_key(&self.records, key, KeyOrder::Plain)
                    || accepts_key(&self.records, key, KeyOrder::Collection)
            };
            if !valid {
                return Err(Diagnostic::new(format!(
                    "{name} の要素またはキーには対応する所有値を使ってください"
                )));
            }
        }
        let count = match count {
            Some(v) => v,
            None => self.expr(scope, arg, None, protected)?,
        };
        if !count.ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} の要素数には整数を指定してください")).at(arg.site),
            );
        }
        if kind == "max_heap" {
            scope.effects.add("HEAP_ORDER");
        }
        if compare {
            if stock {
                stock_reader(scope, "STOCK_VECTOR");
            }
            let mut guarded = protected.clone();
            guarded.extend(count.origins.iter().cloned());
            let order = self.input_order(scope, call.options[0].1, key, name, &guarded)?;
            let ty = cpp(key)?;
            let out = cpp(&result)?;
            // Python allocates both ordered arguments before expanding
            // nested validation, which can allocate more temporaries.
            let initial = scope.fresh("tmp");
            let compare = scope.fresh("tmp");
            let size = dimension(&initial);
            let check = adaptors::finite(&self.records, scope, key, "value");
            let validate = if check.is_empty() {
                String::new()
            } else {
                format!("for (const auto& value : values) {{ {check} }} ")
            };
            let code = format!(
                "([&]() {{ auto&& {initial} = {}; auto&& {compare} = {}; return ([&]() {{ auto values = ::kuma_rt::read_vec<{ty}>({size}); {validate}return {out}({compare}, std::move(values)); }}()); }}())",
                count.code, order.code
            );
            return Ok(Value::new(code, result));
        }
        let validate = if heap || (associative && !kind.starts_with("unordered_")) {
            self.reader_validation(scope, key, if extra { "key" } else { "value" }, heap)
        } else {
            String::new()
        };
        let reader = if associative {
            if stock {
                stock_reader(scope, "STOCK_ASSOCIATIVE_READ");
            }
            "read_counted_associative"
        } else {
            if stock {
                stock_reader(scope, "STOCK_LINEAR_CONTAINER_READ");
            }
            "read_linear_container"
        };
        let size = dimension(&count.code);
        let ty = cpp(&result)?;
        Ok(Value::new(
            format!("::kuma_rt::{reader}<{ty}>({size}{validate})"),
            result,
        ))
    }

    pub(super) fn reader_validation(
        &self,
        scope: &mut Scope,
        ty: &Type,
        key: &str,
        heap: bool,
    ) -> String {
        if accepts_key(&self.records, ty, KeyOrder::Plain) {
            // Ordinary products (including pairs of floats) use the one
            // generic validator only for heaps. Nested keys walk each leaf.
            if heap && !adaptors::finite(&self.records, scope, ty, key).is_empty() {
                return ", [](const auto& value) { ::ac_detail::validate_ordered_finite(value); }"
                    .into();
            }
            return String::new();
        }
        let check = adaptors::finite(&self.records, scope, ty, key);
        if check.is_empty() {
            String::new()
        } else {
            format!(", [](const auto& {key}) {{ {check} }}")
        }
    }

    pub(super) fn setpq_order(
        &mut self,
        scope: &mut Scope,
        options: &[(&str, &Expr<'_>)],
        element: &Type,
        owner: &str,
        guarded: &BTreeSet<String>,
    ) -> Result<Value> {
        let direction = match options {
            [("compare", comparison)] => {
                return self.input_order(scope, comparison, element, owner, guarded);
            }
            [("min_first", expr)] => {
                let value = self.expr(scope, expr, None, guarded)?;
                if value.ty.name != "bool" {
                    return Err(Diagnostic::new("min_first には bool を使ってください"));
                }
                value.code
            }
            [] => "false".into(),
            _ => return Err(unsupported("priority option")),
        };
        let ty = cpp(element)?;
        Ok(Value::new(
            format!("::kuma_rt::SetPriorityOrder<{ty}>{{{direction}}}"),
            Type::named("function"),
        ))
    }

    fn read_priority(
        &mut self,
        scope: &mut Scope,
        call: &ReadCall<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if call.args.len() != 1
            || call.types.len() != 1
            || !matches!(call.options.as_slice(), [] | [("min_first" | "compare", _)])
        {
            return Err(Diagnostic::new("in_setpq の型指定と引数を確認してください"));
        }
        let result = Type::new("setpq", self.read_types(scope, call.types)?);
        let element = &result.args[0];
        let source = self.expr(scope, &call.args[0], None, protected)?;
        if !source.ty.is_integer()
            || matches!(
                self.read_type(scope, element)?,
                ReadType::Invalid | ReadType::Existing
            )
        {
            return Err(Diagnostic::new(
                "in_setpq<T>(n) には入力できる要素型と整数の件数を使ってください",
            ));
        }
        check_key_work(&self.records, element)?;
        if !self.can_order(element) {
            return Err(Diagnostic::new(
                "setpq の要素型には比較できる所有値を使ってください",
            ));
        }
        let ty = cpp(element)?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let order = self.setpq_order(scope, &call.options, element, call.name, &guarded)?;
        stock_reader(scope, "SETPQ");
        scope.effects.add("HEAP_ORDER");
        let validate = self.reader_validation(scope, element, "key", false);
        ordered_with_borrow(scope, &[source, order], result, true, |ns| {
            let size = dimension(&ns[0]);
            let order = &ns[1];
            format!(
                "::kuma_rt::read_setpq_with<{ty}>({size}, {order}, [] {{ return ::kuma_rt::read<{ty}>(); }}{validate})"
            )
        })
    }
}
