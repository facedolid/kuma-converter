//! Typed map and hash-container operations on borrowed receivers.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::{self, hash_growth, try_ordered_keys},
    ordered_set::from_sequence,
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn with_buckets(scope: &mut Scope, ty: &Type, n: Value) -> Result<Value> {
    let storage = cpp(ty)?;
    scope.effects.add("STOCK_VECTOR_INDEX");
    Ok(Value::new(
        format!(
            "{storage}(::kuma_rt::checked_vector_index({}, {storage}{{}}.max_bucket_count(), true, \"bucket count out of range\"))",
            n.code
        ),
        ty.clone(),
    ))
}

fn is_map(name: &str) -> bool {
    matches!(name, "multimap" | "unordered_map" | "unordered_multimap")
}

pub(super) fn extra(name: &str) -> bool {
    is_map(name) || matches!(name, "multiset" | "unordered_set" | "unordered_multiset")
}

pub(super) fn associative(kind: &str) -> bool {
    matches!(kind, "dict" | "set") || extra(kind)
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => (name, method),
        _ => return false,
    };
    if !method {
        if scope.find(name).is_some() {
            return false;
        }
        if name != "contains" {
            return is_map(name) || name == "get_or";
        }
    }
    if matches!(
        name,
        "lower_bound" | "upper_bound" | "equal_range" | "extract" | "merge"
    ) {
        return node.args.first().is_some_and(|owner| {
            matches!(name, "equal_range" | "extract")
                || super::utility::declared_type(scope, owner)
                    .is_some_and(|ty| associative(&ty.name))
                || matches!(owner.kind, E::Call { name, method:false,.. } if associative(name))
        });
    }
    if !bucket_method(name)
        && !matches!(
            name,
            "size"
                | "empty"
                | "clear"
                | "insert"
                | "erase"
                | "erase_one"
                | "contains"
                | "count"
                | "values"
                | "at"
                | "get"
                | "reserve"
        )
    {
        return false;
    }
    let Some(owner) = node.args.first() else {
        return false;
    };
    match &owner.kind {
        E::Name(id) => scope.find(id).is_some_and(|s| extra(&s.ty.name)),
        E::Call {
            name,
            method: false,
            ..
        } => {
            (extra(name)
                || matches!(
                    *name,
                    "in_uset" | "in_umset" | "in_mset" | "in_mmap" | "in_umap" | "in_ummap"
                ))
                && scope.find(name).is_none()
        }
        E::Resolved(value) => extra(&value.0.ty.name),
        _ => false,
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn bucket_method(name: &str) -> bool {
    matches!(
        name,
        "bucket_count"
            | "max_bucket_count"
            | "bucket_size"
            | "bucket"
            | "load_factor"
            | "max_load_factor"
            | "rehash"
    )
}

impl Checker<'_> {
    /// Braces are ordered element initializers. A same-type copy must keep the
    /// original hash policy, so recognize it before converting a row sequence.
    pub(super) fn direct_associative(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        braced: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let kind = ty.name.as_str();
        let key = &ty.args[0];
        let mapped = ty.args.get(1);
        if !braced {
            let [arg] = node.args.as_slice() else {
                return Err(Diagnostic::new(format!(
                    "{kind} の型引数と引数を確認してください"
                )));
            };
            let row = if mapped.is_some() {
                Type::new("tuple", ty.args.clone())
            } else {
                key.clone()
            };
            let hint = Type::new("vec", vec![row]);
            let source = self.expr_with_copy(scope, arg, Some(&hint), Some(ty), protected)?;
            if &source.ty == ty {
                source.ty.owned(false).map_err(|e| e.at(arg.site))?;
                return Ok(source);
            }
            if kind.starts_with("unordered_") && source.ty.is_integer() {
                return with_buckets(scope, ty, source);
            }
            // The single-sequence shorthand belongs to Kuma declarations.
            // A qualified constructor expression needs a copy or a range.
            if matches!(node.kind, E::StandardInit { .. }) {
                return Err(
                    Diagnostic::new(format!("{kind} のコピー元は同じ型にしてください"))
                        .at(arg.site),
                );
            }
            let call = Expr {
                site: node.site,
                kind: E::Call {
                    name: kind,
                    types: vec![],
                    method: false,
                },
                args: vec![super::reference::resolved(arg.site, source)],
            };
            return match kind {
                "dict" => self.dictionary(scope, &call, kind, &[], Some(ty), protected),
                "set" | "multiset" => self.ordered_set(scope, &call, Some(ty), protected),
                "unordered_set" | "unordered_multiset" => {
                    self.hash_set(scope, &call, Some(ty), protected)
                }
                _ => self.construct_entries(scope, &call, kind, ty.args.clone(), protected),
            };
        }
        if kind.starts_with("unordered_") {
            key.check_hash_key(kind)?;
        } else {
            check_key_work(&self.records, key)?;
            if !(accepts_key(&self.records, key, KeyOrder::Optional)
                || accepts_key(&self.records, key, KeyOrder::Collection))
            {
                return Err(Diagnostic::new(format!(
                    "{kind} のキー型には比較できる所有値を使ってください"
                )));
            }
        }
        let method = if matches!(kind, "dict" | "unordered_map") {
            "insert_or_assign"
        } else {
            "emplace"
        };
        let copy = (node.args.len() == 1).then_some(ty);
        let target = scope.fresh("initial_container");
        let mut lines = vec![format!("{} {target};", cpp(ty)?)];
        let k = cpp(key)?;
        for item in &node.args {
            let name = scope.fresh("initial_key");
            let check = dictionary::nested_check_with(
                Some(&self.records),
                scope,
                key,
                &name,
                "::ac_detail::validate_ordered_finite",
            );
            let Some(elem) = mapped else {
                let value = self.expr_with_copy(scope, item, Some(key), copy, protected)?;
                value.ty.owned(false).map_err(|e| e.at(item.site))?;
                if copy == Some(&value.ty) {
                    return Ok(value);
                }
                let v = value
                    .convert(key, Context::Implicit)
                    .map_err(|e| e.at(item.site))?;
                lines.push(format!(
                    "{{ {k} {name} = {}; {check}{target}.emplace(std::move({name})); }}",
                    v.code
                ));
                continue;
            };
            let invalid =
                || Diagnostic::new("辞書の初期値はキーと値の組にしてください").at(item.site);
            let (setup, kv, v) = if matches!(item.kind, E::DirectInit { .. } | E::Tuple) {
                let [a, b] = item.args.as_slice() else {
                    return Err(invalid());
                };
                let kv = self
                    .expr(scope, a, Some(key), protected)?
                    .convert(key, Context::Implicit)
                    .map_err(|e| e.at(a.site))?;
                let v = self
                    .expr(scope, b, Some(elem), protected)?
                    .convert(elem, Context::Implicit)
                    .map_err(|e| e.at(b.site))?;
                (String::new(), kv, v)
            } else {
                let row = self.expr_with_copy(
                    scope,
                    item,
                    Some(&Type::new("pair", ty.args.clone())),
                    copy,
                    protected,
                )?;
                if copy == Some(&row.ty) {
                    row.ty.owned(false).map_err(|e| e.at(item.site))?;
                    return Ok(row);
                }
                if copy.is_some()
                    && kind.starts_with("unordered_")
                    && row.ty.is_integer()
                    && row.integer.is_some_and(|n| n >= 0)
                {
                    return with_buckets(scope, ty, row);
                }
                if !matches!(row.ty.name.as_str(), "pair" | "tuple") || row.ty.args.len() != 2 {
                    return Err(invalid());
                }
                let tmp = scope.fresh("initial_row");
                let field = |i: usize| {
                    Value::new(
                        format!("std::get<{i}>(std::move({tmp}))"),
                        row.ty.args[i].clone(),
                    )
                    .convert(&ty.args[i], Context::Implicit)
                    .map_err(|e| e.at(item.site))
                };
                (format!("auto {tmp} = {}; ", row.code), field(0)?, field(1)?)
            };
            kv.ty.owned(false).map_err(|e| e.at(item.site))?;
            v.ty.owned(false).map_err(|e| e.at(item.site))?;
            lines.push(format!("{{ {setup}{k} {name} = {}; {check}{} value = {}; {target}.{method}(std::move({name}), std::move(value)); }}",kv.code,cpp(elem)?,v.code));
        }
        lines.push(format!("return {target};"));
        Ok(Value::new(
            format!("([&]() {{ {} }}())", lines.join(" ")),
            ty.clone(),
        ))
    }

    pub(super) fn map_entries(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let E::DefaultInit = node.kind
            && let Some(ty) = hint.filter(|ty| is_map(&ty.name))
        {
            return Ok(Value::new("{}", ty.clone()));
        }
        let (name, types, keywords) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), false),
            E::KeywordCall { name, .. } => (*name, &[][..], true),
            _ => return Err(unsupported("associative call")),
        };
        if name == "get_or" {
            return self.get_or(scope, node, protected);
        }
        if is_map(name) {
            if keywords || node.args.len() > 1 || !types.is_empty() && types.len() != 2 {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数と引数を確認してください"
                )));
            }
            let mut fields = types
                .iter()
                .map(|s| parse_type_with_records(s, self.records.names()))
                .collect::<Result<Vec<_>>>()?;
            for field in &fields {
                scope.effects.annotation(field);
            }
            if fields.is_empty()
                && let Some(ty) = hint.filter(|t| t.name == name)
            {
                fields.clone_from(&ty.args);
            }
            return self.construct_entries(scope, node, name, fields, protected);
        }
        // Size, empty and at also pass through the earlier receiver probe.
        let probes = u64::from(matches!(name, "size" | "empty" | "at"));
        let owner = self.receiver_with_probes(scope, node, &node.args[0], protected, probes)?;
        self.associative_method(scope, node, name, owner, protected)
    }

    fn construct_entries(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        mut fields: Vec<Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let source = if let Some(arg) = node.args.first() {
            let hint = (!fields.is_empty())
                .then(|| Type::new("vec", vec![Type::new("tuple", fields.clone())]));
            let source = self.expr(scope, arg, hint.as_ref(), protected)?;
            if !dictionary::source_type(&source.ty) {
                return Err(
                    Diagnostic::new(format!("{name} には走査できる列を渡してください"))
                        .at(arg.site),
                );
            }
            let row = source.ty.loop_element().map_err(|e| e.at(arg.site))?;
            row.owned(false).map_err(|e| e.at(arg.site))?;
            if !matches!(row.name.as_str(), "pair" | "tuple") || row.args.len() != 2 {
                return Err(
                    Diagnostic::new(format!("{name} の各行はキーと値の組にしてください"))
                        .at(arg.site),
                );
            }
            if !fields.is_empty() && row.args != fields {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数と列の要素型を揃えてください"
                ))
                .at(arg.site));
            }
            fields = row.args;
            Some(source)
        } else {
            None
        };
        let [key, _] = fields.as_slice() else {
            return Err(Diagnostic::new(format!(
                "空の {name} には型引数を指定してください"
            )));
        };
        let mut validate = String::new();
        if name == "multimap" {
            check_key_work(&self.records, key)?;
            if !(accepts_key(&self.records, key, KeyOrder::Optional)
                || accepts_key(&self.records, key, KeyOrder::Collection))
            {
                return Err(Diagnostic::new(
                    "multimap のキー型には比較できる所有値を使ってください",
                ));
            }
            if source.is_some() && !accepts_key(&self.records, key, KeyOrder::Plain) {
                let check = projection_guard(&self.records, scope, key, "key")?;
                if !check.is_empty() {
                    validate = format!(", [](const auto& key) {{ {check} }}");
                }
            }
        } else {
            key.check_hash_key(name)?;
        }
        let result = Type::new(name, fields);
        match source {
            Some(source) => from_sequence(scope, source, result, &validate),
            None => Ok(Value::new(format!("{}{{}}", cpp(&result)?), result)),
        }
    }

    fn get_or(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(&node.kind,E::Call{types,..} if types.is_empty()) || node.args.len() != 3 {
            return Err(Diagnostic::new("get_or(d, key, fallback) と書いてください"));
        }
        let args = &node.args;
        let d = self.expr(scope, &args[0], None, protected)?;
        if d.ty.name != "dict" && !is_map(&d.ty.name) {
            return Err(Diagnostic::new("get_or には辞書を渡してください").at(args[0].site));
        }
        let guard = super::dispatch_graph::guarded(protected, &d);
        let key = &d.ty.args[0];
        let mapped = &d.ty.args[1];
        let mut values = Vec::with_capacity(2);
        for (arg, ty) in args[1..].iter().zip(&d.ty.args) {
            let value = self
                .expr(scope, arg, Some(ty), &guard)?
                .convert(ty, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            value.ty.owned(false)?;
            values.push(value);
        }
        let owner = scope.fresh("get_or_source");
        let lookup =
            dictionary::ordered_keys(scope, &values, mapped.clone(), false, |scope, ns| {
                let check = dictionary::key_check(&self.records, scope, key, &ns[0]);
                let call = format!("::get_or({owner}, {}, {})", ns[0], ns[1]);
                if check.is_empty() {
                    call
                } else {
                    format!("([&]() {{ {check}return {call}; }}())")
                }
            })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; return {}; }}())",
                d.code, lookup.code
            ),
            mapped.clone(),
        ))
    }

    fn merge_entries(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        owner: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(&node.kind,E::Call{types,..} if types.is_empty()) || node.args.len() != 2 {
            return Err(Diagnostic::new(
                "集合・辞書の merge(移動元) と書いてください",
            ));
        }
        owner
            .writable_in(scope, protected)
            .map_err(|e| e.at(node.args[0].site))?;
        let other = &node.args[1];
        let src = self.expr(
            scope,
            other,
            None,
            &super::dispatch_graph::guarded(protected, &owner),
        )?;
        let hashed = owner.ty.name.starts_with("unordered_");
        if !associative(&src.ty.name)
            || owner.ty.args != src.ty.args
            || hashed != src.ty.name.starts_with("unordered_")
        {
            return Err(Diagnostic::new(
                "merge では順序付き・ハッシュ型の種類とキー・値の型を揃えてください",
            )
            .at(other.site));
        }
        src.writable_in(scope, protected)
            .map_err(|e| e.at(other.site))?;
        let same = owner.ty == src.ty;
        let unique = matches!(owner.ty.name.as_str(), "unordered_set" | "unordered_map");
        if hashed {
            scope.effects.header_features.insert(HeaderFeature::Hash);
        }
        crate::value::ordered_with_borrow(scope, &[owner, src], Type::named("void"), true, |ns| {
            let (a, b) = (&ns[0], &ns[1]);
            let mut call = format!("{a}.merge({b})");
            if hashed {
                call = format!(
                    "::ac_detail::algorithm::check_hash_merge_growth<{unique}>({a}, {b}); {call}"
                );
            }
            if same {
                format!(
                    "([&]() {{ if (std::addressof({a}) != std::addressof({b})) {{ {call}; }} }}())"
                )
            } else if hashed {
                format!("([&]() {{ {call}; }}())")
            } else {
                call
            }
        })
    }

    pub(super) fn entry_lookup(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        owner: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let kind = owner.ty.name.as_str();
        if !associative(kind) {
            return Err(unsupported(name));
        }
        let extract = name == "extract";
        if node.args.len() != 2
            || !matches!(&node.kind,E::Call{types,..} if types.is_empty())
            || (kind.starts_with("unordered_") && matches!(name, "lower_bound" | "upper_bound"))
        {
            return Err(Diagnostic::new(if extract {
                format!("{kind}.extract(key) と書いてください")
            } else {
                format!("{kind} の {name} の引数を確認してください")
            }));
        }
        if extract {
            owner
                .writable_in(scope, protected)
                .map_err(|e| e.at(node.args[0].site))?;
        }
        let guard = super::dispatch_graph::guarded(protected, &owner);
        let key = owner.ty.args[0].clone();
        let arg = &node.args[1];
        let needle = self
            .expr(scope, arg, Some(&key), &guard)?
            .convert(&key, Context::Implicit)
            .map_err(|e| e.at(arg.site))?;
        let mapped = owner.ty.args.len() == 2;
        let entry = if mapped {
            Type::new("pair", owner.ty.args.clone())
        } else {
            key.clone()
        };
        let result = Type::new(
            if name == "equal_range" {
                "vec"
            } else {
                "optional"
            },
            vec![entry.clone()],
        );
        let multi = matches!(kind, "multiset" | "multimap");
        let out = cpp(&result)?;
        let item = cpp(&entry)?;
        dictionary::ordered_keys(scope, &[owner, needle], result, true, |scope, ns| {
            let (base, key_name) = (&ns[0], &ns[1]);
            let check = dictionary::nested_check(scope, &key, key_name);
            if extract {
                let lookup = if multi {
                    format!(
                        "const auto [first, last] = {base}.equal_range({key_name}); if (first == last) return std::nullopt; "
                    )
                } else {
                    format!(
                        "const auto first = {base}.find({key_name}); if (first == {base}.end()) return std::nullopt; "
                    )
                };
                let parts = if mapped {
                    "std::move(node.key()), std::move(node.mapped())"
                } else {
                    "std::move(node.value())"
                };
                // If a move can throw, erase only after constructing the returned value.
                return format!(
                    "([&]() -> {out} {{ {check}{lookup}if constexpr (std::is_nothrow_move_constructible_v<{item}>) {{ \
                    auto node = {base}.extract(first); return {out}(std::in_place, {parts}); \
                    }} else {{ using Container = std::remove_reference_t<decltype({base})>; \
                    struct EraseOnSuccess {{ Container& owner; typename Container::iterator first; \
                    int exceptions = std::uncaught_exceptions(); \
                    ~EraseOnSuccess() {{ if (exceptions == std::uncaught_exceptions()) owner.erase(first); }} }}; \
                    const EraseOnSuccess commit{{{base}, first}}; return {out}(std::in_place, *first); }} }}())"
                );
            }
            let call = format!("{base}.{name}({key_name})");
            let body = if name == "equal_range" {
                format!("const auto [first, last] = {call}; return {out}(first, last);")
            } else {
                format!(
                    "const auto found = {call}; if (found == {base}.end()) return {out}{{}}; return {out}(std::in_place, *found);"
                )
            };
            format!("([&]() {{ {check}{body} }}())")
        })
    }

    pub(super) fn associative_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        owner: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args[1..];
        let kind = owner.ty.name.as_str();
        let plain = matches!(&node.kind, E::Call { types,.. } if types.is_empty());
        if matches!(
            name,
            "lower_bound" | "upper_bound" | "equal_range" | "extract"
        ) {
            return self.entry_lookup(scope, node, name, owner, protected);
        }
        if name == "merge" && associative(kind) {
            return self.merge_entries(scope, node, owner, protected);
        }
        if name == "at" && kind == "unordered_map" {
            return self.dictionary_at(scope, node, owner, false, protected);
        }
        if name == "values" && kind == "unordered_map" {
            return dictionary::projection(owner, name, !args.is_empty() || !plain);
        }
        if bucket_method(name) {
            return self.hash_bucket(scope, node, name, owner, protected);
        }
        let mapped = is_map(kind);
        let unique = matches!(kind, "unordered_map" | "unordered_set");
        let hashed = kind.starts_with("unordered_");
        let count = match name {
            "size" | "empty" | "clear" => 0,
            "get" => 2,
            "insert" if mapped => 2,
            _ => 1,
        };
        if !plain
            || args.len() != count
            || name == "values" && !matches!(kind, "multimap" | "unordered_multimap")
            || matches!(name, "at" | "get") && kind != "unordered_map"
            || name == "reserve" && !hashed
        {
            return Err(Diagnostic::new(format!(
                "{kind} の {name} の引数を確認してください"
            )));
        }
        if matches!(name, "insert" | "erase" | "erase_one" | "clear" | "reserve") {
            owner.writable_in(scope, protected)?;
        }
        let key = &owner.ty.args[0];
        let mut guard = protected.clone();
        guard.extend(owner.origins.iter().cloned());
        let mut values = Vec::with_capacity(args.len() + 1);
        let size = Type::named("i64");
        for (arg, field) in args.iter().zip(&owner.ty.args) {
            let reserve = name == "reserve";
            let ty = if reserve { &size } else { field };
            let mut value = self.expr(scope, arg, Some(ty), &guard)?;
            if reserve {
                if !value.ty.is_integer() {
                    return Err(Diagnostic::new("reserve の件数は整数にしてください").at(arg.site));
                }
            } else {
                value = value
                    .convert(ty, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
            }
            value.code = format!("static_cast<{}>({})", cpp(&value.ty)?, value.code);
            values.push(value);
        }
        let result = match name {
            "get" => owner.ty.args[1].clone(),
            "values" => Type::new("vec", vec![owner.ty.args[1].clone()]),
            "size" | "count" | "erase" => size,
            "insert" if !unique => Type::named("void"),
            "clear" | "reserve" => Type::named("void"),
            "empty" | "contains" | "insert" | "erase_one" => Type::named("bool"),
            _ => return Err(unsupported(name)),
        };
        let declared = cpp(&result)?;
        let void = result.name == "void";
        let nested = if !hashed && !values.is_empty() {
            check_key_work(&self.records, key)?;
            !accepts_key(&self.records, key, KeyOrder::Plain)
        } else {
            false
        };
        let key = key.clone();
        values.insert(0, owner);
        try_ordered_keys(scope, &values, result, true, |scope, names| {
            let (base, rest) = names.split_first().unwrap();
            if name == "reserve" {
                scope.effects.header_features.insert(HeaderFeature::Hash);
                return Ok(format!(
                    "::ac_detail::algorithm::checked_hash_reserve({base}, {})",
                    rest[0]
                ));
            }
            let mut check = match rest.first() {
                None => String::new(),
                Some(needle) if nested => projection_guard(&self.records, scope, &key, needle)?,
                Some(needle) => format!("::ac_detail::validate_ordered_finite({needle}); "),
            };
            if hashed && name == "insert" {
                check.push_str(&hash_growth(scope, base, &rest[0], unique));
            }
            let action = match name {
                "get" => format!(
                    "auto entry = {base}.find({}); return entry == {base}.end() ? {} : entry->second;",
                    rest[0], rest[1]
                ),
                "erase_one" | "values" => {
                    let op = if name == "erase_one" {
                        format!(
                            "if (first == last) return false; {base}.erase(first); return true;"
                        )
                    } else {
                        format!(
                            "{declared} result; for (; first != last; ++first) result.push_back(first->second); return result;"
                        )
                    };
                    format!("auto [first, last] = {base}.equal_range({}); {op}", rest[0])
                }
                _ => {
                    let method = if name == "insert" { "emplace" } else { name };
                    let suffix = if unique && name == "insert" {
                        ".second"
                    } else {
                        ""
                    };
                    let call = format!("{base}.{method}({}){suffix}", rest.join(", "));
                    if void {
                        format!("{call};")
                    } else {
                        format!("return static_cast<{declared}>({call});")
                    }
                }
            };
            Ok(format!("([&]() {{ {check}{action} }}())"))
        })
    }

    fn hash_bucket(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        owner: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args[1..];
        let setting = name == "max_load_factor" && args.len() == 1;
        let arg = setting || matches!(name, "bucket_size" | "bucket" | "rehash");
        if !owner.ty.name.starts_with("unordered_")
            || args.len() != usize::from(arg)
            || !matches!(&node.kind,E::Call{types,..} if types.is_empty())
        {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                owner.ty
            )));
        }
        let update = setting || name == "rehash";
        if update {
            owner.writable_in(scope, protected)?;
            scope.effects.header_features.insert(HeaderFeature::Hash);
        }
        let target = if name == "bucket" {
            owner.ty.args[0].clone()
        } else if setting {
            Type::named("f64")
        } else {
            Type::named("i64")
        };
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut values = vec![owner];
        if let Some(arg) = args.first() {
            let mut value = self.expr(scope, arg, Some(&target), &guarded)?;
            if matches!(name, "bucket_size" | "rehash") {
                if !value.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} のバケット番号または件数は整数にしてください"
                    ))
                    .at(arg.site));
                }
            } else {
                value = value
                    .convert(&target, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
            }
            values.push(value);
        }
        let load = name.ends_with("load_factor");
        let result = Type::named(if update {
            "void"
        } else if load {
            "f64"
        } else {
            "i64"
        });
        try_ordered_keys(scope, &values, result, true, |scope, names| {
            let base = &names[0];
            let mut arg = names.get(1).cloned().unwrap_or_default();
            if setting {
                return Ok(format!(
                    "::ac_detail::algorithm::checked_hash_set_load_factor({base}, {arg})"
                ));
            }
            if matches!(name, "bucket_size" | "rehash") {
                let limit = if update {
                    "max_bucket_count"
                } else {
                    "bucket_count"
                };
                arg = format!(
                    "::kuma_rt::checked_vector_index({arg}, {base}.{limit}(), {update}, \"{name}: bucket count or index out of range\")"
                );
                if update {
                    return Ok(format!(
                        "::ac_detail::algorithm::checked_hash_rehash({base}, {arg})"
                    ));
                }
            }
            let call = format!("{base}.{name}({arg})");
            let value = if load {
                format!("static_cast<double>({call})")
            } else {
                format!("::ac_detail::checked_ll(static_cast<__int128>({call}), \"{name}\")")
            };
            if name == "bucket" {
                let check = dictionary::nested_check(scope, &target, &arg);
                return Ok(format!(
                    "([&]() {{ {check}if ({base}.bucket_count() == 0) throw std::out_of_range(\"bucket: no buckets\"); return {value}; }}())"
                ));
            }
            Ok(value)
        })
    }
}
