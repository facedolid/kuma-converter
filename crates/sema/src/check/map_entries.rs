//! Typed map and hash-container operations on borrowed receivers.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::{self, hash_growth, try_ordered_keys},
    ordered_set::from_sequence,
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
    sets::hashable,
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

fn is_map(name: &str) -> bool {
    matches!(name, "multimap" | "unordered_map" | "unordered_multimap")
}

pub(super) fn extra(name: &str) -> bool {
    is_map(name) || matches!(name, "multiset" | "unordered_set" | "unordered_multiset")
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
            return is_map(name);
        }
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
        } else if !hashable(key) {
            return Err(Diagnostic::new(format!(
                "{name} のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください"
            )));
        }
        let result = Type::new(name, fields);
        match source {
            Some(source) => from_sequence(scope, source, result, &validate),
            None => Ok(Value::new(format!("{}{{}}", cpp(&result)?), result)),
        }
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
