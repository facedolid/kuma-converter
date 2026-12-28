//! Runtime-sized bitsets and priority queues backed by an ordered set.
use super::{
    Checker, Result, adaptors, dictionary, projections::check_key_work, vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn cpp(t: &Type) -> Result<String> {
    t.cpp().ok_or_else(|| unsupported(&t.name))
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match &node.kind {
        E::Call { name, method, .. }
        | E::KeywordCall { name, method, .. }
        | E::TypedOptions { name, method, .. } => (*name, *method),
        _ => return false,
    };
    if !method {
        return matches!(name, "dynamic_bitset" | "setpq") && scope.find(name).is_none();
    }
    let Some(source) = node.args.first() else {
        return false;
    };
    let kind = match &source.kind {
        E::Name(n) => scope.find(n).map(|s| s.ty.name.as_str()),
        E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        }
        | E::TypedOptions {
            name,
            method: false,
            ..
        } if scope.find(name).is_none() => Some(*name),
        E::Index => source
            .args
            .first()
            .and_then(|a| {
                if let E::Name(key) = a.kind {
                    scope.find(key)
                } else {
                    None
                }
            })
            .and_then(|s| s.ty.args.last())
            .map(|t| t.name.as_str()),
        E::Resolved(v) => Some(v.0.ty.name.as_str()),
        _ => None,
    };
    match kind {
        Some("dynamic_bitset") => {
            matches!(name, "size" | "count" | "test" | "set" | "or_shift_left")
        }
        Some("setpq" | "in_setpq") => matches!(
            name,
            "push"
                | "top"
                | "pop"
                | "popv"
                | "size"
                | "empty"
                | "clear"
                | "contains"
                | "erase"
                | "emplace"
        ),
        _ => false,
    }
}

impl Checker<'_> {
    pub(super) fn storage(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        let (name, method, types, args, options) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), args, vec![]),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (
                *name,
                *method,
                &[][..],
                args,
                keywords.iter().map(|(k, v)| (*k, v)).collect(),
            ),
            E::TypedOptions {
                name,
                method,
                types,
                keywords,
            } => {
                let (args, opts) = args
                    .split_at_checked(args.len().saturating_sub(keywords.len()))
                    .ok_or_else(|| unsupported("priority options"))?;
                if opts.len() != keywords.len() {
                    return Err(unsupported("priority keywords"));
                }
                (
                    *name,
                    *method,
                    types.as_slice(),
                    args,
                    keywords.iter().copied().zip(opts).collect(),
                )
            }
            E::DirectInit { braced: false } if hint.is_some_and(|t| t.name == "setpq") => {
                ("setpq", false, &[][..], args, vec![])
            }
            _ => return Err(unsupported("storage call")),
        };
        if method {
            let probes = match name {
                "set" => 2,
                "test" => 1,
                _ => super::receiver::probes(node),
            };
            let receiver = self.receiver_with_probes(scope, node, &args[0], protected, probes)?;
            let invalid = !types.is_empty() || !options.is_empty();
            return match receiver.ty.name.as_str() {
                "dynamic_bitset" if !invalid => {
                    self.bitset_operation(scope, name, receiver, &args[1..], protected)
                }
                "setpq" if !invalid => self.setpq_operation(scope, node, name, receiver, protected),
                "dynamic_bitset" | "setpq" => Err(Diagnostic::new(format!(
                    "{} の {name} の引数を確認してください",
                    receiver.ty.name
                ))),
                _ => Err(unsupported(name)),
            };
        }
        if name == "dynamic_bitset" {
            if args.len() != 1 || !types.is_empty() || !options.is_empty() {
                return Err(Diagnostic::new("dynamic_bitset(width) と書いてください"));
            }
            let size = self.expr(scope, &args[0], None, protected)?;
            if !matches!(size.ty.name.as_str(), "i32" | "i64") {
                return Err(Diagnostic::new("dynamic_bitset の幅は整数にしてください"));
            }
            return ordered(scope, &[size], Type::named(name), |ns| {
                format!("kuma_rt::DynamicBitset(static_cast<long long>({}))", ns[0])
            });
        }
        if types.len() > 1
            || args.len() > 1
            || !matches!(options.as_slice(), [] | [("compare" | "min_first", _)])
        {
            return Err(Diagnostic::new("setpq の型指定と引数を確認してください"));
        }
        let mut expected = match types.first() {
            Some(raw) => Some(parse_type_with_records(raw, self.records.names())?),
            None => hint
                .filter(|h| h.name == "setpq")
                .and_then(|h| h.args.first())
                .cloned(),
        };
        let source = if let Some(arg) = args.first() {
            let value = if matches!(arg.kind, E::Array)
                && let Some(t) = expected.as_ref().filter(|t| t.is_integer())
            {
                self.checked_integer_literal(scope, arg, t, protected)?
            } else {
                let array = expected
                    .clone()
                    .or_else(|| {
                        (matches!(arg.kind, E::Array) && arg.args.is_empty())
                            .then(|| Type::named("i64"))
                    })
                    .map(|t| Type::new("vec", vec![t]));
                self.expr_with_copy(scope, arg, array.as_ref(), copy_type, protected)?
            };
            if Some(&value.ty) == copy_type && value.ty.name == "setpq" {
                return Ok(value);
            }
            if !dictionary::source_type(&value.ty) {
                return Err(
                    Diagnostic::new("setpq の構築には走査できる列を使ってください").at(arg.site),
                );
            }
            value
        } else {
            let t = Type::new(
                "vec",
                vec![expected.take().unwrap_or_else(|| Type::named("i64"))],
            );
            Value::new(format!("{}{{}}", cpp(&t)?), t)
        };
        let incoming = source.ty.loop_element()?;
        let element = expected.unwrap_or_else(|| incoming.clone());
        let convert = incoming != element;
        if convert && !(incoming.is_integer() && element.is_integer()) {
            return Err(
                Diagnostic::new("setpq の構築では列と要素型を揃えてください").at(args[0].site),
            );
        }
        check_key_work(&self.records, &element)?;
        if !self.can_order(&element) {
            return Err(Diagnostic::new(
                "setpq の要素型には比較できる所有値を使ってください",
            ));
        }
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let order = self.setpq_order(scope, &options, &element, name, &guarded)?;
        scope.effects.add("SETPQ");
        scope.effects.add("HEAP_ORDER");
        let ty = cpp(&element)?;
        let validate = self.reader_validation(scope, &element, "key", false);
        let result = Type::new("setpq", vec![element]);
        let owner = scope.fresh("tmp");
        let compare = scope.fresh("tmp");
        let initial = if convert {
            adaptors::priority_array(scope, &source.ty, incoming, &result, &owner)?
        } else if source.ty.name == "SortedList" {
            format!("{owner}.values_view()")
        } else {
            owner.clone()
        };
        let mut call = format!("::kuma_rt::make_setpq<{ty}>({initial}, {compare}{validate})");
        if source.ty.name == "range" && !matches!(options.as_slice(), [("compare", _)]) {
            call = format!(
                r#"([&]() {{ if ({owner}.length() > std::set<{ty}>{{}}.max_size()) throw std::length_error("setpq: sequence exceeds max_size"); return {call}; }}())"#
            );
        }
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; auto&& {compare} = {}; return {call}; }}())",
                source.code, order.code
            ),
            result,
        ))
    }

    fn bitset_operation(
        &mut self,
        scope: &mut Scope,
        name: &str,
        receiver: Value,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(
            (name, args.len()),
            ("size" | "count", 0) | ("set" | "test" | "or_shift_left", 1) | ("set", 2)
        ) {
            return Err(Diagnostic::new(format!(
                "dynamic_bitset の {name} の引数を確認してください"
            )));
        }
        let mutation = matches!(name, "set" | "or_shift_left");
        if mutation {
            receiver.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let ty = Type::named(if i == 1 { "bool" } else { "i64" });
            values.push(
                self.expr(scope, arg, None, &guarded)?
                    .convert(&ty, Context::Implicit)?,
            );
        }
        let recv = scope.fresh("dynamic_bitset");
        let ty = Type::named(if mutation {
            "void"
        } else if name == "test" {
            "bool"
        } else {
            "i64"
        });
        let tail = ordered(scope, &values, ty.clone(), |ns| {
            format!("{recv}.{name}({})", ns.join(", "))
        })?;
        let ret = if mutation { "" } else { "return " };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {recv} = {}; {ret}{}; }}())",
                receiver.code, tail.code
            ),
            ty,
        ))
    }

    pub(super) fn setpq_operation(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let key = matches!(name, "push" | "contains" | "erase" | "emplace");
        if name != "emplace" && node.args.len() != 1 + usize::from(key) {
            return Err(Diagnostic::new(format!(
                "setpq の {name} の引数を確認してください"
            )));
        }
        if matches!(
            name,
            "push" | "emplace" | "erase" | "pop" | "popv" | "clear"
        ) {
            receiver.writable_in(scope, protected)?
        }
        let t = receiver.ty.args[0].clone();
        let mut values = vec![receiver];
        if key {
            let mut guarded = protected.clone();
            guarded.extend(values[0].origins.iter().cloned());
            let arg = if name == "emplace" {
                self.emplace_value(scope, node, &values[0].ty, &guarded)?
            } else {
                let arg = &node.args[1];
                let v = self.expr(scope, arg, Some(&t), &guarded)?;
                (if name == "push" {
                    element_cast(scope, v, &t)
                } else {
                    v.convert(&t, Context::Implicit)
                })
                .map_err(|e| e.at(arg.site))?
            };
            values.push(Value::new(
                format!("static_cast<{}>({})", cpp(&t)?, arg.code),
                t.clone(),
            ));
        }
        let result = match name {
            "top" | "popv" => t.clone(),
            "size" => Type::named("i64"),
            "pop" | "clear" => Type::named("void"),
            _ => Type::named("bool"),
        };
        if key {
            let owner = scope.fresh("tmp");
            let value = scope.fresh("tmp");
            let check = adaptors::finite(&self.records, scope, &t, &value);
            let (method, argument) = if name == "emplace" {
                ("push", format!("std::move({value})"))
            } else {
                (name, value.clone())
            };
            return Ok(Value::new(
                format!(
                    "([&]() {{ auto&& {owner} = {}; auto&& {value} = {}; return ([&]() {{ {check}return {owner}.{method}({argument}); }}()); }}())",
                    values[0].code, values[1].code
                ),
                result,
            ));
        }
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let owner = &ns[0];
            if name == "size" {
                return format!(
                    r#"([&]() {{ if (std::cmp_greater({owner}.size(), std::numeric_limits<long long>::max())) throw std::length_error("setpq: size too large"); return static_cast<long long>({owner}.size()); }}())"#
                );
            }
            let call = if name == "popv" {
                format!("::popv({owner})")
            } else {
                format!("{owner}.{name}()")
            };
            if matches!(name, "top" | "pop" | "popv") {
                format!(
                    r#"([&]() {{ if ({owner}.empty()) throw std::out_of_range("setpq: empty"); return {call}; }}())"#
                )
            } else {
                call
            }
        })
    }
}
