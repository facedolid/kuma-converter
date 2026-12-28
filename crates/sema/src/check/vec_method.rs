//! Basic vec operations. The receiver is checked once and protected while
//! evaluating later operands. Mutating methods borrow it in generated code.
use super::{Checker, Result, vector::element_cast};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn vec_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        match name {
            "desc" => return self.descending_key(scope, node, protected),
            "sort_by" | "sorted_by" => return self.sort_by_key(scope, node, name, protected),
            "sort" | "stable_sort" | "sorted" => {
                return self.sort_call(scope, node, name, protected);
            }
            _ => {}
        }
        let reversing = matches!(name, "reverse" | "reversed");
        if reversing && node.args.len() != 1 {
            return Err(Diagnostic::new(format!(
                "{name} の列・添字範囲・関数の引数を確認してください"
            )));
        }
        // Capacity operations and string assignment share the positional
        // API. Keyword values live outside args and must not be dropped.
        if matches!(node.kind, E::KeywordCall { .. })
            && matches!(
                name,
                "append"
                    | "assign"
                    | "capacity"
                    | "max_size"
                    | "resize"
                    | "reserve"
                    | "shrink_to_fit"
            )
        {
            return Err(Diagnostic::new("この操作には位置引数を指定してください"));
        }
        let Some((source, args)) = node.args.split_first() else {
            return Err(Diagnostic::new("この操作には位置引数を指定してください"));
        };
        let receiver = self.receiver(scope, node, source, protected)?;
        if matches!(name, "add_assign" | "sub_assign") {
            let [arg] = args else {
                return Err(Diagnostic::new(format!(
                    "{name}(配列) の引数を1個指定してください"
                )));
            };
            receiver.writable_in(scope, protected)?;
            let mut guarded = protected.clone();
            if matches!(source.kind, E::Index | E::Member(_)) {
                guarded.extend(receiver.origins.iter().cloned());
            }
            let other = self.expr(scope, arg, None, &guarded)?;
            other.ty.owned(false)?;
            if receiver.ty.name != "vec"
                || !receiver.ty.args.first().is_some_and(Type::is_number)
                || receiver.ty != other.ty
            {
                return Err(Diagnostic::new(format!(
                    "{name} は要素型が同じ数値配列同士に使ってください"
                )));
            }
            let helper = if name == "add_assign" { "iadd" } else { "isub" };
            return ordered_with_borrow(
                scope,
                &[receiver, other],
                Type::named("void"),
                true,
                |ns| format!("kuma_rt::kuma_vector_{helper}({}, {})", ns[0], ns[1]),
            );
        }
        // Indexed and computed owners can reveal a hash table only here.
        // Reuse the evaluated lvalue, as dictionary_method does for lookups.
        if name == "reserve" && super::map_entries::extra(&receiver.ty.name) {
            return self.associative_method(scope, node, name, receiver, protected);
        }
        if super::adaptors::handles(&receiver.ty.name) && matches!(name, "empty" | "clear") {
            return self.adaptor_method(scope, node, &receiver, protected);
        }
        if matches!(receiver.ty.name.as_str(), "list" | "deque") {
            match name {
                "pop_back" | "clear" => {
                    return self.deque_method(scope, node, &receiver, protected);
                }
                "empty" => return super::linear::query(scope, node, &receiver),
                "push_back" | "push_front" => {
                    return self.linear_push(scope, node, &receiver, protected);
                }
                _ => {}
            }
        }
        if name == "clear" && receiver.ty.name == "SortedList" {
            return Err(Diagnostic::new("この操作はコンテナに使ってください"));
        }
        if name == "push_front" {
            return Err(unsupported(name));
        }
        // Free contains(p, key) and computed receivers reach this overload
        // after lookup. Keep the evaluated owner and the method's key checks.
        if name == "contains" && receiver.ty.name == "setpq" {
            return self.setpq_operation(scope, node, name, receiver, protected);
        }
        if name == "contains"
            && matches!(
                receiver.ty.name.as_str(),
                "multiset"
                    | "unordered_set"
                    | "unordered_multiset"
                    | "unordered_map"
                    | "unordered_multimap"
                    | "multimap"
            )
        {
            let [arg] = args else {
                return Err(Diagnostic::new(format!(
                    "{} の contains の引数を確認してください",
                    receiver.ty.name
                )));
            };
            let key = receiver
                .ty
                .args
                .first()
                .ok_or_else(|| unsupported("associative lookup"))?;
            let mut guarded = protected.clone();
            guarded.extend(receiver.origins.iter().cloned());
            let item = self.expr(scope, arg, None, &guarded)?;
            let mut item = item
                .convert(key, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            let cpp = key.cpp().ok_or_else(|| unsupported(&key.name))?;
            item.code = format!("static_cast<{cpp}>({})", item.code);
            return ordered_with_borrow(
                scope,
                &[receiver, item],
                Type::named("bool"),
                true,
                |ns| {
                    format!(
                        "([&]() {{ ::ac_detail::validate_ordered_finite({}); return static_cast<bool>({}.contains({})); }}())",
                        ns[1], ns[0], ns[1]
                    )
                },
            );
        }
        if matches!(receiver.ty.name.as_str(), "dict" | "set")
            && matches!(name, "empty" | "clear" | "contains")
        {
            return self.dictionary_method(scope, node, name, receiver, protected);
        }
        if receiver.ty.name == "string" && matches!(name, "append" | "assign") {
            return self.string_append_or_assign(scope, name, receiver, args, protected);
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let arity = match name {
            "reserve" => Some(1..=1),
            "assign" => Some(2..=2),
            "resize" => Some(1..=2),
            "max_size" | "capacity" | "shrink_to_fit" => Some(0..=0),
            _ => None,
        };
        if let Some(allowed) = arity {
            let kind = receiver.ty.name.as_str();
            let valid = match name {
                "reserve" | "capacity" => matches!(kind, "vec" | "string"),
                "shrink_to_fit" => matches!(kind, "vec" | "string" | "deque"),
                "resize" => matches!(kind, "vec" | "string" | "deque" | "list"),
                "assign" => matches!(kind, "vec" | "deque" | "list"),
                _ => matches!(
                    kind,
                    "vec"
                        | "array"
                        | "string"
                        | "deque"
                        | "list"
                        | "dict"
                        | "set"
                        | "multiset"
                        | "multimap"
                        | "unordered_set"
                        | "unordered_multiset"
                        | "unordered_map"
                        | "unordered_multimap"
                ),
            };
            if !valid
                || !allowed.contains(&args.len())
                || !matches!(&node.kind,E::Call{types,..} if types.is_empty())
            {
                return Err(Diagnostic::new(format!(
                    "{kind} の {name} の引数を確認してください"
                )));
            }
            if matches!(name, "max_size" | "capacity") {
                return ordered_with_borrow(scope, &[receiver], Type::named("i64"), true, |ns| {
                    format!(
                        r#"([&]() {{ const auto n = {}.{name}(); if (!std::in_range<long long>(n)) throw std::length_error("{name} exceeds i64"); return static_cast<long long>(n); }}())"#,
                        ns[0]
                    )
                });
            }
            receiver.writable_in(scope, protected)?;
            if name == "shrink_to_fit" {
                return Ok(Value::new(
                    format!("({}).shrink_to_fit()", receiver.code),
                    Type::named("void"),
                ));
            }
            let owner = scope.fresh("sequence");
            let count = self.expr(scope, &args[0], None, &guarded)?;
            if !count.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の大きさは整数にしてください"))
                        .at(args[0].site),
                );
            }
            let mut values = vec![count];
            if let Some(fill) = args.get(1) {
                let element = &receiver.ty.loop_element()?;
                let value = self.expr(scope, fill, Some(element), &guarded)?;
                values.push(element_cast(scope, value, element).map_err(|e| e.at(fill.site))?);
            }
            let cpp = receiver
                .ty
                .cpp()
                .ok_or_else(|| unsupported(&receiver.ty.to_string()))?;
            let tail = crate::value::snapshots(scope, &values, Type::named("void"), |ns| {
                let size = format!(
                    r#"::kuma_rt::checked_vector_index({}, {owner}.max_size(), true, "{name}: size must be in 0..max_size")"#,
                    ns[0]
                );
                match (name, ns.get(1)) {
                    ("resize", None) => format!(
                        r#"[](auto& sequence, std::size_t n) {{ using Item = typename std::remove_reference_t<decltype(sequence)>::value_type; if constexpr (std::is_default_constructible_v<Item>) sequence.resize(n); else {{ if (n > sequence.size()) throw std::invalid_argument("resize: this element type needs a fill value"); while (sequence.size() > n) sequence.pop_back(); }} }}({owner}, {size})"#
                    ),
                    ("assign", Some(fill)) => format!("{owner} = {cpp}({size}, {fill})"),
                    (_, Some(fill)) => format!("{owner}.{name}({size}, {fill})"),
                    (_, None) => format!("{owner}.{name}({size})"),
                }
            })?;
            return Ok(with_receiver(receiver, owner, tail));
        }

        let ch = Type::named("char");
        let element = match (receiver.ty.name.as_str(), receiver.ty.args.as_slice()) {
            ("vec", [element]) => element,
            ("list" | "deque", [element]) if name == "contains" => element,
            ("array", [element, ..]) if matches!(name, "empty" | "contains") => element,
            ("string", [])
                if matches!(
                    name,
                    "push_back" | "pop_back" | "contains" | "clear" | "empty"
                ) =>
            {
                &ch
            }
            _ => return Err(unsupported(&format!("{}.{name}", receiver.ty))),
        };
        if reversing {
            if name == "reverse" {
                receiver.writable_in(scope, protected)?;
            }
            return reverse(scope, name, &receiver);
        }

        let pushing = matches!(name, "push_back" | "append");
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let pair_literal = pushing
                && args.len() == 1
                && element.name == "pair"
                && matches!(arg.kind, E::Tuple);
            values.push(if pair_literal {
                self.vector_element(scope, arg, Some(element), &guarded)?
            } else {
                self.expr(scope, arg, None, &guarded)?
            });
        }
        for arg in &values {
            arg.ty.owned(false)?;
        }
        match name {
            "empty" | "clear" | "pop_back" => {
                if !values.is_empty() {
                    return Err(Diagnostic::new(format!("{name} の引数は不要です")));
                }
            }
            "push_back" | "append" | "contains" => {
                if values.len() != 1 {
                    return Err(Diagnostic::new(format!("{name} の引数は1個です")));
                }
                let value = values.pop().unwrap();
                if name == "contains" && receiver.ty.name == "string" && value.ty.name == "string" {
                    return ordered_with_borrow(
                        scope,
                        &[receiver, value],
                        Type::named("bool"),
                        true,
                        |ns| format!("{}.contains({})", ns[0], ns[1]),
                    );
                }
                values.push(if pushing {
                    element_cast(scope, value, element)?
                } else {
                    value.convert(element, Context::Implicit)?
                });
            }
            _ => return Err(unsupported(name)),
        }
        let read = matches!(name, "empty" | "contains");
        if !read {
            receiver.writable_in(scope, protected)?;
        }
        let result = Type::named(if read { "bool" } else { "void" });
        let mut receiver = receiver;
        let mut origin = source;
        let predicate = if name == "contains"
            && self.facts.refined()
            && matches!(args[0].kind, E::Name(_) | E::Literal { .. })
            && let Some(proof) = receiver.filtered.take()
        {
            let (original, predicate) = *proof;
            receiver = original;
            origin = &source.args[0];
            self.facts.used_refinements = true;
            Some(predicate)
        } else {
            None
        };
        let order = self.facts.order(scope, origin, &receiver);
        let owner = scope.fresh("receiver");
        let tail = ordered(scope, &values, result, |ns| match name {
            "empty" | "clear" => format!("{owner}.{name}()"),
            "pop_back" => format!("kuma_rt::pop_back({owner})"),
            "contains" => {
                let key = &ns[0];
                let search = match order {
                    Some(cmp) => {
                        format!("std::ranges::binary_search({owner}, {key}, std::{cmp}<>{{}})")
                    }
                    None => format!(
                        "(std::find({owner}.begin(), {owner}.end(), {key}) != {owner}.end())"
                    ),
                };
                if let Some(test) = predicate {
                    format!("({search} && ({test})({key}))")
                } else {
                    search
                }
            }
            _ => format!("{owner}.push_back({})", ns[0]),
        })?;
        Ok(with_receiver(receiver, owner, tail))
    }
}

fn with_receiver(receiver: Value, owner: String, tail: Value) -> Value {
    let ret = if tail.ty.name == "void" {
        ""
    } else {
        "return "
    };
    Value::new(
        format!(
            "([&]() {{ auto&& {owner} = {}; {ret}{}; }}())",
            receiver.code, tail.code
        ),
        tail.ty,
    )
}

fn reverse(scope: &mut Scope, name: &str, receiver: &Value) -> Result<Value> {
    let inplace = name == "reverse";
    let (qualifier, result) = if inplace {
        ("auto&".to_owned(), Type::named("void"))
    } else {
        (
            receiver
                .ty
                .cpp()
                .ok_or_else(|| unsupported(&receiver.ty.to_string()))?,
            receiver.ty.clone(),
        )
    };
    let owner = scope.fresh("sort_source");
    let mut body = format!("{qualifier} {owner} = {}; ", receiver.code);
    body.push_str(&format!("kuma_rt::reverse({owner});"));
    if !inplace {
        body.push_str(&format!(" return {owner};"));
    }
    Ok(Value::new(format!("([&]() {{ {body} }}())"), result))
}
