//! SortedList owns its elements. The optional projection is stored by value;
//! it is not re-evaluated when an element or a bound is checked.
use super::{Checker, Result, projections::check_key_work, records::Records};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

// The plain ordered types include integral points but no optional or
// container fields. Bound the work before expanding repeated record fields.
pub(super) fn owned(records: &Records<'_>, ty: &Type) -> Result<bool> {
    check_key_work(records, ty)?;
    fn plain(records: &Records<'_>, ty: &Type) -> bool {
        if let Some(name) = ty.name.strip_prefix("record:") {
            return records
                .get(name)
                .is_ok_and(|record| record.fields.iter().all(|field| plain(records, &field.ty)));
        }
        match ty.name.as_str() {
            "pair" | "tuple" => ty.args.iter().all(|t| plain(records, t)),
            "Point" | "descending_integral_key" => ty.args.first().is_some_and(Type::is_integer),
            "bool" | "string" | "char" => true,
            _ => ty.is_numeric(),
        }
    }
    Ok(plain(records, ty))
}

pub(super) fn source(scope: &Scope, arg: &Expr<'_>) -> bool {
    match &arg.kind {
        E::Call {
            name: "SortedList",
            method: false,
            ..
        }
        | E::KeywordCall {
            name: "SortedList",
            method: false,
            ..
        }
        | E::TypedOptions {
            name: "SortedList",
            method: false,
            ..
        } => true,
        _ => super::utility::declared_type(scope, arg).is_some_and(|ty| ty.name == "SortedList"),
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. }
        | E::KeywordCall { name, method, .. }
        | E::TypedOptions { name, method, .. } => (name, method),
        _ => return false,
    };
    if !method {
        return name == "SortedList";
    }
    matches!(
        name,
        "add"
            | "remove"
            | "discard"
            | "pop"
            | "bisect_left"
            | "bisect_right"
            | "empty"
            | "snapshot"
            | "try_kth"
    ) && node.args.first().is_some_and(|v| source(scope, v))
}

impl Checker<'_> {
    pub(super) fn sorted_list(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, typed, options) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty(), &[][..]),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (*name, *method, false, keywords.as_slice()),
            E::TypedOptions { name, method, .. } => (*name, *method, true, &[][..]),
            _ => return Err(unsupported("SortedList")),
        };
        if method {
            return self.sorted_method(scope, node, name, typed || !options.is_empty(), protected);
        }
        scope.effects.add("SORTED_LIST");
        if typed || node.args.len() > 1 || !matches!(options, [] | [("key", _)]) {
            return Err(Diagnostic::new(
                "SortedList([配列], key=関数) と書いてください",
            ));
        }
        let mut values = Vec::new();
        let mut element = Type::named("i64");
        if let Some(arg) = node.args.first() {
            let hint =
                super::utility::empty_array(arg).then(|| Type::new("vec", vec![element.clone()]));
            let input = self.expr(scope, arg, hint.as_ref(), protected)?;
            if input.ty.name != "vec"
                || input.ty.args.len() != 1
                || !owned(&self.records, &input.ty.args[0])?
            {
                return Err(Diagnostic::new(
                    "SortedListには対応するスカラー・タプル・Kuma構造体を使ってください",
                ));
            }
            element = input.ty.args[0].clone();
            values.push(input);
        }
        let mut args = vec![element];
        let suffix = if let [(_, key)] = options {
            let (code, key_type) = self.sorted_key(scope, key, &args[0], protected)?;
            if values.is_empty() {
                values.push(Value::new(
                    "std::vector<long long>{}",
                    Type::new("vec", args.clone()),
                ));
            }
            args.push(key_type);
            format!(", {code}")
        } else {
            String::new()
        };
        let ty = Type::new("SortedList", args);
        let cpp = ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))?;
        ordered(scope, &values, ty, |ns| {
            format!("{cpp}({}{suffix})", ns.join(", "))
        })
    }

    fn sorted_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        invalid: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((arg, rest)) = node.args.split_first() else {
            return Err(unsupported("SortedList receiver"));
        };
        let probes = match name {
            "add" => 3,
            "remove" | "try_kth" => 1,
            "pop" => 2,
            "empty" => 6,
            _ => 0,
        };
        let receiver = self.receiver_with_probes(scope, node, arg, protected, probes)?;
        let Some(element) = receiver
            .ty
            .args
            .first()
            .filter(|_| receiver.ty.name == "SortedList")
        else {
            return Err(unsupported("SortedList receiver"));
        };
        let base = &receiver.code;
        if matches!(name, "empty" | "snapshot") {
            if invalid || !rest.is_empty() {
                return Err(Diagnostic::new(if name == "empty" {
                    "SortedList.empty() は引数を取りません"
                } else {
                    "SortedList.snapshot() と書いてください"
                }));
            }
            let ty = if name == "empty" {
                Type::named("bool")
            } else {
                Type::new("vec", vec![element.clone()])
            };
            return Ok(Value::new(format!("({base}).{name}()"), ty));
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        if name == "try_kth" {
            if invalid || rest.len() != 1 {
                return Err(Diagnostic::new("SortedList.try_kth(k) と書いてください"));
            }
            let rank = self.expr(scope, &rest[0], None, &guarded)?;
            if !rank.ty.is_integer() {
                return Err(Diagnostic::new("try_kth の順位は整数にしてください").at(rest[0].site));
            }
            let result = Type::new("optional", vec![element.clone()]);
            return ordered_with_borrow(scope, &[receiver, rank], result, true, |ns| {
                format!("{}.try_kth({})", ns[0], ns[1])
            });
        }
        if invalid || rest.len() > 1 || (rest.is_empty() && name != "pop") {
            return Err(Diagnostic::new("SortedListの引数を確認してください"));
        }
        if matches!(name, "add" | "remove" | "discard" | "pop") {
            receiver.writable_in(scope, protected)?;
        }
        let mut values = Vec::new();
        if let Some(operand) = rest.first() {
            let mut item = self.expr(scope, operand, None, &guarded)?;
            if name == "pop" {
                if !item.ty.is_integer() {
                    return Err(Diagnostic::new("SortedList.pop の添字は整数にしてください")
                        .at(operand.site));
                }
            } else {
                item = item.convert(element, Context::Implicit)?;
            }
            values.push(item);
        }
        let result = match name {
            "add" | "remove" => Type::named("void"),
            "discard" => Type::named("bool"),
            "pop" => element.clone(),
            _ => Type::named("i64"),
        };
        let prefix = if result.name == "void" { "" } else { "return " };
        let owner = scope.fresh("sortedlist");
        let tail = ordered(scope, &values, result.clone(), |ns| {
            format!("{owner}.{name}({})", ns.join(", "))
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {base}; {prefix}{}; }}())",
                tail.code
            ),
            result,
        ))
    }

    pub(super) fn sorted_slice(
        &mut self,
        scope: &mut Scope,
        base: &Expr<'_>,
        rest: &[Expr<'_>],
        present: [bool; 3],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let receiver = self.expr(scope, base, None, protected)?;
        if receiver.ty.name != "SortedList" || present.iter().filter(|p| **p).count() != rest.len()
        {
            return Err(unsupported("slice"));
        }
        let element = receiver
            .ty
            .args
            .first()
            .ok_or_else(|| unsupported("SortedList element"))?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins);
        let bounds = rest
            .iter()
            .map(|e| self.expr(scope, e, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if bounds.iter().any(|b| !b.ty.is_integer()) {
            return Err(Diagnostic::new("スライスの端点・stepは整数にしてください"));
        }
        let source = scope.fresh("slice_source");
        let mut code = format!("([&]() {{ auto&& {source} = {}; ", receiver.code);
        let mut it = bounds.into_iter();
        let mut args = Vec::new();
        for has_bound in present {
            if has_bound {
                let value = it.next().ok_or_else(|| unsupported("slice bound"))?;
                let name = scope.fresh("slice_bound");
                code += &format!("auto {name} = ::kuma_rt::slice_argument({}); ", value.code);
                args.push(format!("std::optional<::i128>({name})"));
            } else {
                args.push("std::nullopt".to_owned());
            }
        }
        scope.effects.add("SORTED_LIST");
        scope.effects.add("SLICE_BOUNDS");
        scope.effects.add("SORTED_LIST_SLICE");
        code += &format!(
            "return kuma_rt::sorted_list_slice({source}, {}); }}())",
            args.join(", ")
        );
        Ok(Value::new(code, Type::new("vec", vec![element.clone()])))
    }
}
