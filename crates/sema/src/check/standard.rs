//! Explicit standard algorithms keep their C++ spelling and overloads. Whole
//! sequences are borrowed, never copied. Iterators crossing back into Kuma
//! are represented by the same checked position as a.begin() and a.end().
use super::{Checker, Result, dictionary::nested_check, iterator::iterator_type};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

mod construct;
mod values;

fn invalid(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message)
        .with_code("KUMA_V2_CPP")
        .with_hint("標準C++の別のオーバーロードには cpp<T>{...} または cpp { ... } を使えます。")
}

pub(super) fn ordered_element(ty: &Type) -> bool {
    match ty.name.as_str() {
        "bool" | "char" | "string" => true,
        "pair" | "tuple" => ty.args.iter().all(ordered_element),
        "Point" | "descending_integral_key" => ty.args.first().is_some_and(Type::is_integer),
        _ => ty.is_numeric(),
    }
}

fn endpoint(op: &str) -> bool {
    matches!(op, "begin" | "end" | "cbegin" | "cend")
}

pub(super) fn search_iterator(name: &str) -> bool {
    let op = name.strip_prefix("ranges::").unwrap_or(name);
    endpoint(op)
        || matches!(name, "next" | "prev")
        || matches!(
            op,
            "find" | "lower_bound" | "upper_bound" | "min_element" | "max_element"
        )
}

pub(super) fn returns_iterator(name: &str) -> bool {
    search_iterator(name)
        || matches!(
            name,
            "ranges::sort" | "ranges::stable_sort" | "ranges::reverse" | "ranges::fill"
        )
}

fn edge<'n, 'a>(name: &str, expr: &'n Expr<'a>) -> Result<(&'a str, &'n Expr<'a>)> {
    if let [owner] = expr.args.as_slice()
        && matches!(owner.kind, E::Name(_))
    {
        match &expr.kind {
            E::Call {
                name: method,
                method: true,
                types,
            } if types.is_empty() => return Ok((method, owner)),
            E::Standard(path) => {
                let op = path.strip_prefix("ranges::").unwrap_or(path);
                if endpoint(op) {
                    return Ok((op, owner));
                }
            }
            _ => {}
        }
    }
    Err(invalid(format!(
        "std::{name} には a.begin(), a.end() の形で範囲を指定してください"
    ))
    .at(expr.site))
}

fn edge_code(expr: &Expr<'_>, seq: &str, method: &str) -> String {
    if let E::Standard(path) = expr.kind {
        format!("::std::{path}({seq})")
    } else {
        format!("{seq}.{method}()")
    }
}

// A typed functor accepts const T&. Standard arithmetic conversions are
// valid. A converting comparison constructor must also be able to build
// each contained value, even when the outer pair/tuple names differ.
fn functor_operand(param: &Type, element: &Type, comparison: bool) -> bool {
    let arithmetic = |ty: &Type| ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char");
    if param == element || arithmetic(param) && arithmetic(element) {
        return true;
    }
    if !comparison {
        return false;
    }
    match (param.name.as_str(), param.args.as_slice()) {
        ("optional", [inner]) => functor_operand(inner, element, true),
        ("tuple" | "pair", fields) if matches!(element.name.as_str(), "tuple" | "pair") => {
            fields.len() == element.args.len()
                && fields
                    .iter()
                    .zip(&element.args)
                    .all(|(p, e)| functor_operand(p, e, true))
        }
        _ => false,
    }
}

pub(super) fn comparator(arg: &Expr<'_>, element: &Type, fold: bool) -> Result<String> {
    let error = || {
        invalid(if fold {
            "集約には std::plus<>() または std::multiplies<>() を指定してください"
        } else {
            "比較には std::less<>() または std::greater<>() を指定してください"
        })
        .at(arg.site)
    };
    let (name, (suffix, types)) = match &arg.kind {
        E::StandardTemplate { name, types } if types.len() <= 1 => {
            (*name, values::template(types)?)
        }
        E::Standard(name) => (*name, (String::new(), Vec::new())),
        _ => return Err(error()),
    };
    if !arg.args.is_empty()
        || !(if fold {
            matches!(name, "plus" | "multiplies")
        } else {
            matches!(name, "less" | "greater")
        })
    {
        return Err(error());
    }
    if let [param] = types.as_slice()
        && !functor_operand(param, element, !fold)
    {
        return Err(invalid(format!(
            "std::{name}<{param}> の引数と列の要素型 {element} が合いません"
        ))
        .at(arg.site));
    }
    if name == "multiplies" && element.name == "string" {
        return Err(invalid("文字列の連結には std::plus<>() を使ってください").at(arg.site));
    }
    Ok(format!("::std::{name}{suffix}()"))
}

impl Checker<'_> {
    /// The old unqualified fallback remains available only with its written
    /// header and only after Kuma overload resolution has failed.
    pub(super) fn standard(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if name != "accumulate" {
            return Err(unsupported(name));
        }
        if !self.standard_headers.contains("numeric") {
            return Err(Diagnostic::new(
                "std::accumulate には先頭に #include <numeric> が必要です",
            )
            .with_code("KUMA_V2_CPP"));
        }
        self.standard_algorithm(scope, node, name, protected, false)
    }

    pub(super) fn standard_algorithm(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
        position: bool,
    ) -> Result<Value> {
        if matches!(name, "distance" | "advance" | "next" | "prev") {
            return self.iterator_navigation(scope, node, name, protected);
        }
        let range = name.starts_with("ranges::");
        let op = name.strip_prefix("ranges::").unwrap_or(name);
        let legacy = matches!(node.kind, E::Call { .. });
        let observer = endpoint(op) || matches!(op, "size" | "ssize" | "empty");
        let whole = range || observer;
        let has_key = matches!(
            op,
            "find"
                | "lower_bound"
                | "upper_bound"
                | "binary_search"
                | "count"
                | "fill"
                | "iota"
                | "accumulate"
        );
        let optional = !legacy
            && matches!(
                op,
                "sort"
                    | "stable_sort"
                    | "is_sorted"
                    | "lower_bound"
                    | "upper_bound"
                    | "binary_search"
                    | "next_permutation"
                    | "prev_permutation"
                    | "accumulate"
                    | "min"
                    | "max"
                    | "min_element"
                    | "max_element"
            );
        let edges = if whole { 1 } else { 2 };
        let required = edges + usize::from(has_key);
        let argc = node.args.len();
        if !(required..=required + usize::from(optional)).contains(&argc)
            || matches!(&node.kind, E::Call { types, .. } if !types.is_empty())
        {
            if legacy {
                return Err(Diagnostic::new("std::accumulate は位置引数を3個取ります"));
            }
            let spec = kuma_syntax::standard::function(name).ok_or_else(|| unsupported(name))?;
            return Err(invalid(format!(
                "std::{name}({}) の形で指定してください",
                spec.args
            )));
        }
        let first = &node.args[0];
        let (owner, begin, end) = if whole {
            if !matches!(first.kind, E::Name(_)) {
                return Err(
                    Diagnostic::new("標準範囲には変数に束縛した列を指定してください")
                        .with_code("KUMA_BORROW")
                        .at(first.site),
                );
            }
            let owner = self.expr(scope, first, None, protected)?;
            if matches!(op, "cbegin" | "cend") {
                (owner, "cbegin", "cend")
            } else {
                (owner, "begin", "end")
            }
        } else {
            let last = &node.args[1];
            let (left, start) = edge(name, first)?;
            let (right, finish) = edge(name, last)?;
            let same = matches!((&start.kind, &finish.kind), (E::Name(a), E::Name(b)) if a == b);
            let (begin, end) = match (left, right) {
                ("begin", "end") if same => ("begin", "end"),
                ("cbegin", "cend") if same => ("cbegin", "cend"),
                // Keep the same owner and mutation checks in both directions.
                // A reverse iterator result would need a reverse position.
                ("rbegin", "rend") if same && !legacy && !returns_iterator(name) => {
                    ("rbegin", "rend")
                }
                ("crbegin", "crend") if same && !legacy && !returns_iterator(name) => {
                    ("crbegin", "crend")
                }
                _ => {
                    return Err(Diagnostic::new(
                        "同じ列の begin() と end() を順に指定してください",
                    )
                    .with_code("KUMA_BORROW")
                    .at(last.site));
                }
            };
            let owner = self.expr(scope, start, None, protected)?;
            self.expr(scope, finish, None, protected)?;
            (owner, begin, end)
        };
        if !matches!(owner.ty.name.as_str(), "vec" | "array" | "string" | "deque") {
            return Err(Diagnostic::new(format!(
                "std::{name} には配列、固定長配列、文字列、deque を渡してください"
            ))
            .at(first.site));
        }
        let readonly = owner.readonly || matches!(begin, "cbegin" | "crbegin");
        if matches!(
            op,
            "sort"
                | "stable_sort"
                | "reverse"
                | "next_permutation"
                | "prev_permutation"
                | "iota"
                | "fill"
        ) {
            if matches!(begin, "cbegin" | "crbegin") {
                return Err(
                    Diagnostic::new("変更する列には begin() と end() を使ってください")
                        .with_code("KUMA_BORROW")
                        .at(first.site),
                );
            }
            owner
                .writable_in(scope, protected)
                .map_err(|e| e.at(first.site))?;
        }
        let element = owner.ty.loop_element().map_err(|err| err.at(first.site))?;
        let ordered = !observer
            && !matches!(
                op,
                "reverse" | "find" | "count" | "accumulate" | "fill" | "iota"
            );
        if ordered && !ordered_element(&element) {
            return Err(invalid(format!(
                "std::{name} には順序を比較できる要素が必要です"
            )));
        }
        let mut args = vec![owner];
        if has_key {
            let mut guarded = protected.clone();
            guarded.extend(args[0].origins.iter().cloned());
            let arg = &node.args[edges];
            let key = self.expr(scope, arg, None, &guarded)?;
            if legacy
                && !(key.ty == element && element.is_numeric()
                    || element.name == "i32" && key.ty.name == "i64")
            {
                return Err(Diagnostic::new(
                    "std::accumulate は数値列と同じ型の初期値を使ってください",
                )
                .at(arg.site));
            }
            if !super::native::transferable(&key.ty)
                || !(key.ty == element || element.is_numeric() && key.ty.is_numeric())
            {
                return Err(invalid(format!(
                    "std::{name} の列の要素型 {element} と引数の型 {} を確認してください",
                    key.ty
                ))
                .at(arg.site));
            }
            // iota increments the seed, whereas accumulate adds or multiplies.
            // Having the same transferable type is not sufficient for either.
            if matches!(op, "iota" | "accumulate")
                && !(key.ty.is_numeric()
                    || key.ty.is_modint()
                    || key.ty.name == "char"
                    || op == "accumulate" && matches!(key.ty.name.as_str(), "bool" | "string"))
            {
                return Err(
                    invalid(format!("std::{name} の初期値に {} は使えません", key.ty)).at(arg.site),
                );
            }
            args.push(key);
        }
        let callback = node
            .args
            .get(required)
            .map(|a| comparator(a, &element, op == "accumulate"))
            .transpose()?;
        let mut guard = String::new();
        if ordered {
            guard = nested_check(scope, &element, "v");
        }
        let ty = match op {
            _ if position && returns_iterator(name) => {
                scope.effects.add("ITERATOR_FROM_INDEX");
                scope.effects.add("STOCK_VECTOR_INDEX");
                iterator_type(&args[0].ty, readonly, false)
            }
            "sort" | "stable_sort" | "reverse" | "iota" | "fill" => Type::named("void"),
            "empty" | "is_sorted" | "next_permutation" | "prev_permutation" | "binary_search" => {
                Type::named("bool")
            }
            "accumulate" => args[1].ty.clone(),
            "count" | "ssize" => Type::named("i64"),
            "size" => Type::named("u64"),
            "min" | "max" => element,
            _ => return Err(unsupported(name)),
        };
        let ctor = if position {
            Some(ty.cpp().ok_or_else(|| unsupported(name))?)
        } else {
            None
        };
        let mut value = ordered_with_borrow(scope, &args, ty, true, |ns| {
            let seq = &ns[0];
            let mut params = if whole {
                seq.clone()
            } else {
                let left = edge_code(&node.args[0], seq, begin);
                let right = edge_code(&node.args[1], seq, end);
                format!("{left}, {right}")
            };
            if op == "accumulate" && args[1].ty.name == "bool" {
                // A vec<bool> subscript can be a proxy. Deducing the accumulator
                // from that proxy would write each partial result into the input.
                params.push_str(&format!(", static_cast<bool>({})", ns[1]));
            } else if has_key {
                params.push_str(&format!(", {}", ns[1]));
            }
            if let Some(operation) = callback {
                params.push_str(&format!(", {operation}"));
            }
            let mut call = format!("::std::{name}({params})");
            if let Some(ctor) = ctor {
                call = format!("{ctor}::from_index({seq}, {call} - {seq}.{begin}())");
            } else if op == "size" {
                call = format!("static_cast<unsigned long long>({call})");
            } else if matches!(op, "count" | "ssize") {
                call = format!("static_cast<long long>({call})");
            }
            let mut checks = String::new();
            if matches!(op, "min" | "max") {
                checks.push_str(&format!(
                    "if ({seq}.empty()) throw ::std::out_of_range(\"std::{name}: empty range\"); "
                ));
            }
            if !guard.is_empty() {
                checks.push_str(&format!("for (const auto& v : {seq}) {{ {guard} }} "));
            }
            if checks.is_empty() {
                call
            } else {
                format!("([&]() {{ {checks}return {call}; }}())")
            }
        })?;
        if position {
            value.origins = args[0].origins.clone();
            value.iterator_owner = Some(args[0].iterator_origin());
        }
        Ok(value)
    }
}
