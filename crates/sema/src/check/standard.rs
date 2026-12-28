//! Pure v2 standard-library calls over complete, named ranges.
//! Range endpoints are validated as syntax and never escape as iterators.
use super::{Checker, Result, dictionary::nested_check};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) struct StandardRange {
    pub owner: Value,
    pub element: Type,
    pub readonly: bool,
    pub begin: &'static str,
    pub end: &'static str,
}

pub(super) fn ordered_element(ty: &Type) -> bool {
    match ty.name.as_str() {
        "bool" | "char" | "string" => true,
        "pair" | "tuple" => ty.args.iter().all(ordered_element),
        "Point" | "descending_integral_key" => ty.args.first().is_some_and(Type::is_integer),
        _ => ty.is_numeric(),
    }
}

fn arity(name: &str) -> usize {
    if matches!(name, "accumulate" | "find") {
        3
    } else {
        2
    }
}

fn wrong_arity(name: &str) -> Diagnostic {
    let count = arity(name);
    Diagnostic::new(format!("std::{name} は位置引数を{count}個取ります"))
}

fn edge<'n, 'a>(name: &str, expr: &'n Expr<'a>) -> Result<(&'a str, &'n Expr<'a>)> {
    if let E::Call {
        name: method,
        method: true,
        types,
    } = &expr.kind
        && types.is_empty()
        && let [owner] = expr.args.as_slice()
        && matches!(owner.kind, E::Name(_))
    {
        return Ok((method, owner));
    }
    Err(Diagnostic::new(format!(
        "std::{name} には a.begin(), a.end() の形で範囲を指定してください"
    ))
    .at(expr.site))
}

impl Checker<'_> {
    /// Shared with std::find. Preserve the two independent name uses in the
    /// editor while emitting just one C++ borrow of the underlying sequence.
    pub(super) fn standard_range(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<StandardRange> {
        if node.args.len() != arity(name)
            || matches!(&node.kind, E::Call { types, .. } if !types.is_empty())
        {
            return Err(wrong_arity(name));
        }
        let (first, last) = (&node.args[0], &node.args[1]);
        let (left, start) = edge(name, first)?;
        let (right, finish) = edge(name, last)?;
        let same = matches!((&start.kind, &finish.kind), (E::Name(a), E::Name(b)) if a == b);
        let (begin, end) = match (left, right) {
            ("begin", "end") if same => ("begin", "end"),
            ("cbegin", "cend") if same => ("cbegin", "cend"),
            _ => {
                return Err(
                    Diagnostic::new("同じ列の begin() と end() を順に指定してください")
                        .with_code("KUMA_BORROW")
                        .at(last.site),
                );
            }
        };
        let owner = self.expr(scope, start, None, protected)?;
        self.expr(scope, finish, None, protected)?;
        if !matches!(owner.ty.name.as_str(), "vec" | "array" | "string" | "deque") {
            return Err(Diagnostic::new(format!(
                "std::{name} には配列、固定長配列、文字列、deque を渡してください"
            ))
            .at(first.site));
        }
        let readonly = owner.readonly || begin == "cbegin";
        if matches!(
            name,
            "sort" | "stable_sort" | "reverse" | "next_permutation" | "prev_permutation"
        ) {
            if begin == "cbegin" {
                return Err(
                    Diagnostic::new("変更する列には begin() と end() を使ってください")
                        .with_code("KUMA_BORROW")
                        .at(first.site),
                );
            }
            owner.writable_in(scope, protected)?;
        }
        let element = owner.ty.loop_element().map_err(|err| err.at(first.site))?;
        Ok(StandardRange {
            owner,
            element,
            readonly,
            begin,
            end,
        })
    }

    pub(super) fn standard(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        // Qualified spellings are checked by the parser. The unqualified
        // fallback becomes a standard call only after Kuma name resolution.
        if name == "accumulate"
            && matches!(node.kind, E::Call { method: false, .. })
            && !self.standard_headers.contains("numeric")
        {
            return Err(Diagnostic::new(
                "std::accumulate には先頭に #include <numeric> が必要です",
            )
            .with_code("KUMA_V2_CPP"));
        }
        let result = match name {
            "min" | "max" => {
                let [a, b] = node.args.as_slice() else {
                    return Err(wrong_arity(name));
                };
                let a = self.expr(scope, a, None, protected)?;
                let b = self.expr(scope, b, None, protected)?;
                if a.ty != b.ty
                    || !(a.ty.is_numeric() || matches!(a.ty.name.as_str(), "char" | "bool"))
                {
                    return Err(Diagnostic::new(format!(
                        "std::{name} は同じ型の数値、文字または bool を2個取ります"
                    )));
                }
                let ty = a.ty.clone();
                return ordered(scope, &[a, b], ty, |ns| {
                    format!("::std::{name}({}, {})", ns[0], ns[1])
                });
            }
            "sort" | "stable_sort" | "reverse" => Type::named("void"),
            "is_sorted" | "next_permutation" | "prev_permutation" => Type::named("bool"),
            "accumulate" => {
                let StandardRange {
                    owner,
                    element,
                    begin,
                    end,
                    ..
                } = self.standard_range(scope, node, name, protected)?;
                let mut guarded = protected.clone();
                guarded.extend(owner.origins.iter().cloned());
                let initial = &node.args[2];
                let init = self.expr(scope, initial, None, &guarded)?;
                if !(init.ty == element && element.is_numeric()
                    || element.name == "i32" && init.ty.name == "i64")
                {
                    return Err(Diagnostic::new(
                        "std::accumulate は数値列と同じ型の初期値を使ってください",
                    )
                    .at(initial.site));
                }
                let ty = init.ty.clone();
                return ordered_with_borrow(scope, &[owner, init], ty, true, |ns| {
                    format!(
                        "::std::accumulate({0}.{begin}(), {0}.{end}(), {1})",
                        ns[0], ns[1]
                    )
                });
            }
            _ => return Err(unsupported(name)),
        };
        let StandardRange {
            owner,
            element,
            begin,
            end,
            ..
        } = self.standard_range(scope, node, name, protected)?;
        if name != "reverse" && !ordered_element(&element) {
            return Err(Diagnostic::new(format!(
                "std::{name} には順序を比較できる要素が必要です"
            )));
        }
        let check = if name == "reverse" {
            String::new()
        } else {
            nested_check(scope, &element, "v")
        };
        ordered_with_borrow(scope, &[owner], result, true, |ns| {
            let seq = &ns[0];
            let call = format!("::std::{name}({seq}.{begin}(), {seq}.{end}())");
            if check.is_empty() {
                call
            } else {
                format!("([&]() {{ for (const auto& v : {seq}) {{ {check} }} return {call}; }}())")
            }
        })
    }
}
