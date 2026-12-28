//! A SortedList retains its key callback. Only immutable expression keys and
//! verified, capture-free named functions can outlive the construction call.
use super::{Checker, Result, sorted_list::owned};
use crate::{
    Diagnostic, Type,
    functions::Mode,
    program::{Expr, ExprKind as E, StatementKind as S},
    scope::Scope,
    value::Value,
};
use std::collections::BTreeSet;

fn scalar(name: &str) -> bool {
    matches!(name, "i32" | "i64" | "f64" | "bool" | "char")
}

// Named functions may forward their sole parameter unchanged. Keep calls in
// source order and track whether every operand is safe in a scalar call chain.
// Inline keys cannot forward, but may use captures checked by the caller.
fn key_body<'a>(body: &Expr<'a>, parameter: Option<&str>) -> Option<(Vec<&'a str>, bool)> {
    let mut pending = vec![body];
    let mut calls = Vec::new();
    let mut scalar_only = true;
    while let Some(node) = pending.pop() {
        match (&node.kind, node.args.as_slice()) {
            (E::Literal { ty, .. }, []) => scalar_only &= scalar(ty),
            (E::Name(name), []) if parameter.is_none_or(|p| p == *name) => {}
            (E::Tuple, [_, _, ..]) | (E::Member(_), [_]) => scalar_only = false,
            (E::Unary("+" | "-" | "~"), [_]) => {}
            (
                E::Binary(
                    "+" | "-" | "*" | "%" | "&" | "|" | "^" | "==" | "!=" | "<" | "<=" | ">" | ">=",
                ),
                [_, _],
            ) => {}
            (
                E::Call {
                    name: "min" | "max",
                    types,
                    method: false,
                },
                [_, _],
            ) if types.is_empty() => {}
            (
                E::Call {
                    name,
                    types,
                    method: false,
                },
                [arg],
            ) if types.is_empty() && matches!(arg.kind, E::Name(n) if Some(n) == parameter) => {
                calls.push(*name);
            }
            _ => return None,
        }
        pending.extend(node.args.iter().rev());
    }
    Some((calls, scalar_only))
}

impl Checker<'_> {
    // Strictly earlier definitions exclude cycles. A direct key can still
    // take a record by const reference or return a tuple. Only chains of
    // multiple functions require scalar signatures and scalar operands.
    fn sorted_key_chain(
        &mut self,
        scope: &mut Scope,
        name: &str,
        depth: usize,
        done: &mut BTreeSet<String>,
    ) -> Result<bool> {
        if done.contains(name) {
            return Ok(true);
        }
        if depth >= 64 {
            return Ok(false);
        }
        let Some(function) = self.functions.get(name) else {
            return Ok(false);
        };
        let ([param], [statement]) = (function.signature.params.as_slice(), function.body) else {
            return Ok(false);
        };
        let S::Return {
            value: Some(body), ..
        } = &statement.kind
        else {
            return Ok(false);
        };
        let Some((calls, scalar_only)) = key_body(body, Some(&param.name)) else {
            return Ok(false);
        };
        if depth != 0 || !calls.is_empty() {
            if !scalar_only || param.mode != Mode::Value || !scalar(&param.ty.name) {
                return Ok(false);
            }
            let line = function.site.line;
            let input = param.ty.clone();
            self.resolve(scope, name)?;
            if !self.functions[name]
                .signature
                .result
                .as_ref()
                .is_some_and(|ty| scalar(&ty.name))
            {
                return Ok(false);
            }
            for callee in calls {
                let Some(next) = self.functions.get(callee) else {
                    return Ok(false);
                };
                if next.site.line >= line
                    || !matches!(next.signature.params.as_slice(), [p] if p.ty == input)
                    || !self.sorted_key_chain(scope, callee, depth + 1, done)?
                {
                    return Ok(false);
                }
            }
        }
        done.insert(name.to_owned());
        Ok(true)
    }

    pub(super) fn sorted_key(
        &mut self,
        scope: &mut Scope,
        key: &Expr<'_>,
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let fail = |message: &str| Diagnostic::new(message).at(key.site);
        let unsafe_arrow = || fail("keyは安全な1引数の式にしてください");
        let (code, result) = if let Some(params) = key.arrow() {
            let closure = self.validate_arrow(scope, key)?;
            self.record(key, &Value::new("", Type::named("function")));
            // apply_callback also accepts an implicit tuple destructuring arrow.
            let unpack = !matches!(key.kind, E::PatternLambda { .. })
                && params.len() >= 2
                && params.iter().all(|(_, ty)| ty.is_none())
                && params.len() == element.binding_fields().len();
            if (params.len() != 1 && !unpack)
                || !matches!(key.args.as_slice(), [body] if key_body(body, None).is_some())
            {
                return Err(unsafe_arrow());
            }
            for capture in closure.captures.values() {
                if !owned(&self.records, &capture.ty)? {
                    return Err(fail("keyの値キャプチャには対応する所有値を使ってください"));
                }
            }
            self.apply_callback(
                scope,
                &closure,
                std::slice::from_ref(element),
                protected,
                None,
            )?
        } else {
            let value = self.expr(scope, key, None, protected)?;
            if value.ty.name != "function" {
                return Err(fail("keyは1引数の関数にしてください"));
            }
            let Some(name) = self.closures.named.get(&value.code).copied() else {
                return Err(unsafe_arrow());
            };
            if !matches!(key.kind, E::Name(_)) {
                return Err(unsafe_arrow());
            }
            let mut done = BTreeSet::new();
            if !self.sorted_key_chain(scope, name, 0, &mut done)? {
                return Err(fail(
                    "通常関数のkeyは安全な単一return式と非再帰の検査済み呼び出しにしてください",
                ));
            }
            let lowered = self.search_callback(scope, key, element)?;
            if done.len() > 1 && self.functions[name].signature.result.as_ref() != Some(&lowered.1)
            {
                return Err(fail("key関数の検査結果と生成時の戻り値型が一致しません"));
            }
            lowered
        };
        if !owned(&self.records, &result)? {
            return Err(fail(
                "keyの戻り値には対応するスカラー・タプル・Kuma構造体を使ってください",
            ));
        }
        Ok((code.replacen("[&]", "[=]", 1), result))
    }
}
