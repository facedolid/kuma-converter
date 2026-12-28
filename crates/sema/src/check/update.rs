//! Prefix/postfix updates are expressions. Read the destination just once,
//! and return a value so later operands cannot alias a prefix result.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn scalar_update(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow_iterator: bool,
    ) -> Result<Value> {
        let (E::ScalarUpdate { decrement, postfix }, [operand]) =
            (&node.kind, node.args.as_slice())
        else {
            return Err(unsupported("scalar_update"));
        };
        let target = self.update_operand(scope, operand, protected)?;
        if target.ty.is_iterator() {
            return step_iterator(scope, target, *decrement, *postfix, allow_iterator);
        }
        let op = if *decrement { "--" } else { "++" };
        if !target.ty.is_integer() && !target.ty.is_modint() {
            return Err(Diagnostic::new(format!(
                "{op} は整数またはmodintの変数・要素に使ってください"
            )));
        }
        target.writable_in(scope, protected)?;
        if matches!(target.ty.name.as_str(), "i128" | "u128" | "u32" | "u64") {
            return checked_update(scope, target, *decrement, *postfix);
        }
        let code = if *postfix {
            format!("(({}){op})", target.code)
        } else {
            let cpp = target
                .ty
                .cpp()
                .ok_or_else(|| unsupported(&target.ty.name))?;
            format!("static_cast<{cpp}>({op}({}))", target.code)
        };
        Ok(Value::new(code, target.ty))
    }
}

fn checked_update(
    scope: &mut Scope,
    target: Value,
    decrement: bool,
    postfix: bool,
) -> Result<Value> {
    let name = scope.fresh("integer_target");
    // The reference reserves both names even when no snapshot is emitted.
    let previous = scope.fresh("previous");
    let one = if target.ty.name == "u128" {
        Value::new("static_cast<::u128>(1)", Type::named("u128"))
    } else {
        Value::new("1LL", Type::named("i64"))
    };
    let lhs = Value::new(&name, target.ty.clone());
    let value = Value::binary(scope, if decrement { "-" } else { "+" }, lhs, one)?;
    let mut computed = value.code;
    if matches!(target.ty.name.as_str(), "u32" | "u64") {
        let cpp = target
            .ty
            .cpp()
            .ok_or_else(|| unsupported(&target.ty.name))?;
        let cast = if value.ty.name == "i128" {
            "::i128"
        } else {
            "::u128"
        };
        computed =
            format!("::kuma_rt::checked_unsigned_cast<{cpp}>(static_cast<{cast}>({computed}))");
    }
    let mut code = format!("([&]() {{ auto&& {name} = {}; ", target.code);
    if postfix {
        code.push_str(&format!("const auto {previous} = {name}; "));
    }
    let result = if postfix { previous } else { name.clone() };
    code.push_str(&format!("{name} = {computed}; return {result}; }}())"));
    Ok(Value::new(code, target.ty))
}

fn step_iterator(
    scope: &mut Scope,
    target: Value,
    decrement: bool,
    postfix: bool,
    allow: bool,
) -> Result<Value> {
    if !target.lvalue || target.readonly {
        return Err(
            Diagnostic::new("イテレータの更新には変更可能なローカル変数を使ってください")
                .with_code("KUMA_BORROW"),
        );
    }
    let step = if decrement {
        if target
            .ty
            .args
            .first()
            .is_some_and(|owner| owner.name.starts_with("unordered_"))
        {
            return Err(Diagnostic::new(
                "イテレータの -- には双方向に走査できるコンテナを使ってください",
            )
            .with_code("KUMA_BORROW"));
        }
        scope.effects.add("ITERATOR_RETREAT");
        "retreat"
    } else {
        "advance"
    };
    if !allow {
        return Ok(Value::new(
            format!("({}).{step}()", target.code),
            Type::named("void"),
        ));
    }
    let cursor = scope.fresh("iterator_target");
    let mut code = format!("([&]() {{ auto& {cursor} = {}; ", target.code);
    let result = if postfix {
        let previous = scope.fresh("previous");
        code.push_str(&format!("auto {previous} = {cursor}; "));
        previous
    } else {
        cursor.clone()
    };
    code.push_str(&format!("{cursor}.{step}(); return {result}; }}())"));
    Ok(Value {
        origins: target.origins,
        iterator_owner: target.iterator_owner,
        ..Value::new(code, target.ty)
    })
}
