//! Short-circuiting all/any with an optional unary predicate.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type, infer,
    program::Expr,
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn aggregate(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [receiver, ..] = node.args.as_slice() else {
            return Err(arity());
        };
        if node.args.len() > 2 {
            // Earlier overloads inspect a method receiver even when the
            // eventual aggregate call rejects the argument count.
            let count = super::receiver::probes(node);
            if count > 0 {
                let before = scope.probe_start();
                let saved = std::mem::replace(&mut self.probing, true);
                let effects = std::mem::take(&mut scope.effects);
                let preview = self.expr(scope, receiver, None, protected);
                self.probing = saved;
                scope.effects = effects;
                preview?;
                scope.repeat_probes(before, count - 1)?;
            }
            return Err(arity());
        }
        let sequence = self.receiver(scope, node, receiver, protected)?;
        if sequence.ty.name == "bitset"
            && let Some((method, _)) = super::bitset::method(node)
        {
            return self.fixed_bitset_method(scope, node, method, sequence, protected);
        }
        let element = match (sequence.ty.name.as_str(), sequence.ty.args.as_slice()) {
            ("SortedList" | "deque", [first, ..]) => first.clone(),
            ("bitset" | "dynamic_bitset", _) => return Err(unsupported(name)),
            _ => sequence.ty.iter_element()?,
        };
        let item = element
            .cpp()
            .ok_or_else(|| unsupported(&element.to_string()))?;
        let predicate = if let Some(arg) = node.args.get(1) {
            let mut guarded = protected.clone();
            guarded.extend(sequence.origins.iter().cloned());
            let (code, result) = if self.is_local_arrow(scope, arg) {
                self.expression_callback(scope, arg, &element, &guarded, false)?
            } else {
                let callback = self.expr(scope, arg, None, &guarded)?;
                if callback.ty.name != "function" {
                    return Err(Diagnostic::new(
                        "any/allの第2引数は1引数の関数にしてください",
                    ));
                }
                self.search_callback(scope, arg, &element)?
            };
            infer::condition(&result)?;
            code
        } else {
            infer::condition(&element)?;
            format!("[]({item} value) {{ return static_cast<bool>(value); }}")
        };
        let source = scope.fresh("aggregate_source");
        let view = if sequence.ty.name == "SortedList" {
            ".values_view()"
        } else {
            ""
        };
        let call = self
            .threshold_reduce(scope, node, &sequence, &source, &predicate)
            .unwrap_or_else(|| {
                format!("kuma_rt::{name}_matching<{item}>({source}{view}, {predicate})")
            });
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {source} = {}; return {call}; }}())",
                sequence.code
            ),
            Type::named("bool"),
        ))
    }
}

fn arity() -> Diagnostic {
    Diagnostic::new(
        "reduce(a,f,initial)、count(a,predicate_or_value)、any/all(a[,predicate]) と書いてください",
    )
}

impl Checker<'_> {
    pub(super) fn reduce(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        use crate::{infer::Context, program::ExprKind as E};
        let [source, callback, seed] = node.args.as_slice() else {
            return Err(arity());
        };
        let sequence = self.expr(scope, source, None, protected)?;
        let element = match (sequence.ty.name.as_str(), sequence.ty.args.as_slice()) {
            ("SortedList" | "deque", [first, ..]) => first.clone(),
            _ => sequence.ty.iter_element()?,
        };
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());

        // Capture before checking the seed, but specialize the reducer only
        // after the seed is known. Both are evaluated under receiver protection.
        let function = self.expr(scope, callback, None, &guarded)?;
        let initial = self.expr(scope, seed, None, &guarded)?;
        initial.ty.owned(false)?;
        if function.ty.name != "function" {
            return Err(Diagnostic::new(
                "reduceの第2引数は2引数の関数にしてください",
            ));
        }
        let mut types = vec![initial.ty.clone(), element.clone()];
        let mut arity = None;
        let (code, returned) = if self.is_local_arrow(scope, callback) {
            let closure = self.local_value(scope, callback, &function)?;
            let params = closure.node.arrow().unwrap();
            if matches!(node.kind, E::Call { method: true, .. })
                && sequence.ty.name == "windows_view"
                && params.len() > 2
            {
                if !callback.is_arrow() || params.iter().any(|(_, ty)| ty.is_some()) {
                    return Err(Diagnostic::new(
                        "windows.reduce の分割引数は型なしのアロー関数を直接指定してください",
                    )
                    .at(callback.site));
                }
                let width = params.len() - 1;
                if let Some(Expr {
                    kind: E::Literal { ty: "i64", raw },
                    ..
                }) = super::windows::direct_width(source)
                    && let Some(n) = Value::integer_literal(raw, false)?.integer
                    && n > 0
                    && n as usize != width
                {
                    return Err(Diagnostic::new(
                        "windows の幅と累積値を除いた引数の数を一致させてください",
                    )
                    .at(callback.site));
                }
                types.truncate(1);
                types.resize(params.len(), element.iter_element()?);
                arity = Some(width);
            }
            self.apply_callback(scope, &closure, &types, &guarded, arity.map(|_| 1))?
        } else {
            self.named_callback(scope, callback, &types)?
        };
        infer::coerce(&returned, &initial.ty, None, Context::Implicit)?;
        let source_name = scope.fresh("aggregate_source");
        let initial_name = scope.fresh("initial");
        let accumulator = initial
            .ty
            .cpp()
            .ok_or_else(|| unsupported(&initial.ty.name))?;
        let operation = if let Some(width) = arity {
            format!("{source_name}.reduce_fields<{width}>({code}, std::move({initial_name}))")
        } else {
            let item = element.cpp().ok_or_else(|| unsupported(&element.name))?;
            let view = if sequence.ty.name == "SortedList" {
                ".values_view()"
            } else {
                ""
            };
            format!("kuma_rt::fold<{item}>({source_name}{view}, {code}, std::move({initial_name}))")
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {source_name} = {}; {accumulator} {initial_name} = {}; return {operation}; }}())",
                sequence.code, initial.code
            ),
            initial.ty,
        ))
    }
}
