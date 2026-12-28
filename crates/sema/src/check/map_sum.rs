//! Fuse a direct chain of read-only vector adapters into one checked sum.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type, infer,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn literal_index(node: &Expr<'_>) -> Option<usize> {
    let E::Literal { ty: "i64", raw } = node.kind else {
        return None;
    };
    Value::integer_literal(raw, false)
        .ok()?
        .integer?
        .try_into()
        .ok()
}

fn truthy(t: &Type) -> bool {
    t.is_number() || t.name == "bool"
}

// Match fusion.read_type without consuming names or recording any uses.
// In particular, an arbitrary index, call or divisor can fail or mutate
// state, so evaluating its callback in lockstep would change error order.
pub(super) fn read_type_with(
    node: &Expr<'_>,
    lookup: &impl Fn(&str) -> Option<Type>,
) -> Option<Type> {
    let read = |child| read_type_with(child, lookup);
    let boolean = || Type::named("bool");
    match (&node.kind, node.args.as_slice()) {
        (E::Name(name), []) => lookup(name),
        (E::Literal { ty, .. }, []) => Some(Type::named(*ty)),
        (E::Index, [owner, index]) => {
            let ty = read(owner)?;
            if !matches!(ty.name.as_str(), "tuple" | "pair") {
                return None;
            }
            ty.args.get(literal_index(index)?).cloned()
        }
        (E::Unary(op), [value]) => {
            let t = read(value)?;
            match *op {
                "!" if truthy(&t) => Some(boolean()),
                "+" | "-" if t.is_number() => Some(t),
                "~" if matches!(t.name.as_str(), "i32" | "i64") => Some(t),
                _ => None,
            }
        }
        (E::Binary(op), [left, right]) => {
            let (a, b) = (read(left)?, read(right)?);
            if matches!(*op, "&&" | "||") {
                return (truthy(&a) && truthy(&b)).then(boolean);
            }
            let compare = matches!(*op, "==" | "!=" | "<" | "<=" | ">" | ">=");
            if compare && a == b && matches!(a.name.as_str(), "string" | "bool" | "char") {
                return Some(boolean());
            }
            if !a.is_number() || !b.is_number() {
                return None;
            }
            if compare {
                return Some(boolean());
            }
            match *op {
                "/" | "%" if literal_index(right)? > 0 => {}
                "+" | "-" | "*" | "&" | "|" | "^" => {}
                _ => return None,
            }
            if a.name == "f64" || b.name == "f64" {
                return (!matches!(*op, "%" | "&" | "|" | "^")).then(|| Type::named("f64"));
            }
            Some(if b.name == "i64" { b } else { a })
        }
        (E::Conditional, [cond, yes, no]) if truthy(&read(cond)?) => {
            let (a, b) = (read(yes)?, read(no)?);
            if a == b {
                Some(a)
            } else if a.is_number() && b.is_number() {
                Some(Type::named(if a.name == "f64" || b.name == "f64" {
                    "f64"
                } else {
                    "i64"
                }))
            } else {
                None
            }
        }
        (E::Call { name, types, .. }, [source]) if types.is_empty() => {
            let ty = read(source)?;
            match (*name, ty.name.as_str()) {
                ("size" | "len", "vec" | "string" | "set" | "dict") => Some(Type::named("i64")),
                ("sum", "vec") if ty.args.first()?.is_number() => ty.args[0].scalar_sum_type(),
                _ => None,
            }
        }
        _ => None,
    }
}

impl Checker<'_> {
    pub(super) fn arrow_result(
        &self,
        scope: &Scope,
        callback: &Expr<'_>,
        item: &Type,
    ) -> Result<Option<Type>> {
        let stored = if let E::Name(name) = callback.kind {
            let Some(f) = scope.find(name).and_then(|s| self.closures.get(&s.code)) else {
                return Ok(None);
            };
            Some(f)
        } else {
            None
        };
        let callback = stored.as_ref().map_or(callback, |f| f.node);
        let Some(params) = callback.arrow() else {
            return Ok(None);
        };
        // Only expression bodies are eligible for fusion.
        let ([(param, annotation)], [body]) = (params.as_slice(), callback.args.as_slice()) else {
            return Ok(None);
        };
        let target = if let Some(label) = annotation {
            let p =
                crate::functions::Parameter::parse_with_records(param, label, self.records.names())
                    .map_err(|e| e.at(callback.site))?;
            if p.mode == crate::functions::Mode::Ref {
                return Ok(None);
            }
            p.ty
        } else {
            item.clone()
        };
        // A named arrow's free variables are fixed at definition time.
        Ok(read_type_with(body, &|name| {
            if name == *param {
                Some(target.clone())
            } else if let Some(f) = &stored {
                Some(f.captures.get(name)?.ty.clone())
            } else {
                Some(scope.find(name)?.ty.clone())
            }
        }))
    }

    pub(super) fn map_sum(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Option<Value>> {
        let [root] = node.args.as_slice() else {
            return Ok(None);
        };
        let mut source = root;
        let mut stages = Vec::new();
        while let (
            E::Call {
                name: name @ ("map" | "filter"),
                types,
                ..
            },
            [input, callback],
        ) = (&source.kind, source.args.as_slice())
            && types.is_empty()
        {
            stages.push((source, callback, *name == "map"));
            source = input;
        }
        if stages.is_empty() {
            return Ok(None);
        }
        // The initial source visit is observable even on fallback: preserve
        // fresh names, native slots and editor references, not duplicate IR.
        let nested = std::mem::replace(&mut self.probing, true);
        let effects = std::mem::take(&mut scope.effects);
        let preview = self.expr(scope, source, None, protected);
        self.probing = nested;
        scope.effects = effects;
        let preview = preview?;
        let mut ty = preview.ty.iter_element()?;
        if preview.ty.name != "vec" {
            return Ok(None);
        }
        stages.reverse();
        for &(_, callback, map) in &stages {
            let Some(result) = self.arrow_result(scope, callback, &ty)? else {
                return Ok(None);
            };
            if map {
                ty = result;
            }
        }
        if !ty.is_number() {
            return Ok(None);
        }

        let sequence = self.expr(scope, source, None, protected)?;
        let mut element = sequence.ty.iter_element()?;
        let item = scope.fresh("fused_item");
        let output = scope.fresh("fused_sum");
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins);
        let mut current = item.clone();
        let mut lines = Vec::new();
        for (stage, callback, map) in stages {
            // Borrow ordered operands and tuple fields only during this
            // callback. Restore the surrounding mode even on diagnostics.
            let was_observing = std::mem::replace(&mut scope.observing, true);
            let lowered = self.expression_callback(scope, callback, &element, &guarded, true);
            scope.observing = was_observing;
            let (code, result) = lowered?;
            if map {
                let mapped = scope.fresh("fused_map");
                let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
                lines.push(format!("{cpp} {mapped} = ({code})({current});"));
                current = mapped;
                element = result;
            } else {
                infer::condition(&result).map_err(|e| e.at(stage.site))?;
                lines.push(format!("if (!({code})({current})) continue;"));
            }
            // Preserve the source-level adapter type despite eliding its vector.
            self.record(
                stage,
                &Value::new("", Type::new("vec", vec![element.clone()])),
            );
        }
        let (result, cpp) = if element.name == "f64" {
            lines.push(format!("{output} += {current};"));
            (Type::named("f64"), "double")
        } else {
            lines.push(format!("if (__builtin_add_overflow({output}, {current}, &{output})) throw ::std::overflow_error(\"sum: result does not fit the element type\");"));
            (Type::named("i64"), "long long")
        };
        let seq = scope.fresh("fused_source");
        let code = format!(
            "([&]() {{  auto&& {seq} = {}; {cpp} {output}{{}};\nfor (const auto& {item} : {seq}) {{\n{}\n}} return {output}; }}())",
            sequence.code,
            lines.join("\n")
        );
        Ok(Some(Value::new(code, result)))
    }

    /// With optimization off or a failed proof, evaluate the full filter
    /// before proceeding to the next adapter.
    pub(super) fn filter(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [source, callback] = node.args.as_slice() else {
            return Err(Diagnostic::new(
                "filter は配列・文字列と1引数の関数を指定してください",
            ));
        };
        let sequence = self.expr(scope, source, None, protected)?;
        let method = matches!(node.kind, E::Call { method: true, .. });
        let kind = sequence.ty.name.as_str();
        match kind {
            "vec" | "string" => {}
            "range" | "dict" if method => {}
            "windows_view" => return self.window_callback(scope, node, sequence, protected),
            "void" => return Err(Diagnostic::new(
                "値を返さない処理の結果には配列操作を続けられません",
            )
            .with_code("KUMA_API")
            .with_hint(
                "sort/reverse は値を返しません。sorted/reversed か、別の文を使ってください。",
            )),
            _ => {
                return Err(Diagnostic::new(
                    "filter は配列・文字列に対応しています（辞書・整数範囲・windowsにはメンバ記法を使ってください）",
                ));
            }
        }
        let element = sequence.ty.iter_element()?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let (arrow, result) = if self.is_local_arrow(scope, callback) {
            self.expression_callback(scope, callback, &element, &guarded, false)?
        } else {
            if self.expr(scope, callback, None, protected)?.ty.name != "function" {
                return Err(Diagnostic::new(
                    "filter の第2引数はアロー関数にしてください",
                ));
            }
            self.search_callback(scope, callback, &element)?
        };
        infer::condition(&result)?;
        let source = scope.fresh("source");
        let call = match kind {
            "vec" => format!("kuma_rt::filter({source}, {arrow})"),
            "dict" => {
                let pair = element.cpp().ok_or_else(|| unsupported(&element.name))?;
                format!("kuma_rt::cpp_filter(::kuma_rt::forward_values<{pair}>({source}), {arrow})")
            }
            _ => format!("kuma_rt::cpp_filter({source}, {arrow})"),
        };
        let mut value = Value::new(
            format!(
                "([&]() {{ auto&& {source} = {}; return {call}; }}())",
                sequence.code
            ),
            Type::new("vec", vec![element]),
        );
        if kind == "vec"
            && self.facts.active()
            && self.facts.safe_filter(scope, node)
            && scope.find("filter").is_none()
            && !self.functions.contains_key("filter")
            && !self.records.contains("filter")
        {
            value.filtered = Some(Box::new((sequence, arrow)));
        }
        Ok(value)
    }
}
