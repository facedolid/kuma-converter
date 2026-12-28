//! Slices keep the receiver alive through all argument evaluations. Bracket
//! operands are supplied in axis order; sliced() keywords retain source order.
use super::{Checker, Result, facts, receiver, utility::empty_array};
use crate::{
    Diagnostic, Location, Type, builtin,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
enum Use {
    Copy,
    View,
    Sum,
}

fn copy_type(source: &Type) -> Result<Option<Type>> {
    Ok(Some(match source.name.as_str() {
        "vec" | "list" | "deque" | "string" => source.clone(),
        "range" | "array" | "enumerate_view" | "zip_view" | "product_view" | "window_row" => {
            Type::new("vec", vec![source.iter_element()?])
        }
        "SortedList" => Type::new("vec", vec![source.loop_element()?]),
        _ => return Ok(None),
    }))
}

fn copy_helper(scope: &mut Scope, source: &Type, result: &Type, signed: bool) -> Result<String> {
    let effects = &mut scope.effects;
    effects.uses_slice_copy = true;
    effects.non_core_slice |= !(signed && *source == Type::new("vec", vec![Type::named("i64")]));
    effects.add("SLICE_BOUNDS");
    match source.name.as_str() {
        "SortedList" => {
            effects.add("SORTED_LIST");
            effects.add("SORTED_LIST_SLICE");
            Ok("sorted_list_slice".into())
        }
        "range" => {
            effects.add("INTEGER_RANGE");
            effects.add("RANGE_SLICE");
            Ok("range_slice".into())
        }
        "enumerate_view" | "zip_view" | "product_view" | "window_row" => {
            effects.add("VIEW_LENGTH");
            effects.add("VIEW_SLICE");
            let cpp = result
                .args
                .first()
                .and_then(Type::cpp)
                .ok_or_else(|| unsupported("slice element"))?;
            Ok(format!("slice_view<{cpp}>"))
        }
        _ => {
            effects.add("SLICE_COPY");
            Ok("slice".into())
        }
    }
}

fn check_bounds(present: &[bool; 3], bounds: &[Value]) -> Result<()> {
    if present.iter().filter(|p| **p).count() != bounds.len() {
        return Err(unsupported("slice bounds"));
    }
    if bounds.iter().any(|b| !b.ty.is_integer()) {
        return Err(Diagnostic::new("スライスの端点・stepは整数にしてください"));
    }
    Ok(())
}

fn emit_bounds(
    scope: &mut Scope,
    code: &mut String,
    present: &[bool; 3],
    bounds: &[Value],
    wrap_optional: bool,
) -> Result<Vec<String>> {
    let mut it = bounds.iter();
    let mut args = Vec::with_capacity(3);
    for &has_bound in present {
        if has_bound {
            let value = it.next().ok_or_else(|| unsupported("slice bound"))?;
            let name = scope.fresh("slice_bound");
            code.push_str(&format!(
                "auto {name} = ::kuma_rt::slice_argument({}); ",
                value.code
            ));
            args.push(if wrap_optional {
                format!("std::optional<::i128>({name})")
            } else {
                name
            });
        } else {
            args.push("std::nullopt".to_owned());
        }
    }
    Ok(args)
}

impl Checker<'_> {
    pub(super) fn slice(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.brackets(scope, n, Use::Copy, protected)
    }

    fn brackets(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        usage: Use,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (E::Slice(present), [base, rest @ ..]) = (&n.kind, n.args.as_slice()) else {
            return Err(unsupported("slice"));
        };
        let sequence = self.expr(scope, base, None, protected)?;
        let result = copy_type(&sequence.ty)?.ok_or_else(|| {
            Diagnostic::new("スライスには配列・文字列・整数範囲などの対応する列を使ってください")
        })?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins);
        // Brackets check all bound types only after evaluating every expression.
        let bounds = rest
            .iter()
            .map(|e| self.expr(scope, e, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        check_bounds(present, &bounds)?;
        let source = scope.fresh("slice_source");
        let mut code = format!("([&]() {{ auto&& {source} = {}; ", sequence.code);
        let args = emit_bounds(scope, &mut code, present, &bounds, true)?;
        let ty = match usage {
            Use::Copy => {
                let signed = bounds
                    .iter()
                    .all(|b| matches!(b.ty.name.as_str(), "i32" | "i64"));
                let method = copy_helper(scope, &sequence.ty, &result, signed)?;
                code += &format!("return kuma_rt::{method}({source}, {}); ", args.join(", "));
                result
            }
            Use::View => {
                let view = self.unit_slice(scope, n.site);
                code += &format!("return {view}({source}, {}, {}); ", args[0], args[1]);
                result
            }
            Use::Sum => {
                scope.effects.add("SLICE_BOUNDS");
                let ty = result
                    .args
                    .first()
                    .and_then(Type::scalar_sum_type)
                    .ok_or_else(|| unsupported("slice sum"))?;
                let cpp = ty.cpp().ok_or_else(|| unsupported("slice sum"))?;
                let span = scope.fresh("bounds");
                let first = scope.fresh("first");
                code += &format!(
                    "const auto {span} = ::kuma_rt::slice_bounds({source}.size(), {}); ",
                    args.join(", ")
                );
                code += &format!("const auto {first} = {source}.cbegin() + {span}.start; ");
                code += &format!(
                    "return ::ac_detail::nested_sum::kuma_reduce<false, {cpp}>(std::ranges::subrange({first}, {first} + {span}.count), [](auto item) {{ return static_cast<{cpp}>(item); }}, \"sum\"); "
                );
                ty
            }
        };
        code += "}())";
        Ok(Value::new(code, ty))
    }

    pub(super) fn assign_slice(
        &mut self,
        scope: &mut Scope,
        lhs: &Expr<'_>,
        op: &str,
        rhs: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let (E::Slice(present), [base, rest @ ..]) = (&lhs.kind, lhs.args.as_slice()) else {
            return Err(unsupported("slice assignment"));
        };
        let owner = self.expr(scope, base, None, protected)?;
        let fixed = owner.ty.name == "array";
        if op != "="
            || !matches!(
                owner.ty.name.as_str(),
                "vec" | "array" | "deque" | "list" | "string"
            )
        {
            return Err(Diagnostic::new(
                "スライス代入は配列・固定長配列・deque・list・文字列への = に対応しています",
            ));
        }
        owner.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let bounds = rest
            .iter()
            .map(|e| self.expr(scope, e, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        let expected = copy_type(&owner.ty)?.ok_or_else(|| unsupported("slice assignment type"))?;
        // Record the writable projection without generating a read or a copy.
        let mut target = Value::new("", expected.clone());
        target.lvalue = true;
        target.origins = owner.origins;
        self.record(lhs, &target);
        let replacement = self.expr(scope, rhs, Some(&expected), &guarded)?;
        let replacement = if fixed {
            if !matches!(replacement.ty.name.as_str(), "vec" | "array")
                || replacement.ty.args.first() != owner.ty.args.first()
            {
                return Err(Diagnostic::new(
                    "固定長配列のスライスには同じ要素型の配列・固定長配列を代入してください",
                )
                .at(rhs.site));
            }
            replacement.ty.owned(false).map_err(|e| e.at(rhs.site))?;
            replacement
        } else {
            replacement.convert(&expected, crate::infer::Context::Implicit)?
        };
        // Assignment validates the RHS before rejecting noninteger bounds.
        check_bounds(present, &bounds)?;
        scope.effects.add("SLICE_BOUNDS");
        scope.effects.add("SLICE_ASSIGNMENT");
        let source = scope.fresh("slice_target");
        let mut code = format!("{{ auto&& {source} = {}; ", owner.code);
        let args = emit_bounds(scope, &mut code, present, &bounds, false)?;
        let name = scope.fresh("slice_replacement");
        let cpp = replacement
            .ty
            .cpp()
            .ok_or_else(|| unsupported("slice replacement type"))?;
        code += &format!("{cpp} {name} = {}; ", replacement.code);
        code += &format!(
            "kuma_rt::assign_slice({source}, {}, std::move({name})); }}",
            args.join(", ")
        );
        Ok(code)
    }

    pub(super) fn sliced(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.sliced_call(scope, n, hint, false, protected)
    }

    fn sliced_call(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        view: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let signature = || Diagnostic::new("sliced(a[, start, stop, step]) と書いてください");
        let keywords = match &n.kind {
            E::Call { types, .. } if types.is_empty() => &[][..],
            E::KeywordCall { keywords, .. } => keywords.as_slice(),
            _ => return Err(signature()),
        };
        let [base, rest @ ..] = n.args.as_slice() else {
            return Err(signature());
        };
        let fields = ["start", "stop", "step"];
        if rest.len() > fields.len() {
            return Err(signature());
        }
        // The syntax adapter stores keywords in a map. Evaluate their
        // expressions in source order before arranging the runtime arguments.
        let mut keywords = keywords.iter().collect::<Vec<_>>();
        keywords.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
        let mut indices: Vec<usize> = (0..rest.len()).collect();
        for (keyword, _) in &keywords {
            let slot = fields
                .iter()
                .position(|k| k == keyword)
                .ok_or_else(signature)?;
            if indices.contains(&slot) {
                return Err(signature());
            }
            indices.push(slot);
        }
        let default = Type::new("vec", vec![Type::named("i64")]);
        let expected =
            empty_array(base).then(|| hint.filter(|t| t.name == "vec").unwrap_or(&default));
        let sequence = self.expr(scope, base, expected, protected)?;
        let result = copy_type(&sequence.ty)?.ok_or_else(|| {
            Diagnostic::new("sliced には配列・文字列・整数範囲などの対応する列を渡してください")
                .at(base.site)
        })?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let mut operands = vec![sequence];
        let args = rest.iter().chain(keywords.iter().map(|(_, arg)| arg));
        for (arg, &slot) in args.zip(&indices) {
            let value = self.expr(scope, arg, None, &guarded)?;
            let code = format!("::kuma_rt::slice_argument({})", value.code);
            let int = Type::named("i128");
            if slot == 2 {
                if !value.ty.is_integer() {
                    return Err(Diagnostic::new("sliced の step は整数にしてください").at(arg.site));
                }
                operands.push(Value::new(code, int));
            } else {
                if !(value.ty.is_integer()
                    || (value.ty.name == "optional"
                        && value.ty.args.first().is_some_and(Type::is_integer)))
                {
                    return Err(Diagnostic::new(
                        "sliced の端点は整数または整数の optional にしてください",
                    )
                    .at(arg.site));
                }
                operands.push(Value::new(
                    format!("std::optional<::i128>({code})"),
                    Type::new("optional", vec![int]),
                ));
            }
        }
        let helper = if view {
            self.unit_slice(scope, n.site)
        } else {
            copy_helper(scope, &operands[0].ty, &result, false)?
        };
        ordered_with_borrow(scope, &operands, result, true, |names| {
            let mut bounds = ["std::nullopt", "std::nullopt", "1LL"];
            for (&slot, name) in indices.iter().zip(&names[1..]) {
                bounds[slot] = name.as_str();
            }
            let source = &names[0];
            let [start, stop, step] = bounds;
            if view {
                format!("{helper}({source}, {start}, {stop})")
            } else {
                format!(
                    "([&]() {{ if ({step} == 0) throw std::invalid_argument(\"sliced: step must not be zero\"); return ::kuma_rt::{helper}({source}, {start}, {stop}, {step}); }}())"
                )
            }
        })
    }

    fn unit_slice(&mut self, scope: &mut Scope, site: Location) -> String {
        scope.effects.add("SLICE_BOUNDS");
        self.helper(scope, site, "unit_slice", "unit_slice", |helper| format!(
            "auto {helper}(const auto& values, auto first, auto last) {{\n    const auto bounds = ::kuma_rt::slice_bounds(values.size(), first, last, std::nullopt);\n    const auto begin = values.cbegin() + bounds.start;\n    return std::ranges::subrange(begin, begin + bounds.count);\n}}"
        ))
    }

    /// Replace the copy only for an immediate scalar read of a pure interval
    /// on an independently owned integer vector. Explicit steps still copy.
    pub(super) fn slice_reduction(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Option<Value>> {
        let (E::Call { name, .. }, [slice]) = (&n.kind, n.args.as_slice()) else {
            return Ok(None);
        };
        // The editor walks the complete overload search without fusion.
        if scope.trace.is_some() || !self.facts.active() || scope.find(name).is_some() {
            return Ok(None);
        }
        let brackets = match &slice.kind {
            E::Slice([_, _, false]) => true,
            E::Call {
                name: "sliced",
                types,
                ..
            } if types.is_empty() && slice.args.len() <= 3 => false,
            E::KeywordCall {
                name: "sliced",
                keywords,
                ..
            } if slice.args.len() <= 3 && !keywords.iter().any(|(k, _)| *k == "step") => false,
            _ => return Ok(None),
        };
        let direct_sum = brackets && *name == "sum";
        if !direct_sum && !self.facts.extended() {
            return Ok(None);
        }
        let Some(Expr {
            kind: E::Name(owner),
            ..
        }) = slice.args.first()
        else {
            return Ok(None);
        };
        let Some(symbol) = scope.independent(owner) else {
            return Ok(None);
        };
        if symbol.ty.name != "vec"
            || !symbol.ty.args.first().is_some_and(Type::is_integer)
            || !facts::observes(&mut self.facts, scope, slice, "")
        {
            return Ok(None);
        }
        if direct_sum {
            let slice_type = symbol.ty.clone();
            let value = self
                .brackets(scope, slice, Use::Sum, protected)
                .map_err(|e| e.at(slice.site))?;
            self.record(slice, &Value::new("", slice_type));
            return Ok(Some(value));
        }
        // Unit views are selected after the ordinary receiver overload probes.
        let probes = receiver::probes(n);
        if probes > 0 {
            let before = scope.probe_start();
            let nested = std::mem::replace(&mut self.probing, true);
            let preview = self.expr(scope, slice, None, protected);
            self.probing = nested;
            preview?;
            scope.repeat_probes(before, probes - 1)?;
        }
        let interval = if brackets {
            self.brackets(scope, slice, Use::View, protected)
        } else {
            self.sliced_call(scope, slice, None, true, protected)
        }
        .map_err(|e| e.at(slice.site))?;
        self.record(slice, &interval);
        builtin::reduction(scope, name, &[interval]).map(Some)
    }
}
