//! Values and operators are checked once higher-priority overloads decline.
//! Only conditional branches can inherit a whole-aggregate copy alternative.
use crate::{
    Diagnostic, Location, Type,
    check::{self, Checker, Result},
    infer, literal, parse_type,
    program::{Expr, ExprKind as E},
    range,
    scope::Scope,
    unary,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

// Without an initializer, stack<T> s can also be a comparison.
// Only offer the declaration hint after name resolution fails.
fn comparison_diagnostic(
    err: Diagnostic,
    operators: &[(&str, Location)],
    args: &[Expr<'_>],
) -> Diagnostic {
    if err.code == "KUMA_NAME"
        && let [("<", open), (">", _)] = operators
        && let [head, element, binding] = args
        && err.location == Some(head.site)
        && head.site.line == open.line
        && head.site.end_column == open.column
        && let E::Name(kind @ ("stack" | "queue")) = head.kind
        && let E::Name(ty) = element.kind
        && let E::Name(var) = binding.kind
        && parse_type(&format!("{kind}<{ty}>")).is_ok()
    {
        return err.with_hint(format!(
            "空のコンテナを宣言するには {kind}<{ty}> {var}{{}} のように初期化してください。"
        ));
    }
    err
}

impl Checker<'_> {
    pub(super) fn value_expression(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        copy_type: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = n.args.as_slice();
        match (&n.kind, args) {
            (E::AclVectorList, _) => {
                let ty = hint
                    .filter(|ty| ty.name == "vec" && ty.args.first().is_some_and(Type::is_modint))
                    .ok_or_else(|| unsupported("ACL vector initializer"))?;
                self.vector_list_with_acl(scope, args, ty, protected, true)
            }
            (E::DirectInit { .. } | E::DefaultInit, _) => {
                self.initializer(scope, n, hint, protected)
            }
            (E::Literal { ty, raw }, []) => match *ty {
                "i64" => Value::integer_literal(raw, false),
                "f64" => Value::float_literal(raw),
                "bool" if matches!(*raw, "true" | "false") => {
                    Ok(Value::new(*raw, Type::named("bool")))
                }
                "char" | "string" => literal::quoted(raw, *ty == "char"),
                other => Err(unsupported(other)),
            },
            (
                E::RangeSum {
                    edges,
                    method,
                    kwargs,
                },
                _,
            ) => self.range_sum_edges(scope, n, edges, *method, *kwargs, protected),
            (E::Name(name), []) => {
                scope.record_use(name, n.site);
                if let Some(symbol) = scope.find(name)
                    && symbol.ty.name == "function"
                {
                    return Ok(Value::new(&symbol.code, symbol.ty.clone()));
                }
                if scope.find(name).is_none()
                    && let Some(value) = check::utility::grid_constant(name)
                {
                    return Ok(value);
                }
                Value::name(scope, name)
            }
            (E::Lambda { .. } | E::TypedLambda { .. }, [_])
            | (E::BlockLambda { .. }, [])
            | (E::PatternLambda { .. }, _) => {
                self.validate_arrow(scope, n)?;
                Ok(Value::new("", Type::named("function")))
            }
            (E::NativeInteger(part), args) => {
                let ctx = check::Context {
                    protected: protected.clone(),
                    ..Default::default()
                };
                let code = self.cpp23(scope, part, args, &ctx, false)?;
                Ok(Value::new(code, Type::named("i64")))
            }
            (E::Native(annotation), _) => self.native(scope, n, *annotation, protected),
            (E::Standard(name), _) if check::standard::search_iterator(name) => {
                self.iterator(scope, n, name, protected)
            }
            (E::ScalarUpdate { .. }, [_]) => self.scalar_update(scope, n, protected, false),
            (E::Unary("*"), [_]) => self.iterator(scope, n, "*", protected),
            (E::Binary("==" | "!=" | "<" | "<=" | ">" | ">=" | "+" | "-"), [_, _]) => {
                self.iterator_binary(scope, n, protected, false)
            }
            (E::StandardInit { ty, braced }, _) => {
                self.standard_init(scope, n, ty, *braced, protected)
            }
            (E::Standard(name), _) => self.qualified(scope, n, name, None, protected),
            (E::StandardTemplate { name, types }, _) => {
                self.qualified(scope, n, name, Some(types), protected)
            }
            (E::Unary(op), [child]) => {
                if *op == "-"
                    && let E::Literal { ty: "i64", raw } = child.kind
                {
                    return Value::integer_literal(raw, true).map_err(|e| e.at(child.site));
                }
                let value = self.expr(scope, child, None, protected)?;
                unary::apply_scoped(scope, op, value)
            }
            (E::Binary(op), [left, right]) => {
                self.binary_expression(scope, op, left, right, protected)
            }
            (E::Slice(_), _) => self.slice(scope, n, protected),
            (E::Index, [owner, subscript]) => Ok(self
                .subscript(
                    scope,
                    owner,
                    subscript,
                    protected,
                    n.site,
                    check::reference::Projection::Read,
                )?
                .value),
            (E::Member(name), [owner]) => self.member_at(scope, owner, name, protected, n.site),
            (E::Conditional, [test, yes, no]) => {
                let cond = self.expr(scope, test, None, protected)?;
                infer::condition(&cond.ty)?;
                let yes = self.expr_with_copy(scope, yes, hint, copy_type, protected)?;
                let no = self.expr_with_copy(scope, no, hint, copy_type, protected)?;
                let target = copy_type
                    .filter(|ty| **ty == yes.ty && yes.ty == no.ty)
                    .or(hint);
                Value::conditional(cond, yes, no, target)
            }
            (E::Comprehension { .. }, _) => self.comprehension(scope, n, hint, protected),
            (E::ArraySpread, _) => self.array_spread(scope, n, hint, protected),
            (E::DictSpread, _) => self.dict_spread(scope, n, hint, protected),
            (E::Tuple | E::Array, _) => self.collection_literal(scope, n, hint, protected),
            (E::CompareChain(operators), _) => self
                .comparison_chain(scope, operators, args, protected)
                .map_err(|err| comparison_diagnostic(err, operators, args)),
            (E::Unsupported(what), _) => Err(unsupported(what)),
            _ => Err(unsupported("expression shape")),
        }
    }

    fn binary_expression(
        &mut self,
        scope: &mut Scope,
        op: &str,
        left: &Expr<'_>,
        right: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let a = self.expr(scope, left, None, protected)?;
        let column = (op == "*" && a.ty.name == "matrix" && matches!(right.kind, E::Array))
            .then(|| Type::new("vec", a.ty.args.clone()));
        let b = self.expr(scope, right, column.as_ref(), protected)?;
        if matches!(op, "*" | "+" | "-") && a.ty.name == "matrix" && b.ty.name == "matrix" {
            return check::dispatch_library::matrix_binary(scope, op, a, b);
        }
        if matches!(op, "*" | "/") && (a.ty.name == "matrix" || b.ty.name == "matrix") {
            return check::matrix_ops::binary(scope, op, a, b);
        }
        if op == ".." {
            return range::integer_range(scope, op, &[a, b]);
        }
        if (a.ty.is_modint() || b.ty.is_modint()) && !matches!(op, "&&" | "||" | "**") {
            return check::modint::binary(scope, op, a, b);
        }
        Value::binary_operand(scope, op, a, b, left.is_print_call())
    }

    fn comparison_chain(
        &mut self,
        scope: &mut Scope,
        operators: &[(&str, crate::Location)],
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        use std::fmt::Write;

        if operators.len() < 2
            || args.len() != operators.len() + 1
            || !operators
                .iter()
                .all(|(op, _)| matches!(*op, "<" | ">" | "<=" | ">="))
        {
            return Err(unsupported("comparison chain"));
        }
        // Resolve every operand before checking pairs. An earlier iterator
        // stays live while subsequent operands are evaluated.
        let mut guarded = protected.clone();
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let value = self.iterator_operand(scope, arg, &guarded)?;
            if value.ty.is_iterator() {
                guarded.extend(value.origins.iter().cloned());
            }
            values.push(value);
        }
        // Check only types, using the ordinary comparison path. Its discarded
        // temporaries still participate in the converter's fresh-name order.
        for (&(op, site), pair) in operators.iter().zip(values.windows(2)) {
            let comparison = Expr {
                site,
                kind: E::Binary(op),
                args: pair
                    .iter()
                    .map(|v| Expr {
                        site,
                        kind: E::Resolved(crate::program::Resolved(Box::new(Value::new(
                            "",
                            v.ty.clone(),
                        )))),
                        args: vec![],
                    })
                    .collect(),
            };
            self.iterator_binary(scope, &comparison, protected, false)
                .map_err(|e| e.at(site))?;
        }

        // Each comparison guards the next snapshot, so the middle operand
        // is evaluated once and later side effects can be skipped.
        let mut code = String::from("([&]() { ");
        let mut previous: Option<(String, String)> = None;
        for (i, mut value) in values.into_iter().enumerate() {
            if matches!(value.ty.name.as_str(), "u32" | "u64") {
                value = value.convert(&Type::named("i128"), infer::Context::Implicit)?;
            }
            let ty = value.ty.cpp().ok_or_else(|| unsupported(&value.ty.name))?;
            let name = scope.fresh("compare_operand");
            write!(code, "{ty} {name} = ({}); ", value.code).unwrap();
            if let Some((prev, prev_ty)) = previous {
                let op = operators[i - 1].0;
                let comparison = if (prev_ty == "::u128" || ty == "::u128")
                    && prev_ty != "long double"
                    && ty != "long double"
                {
                    format!("::kuma_rt::compare_u128_integers({prev}, {name}) {op} 0")
                } else {
                    format!("{prev} {op} {name}")
                };
                write!(code, "if (!static_cast<bool>({comparison})) return false; ").unwrap();
            }
            previous = Some((name, ty));
        }
        code.push_str("return true; }())");
        Ok(Value::new(code, Type::named("bool")))
    }
}
