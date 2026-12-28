//! Binary steps on numeric sequences. Each API specifies independently
//! whether the accumulator and the element are values or borrowed operands.
use super::{Checker, Result, utility::empty_array};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let E::Call { name, method, .. } = node.kind else {
        return false;
    };
    (method || scope.find(name).is_none())
        && (matches!(name, "fold_left" | "fold_right" | "reduce")
            || !method && name == "prefix_scan")
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    /// Use the normal expression checker to validate lexical captures first.
    /// Only direct, unannotated expression steps need this mixed convention.
    /// Block bodies and specialized closures belong to the closure checker.
    pub(super) fn numeric_step(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        operands: [(&Type, bool); 2],
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let (E::Lambda { params }, [body]) = (&callback.kind, callback.args.as_slice()) else {
            return Err(unsupported("binary sequence callback"));
        };
        self.expr(scope, callback, None, protected)?;
        if params.len() != 2 {
            return Err(Diagnostic::new(format!(
                "引数は {} 個必要です（指定は 2 個）",
                params.len()
            ))
            .at(callback.site));
        }
        scope.with_block(|scope| {
            let mut declarations = Vec::with_capacity(2);
            for (&name, (ty, borrowed)) in params.iter().zip(operands) {
                let input = if borrowed {
                    "const auto&".to_owned()
                } else {
                    cpp(ty)?
                };
                let code = scope.at_site(callback.site, |scope| {
                    let symbol = scope
                        .bind(name, ty.clone())
                        .map_err(|e| e.at(callback.site))?;
                    symbol.readonly = borrowed;
                    Ok::<_, Diagnostic>(symbol.code.clone())
                })?;
                declarations.push(format!("{input} {code}"));
            }
            let result = self.expr(scope, body, None, protected)?;
            result.ty.owned(true).map_err(|e| e.at(callback.site))?;
            let code = format!(
                "[&]({}) -> {} {{\nreturn {};\n}}",
                declarations.join(", "),
                cpp(&result.ty)?,
                result.code
            );
            Ok((code, result.ty))
        })
    }

    pub(super) fn dispatch_steps(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { name, types, .. } = &node.kind else {
            unreachable!()
        };
        if !types.is_empty() {
            return Err(unsupported(name));
        }
        let [arg, second, third] = node.args.as_slice() else {
            return Err(unsupported(name));
        };
        let hint = empty_array(arg).then(|| Type::new("vec", vec![Type::named("i64")]));
        let source = self.expr(scope, arg, hint.as_ref(), protected)?;
        if !matches!(source.ty.name.as_str(), "vec" | "range") {
            return Err(unsupported("sequence step source"));
        }
        let item = source.ty.loop_element()?;
        if !item.is_numeric() {
            return Err(unsupported("sequence step element"));
        }
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let (initial, callback) = if *name == "reduce" {
            (third, second)
        } else {
            (second, third)
        };
        let seed = self.expr(scope, initial, None, &guarded)?;
        if !seed.ty.is_numeric() {
            return Err(unsupported("sequence step initial"));
        }
        let operands = match *name {
            "fold_right" => [(&item, true), (&seed.ty, false)],
            "fold_left" => [(&seed.ty, false), (&item, true)],
            _ => [(&seed.ty, false), (&item, false)],
        };
        let (step, result) = self.numeric_step(scope, callback, operands, &guarded)?;
        if result != seed.ty {
            if *name == "prefix_scan" {
                return Err(Diagnostic::new(
                    "prefix_scan の演算の戻り値は初期値と同じ型にしてください",
                )
                .at(callback.site));
            }
            return Err(unsupported("changing accumulator type"));
        }
        let value = cpp(&result)?;
        let element = cpp(&item)?;
        match *name {
            "prefix_scan" => {
                let input = scope.fresh("scan_source");
                let start = scope.fresh("scan_initial");
                let routine = if source.ty.name == "vec" {
                    "::ac_detail::prefix_scan_values".to_owned()
                } else {
                    format!("::kuma_rt::prefix_scan_sequence<{element}, false, false>")
                };
                Ok(Value::new(
                    format!(
                        "([&]() {{ const auto& {input} = {}; {value} {start} = {}; return {routine}({input}, {start}, {step}); }}())",
                        source.code, seed.code
                    ),
                    Type::new("vec", vec![result]),
                ))
            }
            "reduce" => {
                let input = scope.fresh("aggregate_source");
                let start = scope.fresh("initial");
                Ok(Value::new(
                    format!(
                        "([&]() {{ auto&& {input} = {}; {value} {start} = {}; return kuma_rt::fold<{element}>({input}, {step}, std::move({start})); }}())",
                        source.code, seed.code
                    ),
                    result,
                ))
            }
            _ => {
                let right = *name == "fold_right";
                ordered_with_borrow(scope, &[source, seed], result, true, |ns| {
                    format!(
                        "::kuma_rt::sequence_fold<{right}, true, false, {element}, {value}>({}, std::optional<{value}>{{{}}}, {step})",
                        ns[0], ns[1]
                    )
                })
            }
        }
    }
}
