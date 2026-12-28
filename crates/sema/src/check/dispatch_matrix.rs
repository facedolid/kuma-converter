//! Standard matrix operators. A shaped Matrix retains zero-width dimensions;
//! row sequences and shaped arguments must not be mixed by matrix_product.
use super::{Checker, HeaderFeature, Result, utility::empty_array};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn operator(name: &str) -> bool {
    matches!(
        name,
        "matrix_identity" | "matrix_product" | "matrix_trace" | "matrix_power" | "matrix_power_sum"
    )
}

fn rows(element: Type) -> Type {
    Type::new("vec", vec![Type::new("vec", vec![element])])
}

fn item(ty: &Type) -> Option<&Type> {
    match ty.name.as_str() {
        "matrix" => ty.args.first(),
        "vec" => ty.args.first().filter(|t| t.name == "vec")?.args.first(),
        _ => None,
    }
}

pub(super) fn operator_call(
    scope: &mut Scope,
    operands: &[Value],
    result: Type,
    routine: &str,
    dynamic: bool,
    two_matrices: bool,
    borrow: bool,
) -> Result<Value> {
    let invoke = |names: &[String]| {
        let call = format!("::ac_detail::matrix::{routine}({})", names.join(", "));
        if !dynamic {
            return call;
        }
        // Power's second operand is the exponent and has no modulus.
        let mut checks = String::new();
        for n in names.iter().take(if two_matrices { 2 } else { 1 }) {
            checks.push_str(&format!("::kuma_rt::validate_current_modints({n}); "));
        }
        format!("([&]() {{ {checks}return {call}; }}())")
    };
    if borrow {
        ordered_with_borrow(scope, operands, result, true, invoke)
    } else {
        snapshots(scope, operands, result, invoke)
    }
}

impl Checker<'_> {
    fn matrix_operand(
        &mut self,
        scope: &mut Scope,
        name: &str,
        arg: &Expr<'_>,
        default: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let empty = matches!(arg.kind, E::Array) && arg.args.iter().all(empty_array);
        let hint =
            empty.then(|| rows(item(default).cloned().unwrap_or_else(|| Type::named("i64"))));
        let value = self.expr(scope, arg, hint.as_ref(), protected)?;
        if !item(&value.ty).is_some_and(|t| t.is_numeric() || t.is_modint()) {
            return Err(Diagnostic::new(format!(
                "{name} には数値またはmodintの行の列か matrix を渡してください"
            ))
            .at(arg.site));
        }
        Ok(value)
    }

    pub(super) fn matrix_operator(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &[Expr<'_>],
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if name == "matrix_identity" {
            if args.len() != 1 || types.len() > 1 {
                return Err(Diagnostic::new("matrix_identity<T>(n) と書いてください"));
            }
            let element = types
                .first()
                .map(|s| parse_type_with_records(s, self.records.names()))
                .transpose()?
                .or_else(|| hint.filter(|t| t.name == "matrix")?.args.first().cloned())
                .unwrap_or_else(|| Type::named("i64"));
            if !element.is_numeric() && !element.is_modint() {
                return Err(Diagnostic::new(
                    "matrix_identity の要素には数値またはmodintを使ってください",
                ));
            }
            let size = self.expr(scope, &args[0], None, protected)?;
            if !size.ty.is_integer() {
                return Err(
                    Diagnostic::new("matrix_identity の大きさには整数を使ってください")
                        .at(args[0].site),
                );
            }
            let cpp = element
                .cpp()
                .ok_or_else(|| unsupported("matrix identity"))?;
            let result = Type::new("matrix", vec![element]);
            scope.effects.annotation(&result);
            return Ok(Value::new(
                format!(
                    "::ac_detail::matrix::kuma_matrix_identity<{cpp}>({})",
                    size.code
                ),
                result,
            ));
        }
        let trace = name == "matrix_trace";
        let product = name == "matrix_product";
        if types.is_empty()
            && ((product && (3..=5).contains(&args.len()))
                || (name == "matrix_power" && args.len() == 4))
        {
            return self.matrix_semiring(scope, name, args, hint, protected);
        }
        if !types.is_empty() || args.len() != if trace { 1 } else { 2 } {
            return Err(Diagnostic::new(format!(
                "{name} の行列と第2引数を確認してください"
            )));
        }
        let default = rows(Type::named("i64"));
        let hint = hint
            .filter(|t| t.name == "vec" && item(t).is_some())
            .unwrap_or(&default);
        let left = self.matrix_operand(scope, name, &args[0], hint, protected)?;
        let repr = left.ty.clone();
        let element = item(&repr)
            .ok_or_else(|| unsupported("matrix element"))?
            .clone();
        let mut operands = vec![left];
        if let Some(arg) = args.get(1) {
            let mut guarded = protected.clone();
            guarded.extend(operands[0].origins.iter().cloned());
            let right = if product {
                let right = self.matrix_operand(scope, name, arg, &repr, &guarded)?;
                if repr != right.ty {
                    return Err(Diagnostic::new(
                        "matrix_product の行列表現と要素型を揃えてください",
                    ));
                }
                right
            } else {
                let power = self.expr(scope, arg, None, &guarded)?;
                if !power.ty.is_integer() {
                    return Err(Diagnostic::new("行列の指数は整数にしてください").at(arg.site));
                }
                power
            };
            operands.push(right);
        }
        let prefix = if repr.name == "matrix" {
            "kuma_shaped_"
        } else {
            "kuma_"
        };
        let routine = if trace || product {
            format!("{prefix}{name}")
        } else {
            format!("{prefix}matrix_power<{}>", name == "matrix_power_sum")
        };
        scope.effects.header_features.insert(HeaderFeature::Matrix);
        let dynamic = element.name == "dynamic_modint";
        operator_call(
            scope,
            &operands,
            if trace { element } else { repr },
            &routine,
            dynamic,
            product,
            true,
        )
    }

    fn matrix_semiring(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &[Expr<'_>],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let product = name == "matrix_product";
        let default = rows(Type::named("i64"));
        let hint = if matches!(args[0].kind, E::Array) {
            hint.filter(|t| t.name == "vec" && item(t).is_some())
                .or_else(|| args[0].args.iter().all(empty_array).then_some(&default))
        } else {
            None
        };
        let left = self.expr(scope, &args[0], hint, protected)?;
        let repr = left.ty.clone();
        let Some(element) = item(&repr) else {
            return Err(Diagnostic::new(format!(
                "{name} の演算指定には matrix<T> または行の列を使ってください"
            ))
            .at(args[0].site));
        };
        let dynamic = self
            .matrix_element(element)
            .map_err(|e| e.at(args[0].site))?;
        if dynamic && element.name != "dynamic_modint" {
            return Err(unsupported("nested dynamic matrix semiring"));
        }
        let mut guarded = protected.clone();
        guarded.extend(left.origins.iter().cloned());
        let right = self.expr(scope, &args[1], product.then_some(&repr), &guarded)?;
        if product && right.ty != repr {
            return Err(
                Diagnostic::new("matrix_product の行列表現と要素型を揃えてください")
                    .at(args[1].site),
            );
        }
        if !product && !right.ty.is_integer() {
            return Err(Diagnostic::new("行列の指数は整数にしてください").at(args[1].site));
        }
        guarded.extend(right.origins.iter().cloned());
        let expected = if product { element } else { &repr };
        let identity = self.expr(scope, &args[2], Some(expected), &guarded)?;
        let identity = if repr.name == "vec" && !product {
            if identity.ty != repr {
                return Err(Diagnostic::new(
                    "matrix_power の単位元の行列表現と要素型を底に揃えてください",
                )
                .at(args[2].site));
            }
            identity
        } else {
            identity
                .convert(expected, Context::Implicit)
                .map_err(|e| e.at(args[2].site))?
        };
        guarded.extend(identity.origins.iter().cloned());
        let mut values = vec![left, right, identity];
        let parameters = [expected.clone(), expected.clone()];
        for arg in &args[3..] {
            let function = self.expr(scope, arg, None, &guarded)?;
            if function.ty.name != "function" {
                return Err(
                    Diagnostic::new("半環の演算には2引数の関数を渡してください").at(arg.site)
                );
            }
            let (code, result) = if self.is_local_arrow(scope, arg) {
                let closure = self
                    .local_value(scope, arg, &function)?
                    .with_result(expected);
                self.apply_callback(scope, &closure, &parameters, &guarded, Some(0))?
            } else {
                self.named_callback(scope, arg, &parameters)?
            };
            if &result != expected {
                return Err(
                    Diagnostic::new(format!("半環の演算は {expected} を返してください"))
                        .at(arg.site),
                );
            }
            values.push(Value::new(code, Type::named("function")));
        }
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported("matrix semiring element"))?;
        if product && args.len() < 5 {
            if !element.is_numeric() && !element.is_modint() {
                return Err(Diagnostic::new(
                    "行列積の演算を省略する場合は数値またはmodintを使ってください",
                ));
            }
            for op in ["+", "*"].into_iter().skip(args.len() - 3) {
                let arithmetic = if element.is_integer() {
                    format!(
                        "::ac_detail::matrix::KumaCheckedInteger<{cpp}>::arithmetic<'{op}'>(a, b)"
                    )
                } else {
                    format!("a {op} b")
                };
                values.push(Value::new(
                    format!("[]({cpp} a, {cpp} b) -> {cpp} {{ return {arithmetic}; }}"),
                    Type::named("function"),
                ));
            }
        }
        scope.effects.header_features.insert(HeaderFeature::Matrix);
        let call = semiring_call(scope, name, &values, &cpp, repr.name == "vec", dynamic);
        Ok(Value::new(call, repr))
    }
}

// Allocate all operand temporaries before the row conversions and the
// modulus lock. The oracle borrows arguments in source order, including
// callbacks, while performing the actual operations under the lock.
fn semiring_call(
    scope: &mut Scope,
    name: &str,
    values: &[Value],
    cpp: &str,
    array: bool,
    dynamic: bool,
) -> String {
    let product = name == "matrix_product";
    let mut bind = String::new();
    let mut names = Vec::new();
    for value in values {
        let n = scope.fresh("tmp");
        bind.push_str(&format!("auto&& {n} = {}; ", value.code));
        names.push(n);
    }
    let mut operands = names[..3].to_vec();
    let mut setup = String::new();
    if array {
        for i in [0, if product { 1 } else { 2 }] {
            let matrix = scope.fresh("semiring_matrix");
            setup.push_str(&format!(
                "const auto {matrix} = ::ac_detail::matrix::make_kuma_matrix<{cpp}>({}); ",
                operands[i]
            ));
            operands[i] = matrix;
        }
    }
    let wrap = array && !product;
    for cb in &names[3..] {
        if dynamic || wrap {
            let inputs = if wrap { "a.values, b.values" } else { "a, b" };
            let validate = if dynamic {
                "::kuma_rt::validate_current_modints(result); "
            } else {
                ""
            };
            let output = if wrap {
                format!(
                    "::ac_detail::matrix::require_kuma_matrix_shape(result); return ::Matrix<{cpp}>(std::move(result));"
                )
            } else {
                "return result;".to_owned()
            };
            operands.push(format!("[&](const auto& a, const auto& b) {{ auto result = {cb}({inputs}); {validate}{output} }}"));
        } else {
            operands.push(cb.clone());
        }
    }
    let mut call = format!(
        "::ac_detail::matrix::kuma_shaped_{name}({})",
        operands.join(", ")
    );
    if array {
        call = format!("([&]() {{ {setup}return {call}.values; }}())");
    }
    if dynamic {
        let lock = scope.fresh("matrix_modulus");
        let mut checks = String::new();
        for (i, n) in names[..3].iter().enumerate() {
            if product || i != 1 {
                checks.push_str(&format!("::kuma_rt::validate_current_modints({n}); "));
            }
        }
        call = format!(
            "([&]() {{ {cpp}::ModulusLock {lock}(\"a matrix operation\"); return ([&]() {{ {checks}return {call}; }}()); }}())"
        );
    }
    format!("([&]() {{ {bind}return {call}; }}())")
}
