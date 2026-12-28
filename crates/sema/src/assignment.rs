//! Pure v2 assignment after resolving the target, without line directives.
use crate::{
    Diagnostic, Location, Type,
    infer::{Context, common_type},
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;

/// Check the destination before evaluating the RHS. The callback receives the
/// expected type where the checked frontend supplies one. Nested diagnostics
/// keep their own locations. `protected` includes active container borrows.
pub fn assign_name(
    scope: &mut Scope,
    name: &str,
    op: &str,
    at: Location,
    protected: &BTreeSet<String>,
    rhs: impl FnOnce(&mut Scope, Option<&Type>) -> Result<Value, Diagnostic>,
) -> Result<String, Diagnostic> {
    lower(scope, name, op, protected, rhs).map_err(|error| error.at(at))
}

fn lower(
    scope: &mut Scope,
    name: &str,
    op: &str,
    protected: &BTreeSet<String>,
    rhs: impl FnOnce(&mut Scope, Option<&Type>) -> Result<Value, Diagnostic>,
) -> Result<String, Diagnostic> {
    if op == "=" && scope.find(name).is_none() {
        return rhs(scope, None)?.declare(scope, &[name], None, false);
    }
    if !matches!(
        op,
        "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" | "**="
    ) {
        return Err(unsupported(op));
    }
    if let Some(symbol) = scope.find(name) {
        match symbol.ty.name.as_str() {
            "recur" | "memoize" | "recursive_self" | "memoized_self" => {
                return Err(Diagnostic::new("再帰関数の再代入は未対応です"));
            }
            _ => {}
        }
    }
    let left = Value::name(scope, name)?;
    assign_value(scope, left, op, Destination::Scalar, protected, rhs)
}

pub(crate) enum Destination {
    Scalar,
    Subobject,
    MatrixCell { dynamic: bool },
}

/// A scalar assignment to a name or integer/bool vector slot permits the
/// language's explicit checked narrowing. Other subobjects use implicit casts.
pub(crate) fn assign_value(
    scope: &mut Scope,
    left: Value,
    op: &str,
    destination: Destination,
    protected: &BTreeSet<String>,
    rhs: impl FnOnce(&mut Scope, Option<&Type>) -> Result<Value, Diagnostic>,
) -> Result<String, Diagnostic> {
    let scalar = matches!(destination, Destination::Scalar);
    left.writable_in(scope, protected)?;
    let ty = &left.ty;
    let kind = ty.name.as_str();
    let arithmetic = matches!(op, "+=" | "-=" | "*=" | "/=");
    if arithmetic && matches!(kind, "pair" | "tuple" | "Point" | "array") {
        let right = rhs(scope, None)?;
        let (prefix, label) = if kind == "array" {
            ("fixed_array_target", "固定長配列")
        } else {
            ("coordinate_target", "組")
        };
        let target = scope.fresh(prefix);
        let value = Value::binary(scope, &op[..1], Value::new(&target, ty.clone()), right)?;
        if value.ty != *ty {
            return Err(Diagnostic::new(format!(
                "{label}の複合代入では結果型を左辺の型に揃えてください"
            )));
        }
        return Ok(format!(
            "{{ auto&& {target} = {}; {target} = {}; }}",
            left.code, value.code
        ));
    }
    if arithmetic && kind == "matrix" {
        let right = rhs(scope, Some(ty))?;
        let target = scope.fresh("matrix_target");
        let lhs = Value::new(&target, ty.clone());
        let result = crate::check::matrix_ops::binary(scope, &op[..1], lhs, right)?
            .convert(ty, Context::Implicit)?;
        return Ok(format!(
            "{{ auto&& {target} = {}; {target} = {}; }}",
            left.code, result.code
        ));
    }
    if (arithmetic || op == "%=") && crate::wide::wide_scalar(ty) {
        // Capture the destination once. The ordinary binary operator resolves
        // promotions and overflow checks before narrowing unsigned results.
        let right = rhs(scope, None)?;
        let target = scope.fresh("integer_target");
        let operand = Value::new(&target, ty.clone());
        let value = Value::binary(scope, &op[..1], operand, right)?;
        let result = if matches!(kind, "u32" | "u64") {
            let cast = if value.ty.name == "i128" {
                "::i128"
            } else {
                "::u128"
            };
            let cpp = ty.cpp().ok_or_else(|| unsupported(kind))?;
            format!(
                "::kuma_rt::checked_unsigned_cast<{cpp}>(static_cast<{cast}>({}))",
                value.code
            )
        } else {
            value.code
        };
        return Ok(format!(
            "{{ auto&& {target} = {}; {target} = {result}; }}",
            left.code
        ));
    }
    if arithmetic && matches!(kind, "array" | "pair" | "tuple" | "Point")
        || kind.starts_with("record:") && op != "="
    {
        return Err(unsupported(&format!("{ty} {op}")));
    }
    if op == "**=" {
        if !ty.is_integer() && kind != "f64" {
            return Err(Diagnostic::new("この型の複合代入には対応していません"));
        }
        let right = rhs(scope, None)?;
        return power(scope, left, right);
    }
    if arithmetic && let Some(element) = numeric_vec(ty) {
        let right = rhs(scope, None)?;
        right.ty.owned(false)?;
        let (helper, other) = match op {
            "+=" | "-=" => (
                if op == "+=" { "iadd" } else { "isub" },
                numeric_vec(&right.ty).ok_or_else(|| {
                    Diagnostic::new("配列の複合代入の右辺は数値配列にしてください")
                })?,
            ),
            _ if right.ty.is_number() => (if op == "*=" { "imul" } else { "idiv" }, &right.ty),
            _ => return Err(Diagnostic::new("配列の複合代入の右辺は数値にしてください")),
        };
        if common_type(&[element.clone(), other.clone()])? != *element {
            return Err(Diagnostic::new(
                "複合代入の結果型が左辺より狭くなることはできません",
            ));
        }
        let target = scope.fresh("tmp");
        let source = scope.fresh("tmp");
        return Ok(format!(
            "{{ auto&& {target} = {}; auto&& {source} = {}; kuma_rt::kuma_vector_{helper}({target}, {source}); }}",
            left.code, right.code
        ));
    }

    let right = rhs(scope, Some(ty))?;
    if !(scalar && op == "=" && kind == "lazy_segment_tree" && &right.ty == ty) {
        right.ty.owned(false)?;
    }
    if matches!(op, "+=" | "-=") && matches!(kind, "i32" | "i64") && right.ty.name == "bool" {
        let dest = scope.fresh("tmp");
        let delta = scope.fresh("tmp");
        let result = scope.fresh("tmp");
        let operation = if op == "+=" { "add" } else { "sub" };
        let cpp = ty.cpp().ok_or_else(|| unsupported(kind))?;
        return Ok(format!(
            "{{ auto&& {dest} = {}; const int {delta} = ({}) ? 1 : 0; {cpp} {result}; if (__builtin_{operation}_overflow({dest}, {delta}, &{result})) throw std::overflow_error(\"integer arithmetic out of range\"); {dest} = {result}; }}",
            left.code, right.code
        ));
    }
    if scalar && op == "=" && right.ty.name == "i64" && right.integer.is_none() && ty.name == "i32"
    {
        scope.effects.add("INTEGRAL_CAST");
    }
    let right = if scalar && op == "=" {
        right.convert(ty, Context::PureScalarAssignment)?
    } else if kind == "bitset" && matches!(op, "<<=" | ">>=") {
        right.convert(&Type::named("i64"), Context::Implicit)?
    } else {
        right.convert(ty, Context::Implicit)?
    };
    let bool_bitwise = kind == "bool" && matches!(op, "&=" | "|=" | "^=");
    if op != "=" && !bool_bitwise {
        let valid = if kind == "bitset" {
            matches!(op, "|=" | "&=" | "^=" | "<<=" | ">>=")
        } else if ty.is_modint() {
            if !arithmetic {
                return Err(Diagnostic::new(format!(
                    "{ty} には +=、-=、*=、/= を使えます"
                )));
            }
            true
        } else if ty.is_number() {
            if !arithmetic && !ty.is_integer() {
                return Err(Diagnostic::new("この複合代入は整数に使ってください"));
            }
            true
        } else {
            kind == "string" && op == "+="
        };
        if !valid {
            return Err(Diagnostic::new("この型の複合代入には対応していません"));
        }
    }
    let cpp = right.ty.cpp().ok_or_else(|| unsupported(kind))?;
    let target = scope.fresh("tmp");
    let source = scope.fresh("tmp");
    let guard = match (op, kind) {
        ("/=", "mint998244353" | "mint1000000007") => format!(
            "if ({source}.val() == 0) throw std::domain_error(\"{ty}: division by zero\"); "
        ),
        ("/=", "modint") => format!(
            "if (std::gcd({source}.val(), {}) != 1) throw std::domain_error(\"{ty}: value has no multiplicative inverse\"); ",
            ty.modulus().ok_or_else(|| unsupported(kind))?
        ),
        _ => String::new(),
    };
    let assignment = if bool_bitwise {
        format!(
            "{target} = static_cast<bool>({target}) {} {source}",
            &op[..1]
        )
    } else {
        format!("{target} {op} {source}")
    };
    let assignment = match destination {
        Destination::MatrixCell { dynamic: true } => format!(
            "([&]() {{ ::kuma_rt::validate_current_modints({source}); return static_cast<void>({assignment}); }}())"
        ),
        Destination::MatrixCell { dynamic: false } => format!("static_cast<void>({assignment})"),
        _ => assignment,
    };
    Ok(format!(
        "{{ auto&& {target} = {}; {cpp} {source} = {}; {guard}{assignment}; }}",
        left.code, right.code
    ))
}

fn numeric_vec(ty: &Type) -> Option<&Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("vec", [element]) if element.is_number() => Some(element),
        _ => None,
    }
}

fn power(scope: &mut Scope, left: Value, right: Value) -> Result<String, Diagnostic> {
    let target = left.ty.clone();
    let dest = left.code.clone();
    let value = if target.is_number() && right.ty.is_number() {
        let mut result = crate::value::power(scope, left, right)?;
        // Compound assignment checks the operation's result type, even if
        // the right hand side happens to be a literal.
        result.integer = None;
        result
    } else if target.is_integer() && right.ty.is_integer() {
        let result = if target.is_number() {
            Type::named("i64")
        } else {
            target.clone()
        };
        let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
        ordered(scope, &[left, right], result, |names| {
            format!(
                "::ac_detail::checked_integer_power<{cpp}>({}, {})",
                names[0], names[1]
            )
        })?
    } else {
        return Err(Diagnostic::new("** の両辺は数値にしてください"));
    };
    let value = value.convert(&target, Context::Implicit)?;
    Ok(format!("{dest} = {};", value.code))
}
