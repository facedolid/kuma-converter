//! Wide scalar arithmetic after syntax-specific dispatch. Ordered operations
//! materialize both operands once, even for comparisons and checked division.
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    scope::Scope,
    value::{Value, ordered, snapshots, unsupported},
};

pub(crate) fn wide_scalar(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "u32" | "u64" | "u128" | "i128" | "ld")
}

fn unsigned(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "u32" | "u64" | "u128")
}

fn unsigned_expression(op: &str, cpp: &str, a: &str, b: &str) -> String {
    let checked =
        format!("::kuma_rt::checked_unsigned_cast<{cpp}>(static_cast<::u128>({a}) {op} {b})");
    let guard = match op {
        "-" => format!(
            r#"if ({a} < {b}) throw std::overflow_error("unsigned subtraction: result out of range");"#
        ),
        "/" | "%" => {
            format!(r#"if ({b} == 0) throw std::domain_error("unsigned division by zero");"#)
        }
        _ => return checked,
    };
    format!("([&]() {{ {guard} return {checked}; }}())")
}

fn signed_expression(op: &str, a: &str, b: &str) -> String {
    match op {
        "+" | "*" => {
            let routine = if op == "+" {
                "checked_add_i128"
            } else {
                "checked_mul_i128"
            };
            format!(r#"::ac_detail::{routine}({a}, {b}, "i128 {op}")"#)
        }
        "-" => format!(
            r#"([&]() {{ ::i128 result; if (__builtin_sub_overflow({a}, {b}, &result)) throw std::overflow_error("i128 subtraction: result out of range"); return result; }}())"#
        ),
        "/" | "%" => {
            // MIN / -1 cannot be represented, but the remainder is exactly 0.
            let extreme = if op == "/" {
                r#"throw std::overflow_error("i128 division: result out of range");"#
            } else {
                "return static_cast<::i128>(0);"
            };
            format!(
                r#"([&]() {{ if ({b} == 0) throw std::domain_error("i128 division by zero"); if ({a} == std::numeric_limits<::i128>::min() && {b} == -1) {extreme} return {a} {op} {b}; }}())"#
            )
        }
        _ => format!("({a} {op} {b})"),
    }
}

pub(crate) fn integer_power(
    scope: &mut Scope,
    base: Value,
    exponent: Value,
) -> Result<Value, Diagnostic> {
    let result = if matches!(base.ty.name.as_str(), "i32" | "i64") {
        Type::named("i64")
    } else {
        base.ty.clone()
    };
    let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
    snapshots(scope, &[base, exponent], result, |n| {
        format!(
            "::ac_detail::checked_integer_power<{cpp}>({}, {})",
            n[0], n[1]
        )
    })
}

/// Widen both operands before multiplication. At the widest integer size
/// there is no wider intermediate, so use the checked runtime operation.
pub(crate) fn wide_mul(scope: &mut Scope, a: Value, b: Value) -> Result<Value, Diagnostic> {
    if !a.ty.is_numeric() || !b.ty.is_numeric() {
        return Err(Diagnostic::new(
            "wide_mul の引数は整数・f64・ld のいずれかにしてください",
        ));
    }
    let kinds = [a.ty.name.as_str(), b.ty.name.as_str()];
    let result = if kinds.contains(&"ld") {
        "ld"
    } else if kinds.contains(&"f64") {
        "f64"
    } else if unsigned(&a.ty) != unsigned(&b.ty) {
        return Err(Diagnostic::new(
            "wide_mul の整数引数は符号の有無を揃えてください",
        ));
    } else if kinds.contains(&"u128") {
        return snapshots(scope, &[a, b], Type::named("u128"), |n| {
            format!(
                "::kuma_rt::checked_u128_arithmetic<'*'>({}, {})",
                n[0], n[1]
            )
        });
    } else if kinds.contains(&"i128") {
        return snapshots(scope, &[a, b], Type::named("i128"), |n| {
            format!(
                r#"::ac_detail::checked_mul_i128({}, {}, "wide_mul")"#,
                n[0], n[1]
            )
        });
    } else if unsigned(&a.ty) {
        if kinds.contains(&"u64") {
            "u128"
        } else {
            "u64"
        }
    } else if kinds.contains(&"i64") {
        "i128"
    } else {
        "i64"
    };
    let ty = Type::named(result);
    let cpp = ty.cpp().ok_or_else(|| unsupported(result))?;
    snapshots(scope, &[a, b], ty, |n| {
        format!(
            "static_cast<{cpp}>({}) * static_cast<{cpp}>({})",
            n[0], n[1]
        )
    })
}

/// At least one operand has type i128/u32/u64/u128/ld, except that both
/// operand orders of string repetition also accept ordinary i32/i64 counts.
pub fn binary(scope: &mut Scope, op: &str, left: Value, right: Value) -> Result<Value, Diagnostic> {
    let a = &left.ty;
    let b = &right.ty;
    let kinds = [a.name.as_str(), b.name.as_str()];
    let comparison = matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=");
    let arithmetic = matches!(op, "+" | "-" | "*" | "/" | "%");
    let basic = matches!(op, "+" | "-" | "*" | "/");
    let boolean = Type::named("bool");
    let pending = || unsupported(&format!("{a} {op} {b}"));

    if op == "*"
        && ((a.name == "string" && b.is_integer()) || (b.name == "string" && a.is_integer()))
    {
        let (text, count) = if a.name == "string" { (0, 1) } else { (1, 0) };
        return ordered(scope, &[left, right], Type::named("string"), |n| {
            format!("kuma_rt::string_repeat({}, {})", n[text], n[count])
        });
    }
    if !(wide_scalar(a) || wide_scalar(b)) || op == ".." {
        return Err(pending());
    }
    if kinds.iter().any(|t| {
        matches!(
            *t,
            "iterator" | "const_iterator" | "reverse_iterator" | "const_reverse_iterator"
        )
    }) {
        return Err(pending());
    }
    if kinds
        .iter()
        .any(|t| matches!(*t, "recur" | "memoize" | "recursive_self" | "memoized_self"))
    {
        return Err(Diagnostic::new("再帰関数に演算子は使えません"));
    }
    if basic && kinds.iter().any(|t| t.starts_with("record:")) {
        return Err(
            Diagnostic::new(format!("純Kumaの構造体には演算子 {op} を定義できません"))
                .with_hint("構造体を受け取る名前付き関数を定義して呼び出してください。"),
        );
    }
    if basic
        && kinds
            .iter()
            .any(|t| matches!(*t, "matrix" | "array" | "tuple" | "pair" | "Point"))
    {
        return Err(pending());
    }
    let invalid = || Diagnostic::new(format!("演算 {op} に {a} と {b} は使えません"));
    if kinds.contains(&"matrix") {
        return Err(invalid());
    }
    if matches!(op, "&&" | "||") {
        infer::condition(a)?;
        infer::condition(b)?;
        return Ok(Value::new(
            format!("(({}) {op} ({}))", left.code, right.code),
            boolean,
        ));
    }
    if comparison && kinds.contains(&"Point") {
        return Err(Diagnostic::new(
            "Point の比較には同じ次元の Point を指定してください",
        ));
    }
    let integers = a.is_integer() && b.is_integer();
    if op == "**" && integers {
        return integer_power(scope, left, right);
    }
    if kinds.contains(&"ld") {
        if !comparison && !basic {
            return Err(Diagnostic::new(format!("ld の演算 {op} は未対応です")));
        }
        let ld = Type::named("ld");
        let values = [
            left.convert(&ld, Context::Implicit)?,
            right.convert(&ld, Context::Implicit)?,
        ];
        return ordered(scope, &values, if comparison { boolean } else { ld }, |n| {
            format!("({} {op} {})", n[0], n[1])
        });
    }
    if kinds.contains(&"u128") {
        if comparison && integers {
            return ordered(scope, &[left, right], boolean, |n| {
                format!(
                    "::kuma_rt::compare_u128_integers({}, {}) {op} 0",
                    n[0], n[1]
                )
            });
        }
        if arithmetic && unsigned(a) && unsigned(b) {
            return ordered(scope, &[left, right], Type::named("u128"), |n| {
                format!(
                    "::kuma_rt::checked_u128_arithmetic<'{op}'>({}, {})",
                    n[0], n[1]
                )
            });
        }
        return Err(Diagnostic::new(format!(
            "u128 の演算 {op} には対応する整数を指定してください"
        )));
    }
    if arithmetic && unsigned(a) && unsigned(b) {
        let result = Type::named(if kinds.contains(&"u64") { "u64" } else { "u32" });
        let cpp = result.cpp().ok_or_else(pending)?;
        return ordered(scope, &[left, right], result, |n| {
            unsigned_expression(op, &cpp, &n[0], &n[1])
        });
    }
    if !integers {
        return Err(invalid());
    }
    if !arithmetic && !comparison {
        return Err(Diagnostic::new(format!(
            "{a} と {b} の演算 {op} は未対応です"
        )));
    }
    let signed = Type::named("i128");
    let values = [
        left.convert(&signed, Context::Implicit)?,
        right.convert(&signed, Context::Implicit)?,
    ];
    ordered(
        scope,
        &values,
        if comparison { boolean } else { signed },
        |n| signed_expression(op, &n[0], &n[1]),
    )
}
