//! Pure v2 modular values. Arithmetic snapshots both operands before any
//! runtime checks, including when an operand refers to mutable storage.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type, parse_type,
    program::Expr,
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn mint_type(scope: &mut Scope, raw: &str) -> Result<Type> {
    let ty = parse_type(raw)?;
    scope.effects.annotation(&ty);
    Ok(ty)
}

// Fixed aliases have prime moduli. Other static moduli may be composite, and
// the dynamic runtime checks its own modulus and operand lifetimes.
pub(super) fn unit_check(ty: &Type, variable: &str, action: &str) -> String {
    match ty.modulus() {
        None if ty.is_acl_dynamic() => format!(
            r#"if (std::gcd({variable}.val(), {variable}.mod()) != 1) throw std::domain_error("{ty}: value has no multiplicative inverse"); "#
        ),
        None => String::new(),
        Some(m) if ty.name == "modint" => format!(
            r#"if (std::gcd({variable}.val(), {m}) != 1) throw std::domain_error("{ty}: value has no multiplicative inverse"); "#
        ),
        Some(_) => {
            format!(r#"if ({variable}.val() == 0) throw std::domain_error("{ty}: {action}"); "#)
        }
    }
}

pub(super) fn binary(scope: &mut Scope, op: &str, left: Value, right: Value) -> Result<Value> {
    if left.ty != right.ty || !matches!(op, "+" | "-" | "*" | "/" | "==" | "!=") {
        return Err(Diagnostic::new(format!(
            "演算 {op} に {} と {} は使えません",
            left.ty, right.ty
        )));
    }
    let ty = left.ty.clone();
    let result = if matches!(op, "==" | "!=") {
        Type::named("bool")
    } else {
        ty.clone()
    };
    ordered(scope, &[left, right], result, |ns| {
        let (a, b) = (&ns[0], &ns[1]);
        if op == "/" {
            let guard = unit_check(&ty, b, "division by zero");
            format!("([&]() {{ {guard} return {a} / {b}; }}())")
        } else {
            format!("({a} {op} {b})")
        }
    })
}

impl Checker<'_> {
    pub(super) fn modint(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        match name {
            "modint" | "dynamic_modint" | "set_mod" | "mint998244353" | "mint1000000007" => {
                self.mint_constructor(scope, args, name, types, protected)
            }
            "mint_mod" => Self::mint_modulus(scope, args, types),
            "mint_raw" | "mint_cast" => {
                self.mint_conversion(scope, args, name, types, hint, protected)
            }
            "mul_mod" => self.mint_multiply(scope, node, name, types, protected),
            "val" | "mod" | "pow" | "inv" | "pow_mod" | "inv_mod" => {
                self.mint_method(scope, args, name, types, protected)
            }
            _ => Err(unsupported(name)),
        }
    }

    fn mint_constructor(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let result = match name {
            "modint" => {
                if types.len() != 1 || args.len() > 1 {
                    return Err(Diagnostic::new("modint<M>([整数]) と書いてください"));
                }
                mint_type(scope, &format!("modint<{}>", types[0]))?
            }
            "dynamic_modint" | "set_mod" => {
                if types.len() != 1 || args.len() > 1 || name == "set_mod" && args.is_empty() {
                    return Err(Diagnostic::new(
                        "dynamic_modint<ID>([整数]) または set_mod<ID>(法) と書いてください",
                    ));
                }
                mint_type(scope, &format!("dynamic_modint<{}>", types[0]))?
            }
            _ => {
                if !types.is_empty() || args.len() > 1 {
                    return Err(Diagnostic::new(format!("{name}([整数]) と書いてください")));
                }
                mint_type(scope, name)?
            }
        };
        let ty = cpp(&result)?;
        let Some(arg) = args.first() else {
            return Ok(Value::new(format!("{ty}{{}}"), result));
        };
        let value = self.expr(scope, arg, None, protected)?;
        if !value.ty.is_integer() {
            return Err(Diagnostic::new(format!("{name} の引数は整数にしてください")).at(arg.site));
        }
        Ok(if name == "set_mod" {
            Value::new(
                format!("{ty}::set_mod({})", value.code),
                Type::named("void"),
            )
        } else {
            Value::new(format!("{ty}({})", value.code), result)
        })
    }

    fn mint_modulus(scope: &mut Scope, args: &[Expr<'_>], types: &[&str]) -> Result<Value> {
        if !args.is_empty() || types.len() != 1 {
            return Err(Diagnostic::new("mint_mod<T>() と書いてください"));
        }
        let mint = mint_type(scope, types[0])?;
        if !mint.is_modint() {
            return Err(Diagnostic::new("mint_mod の型引数はmodintにしてください"));
        }
        let method = if mint.name == "dynamic_modint" {
            "current_modulus"
        } else {
            "mod"
        };
        let mut result = Value::new(format!("{}::{method}()", cpp(&mint)?), Type::named("i32"));
        result.integer = mint.modulus().map(i128::from);
        Ok(result)
    }

    fn mint_conversion(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if args.len() != 1 || types.len() > 1 {
            return Err(Diagnostic::new(format!(
                "{name}<T>(value) と書いてください"
            )));
        }
        let result = if let Some(raw) = types.first() {
            mint_type(scope, raw)?
        } else if let Some(ty) =
            hint.filter(|t| t.modulus().is_some() || name == "mint_cast" && t.is_integer())
        {
            ty.clone()
        } else {
            let extra = if name == "mint_cast" {
                "または整数"
            } else {
                ""
            };
            return Err(Diagnostic::new(format!(
                "{name}<T>(value) と書いてください。結果の型が決まっていれば固定法modint{extra}の型引数を省略できます"
            )));
        };
        let value = self.expr(scope, &args[0], None, protected)?;
        let code = if name == "mint_raw" {
            if !result.is_modint() || !value.ty.is_integer() {
                return Err(Diagnostic::new(
                    "mint_raw の型引数はmodint、値は整数にしてください",
                ));
            }
            format!(
                "::kuma_rt::checked_mint_raw<{}>({})",
                cpp(&result)?,
                value.code
            )
        } else if value.ty.is_modint() && result.is_integer() {
            format!("static_cast<{}>(({}).val())", cpp(&result)?, value.code)
        } else if value.ty.is_integer() && result.is_modint() {
            format!("{}({})", cpp(&result)?, value.code)
        } else {
            return Err(Diagnostic::new(
                "mint_cast は整数とmodintの間で使ってください",
            ));
        };
        Ok(Value::new(code, result))
    }

    fn mint_multiply(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        if !types.is_empty() {
            return Err(Diagnostic::new("この呼び出しの明示型引数は未対応です"));
        }
        if !matches!(args.len(), 2 | 3) {
            return Err(Diagnostic::new(
                "mul_mod(a, b, m) または mul_mod(modint, factor) と書いてください",
            ));
        }
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        if values.len() == 3 {
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(
                    "法を指定する mul_mod には整数を渡してください",
                ));
            }
            if values
                .iter()
                .any(|v| !matches!(v.ty.name.as_str(), "i32" | "i64"))
            {
                return self.wide_modular_call(scope, node.site, name, &values);
            }
            return ordered(scope, &values, Type::named("i64"), |ns| {
                format!("::mul_mod({})", ns.join(", "))
            });
        }
        let result = &values[0].ty;
        let factor = &values[1].ty;
        if !result.is_modint() || !(factor.is_integer() || factor == result) {
            return Err(Diagnostic::new(
                "2引数の mul_mod にはmodintと整数か同じ型の値を使ってください",
            ));
        }
        let ty = cpp(result)?;
        ordered(scope, &values, result.clone(), |ns| {
            format!("({} * {ty}({}))", ns[0], ns[1])
        })
    }

    fn mint_method(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some(receiver) = args.first() else {
            return Err(unsupported(name));
        };
        let free = matches!(name, "pow_mod" | "inv_mod");
        if free && !types.is_empty() {
            return Err(Diagnostic::new("この呼び出しの明示型引数は未対応です"));
        }
        let before = scope.probe_start();
        let value = self.expr(scope, receiver, None, protected)?;
        if !value.ty.is_modint() {
            if free {
                return Err(Diagnostic::new(format!(
                    "{name} の法を省略するときは最初の引数に modint を渡してください"
                ))
                .at(receiver.site));
            }
            if name == "pow" && value.ty.name == "matrix" {
                return self.matrix_operator(scope, "matrix_power", args, types, None, protected);
            }
            // Falling through the modint overload re-visits the receiver
            // and checks the remaining arguments before the API error.
            scope.repeat_probes(before, 1)?;
            for arg in &args[1..] {
                self.expr(scope, arg, None, protected)?;
            }
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        }
        let count = if matches!(name, "pow" | "pow_mod") {
            2
        } else {
            1
        };
        if !types.is_empty() || args.len() != count {
            return Err(Diagnostic::new(
                "a.val()、a.mod()、a.inv()、a.pow(非負整数) の形で書いてください",
            ));
        }
        if matches!(name, "val" | "mod") {
            return Ok(Value::new(
                format!("({}).{name}()", value.code),
                Type::named("i32"),
            ));
        }
        self.mint_power_or_inverse(scope, value, args.get(1), protected)
    }

    fn mint_power_or_inverse(
        &mut self,
        scope: &mut Scope,
        value: Value,
        exponent: Option<&Expr<'_>>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let result = value.ty.clone();
        let Some(arg) = exponent else {
            return ordered(scope, &[value], result.clone(), |ns| {
                let check = unit_check(&result, &ns[0], "inverse of zero");
                format!("([&]() {{ {check} return {}.inv(); }}())", ns[0])
            });
        };
        let exp = self.expr(scope, arg, None, protected)?;
        if !exp.ty.is_integer() || exp.integer.is_some_and(|v| v < 0) {
            return Err(Diagnostic::new("pow の指数は 0 以上の整数にしてください").at(arg.site));
        }
        if !matches!(exp.ty.name.as_str(), "i32" | "i64") {
            let helpers = self.wide_modular_helpers(scope, arg.site);
            let signed = exp.ty.name == "i128";
            let ty = cpp(&result)?;
            return ordered(scope, &[value, exp], result.clone(), |ns| {
                let (base, n) = (&ns[0], &ns[1]);
                let check = if signed {
                    format!(
                        r#"if ({n} < 0) throw std::invalid_argument("{result}.pow: negative exponent"); "#
                    )
                } else {
                    String::new()
                };
                format!(
                    "([&]() {{ {check}const auto result = {helpers}::pow({base}.val(), static_cast<::u128>({n}), {base}.mod()); return {ty}(static_cast<long long>(result)); }}())"
                )
            });
        }
        ordered(scope, &[value, exp], result.clone(), |ns| {
            let (base, n) = (&ns[0], &ns[1]);
            format!(
                r#"([&]() {{ if ({n} < 0) throw std::invalid_argument("{result}.pow: negative exponent"); return {base}.pow({n}); }}())"#
            )
        })
    }
}
