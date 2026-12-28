//! Value-producing overloads. C++ sees the actual types of Kuma operands.
//! Return by value even when a standard overload yields a reference.
use super::{Checker, Expr, Result, Scope, Type, Value, invalid, ordered_element};
use crate::{parse_type, value::ordered_with_borrow};
use std::collections::BTreeSet;

fn integral_result(left: &Type, right: &Type) -> Type {
    // For the supported pairs of signed/unsigned 32, 64 and 128 bit integers,
    // the wider type can represent every value of the narrower one.
    let rank = |ty: &Type| match ty.name.as_str() {
        "i32" => 0,
        "u32" => 1,
        "i64" => 2,
        "u64" => 3,
        "i128" => 4,
        "u128" => 5,
        _ => unreachable!(),
    };
    if rank(left) < rank(right) {
        right.clone()
    } else {
        left.clone()
    }
}

fn result_type(name: &str, args: &[Type], types: &[Type]) -> Option<Type> {
    let first = args.first();
    match (name, args, types) {
        ("gcd" | "lcm", [a, b], [] | [_] | [_, _])
            if a.is_integer() && b.is_integer() && types.iter().all(Type::is_integer) =>
        {
            Some(integral_result(
                types.first().unwrap_or(a),
                types.get(1).unwrap_or(b),
            ))
        }
        ("min" | "max" | "minmax" | "midpoint", [a, b], [])
            if a == b && ordered_element(a) && (name != "midpoint" || a.is_numeric()) =>
        {
            first.cloned()
        }
        ("clamp", [a, b, c], []) if a == b && b == c && ordered_element(a) => first.cloned(),
        ("min" | "max" | "minmax" | "midpoint", [_, _], [t]) | ("clamp", [_, _, _], [t])
            if (t.is_numeric() && args.iter().all(Type::is_numeric))
                || (name != "midpoint" && ordered_element(t) && args.iter().all(|a| a == t)) =>
        {
            Some(t.clone())
        }
        ("make_pair", [_, _], []) => Some(Type::new("pair", args.to_vec())),
        ("make_tuple", _, []) => Some(Type::new("tuple", args.to_vec())),
        ("abs", [t], []) if t.is_numeric() && !t.name.starts_with('u') => Some(t.clone()),
        ("sqrt" | "floor" | "ceil" | "round", [_], []) | ("pow" | "hypot", [_, _], [])
            if args.iter().all(Type::is_numeric) =>
        {
            Some(Type::named(if args.iter().any(|t| t.name == "ld") {
                "ld"
            } else {
                "f64"
            }))
        }
        (
            "popcount" | "countl_zero" | "countr_zero" | "countl_one" | "countr_one" | "bit_width"
            | "has_single_bit" | "bit_floor" | "bit_ceil",
            [t],
            [],
        ) if matches!(t.name.as_str(), "u32" | "u64" | "u128") => Some(match name {
            "has_single_bit" => Type::named("bool"),
            "bit_floor" | "bit_ceil" => t.clone(),
            _ => Type::named("i32"),
        }),
        _ => None,
    }
}

fn get_element(ty: &Type, index: usize) -> Option<Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("pair" | "tuple", fields) => fields.get(index).cloned(),
        ("array", [elem, size]) if index < size.name.parse().ok()? => Some(elem.clone()),
        _ => None,
    }
}

pub(super) fn template(types: &[&str]) -> Result<(String, Vec<Type>)> {
    let parsed = types
        .iter()
        .map(|arg| parse_type(arg))
        .collect::<Result<Vec<_>>>()?;
    let cpp = parsed
        .iter()
        .map(|ty| ty.cpp().filter(|_| super::super::native::transferable(ty)))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| invalid("テンプレート引数には標準型を指定してください"))?;
    Ok((format!("<{}>", cpp.join(", ")), parsed))
}

impl Checker<'_> {
    pub(in crate::check) fn qualified(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: Option<&[&str]>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some(spec) = kuma_syntax::standard::function(name) else {
            return Err(invalid(format!("未対応の標準関数です: std::{name}")));
        };
        if name == "swap" && types.is_none() {
            return self.swap_values(scope, node, false, protected);
        }
        if (matches!(spec.header, "algorithm" | "iterator" | "ranges")
            && !matches!(name, "min" | "max" | "minmax" | "clamp"))
            || matches!(name, "accumulate" | "iota")
        {
            if types.is_some() {
                return Err(invalid(format!(
                    "std::{name} のイテレータの型はC++に推論させてください"
                )));
            }
            return self.standard_algorithm(scope, node, name, protected, false);
        }
        if spec.header == "functional" {
            return Err(invalid(format!(
                "std::{name} は比較や集約の引数に指定してください"
            )));
        }
        let mut operands = Vec::new();
        for arg in &node.args {
            let value = self.expr(scope, arg, None, protected)?;
            if !super::super::native::transferable(&value.ty) {
                return Err(
                    invalid(format!("std::{name} には標準型の値を指定してください")).at(arg.site),
                );
            }
            operands.push(value);
        }
        let args: Vec<_> = operands.iter().map(|v| v.ty.clone()).collect();
        let (suffix, result) = if name == "get" {
            let (Some([raw]), [ty]) = (types, args.as_slice()) else {
                return Err(invalid("std::get<I>(対象) と書いてください"));
            };
            let index = raw
                .parse::<usize>()
                .map_err(|_| invalid("std::get の添字が大きすぎます"))?;
            (
                format!("<{index}>"),
                get_element(ty, index).ok_or_else(|| {
                    invalid("std::get の添字または対象の組・固定長配列の型を確認してください")
                })?,
            )
        } else {
            let (suffix, explicit) = types.map(template).transpose()?.unwrap_or_default();
            let value = result_type(name, &args, &explicit).ok_or_else(|| {
                let list = args
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                invalid(format!(
                    "std::{name}{suffix}({list}) に対応する型と引数を確認してください"
                ))
            })?;
            (suffix, value)
        };
        let result = if name == "minmax" {
            // C++ returns a pair of references. Materialize both while the
            // operand temporaries are still alive, before returning the pair.
            Type::new("pair", vec![result.clone(), result])
        } else {
            result
        };
        let cpp = result
            .cpp()
            .ok_or_else(|| invalid("戻り値の型をKumaで表せません"))?;
        ordered_with_borrow(scope, &operands, result, name == "get", |args| {
            let call = format!("::std::{name}{suffix}({})", args.join(", "));
            if name == "minmax" {
                format!("{cpp}{{{call}}}")
            } else {
                // Check deduction without evaluating the call twice. auto
                // drops top-level cv/ref, so no reference to a temporary leaks.
                format!(
                    "([&]() {{ auto value = {call}; static_assert(::std::is_same_v<decltype(value), {cpp}>); return value; }}())"
                )
            }
        })
    }
}
