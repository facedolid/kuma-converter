//! Lower selected builtin overloads after name, receiver and keyword resolution.
use crate::{
    Diagnostic, Type,
    infer::Context,
    parse_type,
    scope::Scope,
    value::{Value, ordered, unsupported},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastFeature {
    IntegralCast,
    StockUnsignedCast,
}

/// The caller records the selected runtime feature when assembling headers.
pub fn numeric_cast(
    scope: &mut Scope,
    name: &str,
    value: Value,
) -> Result<(Value, Option<CastFeature>), Diagnostic> {
    use CastFeature::*;
    let target = parse_type(name)?;
    if name == "char" {
        if value.ty.name == "char" {
            return Ok((
                Value::new(format!("static_cast<char>({})", value.code), target),
                None,
            ));
        }
        if !value.ty.is_integer() {
            return Err(Diagnostic::new(
                "char への変換には整数か文字を渡してください",
            ));
        }
        // std::in_range excludes plain char. Use its corresponding signed
        // or unsigned integer type, then return an actual char.
        let byte = "::std::conditional_t<::std::is_signed_v<char>,signed char,unsigned char>";
        let code = format!(
            "static_cast<char>(::kuma_rt::checked_integral_cast<{byte}>({}))",
            value.code
        );
        return Ok((Value::new(code, target), Some(IntegralCast)));
    }
    if !target.is_numeric() {
        return Err(unsupported(name));
    }
    value.ty.owned(false)?;
    let cpp = target.cpp().ok_or_else(|| unsupported(name))?;
    let from = value.ty.name.as_str();
    let to = target.name.as_str();
    if from == "char" && matches!(to, "i32" | "i64") {
        return Ok((
            Value::new(format!("static_cast<{cpp}>({})", value.code), target),
            None,
        ));
    }
    // int(condition) is an explicit conversion, including after a Kuma
    // chained comparison. No implicit numeric/boolean coercion is enabled.
    if name == "int" && from == "bool" {
        return Ok((
            Value::new(format!("static_cast<int>({})", value.code), target),
            None,
        ));
    }
    if to == "ld" || (to == "i128" && value.ty.is_integer() && from != "u128") {
        return Ok((value.convert(&target, Context::Implicit)?, None));
    }
    if matches!(to, "u32" | "u64" | "u128") {
        if !value.ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} への変換には整数を渡してください"
            )));
        }
        let integer = if from == "u128" {
            value
        } else {
            value.convert(&Type::named("i128"), Context::Implicit)?
        };
        let code = format!("::kuma_rt::checked_unsigned_cast<{cpp}>({})", integer.code);
        return Ok((Value::new(code, target), Some(StockUnsignedCast)));
    }
    if target.is_integer() && matches!(from, "u128" | "i32" | "i64") {
        let code = format!("::kuma_rt::checked_integral_cast<{cpp}>({})", value.code);
        return Ok((Value::new(code, target), Some(IntegralCast)));
    }
    if matches!(to, "i32" | "i64") && matches!(from, "i128" | "u32" | "u64") {
        let wide = value.convert(&Type::named("i128"), Context::Implicit)?;
        let checked = format!("::ac_detail::checked_ll({}, \"{to}\")", wide.code);
        return Ok(if to == "i64" {
            (Value::new(checked, target), None)
        } else {
            (
                Value::new(
                    format!("::kuma_rt::checked_integral_cast<int>({checked})"),
                    target,
                ),
                Some(IntegralCast),
            )
        });
    }
    if to == "i128" {
        return Err(Diagnostic::new("i128 への変換には整数を渡してください"));
    }
    if !value.ty.is_number() && from != "ld" {
        return Err(Diagnostic::new("数値変換には数値を渡してください"));
    }
    let result = ordered(scope, &[value], target, |ns| {
        format!("kuma_rt::numeric_cast<{cpp}>({})", ns[0])
    })?;
    Ok((result, None))
}

/// Common non-fused consumer path. Receiver-specific overloads and optimized
/// slice/filter reductions are handled before this fallback in Compiler.call.
pub fn reduction(scope: &mut Scope, name: &str, values: &[Value]) -> Result<Value, Diagnostic> {
    if !matches!(name, "sum" | "len" | "size") {
        return Err(unsupported(name));
    }
    let long = Type::named("i64");
    if name == "sum"
        && let [v] = values
        && v.ty.name == "range"
    {
        return ordered(scope, values, long, |ns| format!("kuma_rt::sum({})", ns[0]));
    }
    for value in values {
        if value.ty.name == "void" {
            return Err(Diagnostic::new("値を返さない処理の結果には配列操作を続けられません")
                .with_code("KUMA_API")
                .with_hint("sort/reverse は値を返しません。sorted/reversed か、別の文を使ってください。"));
        }
        value.ty.owned(false)?;
    }
    let [v] = values else {
        return Err(Diagnostic::new(format!(
            "{name} は対象を1個指定してください"
        )));
    };
    let kind = v.ty.name.as_str();
    let result = if name == "sum" {
        if !matches!(kind, "vec" | "deque") {
            return Err(Diagnostic::new("sum は配列に使ってください"));
        }
        v.ty.args
            .first()
            .and_then(Type::scalar_sum_type)
            .ok_or_else(|| {
                Diagnostic::new("sum は1次元の数値・modintの配列または deque に使ってください")
            })?
    } else {
        if !matches!(
            kind,
            "windows_view"
                | "window_row"
                | "vec"
                | "array"
                | "list"
                | "matrix"
                | "string"
                | "set"
                | "dict"
                | "multiset"
                | "multimap"
                | "unordered_set"
                | "unordered_map"
                | "unordered_multiset"
                | "unordered_multimap"
                | "SortedList"
                | "deque"
                | "Point"
        ) {
            return Err(Diagnostic::new(
                "len/size は配列・文字列・集合・辞書・SortedList・deque・Point・windows の結果に使ってください",
            ));
        }
        long
    };
    let tmp = scope.fresh("tmp");
    let body = if name == "sum" {
        let cpp = result
            .cpp()
            .ok_or_else(|| unsupported(&result.to_string()))?;
        format!(
            "::ac_detail::nested_sum::kuma_reduce<false, {cpp}>({tmp}, [](auto item) {{ return static_cast<{cpp}>(item); }}, \"sum\")"
        )
    } else if kind == "deque" {
        format!(
            "([&]() {{ if ({tmp}.size() > static_cast<size_t>(std::numeric_limits<long long>::max())) throw std::length_error(\"deque: size too large\"); return static_cast<long long>({tmp}.size()); }}())"
        )
    } else {
        format!("static_cast<long long>({tmp}.size())")
    };
    Ok(Value::new(
        format!("([&]() {{ auto&& {tmp} = {}; return {body}; }}())", v.code),
        result,
    ))
}
