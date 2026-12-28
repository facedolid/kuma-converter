//! Unary operators on already checked operands. A direct negative integer
//! literal is handled by Value::integer_literal before this step.
use crate::{
    Diagnostic, Type, infer,
    scope::Scope,
    value::{Value, unsupported},
};
use std::fmt::Write;

/// Apply an operator without allocating temporaries. Aggregate negation needs
/// the enclosing scope for fresh names and is available through apply_scoped.
pub fn apply(op: &str, value: Value) -> Result<Value, Diagnostic> {
    lower(None, op, value)
}

/// Apply an operator with the counter shared by the surrounding expressions.
pub fn apply_scoped(scope: &mut Scope, op: &str, value: Value) -> Result<Value, Diagnostic> {
    lower(Some(scope), op, value)
}

fn lower(scope: Option<&mut Scope>, op: &str, value: Value) -> Result<Value, Diagnostic> {
    let ty = value.ty;
    let name = ty.name.as_str();
    let code = value.code;
    match op {
        "!" => {
            infer::condition(&ty)?;
            return Ok(Value::new(format!("(!({code}))"), Type::named("bool")));
        }
        "~" if name == "bitset" => return Ok(Value::new(format!("(~{code})"), ty)),
        "+" | "-" if matches!(name, "vec" | "array" | "Point" | "tuple" | "pair") => {
            return coordinate(scope, op, ty, &code);
        }
        "-" if name == "matrix" => {
            let scope = scope.ok_or_else(|| unsupported("matrix negation"))?;
            return crate::check::matrix_ops::negate(scope, Value::new(code, ty));
        }
        "-" if name.starts_with("record:") => {
            return Err(Diagnostic::new("Kumaの構造体には単項演算子 - を使えません")
                .with_hint("構造体を受け取る名前付き関数を定義して呼び出してください。"));
        }
        "-" if name == "i128" => {
            return Ok(Value::new(
                format!("::ac_detail::checked_mul_i128({code}, -1, \"i128 negation\")"),
                ty,
            ));
        }
        "-" if matches!(name, "u32" | "u64") => {
            return Ok(Value::new(
                format!("(-static_cast<::i128>({code}))"),
                Type::named("i128"),
            ));
        }
        "+" if matches!(name, "i128" | "u32" | "u64" | "u128") => {
            return Ok(Value::new(format!("(+({code}))"), ty));
        }
        "+" | "-" if ty.is_modint() || name == "ld" => {
            return Ok(Value::new(format!("({op}({code}))"), ty));
        }
        "+" | "-" | "~" => {}
        _ => return Err(unsupported(&format!("unary {op}"))),
    }
    if !ty.is_number() || (op == "~" && !ty.is_integer()) {
        return Err(Diagnostic::new("この単項演算子に対応しない型です"));
    }
    let integer = match (op, value.integer) {
        ("-", Some(n)) => Some(
            n.checked_neg()
                .ok_or_else(|| unsupported("unary constant range"))?,
        ),
        ("~", Some(n)) => Some(!n),
        _ => value.integer,
    };
    Ok(Value {
        integer,
        ..Value::new(format!("({op}({code}))"), ty)
    })
}

fn coordinate(
    scope: Option<&mut Scope>,
    op: &str,
    ty: Type,
    code: &str,
) -> Result<Value, Diagnostic> {
    let packed = matches!(ty.name.as_str(), "pair" | "tuple");
    let elements = if packed {
        &ty.args[..]
    } else {
        ty.args
            .get(..1)
            .ok_or_else(|| unsupported("coordinate shape"))?
    };
    if elements.iter().any(|elem| {
        !elem.is_numeric() || (op == "-" && matches!(elem.name.as_str(), "u32" | "u64" | "u128"))
    }) {
        let kind = if op == "+" {
            "数値"
        } else {
            "符号付き整数か実数"
        };
        return Err(Diagnostic::new(format!(
            "{} の単項 {op} には{kind}の要素を使ってください",
            ty.name
        )));
    }
    let storage = ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))?;
    if op == "+" {
        return Ok(Value::new(format!("{storage}({code})"), ty));
    }
    let scope = scope.ok_or_else(|| unsupported("coordinate negation without scope"))?;
    let result = scope.fresh("negate");
    let mut body = format!("([&]() {{ {storage} {result} = {code}; ");
    let negate = |body: &mut String, access: &str, elem: &Type| -> Result<(), Diagnostic> {
        if elem.is_integer() {
            let scalar = elem.cpp().ok_or_else(|| unsupported(&elem.to_string()))?;
            write!(body, "if ({access} == std::numeric_limits<{scalar}>::min()) throw std::overflow_error(\"{} negation out of range\"); ",ty.name).unwrap();
        }
        write!(body, "{access} = -{access}; ").unwrap();
        Ok(())
    };
    if packed {
        for (index, elem) in elements.iter().enumerate() {
            negate(&mut body, &format!("std::get<{index}>({result})"), elem)?;
        }
    } else {
        let i = scope.fresh("coordinate");
        write!(
            body,
            "for (size_t {i} = 0; {i} < {result}.size(); ++{i}) {{ "
        )
        .unwrap();
        negate(&mut body, &format!("{result}[{i}]"), &elements[0])?;
        body.push_str("} ");
    }
    write!(body, "return {result}; }}())").unwrap();
    Ok(Value::new(body, ty))
}
