//! Explicitly typed points snapshot coordinates, including copies from arrays.
use super::{Checker, Result};
use crate::{
    Diagnostic, Location, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn point_receiver(scope: &Scope, arg: &Expr<'_>) -> bool {
    super::utility::declared_type(scope, arg).is_some_and(|t| t.name == "Point")
        || matches!(
            arg.kind,
            E::Call {
                name: "Point" | "Point2" | "Point3" | "make_point" | "rot90_left" | "rot90_right",
                ..
            }
        )
}

impl Checker<'_> {
    pub(super) fn point_method(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let point = self.expr(scope, &n.args[0], None, protected)?;
        if point.ty.name != "Point" {
            return Err(unsupported(&format!("{}.{name}", point.ty)));
        }
        let arity = if name == "at" { 2 } else { 1 };
        if n.args.len() != arity || !matches!(&n.kind,E::Call{types,..} if types.is_empty()) {
            return Err(Diagnostic::new(format!(
                "Point.{name} の引数を確認してください"
            )));
        }
        match name {
            "at" => {
                let owner = super::reference::resolved(n.args[0].site, point);
                Ok(self
                    .subscript(
                        scope,
                        &owner,
                        &n.args[1],
                        protected,
                        n.site,
                        super::reference::Projection::Read,
                    )?
                    .value)
            }
            "empty" => Ok(Value::new(
                format!("(({}).empty())", point.code),
                Type::named("bool"),
            )),
            "rot90_left" | "rot90_right" => {
                let ty = point.ty.clone();
                let scalar = &ty.args[0];
                if ty.args[1].name != "2" {
                    return Err(Diagnostic::new("90度回転には2次元の Point が必要です"));
                }
                if scalar.is_integer() && scalar.name.starts_with('u') {
                    return Err(Diagnostic::new(
                        "90度回転には符号付き整数または実数の Point が必要です",
                    ));
                }
                let signed = scalar.is_integer();
                let cpp = super::graph::cpp(scalar)?;
                let axis = if name == "rot90_right" { "x" } else { "y" };
                snapshots(scope, &[point], ty, |ns| {
                    let p = &ns[0];
                    let guard = if signed {
                        format!(
                            "if ({p}.{axis}() == std::numeric_limits<{cpp}>::min()) throw std::overflow_error(\"Point rotation out of range\"); "
                        )
                    } else {
                        String::new()
                    };
                    format!("([&]() {{ {guard}return {p}.{name}(); }}())")
                })
            }
            _ => coordinate(point, name),
        }
    }

    pub(super) fn make_point(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !(1..=3).contains(&n.args.len())
            || !matches!(&n.kind,E::Call{types,..} if types.is_empty())
        {
            return Err(Diagnostic::new(
                "make_point(x, y[, z]) または make_point(座標の組) と書いてください",
            ));
        }
        let mut values = n
            .args
            .iter()
            .map(|a| self.expr(scope, a, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let mut source = None;
        if values.len() == 1 {
            let packed = values.pop().unwrap();
            if packed.ty.name == "Point" {
                let result = packed.ty.clone();
                return snapshots(scope, &[packed], result, |ns| ns[0].clone());
            }
            let binding = scope.fresh("point_source");
            let fields = match (packed.ty.name.as_str(), packed.ty.args.as_slice()) {
                ("pair" | "tuple", types) => types.to_vec(),
                ("array", [ty, n]) => vec![ty.clone(); n.name.parse::<usize>().unwrap_or(4).min(4)],
                _ => {
                    return Err(Diagnostic::new(
                        "make_point の単一引数には2個または3個の座標の組を指定してください",
                    ));
                }
            };
            if !(2..=3).contains(&fields.len()) {
                return Err(Diagnostic::new(
                    "make_point の座標の組は2要素または3要素にしてください",
                ));
            }
            values = fields
                .into_iter()
                .enumerate()
                .map(|(i, t)| Value::new(format!("std::get<{i}>({binding})"), t))
                .collect();
            source = Some(format!(
                "{} {binding} = {};",
                super::graph::cpp(&packed.ty)?,
                packed.code
            ));
        }
        if values.iter().any(|v| !v.ty.is_numeric()) {
            return Err(Diagnostic::new(
                "make_point の各座標には数値を指定してください",
            ));
        }
        let scalar = infer::common_type(&values.iter().map(|v| v.ty.clone()).collect::<Vec<_>>())?;
        let values = values
            .into_iter()
            .map(|v| v.convert(&scalar, Context::Implicit))
            .collect::<Result<Vec<_>>>()?;
        let ty = Type::new("Point", vec![scalar, Type::named(values.len().to_string())]);
        scope.effects.uses_point = true;
        let cpp = super::graph::cpp(&ty)?;
        let mut point = snapshots(scope, &values, ty, |ns| {
            format!("{cpp}{{{}}}", ns.join(", "))
        })?;
        if let Some(storage) = source {
            point.code = format!("([&]() {{ {storage} return {}; }}())", point.code);
        }
        Ok(point)
    }

    pub(super) fn copy_coordinates(
        &mut self,
        scope: &mut Scope,
        value: Value,
        result: Type,
        site: Location,
    ) -> Result<Value> {
        let [scalar, extent] = result.args.as_slice() else {
            return Err(unsupported("coordinate type"));
        };
        let count = extent
            .name
            .parse::<usize>()
            .map_err(|_| unsupported("coordinate extent"))?;
        let types = match (value.ty.name.as_str(), value.ty.args.as_slice()) {
            ("array" | "Point", [element, n]) if n == extent => vec![element.clone(); count],
            _ => value.ty.binding_fields(),
        };
        if types.len() != count {
            return Err(
                Diagnostic::new(format!("座標数は {result} の次元と同じ数にしてください")).at(site),
            );
        }
        value.ty.owned(false).map_err(|e| e.at(site))?;
        let conversions = types
            .iter()
            .map(|t| infer::coerce(t, scalar, None, Context::Implicit).map_err(|e| e.at(site)))
            .collect::<Result<Vec<_>>>()?;
        let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
        let tuple = matches!(value.ty.name.as_str(), "pair" | "tuple");
        let array = result.name == "array";
        snapshots(scope, &[value], result, |ns| {
            let listed = conversions
                .iter()
                .enumerate()
                .map(|(i, plan)| {
                    let source = if tuple {
                        format!("std::get<{i}>({})", ns[0])
                    } else {
                        format!("{}[{i}]", ns[0])
                    };
                    plan.cpp(&source)
                })
                .collect::<Vec<_>>()
                .join(", ");
            if array {
                format!("{cpp}{{{{{listed}}}}}")
            } else {
                format!("{cpp}{{{listed}}}")
            }
        })
    }

    pub(super) fn point(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        ty: Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [scalar, extent] = ty.args.as_slice() else {
            return Err(unsupported("point type"));
        };
        let n = extent
            .name
            .parse::<usize>()
            .map_err(|_| unsupported("point dimension"))?;
        scope.effects.annotation(&ty);
        if let [arg] = args {
            let hint = match arg.kind {
                E::Array => Some(Type::new("array", ty.args.clone())),
                E::Tuple if arg.args.len() == n => {
                    Some(Type::new("tuple", vec![scalar.clone(); n]))
                }
                _ => None,
            };
            let value = self.expr(scope, arg, hint.as_ref(), protected)?;
            if value.ty == ty {
                return Ok(value);
            }
            if matches!(value.ty.name.as_str(), "array" | "Point" | "tuple" | "pair") {
                return self.copy_coordinates(scope, value, ty, arg.site);
            }
        }
        if !args.is_empty() && args.len() != n {
            return Err(Diagnostic::new(format!(
                "{ty} には引数なし、または次元と同じ数の座標を指定してください"
            )));
        }
        let values = args
            .iter()
            .map(|arg| {
                self.expr(scope, arg, None, protected)?
                    .convert(scalar, Context::Implicit)
                    .map_err(|e| e.at(arg.site))
            })
            .collect::<Result<Vec<_>>>()?;
        let cpp = ty.cpp().ok_or_else(|| unsupported("point type"))?;
        snapshots(scope, &values, ty, |ns| {
            format!("{cpp}{{{}}}", ns.join(", "))
        })
    }
}

pub(super) fn coordinate(point: Value, name: &str) -> Result<Value> {
    if name == "size" {
        return Ok(Value::new(
            format!("static_cast<long long>(({}).size())", point.code),
            Type::named("i64"),
        ));
    }
    let i = match name {
        "x" => 0,
        "y" => 1,
        "z" => 2,
        _ => {
            return Err(Diagnostic::new(format!(
                "構造体のフィールドがありません: {name}"
            )));
        }
    };
    let [scalar, extent] = point.ty.args.as_slice() else {
        return Err(unsupported("point type"));
    };
    if extent.name.parse::<usize>().is_ok_and(|n| i >= n) {
        return Err(Diagnostic::new(format!(
            "{} に {name} 座標はありません",
            point.ty
        )));
    }
    let cpp = scalar.cpp().ok_or_else(|| unsupported("coordinate"))?;
    Ok(Value::new(
        format!("static_cast<{cpp}>(({}).{name}())", point.code),
        scalar.clone(),
    ))
}

/// Evaluate each input once, in source order. A pair and a tuple interoperate
/// component by component, and the left operand supplies the result shape.
pub(crate) fn binary(scope: &mut Scope, op: &str, left: Value, right: Value) -> Result<Value> {
    use super::graph::cpp;

    let packed = |t: &Type| matches!(t.name.as_str(), "pair" | "tuple" | "Point");
    let (lp, rp) = (packed(&left.ty), packed(&right.ty));
    let shape = if lp { &left.ty } else { &right.ty };
    let point = shape.name == "Point";
    if matches!(op, "+" | "-") {
        if left.ty.name == "Point" || right.ty.name == "Point" {
            if left.ty.name != right.ty.name || left.ty.args.get(1) != right.ty.args.get(1) {
                return Err(Diagnostic::new(
                    "Point の足し算・引き算には同じ次元の Point を指定してください",
                ));
            }
        } else if !lp || !rp || left.ty.args.is_empty() || left.ty.args.len() != right.ty.args.len()
        {
            return Err(Diagnostic::new(
                "組の足し算・引き算には要素数が同じ pair または tuple を指定してください",
            ));
        }
    } else if lp == rp || (op == "/" && !lp) {
        return Err(Diagnostic::new(
            "座標の掛け算は数値との間だけ、割り算は 座標 / 数値 だけに使えます",
        ));
    }
    let count = if point {
        shape
            .args
            .get(1)
            .and_then(|n| n.name.parse::<usize>().ok())
            .ok_or_else(|| unsupported("coordinate extent"))?
    } else {
        shape.args.len()
    };
    let numeric = |ty: &Type| match ty.name.as_str() {
        "pair" | "tuple" => ty.args.iter().all(Type::is_numeric),
        "Point" => ty.args.first().is_some_and(Type::is_numeric),
        _ => ty.is_numeric(),
    };
    if count == 0 || !numeric(&left.ty) || !numeric(&right.ty) {
        return Err(Diagnostic::new(
            "座標の四則演算には数値要素と数値を指定してください",
        ));
    }
    let a = scope.fresh("coord_lhs");
    let b = scope.fresh("coord_rhs");
    let mut fields = Vec::with_capacity(count);
    let mut values = Vec::with_capacity(count);
    for i in 0..count {
        let field = |t: &Type, name: &str| match t.name.as_str() {
            "pair" | "tuple" => Value::new(format!("std::get<{i}>({name})"), t.args[i].clone()),
            "Point" => Value::new(format!("{name}[{i}]"), t.args[0].clone()),
            _ => Value::new(name, t.clone()),
        };
        let x = field(&left.ty, &a);
        let y = field(&right.ty, &b);
        let (ac, bc) = (&x.code, &y.code);
        let value = Value::binary(scope, op, x.clone(), y.clone())?;
        let code = if matches!(value.ty.name.as_str(), "i32" | "i64") {
            let t = cpp(&value.ty)?;
            if op == "/" {
                format!(
                    "([&]() {{ if ({ac} == std::numeric_limits<{t}>::min() && {bc} == -1) \
                    throw std::overflow_error(\"coordinate division out of range\"); return {}; }}())",
                    value.code
                )
            } else {
                let (routine, description) = checked_operation(op)?;
                let label = if point {
                    "Point arithmetic"
                } else {
                    description
                };
                format!(
                    "([&]() {{ {t} result; if (__builtin_{routine}_overflow({ac}, {bc}, &result)) \
                    throw std::overflow_error(\"{label} out of range\"); return result; }}())"
                )
            }
        } else {
            value.code
        };
        values.push(code);
        fields.push(value.ty);
    }
    let ty = if point {
        Type::new("Point", vec![fields[0].clone(), shape.args[1].clone()])
    } else {
        Type::new(&shape.name, fields)
    };
    let guard = if op == "/" {
        format!("if ({b} == 0) throw std::domain_error(\"coordinate division by zero\"); ")
    } else {
        String::new()
    };
    let code = format!(
        "([&]() {{ {} {a} = {}; {} {b} = {}; {guard}return {}{{{}}}; }}())",
        cpp(&left.ty)?,
        left.code,
        cpp(&right.ty)?,
        right.code,
        cpp(&ty)?,
        values.join(", ")
    );
    Ok(Value::new(code, ty))
}

fn checked_operation(op: &str) -> Result<(&'static str, &'static str)> {
    match op {
        "+" => Ok(("add", "coordinate addition")),
        "-" => Ok(("sub", "coordinate subtraction")),
        "*" => Ok(("mul", "coordinate multiplication")),
        _ => Err(unsupported("coordinate operation")),
    }
}

pub(crate) fn array_binary(
    scope: &mut Scope,
    op: &str,
    left: Value,
    right: Value,
) -> Result<Value> {
    use super::graph::cpp;
    let (la, ra) = (left.ty.name == "array", right.ty.name == "array");
    let shape = if la { &left.ty } else { &right.ty };
    if matches!(op, "+" | "-") {
        if !la || !ra || left.ty.args.get(1) != right.ty.args.get(1) {
            return Err(Diagnostic::new(
                "固定長配列の足し算・引き算には長さが同じ固定長配列を指定してください",
            ));
        }
    } else if la == ra || (op == "/" && !la) {
        return Err(Diagnostic::new(
            "固定長配列は数値との掛け算と、固定長配列 / 数値 に使えます",
        ));
    }
    let lhs = if la { &left.ty.args[0] } else { &left.ty };
    let rhs = if ra { &right.ty.args[0] } else { &right.ty };
    if !lhs.is_numeric() || !rhs.is_numeric() {
        return Err(Diagnostic::new(
            "固定長配列の四則演算には数値要素と数値を指定してください",
        ));
    }
    let [a, b, i, out] = std::array::from_fn(|_| scope.fresh("fixed_array"));
    let ac = if la { format!("{a}[{i}]") } else { a.clone() };
    let bc = if ra { format!("{b}[{i}]") } else { b.clone() };
    let v = Value::binary(
        scope,
        op,
        Value::new(&ac, lhs.clone()),
        Value::new(&bc, rhs.clone()),
    )?;
    let result = Type::new("array", vec![v.ty.clone(), shape.args[1].clone()]);
    let guard = if op == "/" {
        format!("if ({b} == 0) throw std::domain_error(\"array division by zero\"); ")
    } else {
        String::new()
    };
    let mut assign = format!("{out}[{i}] = {};", v.code);
    if matches!(v.ty.name.as_str(), "i32" | "i64") {
        if op == "/" {
            assign = format!(
                "if ({ac} == std::numeric_limits<{}>::min() && {bc} == -1) throw std::overflow_error(\"array arithmetic out of range\"); {assign}",
                cpp(&v.ty)?
            );
        } else {
            let (routine, _) = checked_operation(op)?;
            assign = format!(
                "if (__builtin_{routine}_overflow({ac}, {bc}, &{out}[{i}])) throw std::overflow_error(\"array arithmetic out of range\");"
            )
        }
    }
    Ok(Value::new(
        format!(
            "([&]() {{ {} {a} = {}; {} {b} = {}; {guard}{} {out}{{}}; \
        for (size_t {i} = 0; {i} < {out}.size(); ++{i}) {{ {assign} }} return {out}; }}())",
            cpp(&left.ty)?,
            left.code,
            cpp(&right.ty)?,
            right.code,
            cpp(&result)?
        ),
        result,
    ))
}

pub(crate) fn compare(scope: &mut Scope, op: &str, left: Value, right: Value) -> Result<Value> {
    if left.ty.name != right.ty.name || left.ty.args.get(1) != right.ty.args.get(1) {
        return Err(Diagnostic::new(
            "Point の比較には同じ次元の Point を指定してください",
        ));
    }
    let category = |t: &Type| match t.name.as_str() {
        "i32" | "i64" | "i128" => Some(0),
        "u32" | "u64" | "u128" => Some(1),
        "f64" | "ld" => Some(2),
        _ => None,
    };
    let lhs = category(&left.ty.args[0]);
    if lhs.is_none() || lhs != category(&right.ty.args[0]) {
        return Err(Diagnostic::new(
            "Point の比較では符号付き整数・符号なし整数・実数を混ぜないでください",
        ));
    }
    snapshots(scope, &[left, right], Type::named("bool"), |ns| {
        format!("({} {op} {})", ns[0], ns[1])
    })
}
