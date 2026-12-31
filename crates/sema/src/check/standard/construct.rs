//! Named standard constructors in expression position. Keep the
//! initializer-list and counted constructors distinct even for one integer.
use super::{Checker, Expr, Result, Scope, Type, Value, invalid};
use crate::{
    check::{linear, map_entries, native::transferable, vector},
    infer::Context,
    parse_type,
    value::snapshots,
};
use std::collections::BTreeSet;

fn unsupported(ty: &str) -> crate::Diagnostic {
    invalid(format!("std::{ty} の初期値と引数の型を確認してください"))
}

impl Checker<'_> {
    pub(in crate::check) fn standard_init(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        spelling: &str,
        braced: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        let family = spelling.split('<').next().unwrap_or_default();
        if kuma_syntax::standard::type_header(family).is_none() {
            return Err(unsupported(spelling));
        }
        let deduce = matches!(spelling, "pair" | "tuple" | "vector" | "array");
        let explicit = if deduce {
            None
        } else {
            Some(parse_type(spelling)?)
        };
        if let Some(ty) = &explicit {
            scope.effects.annotation(ty);
            ty.owned(false)?;
            let cpp = ty
                .cpp()
                .filter(|s| s.trim_start_matches("::").starts_with("std::"))
                .ok_or_else(|| unsupported(spelling))?;
            if args.is_empty() {
                if matches!(family, "array" | "pair" | "tuple") {
                    self.check_stored_default(ty)?;
                }
                return Ok(Value::new(format!("{cpp}{{}}"), ty.clone()));
            }
            if let Some(value) = self.iterator_constructor(scope, node, ty, protected)? {
                return Ok(value);
            }
            // Reuse declaration checks for list elements, key/value rows
            // and width. An expression must produce its own temporary,
            // including when the only argument is a same-type lvalue.
            let materialize = |v: Value| {
                if v.lvalue {
                    Value::new(format!("{cpp}({})", v.code), ty.clone())
                } else {
                    v
                }
            };
            if map_entries::associative(&ty.name) {
                return self
                    .direct_associative(scope, node, ty, braced, protected)
                    .map(materialize);
            }
            if family == "bitset" {
                if args.len() > 1 {
                    return self.standard_bitset_text(scope, node, ty, protected);
                }
                return self.bitset_constructor(scope, node, &[&ty.args[0].name], protected);
            }
            if matches!(family, "queue" | "stack") {
                let [arg] = args else {
                    return Err(unsupported(spelling));
                };
                let storage = Type::new("deque", ty.args.clone());
                let v = self.expr_with_copy(scope, arg, Some(&storage), Some(ty), protected)?;
                if v.ty != *ty && v.ty != storage {
                    return Err(unsupported(spelling).at(arg.site));
                }
                return Ok(Value::new(format!("{cpp}({})", v.code), ty.clone()));
            }
            if matches!(family, "list" | "deque") && braced {
                return self
                    .listed_sequence(scope, node, ty, protected)
                    .map(materialize);
            }
            if family == "vector" && braced {
                return self.vector_list_with_acl(
                    scope,
                    args,
                    ty,
                    protected,
                    spelling.contains("atcoder::"),
                );
            }
        }
        if family == "string"
            && let [text, count] = args
            && matches!(text.kind, super::E::Literal { ty: "string", .. })
        {
            // The literal's terminating NUL is also addressable. Check the
            // full extent before the C++ pointer/count constructor reads it.
            let literal = self.expr(scope, text, None, protected)?;
            let amount = self.expr(scope, count, None, protected)?;
            if !amount.ty.is_integer() {
                return Err(invalid(
                    "std::string の文字列リテラルに続く個数には整数を指定してください",
                )
                .at(count.site));
            }
            scope.effects.add("STOCK_VECTOR_INDEX");
            return snapshots(scope, &[literal, amount], Type::named("string"), |ns| {
                format!(
                    "std::string({0}.data(), ::kuma_rt::checked_vector_index({1}, {0}.size() + 1, true, \"std::string: literal count out of range\"))",
                    ns[0], ns[1]
                )
            });
        }
        if family == "string" && braced {
            return self.string_list(scope, node, protected);
        }
        if family == "string" && args.len() > 1 {
            return self.string_slice(scope, node, "string", true, protected);
        }
        if matches!(family, "vector" | "list" | "deque") && !braced {
            let ty = explicit.ok_or_else(|| unsupported(spelling))?;
            let [size, rest @ ..] = args else {
                return Err(unsupported(spelling));
            };
            let len = self.expr(scope, size, None, protected)?;
            if rest.is_empty() && len.ty == ty {
                return Ok(Value::new(
                    format!(
                        "{}({})",
                        ty.cpp().ok_or_else(|| unsupported(spelling))?,
                        len.code
                    ),
                    ty,
                ));
            }
            if !len.ty.is_integer() || rest.len() > 1 {
                return Err(unsupported(spelling));
            }
            let elem = &ty.args[0];
            let mut values = vec![len];
            if let [arg] = rest {
                let v = self.vector_element(scope, arg, Some(elem), protected)?;
                v.ty.owned(false).map_err(|error| error.at(arg.site))?;
                values.push(
                    if elem.is_modint() && v.ty.is_integer() && spelling.contains("atcoder::") {
                        Value::new(
                            format!(
                                "{}({})",
                                elem.cpp().ok_or_else(|| unsupported(spelling))?,
                                v.code
                            ),
                            elem.clone(),
                        )
                    } else {
                        vector::element_cast(scope, v, elem).map_err(|error| error.at(arg.site))?
                    },
                );
            }
            if family != "vector" {
                return linear::counted(scope, &values, ty);
            }
            // Even vector<T>(0) would instantiate T() in C++. Use the
            // checked empty-only path for elements that require a fill.
            let defaultable = self.check_stored_default(elem).is_ok();
            return vector::counted(scope, values, 1, elem.clone(), defaultable);
        }
        let ok = match family {
            "vector" | "array" => braced && !args.is_empty(),
            "pair" => args.len() == 2,
            "tuple" => !args.is_empty(),
            "string" => args.len() == 1,
            _ => false,
        };
        let copy = explicit
            .as_ref()
            .filter(|_| args.len() == 1 && matches!(family, "pair" | "tuple" | "array"));
        if !ok && copy.is_none() && !(deduce && args.len() == 1) {
            return Err(unsupported(spelling));
        }
        let mut values = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let expected = explicit.as_ref().and_then(|ty| match family {
                "array" => ty.args.first(),
                "string" => Some(ty),
                _ => ty.args.get(i),
            });
            let v = self.expr_with_copy(scope, arg, expected, copy, protected)?;
            if copy == Some(&v.ty)
                || deduce
                    && args.len() == 1
                    && matches!(
                        (family, v.ty.name.as_str()),
                        ("pair", "pair")
                            | ("tuple", "tuple")
                            | ("array", "array")
                            | ("vector", "vec")
                    )
            {
                let cpp = v.ty.cpp().ok_or_else(|| unsupported(spelling))?;
                return Ok(Value::new(format!("{cpp}({})", v.code), v.ty));
            }
            if !ok || !transferable(&v.ty) {
                return Err(unsupported(spelling).at(arg.site));
            }
            values.push(if let Some(target) = expected {
                v.convert(target, Context::Implicit)
                    .map_err(|err| err.at(arg.site))?
            } else {
                v
            });
        }
        let ty = if let Some(ty) = explicit {
            if family == "array"
                && ty.args[1]
                    .name
                    .parse::<usize>()
                    .is_ok_and(|n| n < args.len())
                || family == "tuple" && ty.args.len() != args.len()
            {
                return Err(unsupported(spelling));
            }
            ty
        } else {
            let first = &values[0].ty;
            let fields = values.iter().map(|v| v.ty.clone()).collect::<Vec<_>>();
            if fields.len() == 1
                && matches!(first.name.as_str(), "vec" | "array" | "pair" | "tuple")
            {
                return Err(unsupported(spelling));
            }
            match family {
                "pair" | "tuple" => Type::new(family, fields),
                "vector" | "array" if fields.iter().all(|ty| ty == first) => {
                    if family == "array" {
                        Type::new(
                            "array",
                            vec![first.clone(), Type::named(fields.len().to_string())],
                        )
                    } else {
                        Type::new("vec", vec![first.clone()])
                    }
                }
                _ => return Err(unsupported(spelling)),
            }
        };
        ty.owned(false)?;
        let cpp = ty.cpp().ok_or_else(|| unsupported(spelling))?;
        let constructor = if deduce {
            format!("::std::{family}")
        } else {
            cpp.clone()
        };
        let (open, close) = if braced { ("{", "}") } else { ("(", ")") };
        snapshots(scope, &values, ty, |args| {
            format!(
                "([&]() {{ auto result = {constructor}{open}{}{close}; static_assert(::std::is_same_v<decltype(result), {cpp}>); return result; }}())",
                args.join(", ")
            )
        })
    }
}
