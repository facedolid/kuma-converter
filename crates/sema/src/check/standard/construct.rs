//! Named standard constructors in expression position. Keep the
//! initializer-list and counted constructors distinct even for one integer.
use super::{Checker, Expr, Result, Scope, Type, Value, invalid};
use crate::{
    check::{native::transferable, vector},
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
                return Ok(Value::new(format!("{cpp}{{}}"), ty.clone()));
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
        if family == "vector" && !braced {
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
            return vector::counted(scope, values, 1, elem.clone(), true);
        }
        let ok = match family {
            "vector" | "array" => braced && !args.is_empty(),
            "pair" => args.len() == 2,
            "tuple" => !args.is_empty(),
            "string" => args.len() == 1,
            _ => false,
        };
        if !ok {
            return Err(unsupported(spelling));
        }
        let mut values = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let expected = explicit.as_ref().and_then(|ty| match family {
                "array" => ty.args.first(),
                "string" => Some(ty),
                _ => ty.args.get(i),
            });
            let v = self.expr(scope, arg, expected, protected)?;
            if !transferable(&v.ty) {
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
