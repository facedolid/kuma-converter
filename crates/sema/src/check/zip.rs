//! Cartesian products and zip views own their inputs. Eager zip materializes
//! tuple rows. The two fixed-arity forms produce
//! pairs, with independently optional fields for zip_longest.
use super::{Checker, Result, utility::empty_array};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn item(ty: &Type) -> Result<Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("deque", [element]) => Ok(element.clone()),
        _ => ty.iter_element(),
    }
}

fn check_item(element: &Type, operation: &str) -> Result<()> {
    fn contains_window(t: &Type) -> bool {
        matches!(t.name.as_str(), "windows_view" | "window_row")
            || t.args.iter().any(contains_window)
    }

    element.owned(false)?;
    if contains_window(element) {
        return Err(Diagnostic::new(format!(
            "{operation} には所有できる要素を持つ列を渡してください"
        )));
    }
    Ok(())
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    pub(super) fn zip(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, keywords, typed) = match &node.kind {
            E::Call { name, types, .. } => (*name, &[][..], !types.is_empty()),
            E::KeywordCall { name, keywords, .. } => (*name, keywords.as_slice(), false),
            _ => return Err(unsupported("zip call")),
        };
        let args = node.args.as_slice();
        if name == "product" {
            if !keywords.is_empty() {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            if typed {
                return Err(Diagnostic::new("product には位置引数で列を渡してください"));
            }
            let mut elements = Vec::with_capacity(args.len());
            let mut values = Vec::with_capacity(args.len());
            for arg in args {
                let hint = empty_array(arg).then(|| Type::new("vec", vec![Type::named("i64")]));
                let mut v = self.expr(scope, arg, hint.as_ref(), protected)?;
                if v.ty.name == "SortedList" {
                    v = Value::new(
                        format!("({}).snapshot()", v.code),
                        Type::new("vec", v.ty.args.clone()),
                    );
                }
                if !matches!(
                    v.ty.name.as_str(),
                    "vec" | "deque" | "set" | "dict" | "string" | "range" | "product_view"
                ) {
                    return Err(
                        Diagnostic::new("product には再走査できる列を渡してください").at(arg.site),
                    );
                }
                elements.push(item(&v.ty).map_err(|e| e.at(arg.site))?);
                values.push(v);
            }
            scope.effects.add("PRODUCT_VIEW");
            let params = std::iter::once(Type::new("tuple", elements))
                .chain(values.iter().map(|v| v.ty.clone()))
                .collect();
            let ty = Type::new("product_view", params);
            let view = cpp(&ty)?;
            return snapshots(scope, &values, ty, |ns| {
                let owners = ns
                    .iter()
                    .map(|n| format!("std::move({n})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{view}{{{owners}}}")
            });
        }
        let borrow = self.options.optimize
            && args.iter().all(Expr::pure)
            && keywords.iter().all(|(_, v)| v.pure());
        if matches!(name, "zip" | "zip_view") {
            if args.len() < 2 || !matches!(keywords, [] | [("strict", _)]) {
                return Err(Diagnostic::new(
                    "zip(a, b, ..., strict=false) と書いてください",
                ));
            }
            // Evaluate all positional expressions before checking iterability.
            let mut values = args
                .iter()
                .map(|arg| self.expr(scope, arg, None, protected))
                .collect::<Result<Vec<_>>>()?;
            let items = values
                .iter()
                .map(|v| {
                    if name == "zip_view" {
                        v.ty.iter_element()
                    } else {
                        item(&v.ty)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            let strict = if let [(_, arg)] = keywords {
                self.expr(scope, arg, None, protected)?
            } else {
                Value::new("false", Type::named("bool"))
            };
            if strict.ty.name != "bool" {
                return Err(Diagnostic::new("zipのstrictにはboolを指定してください"));
            }
            let row = Type::new("tuple", items);
            if name == "zip_view" {
                let params = std::iter::once(row)
                    .chain(values.iter().map(|v| v.ty.clone()))
                    .collect();
                let result = Type::new("zip_view", params);
                let view = cpp(&result)?;
                scope.effects.add("ZIP_VIEW");
                values.push(strict);
                return crate::value::ordered(scope, &values, result, |ns| {
                    let owners = ns[..args.len()]
                        .iter()
                        .map(|n| format!("std::move({n})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{view}{{{}, {owners}}}", ns[args.len()])
                });
            }
            let row_cpp = cpp(&row)?;
            let result = Type::new("vec", vec![row]);
            scope.effects.add("EAGER_ZIP");
            values.push(strict);
            return ordered_with_borrow(scope, &values, result, borrow, |ns| {
                format!(
                    "kuma_rt::zip<{row_cpp}>({}, {})",
                    ns[args.len()],
                    ns[..args.len()].join(", ")
                )
            });
        }

        if args.len() != 2 || !keywords.is_empty() || typed {
            return Err(Diagnostic::new(if name == "zip_strict" {
                "zip_strict(a, b) と書いてください"
            } else {
                "zip_longest(列, 列) と書いてください"
            }));
        }
        let mut values = Vec::with_capacity(2);
        let mut elements = Vec::with_capacity(2);
        let (row, start) = if name == "zip_strict" {
            // Strict pairs check each input before visiting the next. Only
            // literal [] inherits the corresponding destination field type.
            let pair = hint
                .filter(|t| t.name == "vec")
                .and_then(|t| t.args.first())
                .filter(|t| t.name == "pair");
            for (i, arg) in args.iter().enumerate() {
                let expected = empty_array(arg).then(|| {
                    let field = pair
                        .and_then(|p| p.args.get(i))
                        .cloned()
                        .unwrap_or_else(|| Type::named("i64"));
                    Type::new("vec", vec![field])
                });
                let v = self.expr(scope, arg, expected.as_ref(), protected)?;
                let element = item(&v.ty).map_err(|e| e.at(arg.site))?;
                check_item(&element, name).map_err(|e| e.at(arg.site))?;
                elements.push(element);
                values.push(v);
            }
            scope.effects.add("EAGER_ZIP");
            let row = Type::new("pair", elements);
            let pair = cpp(&row)?;
            (row, format!("::kuma_rt::zip<{pair}>(true, "))
        } else if name == "zip_longest" {
            for arg in args {
                values.push(self.expr(scope, arg, None, protected)?);
            }
            for (v, arg) in values.iter().zip(args) {
                elements.push(item(&v.ty).map_err(|e| e.at(arg.site))?);
            }
            for (element, arg) in elements.iter().zip(args) {
                check_item(element, name).map_err(|e| e.at(arg.site))?;
            }
            let fields = elements
                .iter()
                .map(cpp)
                .collect::<Result<Vec<_>>>()?
                .join(", ");
            let options = elements
                .into_iter()
                .map(|element| Type::new("optional", vec![element]))
                .collect();
            scope.effects.add("ZIP_LONGEST");
            (
                Type::new("pair", options),
                format!("::kuma_rt::zip_longest<{fields}>("),
            )
        } else {
            return Err(unsupported(name));
        };
        let result = Type::new("vec", vec![row]);
        let call = |ns: &[String]| format!("{start}{})", ns.join(", "));
        if borrow {
            ordered_with_borrow(scope, &values, result, true, call)
        } else {
            snapshots(scope, &values, result, call)
        }
    }
}

impl Checker<'_> {
    // Bind temporaries in the reduction's scope so the borrowed inputs live
    // through the loop. Eager zip checks lengths before reduction; zip_view
    // retains its original on-demand behavior, including any/all short-circuiting.
    pub(super) fn borrow_zip_for_sum(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Option<(Value, String)>> {
        let (view, strict) = match &node.kind {
            E::Call {
                name: name @ ("zip" | "zip_view"),
                types,
                ..
            } if types.is_empty() => (*name == "zip_view", None),
            E::KeywordCall {
                name: name @ ("zip" | "zip_view"),
                keywords,
                ..
            } => {
                let [("strict", arg)] = keywords.as_slice() else {
                    return Ok(None);
                };
                (*name == "zip_view", Some(arg))
            }
            _ => return Ok(None),
        };
        if node.args.len() < 2
            || !node.args.iter().all(Expr::pure)
            || !strict.is_none_or(Expr::pure)
        {
            return Ok(None);
        }
        let mut values = node
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        // Keep probe effects when a direct adapter falls back to snapshots.
        if values.iter().any(|v| v.ty.name == "deque") {
            return Ok(None);
        }
        let row = Type::new(
            "tuple",
            values
                .iter()
                .map(|v| v.ty.iter_element())
                .collect::<Result<Vec<_>>>()?,
        );
        let strict = if let Some(arg) = strict {
            self.expr(scope, arg, None, protected)?
        } else {
            Value::new("false", Type::named("bool"))
        };
        if strict.ty.name != "bool"
            || (!view && values.iter().any(|v| v.ty.name.ends_with("_view")))
        {
            return Ok(None);
        }
        values.push(strict);
        let names = values
            .iter()
            .map(|_| scope.fresh("borrow_input"))
            .collect::<Vec<_>>();
        let bindings = names
            .iter()
            .zip(&values)
            .map(|(n, v)| format!("const auto& {n} = {};", v.code))
            .collect::<Vec<_>>()
            .join(" ");
        let args = format!(
            "{}, {}",
            names[node.args.len()],
            names[..node.args.len()].join(", ")
        );
        let code = format!("kuma_rt::borrow_zip<{}>({args})", cpp(&row)?);
        let (setup, logical) = if view {
            let mut parts = vec![row];
            parts.extend(values[..node.args.len()].iter().map(|v| v.ty.clone()));
            (bindings, Type::new("zip_view", parts))
        } else {
            (
                format!("{bindings} kuma_rt::check_eager_zip({args});"),
                Type::new("vec", vec![row]),
            )
        };
        let mut result = Value::new(code, logical);
        result.origins = values.into_iter().flat_map(|v| v.origins).collect();
        self.record(node, &result);
        Ok(Some((result, setup)))
    }
}
