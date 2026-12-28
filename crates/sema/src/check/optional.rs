//! Optional values returned by zip_longest and explicit constructors.
//! The fallback of value_or is evaluated even when the receiver is engaged.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn window(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "windows_view" | "window_row") || ty.args.iter().any(window)
}

impl Checker<'_> {
    pub(super) fn optional(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let direct = matches!(node.kind, E::DirectInit { .. });
        let types = match &node.kind {
            E::Call { types, .. } if types.len() <= 1 && node.args.len() <= 1 => types.as_slice(),
            E::DirectInit { .. } if node.args.len() <= 1 => &[],
            E::DefaultInit if hint.is_some() => return Ok(Value::new("{}", hint.unwrap().clone())),
            _ => {
                return Err(Diagnostic::new(
                    "optional<T>() または optional(値) と書いてください",
                ));
            }
        };
        let item = types
            .first()
            .map(|t| parse_type_with_records(t, self.records.names()))
            .transpose()?;
        // Parsing an explicit element type also selects its headers even
        // when the optional starts disengaged (e.g. optional<modint<M>>).
        if let Some(ty) = &item {
            scope.effects.annotation(ty);
        }
        let expected = item.as_ref().or_else(|| {
            hint.filter(|t| t.name == "optional")
                .and_then(|t| t.args.first())
        });
        let input = node
            .args
            .first()
            .map(|arg| {
                self.expr_with_copy(scope, arg, expected, hint.filter(|_| direct), protected)
            })
            .transpose()?;
        let elem = expected
            .or_else(|| input.as_ref().map(|v| &v.ty))
            .ok_or_else(|| Diagnostic::new("空の optional には要素型を指定してください"))?
            .clone();
        elem.owned(false)?;
        if window(&elem) {
            return Err(Diagnostic::new(
                "optional には所有できる要素を使ってください",
            ));
        }
        let result = Type::new("optional", vec![elem]);
        let cpp = result.cpp().ok_or_else(|| unsupported("optional type"))?;
        let Some(value) = input else {
            return Ok(Value::new(format!("{cpp}{{}}"), result));
        };
        if direct && value.ty == result {
            return Ok(value);
        }
        let cast = value
            .convert(&result.args[0], Context::Implicit)
            .map_err(|e| e.at(node.args[0].site))?;
        Ok(Value::new(
            format!("{cpp}(std::in_place, {})", cast.code),
            result,
        ))
    }

    // The second reset overload is the fixed-width bitset.
    pub(super) fn bitset_reset(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() > 2 || !matches!(&node.kind, E::Call {types,..} if types.is_empty()) {
            return Err(Diagnostic::new("bitset の reset の引数を確認してください"));
        }
        receiver.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let args = node.args[1..]
            .iter()
            .map(|arg| {
                self.expr(scope, arg, None, &guarded)?
                    .convert(&Type::named("i64"), Context::Implicit)
            })
            .collect::<Result<Vec<_>>>()?;
        let owner = scope.fresh("bitset");
        let tail = crate::value::ordered(scope, &args, Type::named("void"), |ns| {
            format!("{owner}.reset({})", ns.join(", "))
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {}; }}())",
                receiver.code, tail.code
            ),
            Type::named("void"),
        ))
    }

    pub(super) fn optional_mutation(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args[1..];
        if (name == "reset" && !args.is_empty())
            || !matches!(&node.kind, E::Call { types, .. } if types.is_empty())
        {
            return Err(Diagnostic::new(format!(
                "optional の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        if name == "reset" {
            return Ok(Value::new(
                format!("({}).reset()", receiver.code),
                Type::named("void"),
            ));
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let element = &receiver.ty.args[0];
        let mut cpp = element
            .cpp()
            .ok_or_else(|| unsupported("optional element"))?;
        let value = self.optional_replacement(scope, args, element, &guarded)?;
        let value = super::vector::element_cast(scope, value, element)?;
        if matches!(element.name.as_str(), "i64" | "u64" | "ld") {
            cpp = format!("std::type_identity_t<{cpp}>");
        }
        // Materialize the entire replacement before emplace destroys the old
        // element. In particular the argument may read the old value.
        ordered_with_borrow(scope, &[receiver], Type::named("void"), true, |ns| {
            format!("{}.emplace({cpp}({}))", ns[0], value.code)
        })
    }

    fn optional_replacement(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported("optional element"))?;
        if args.is_empty() {
            return Ok(Value::new(
                format!("std::type_identity_t<{cpp}>{{}}"),
                element.clone(),
            ));
        }
        if let Some(name) = element.name.strip_prefix("record:") {
            return self.record_init(scope, args, name, None, protected);
        }
        if element.is_modint() {
            let [arg] = args else {
                return Err(Diagnostic::new(
                    "modint の直接初期化には値を1つ指定してください",
                ));
            };
            let value = self.expr(scope, arg, None, protected)?;
            if value.ty == *element {
                return Ok(value);
            }
            if !value.ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{} の引数は整数にしてください",
                    element.name
                ))
                .at(arg.site));
            }
            return Ok(Value::new(
                format!("{cpp}({})", value.code),
                element.clone(),
            ));
        }
        match element.name.as_str() {
            "Point" => self.point(scope, args, element.clone(), protected),
            "vec" => self.vector(scope, args, &[], Some(element), protected),
            "pair" if args.len() != 1 => self.pair(scope, args, &[], Some(element), protected),
            "tuple" if args.len() != 1 => {
                if args.len() != element.args.len() {
                    return Err(Diagnostic::new("タプルの要素数が代入先と一致しません"));
                }
                let values = args
                    .iter()
                    .zip(&element.args)
                    .map(|(arg, ty)| self.expr(scope, arg, Some(ty), protected))
                    .collect::<Result<Vec<_>>>()?;
                Value::tuple(scope, values, Some(element))
            }
            "pair" | "tuple" => {
                let arg = &args[0];
                let value = self.expr(scope, arg, Some(element), protected)?;
                value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                value
                    .convert(element, Context::Implicit)
                    .map_err(|e| e.at(arg.site))
            }
            "matrix" => {
                if args.len() > 3 {
                    return Err(Diagnostic::new(
                        "matrix<T>([配列 または 行数, 列数[, 初期値]]) と書いてください",
                    ));
                }
                scope.effects.uses_matrix_value = true;
                let item = element.args.first().cloned();
                if let [arg] = args
                    && !super::matrix::matrix_receiver(scope, arg)
                {
                    return self.matrix_rows(scope, Some(arg), item, false, protected);
                }
                self.matrix_init(scope, args, item, protected)
            }
            "optional" => {
                let [arg] = args else {
                    return Err(Diagnostic::new(
                        "optional<T>() または optional(値) と書いてください",
                    ));
                };
                let inner = &element.args[0];
                let value =
                    self.expr_with_copy(scope, arg, Some(inner), Some(element), protected)?;
                if value.ty == *element {
                    return Ok(value);
                }
                let cast = value
                    .convert(inner, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
                Ok(Value::new(
                    format!("{cpp}(std::in_place, {})", cast.code),
                    element.clone(),
                ))
            }
            _ => {
                let [arg] = args else {
                    return Err(Diagnostic::new(
                        "この型の直接初期化には値を1つ指定してください",
                    ));
                };
                self.expr(scope, arg, Some(element), protected)
            }
        }
    }

    pub(super) fn optional_callback(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() != 2 || !matches!(&node.kind, E::Call { types, .. } if types.is_empty())
        {
            return Err(Diagnostic::new(format!(
                "optional の {name} には関数を1つ指定してください"
            )));
        }
        let arg = &node.args[1];
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let operation = self.expr(scope, arg, None, &guarded)?;
        if operation.ty.name != "function" {
            return Err(Diagnostic::new(format!(
                "optional の {name} の引数には関数を指定してください"
            ))
            .at(arg.site));
        }
        let fallback = name == "or_else";
        let params = if fallback {
            &[][..]
        } else {
            receiver.ty.args.as_slice()
        };
        let (code, returned) = if self.is_local_arrow(scope, arg) {
            let mut closure = self.local_value(scope, arg, &operation)?;
            if fallback {
                closure = closure.with_result(&receiver.ty);
            }
            self.apply_callback(scope, &closure, params, &guarded, None)?
        } else {
            self.named_callback(scope, arg, params)?
        };
        let result = if name == "transform" {
            returned.owned(false).map_err(|e| e.at(arg.site))?;
            if window(&returned) {
                return Err(Diagnostic::new(
                    "optional.transform の戻り値には所有できる値を指定してください",
                )
                .at(arg.site));
            }
            Type::new("optional", vec![returned])
        } else {
            if returned.name != "optional" || (fallback && returned != receiver.ty) {
                let expected = if fallback {
                    receiver.ty.to_string()
                } else {
                    "optional<T>".into()
                };
                return Err(Diagnostic::new(format!(
                    "optional の {name} の関数は {expected} を返してください"
                ))
                .at(arg.site));
            }
            returned
        };
        let cpp = result
            .cpp()
            .ok_or_else(|| unsupported("optional callback result"))?;
        // Borrow the receiver once and evaluate only the selected arm.
        ordered_with_borrow(scope, &[receiver], result, true, |ns| {
            let owner = &ns[0];
            if fallback {
                return format!("{owner}.has_value() ? {cpp}({owner}) : ({code})()");
            }
            let call = format!("({code})(*{owner})");
            let present = if name == "transform" {
                format!("{cpp}(std::in_place, {call})")
            } else {
                call
            };
            format!("{owner}.has_value() ? {present} : {cpp}{{}}")
        })
    }

    pub(super) fn optional_member(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some(base) = node.args.first() else {
            return Err(unsupported("optional receiver"));
        };
        let receiver = self.expr(scope, base, None, protected)?;
        if name == "value" && receiver.ty.name == "coordinate_compressor" {
            return self.compressor_member(scope, node, receiver, protected);
        }
        if receiver.ty.name != "optional" {
            return Err(unsupported(name));
        }
        if !matches!(&node.kind,E::Call{types,..} if types.is_empty())
            || node.args.len() != if name == "value_or" { 2 } else { 1 }
        {
            return Err(Diagnostic::new(format!(
                "optional の {name} の引数を確認してください"
            )));
        }
        let elem = receiver.ty.args[0].clone();
        match name {
            "has_value" => Ok(Value::new(
                format!("({}).has_value()", receiver.code),
                Type::named("bool"),
            )),
            "value" => ordered_with_borrow(scope, &[receiver], elem, true, |args| {
                let value = &args[0];
                format!(
                    "([&]() {{ if (!{value}.has_value()) throw std::out_of_range(\"optional.value: missing value\"); return *{value}; }}())"
                )
            }),
            "value_or" => {
                let mut guard = protected.clone();
                guard.extend(receiver.origins.iter().cloned());
                let arg = &node.args[1];
                let fallback = self
                    .expr(scope, arg, Some(&elem), &guard)?
                    .convert(&elem, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
                ordered_with_borrow(scope, &[receiver, fallback], elem, true, |args| {
                    format!("{}.value_or({})", args[0], args[1])
                })
            }
            _ => Err(unsupported(name)),
        }
    }
}
