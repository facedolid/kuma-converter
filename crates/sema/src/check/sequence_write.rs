//! Checked element reads return a copy. Only a direct assignment exposes
//! an element reference (or the vec<bool> proxy).
use super::{Checker, Result, vector::element_cast};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.name))
}
fn cast(value: Value) -> Result<Value> {
    Ok(Value::new(
        format!("static_cast<{}>({})", cpp(&value.ty)?, value.code),
        value.ty,
    ))
}
pub(super) fn handles(name: &str, method: bool) -> bool {
    matches!(
        name,
        "fill" | "generate" | "iota" | "fill_range" | "swap_ranges"
    ) || method && name == "at_wrap"
}
impl Checker<'_> {
    pub(super) fn sequence_at(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        assign: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let kind = receiver.ty.name.as_str();
        if node.args.len() != 2 || !matches!(&node.kind,E::Call{types,..} if types.is_empty()) {
            return Err(Diagnostic::new(format!("{kind}.at(i) と書いてください")));
        }
        if assign {
            receiver.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let index = self.expr(scope, &node.args[1], None, &guarded)?;
        if !index.ty.is_integer() {
            return Err(Diagnostic::new("at の添字は整数にしてください"));
        }
        let ty = receiver.ty.loop_element()?;
        let owner = scope.fresh(kind);
        let pos = scope.fresh("position");
        let (result, qualifier) = if assign {
            ("decltype(auto)".into(), "auto&")
        } else {
            (cpp(&ty)?, "const auto&")
        };
        let body = format!(
            r#"([&]() -> {result} {{ {qualifier} {owner} = {}; const auto {pos} = {}; return {owner}.at(kuma_rt::checked_vector_index({pos}, {owner}.size(), false, "{kind}.at: index out of range")); }}())"#,
            receiver.code, index.code
        );
        let mut value = Value::new(body, ty);
        if assign {
            value.lvalue = true;
            value.origins = receiver.origins;
        }
        Ok(value)
    }
}

fn mutable_item(value: &Value) -> Result<Type> {
    if !matches!(
        value.ty.name.as_str(),
        "vec" | "array" | "deque" | "list" | "string" | "matrix"
    ) {
        return Err(Diagnostic::new(
            "swap_ranges には変更可能な列を指定してください",
        ));
    }
    value.ty.loop_element()
}

impl Checker<'_> {
    pub(super) fn write_sequence(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let count = if name == "fill_range" { 4 } else { 2 };
        if args.len() != count || !matches!(&node.kind,E::Call{types,..} if types.is_empty()) {
            return Err(match name {
                "swap_ranges" => Diagnostic::new("swap_ranges(a, b) と書いてください"),
                "at_wrap" => Diagnostic::new("a.at_wrap(i) の形で使用してください"),
                "fill_range" => Diagnostic::new("fill_range(a, l, r, value) と書いてください"),
                _ => Diagnostic::new(format!("{name} の列と値または生成関数を確認してください")),
            });
        }
        let source = self.expr(scope, &args[0], None, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        if name == "swap_ranges" {
            let right = self.expr(scope, &args[1], None, &guarded)?;
            let check = |value: &Value, arg: &Expr<'_>| -> Result<Type> {
                let item = mutable_item(value).map_err(|e| e.at(arg.site))?;
                value
                    .writable_in(scope, protected)
                    .map_err(|e| e.at(arg.site))?;
                Ok(item)
            };
            if check(&source, &args[0])? != check(&right, &args[1])? {
                return Err(Diagnostic::new("swap_ranges の要素型を揃えてください"));
            }
            return ordered_with_borrow(scope, &[source, right], Type::named("i64"), true, |ns| {
                format!("::kuma_rt::sequence_swap_ranges({}, {})", ns[0], ns[1])
            });
        }
        if matches!(name, "at_wrap" | "fill_range") {
            if !matches!(
                source.ty.name.as_str(),
                "vec" | "array" | "string" | "deque"
            ) {
                return Err(if name == "at_wrap" {
                    Diagnostic::new("at_wrap は配列・固定長配列・文字列・deque に使ってください")
                } else {
                    Diagnostic::new(
                        "fill_range には配列・固定長配列・deque・文字列を渡してください",
                    )
                    .at(args[0].site)
                });
            }
            let element = source.ty.loop_element()?;
            if name == "at_wrap" {
                let index = self.expr(scope, &args[1], None, &guarded)?;
                if !index.ty.is_integer() {
                    return Err(Diagnostic::new("at_wrap の添字は整数にしてください"));
                }
                let ty = cpp(&element)?;
                return ordered_with_borrow(scope, &[source, index], element, true, |ns| {
                    format!(
                        "static_cast<{ty}>(::kuma_rt::checked_index({}, {}))",
                        ns[0], ns[1]
                    )
                });
            }
            source.writable_in(scope, protected)?;
            let left = self.expr(scope, &args[1], None, &guarded)?;
            let right = self.expr(scope, &args[2], None, &guarded)?;
            let item = self.expr(scope, &args[3], Some(&element), &guarded)?;
            let item = element_cast(scope, item, &element).map_err(|e| e.at(args[3].site))?;
            if !left.ty.is_integer() || !right.ty.is_integer() {
                return Err(Diagnostic::new("fill_range の端点は整数にしてください"));
            }
            let values = [source, cast(left)?, cast(right)?, cast(item)?];
            return ordered_with_borrow(scope, &values, Type::named("void"), true, |ns| {
                let pos = |i: usize| {
                    if matches!(values[i].ty.name.as_str(), "i64" | "i32") {
                        ns[i].clone()
                    } else {
                        format!(
                            r#"::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), true, "fill_range: invalid interval")"#,
                            ns[i]
                        )
                    }
                };
                format!(
                    "::ac_detail::checked_fill_range({}, {}, {}, {})",
                    ns[0],
                    pos(1),
                    pos(2),
                    ns[3]
                )
            });
        }
        let element = mutable_item(&source).map_err(|_| {
            Diagnostic::new(format!("{name} は変更可能な列に使ってください")).at(args[0].site)
        })?;
        source
            .writable_in(scope, protected)
            .map_err(|e| e.at(args[0].site))?;
        let arg = &args[1];
        let value = match name {
            "fill" => {
                let item = self.expr(scope, arg, Some(&element), &guarded)?;
                cast(element_cast(scope, item, &element).map_err(|e| e.at(arg.site))?)?
            }
            "iota" => {
                if !element.is_integer() && !element.is_modint() {
                    return Err(Diagnostic::new(
                        "iota には整数または modint の列を指定してください",
                    )
                    .at(args[0].site));
                }
                let mut v = self.expr(
                    scope,
                    arg,
                    element.is_modint().then_some(&element),
                    &guarded,
                )?;
                if element.is_modint() {
                    v = v
                        .convert(&element, Context::Implicit)
                        .map_err(|e| e.at(arg.site))?;
                } else if !v.ty.is_integer() {
                    return Err(
                        Diagnostic::new("iota の開始値には整数を指定してください").at(arg.site)
                    );
                }
                cast(v)?
            }
            _ => {
                let (code, ty) = self.order_callback(
                    scope,
                    arg,
                    &[],
                    &guarded,
                    false,
                    Diagnostic::new("generate には引数を取らない関数を指定してください")
                        .at(arg.site),
                )?;
                let item = Value::new("std::invoke(produce)", ty)
                    .convert(&element, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
                Value::new(
                    format!("[produce = {code}]() {{ return {}; }}", item.code),
                    Type::named("function"),
                )
            }
        };
        ordered_with_borrow(scope, &[source, value], Type::named("void"), true, |ns| {
            format!("::kuma_rt::sequence_{name}({}, {})", ns[0], ns[1])
        })
    }
}
