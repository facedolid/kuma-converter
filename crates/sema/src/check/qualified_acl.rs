//! Direct calls into the pinned ACL. Neither unqualified dispatch nor
//! union_find/convolution from the Kuma API goes through this module.
use super::{Checker, Result, extra_acl};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots},
};
use std::collections::BTreeSet;

fn invalid(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message)
        .with_code("KUMA_V2_CPP")
        .with_hint("別のACL呼び出しには固定ヘッダと cpp { ... } を使えます。")
}

pub(super) fn handles(scope: &Scope, n: &Expr<'_>, hint: Option<&Type>) -> bool {
    match &n.kind {
        E::Acl { .. } => true,
        E::DirectInit { .. } | E::DefaultInit => hint.is_some_and(|ty| {
            ty.name == "atcoder::dsu" || ty.is_acl_dynamic() || ty.modulus().is_some()
        }),
        E::Call { method: true, .. } | E::KeywordCall { method: true, .. } => {
            n.args.first().and_then(|arg| extra_acl::family(scope, arg)) == Some("atcoder::dsu")
        }
        _ => false,
    }
}

fn signed_or_unsigned(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64" | "u32" | "u64")
}

fn vector(element: Type) -> Type {
    Type::new("vec", vec![element])
}

fn constructor_type(name: &str, types: &[&str]) -> Result<Type> {
    match (name, types) {
        ("dsu" | "modint" | "modint998244353" | "modint1000000007", []) => {
            parse_type(&format!("atcoder::{name}"))
        }
        ("dynamic_modint", [id]) if id.parse::<i32>().is_ok() => {
            parse_type(&format!("atcoder::dynamic_modint<{id}>"))
        }
        ("static_modint", [m]) if m.bytes().all(|b| b.is_ascii_digit()) => {
            parse_type(&format!("atcoder::static_modint<{m}>"))
        }
        _ => Err(invalid(format!(
            "atcoder::{name} の型引数を確認してください"
        ))),
    }
}

impl Checker<'_> {
    pub(super) fn qualified_acl(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let ty = match &n.kind {
            E::Acl {
                name: "convolution" | "convolution_ll",
                ..
            } => return self.acl_product(scope, n, protected),
            E::Acl { name, types } if name.contains("::") => {
                let (owner, method) = name.split_once("::").unwrap();
                let ty = constructor_type(owner, types)?;
                let cpp = ty
                    .cpp()
                    .ok_or_else(|| invalid("ACLのmodint型を指定してください"))?;
                if method == "mod" && ty.is_modint() && n.args.is_empty() {
                    return Ok(Value::new(format!("{cpp}::mod()"), Type::named("i32")));
                }
                let [arg] = n.args.as_slice() else {
                    return Err(invalid("mod() または set_mod(m) と書いてください"));
                };
                if method != "set_mod" || !ty.is_acl_dynamic() {
                    return Err(invalid("法を変更できるのはACLの動的modintだけです"));
                }
                let m = self.acl_index(scope, arg, protected)?;
                return snapshots(scope, &[m], Type::named("void"), |args| {
                    let m = &args[0];
                    format!(
                        r#"if (static_cast<unsigned long long>({m}) - 1 >= 2147483647ULL) throw ::std::out_of_range("{ty}::set_mod"); {cpp}::set_mod(static_cast<int>({m}))"#
                    )
                });
            }
            E::Acl { name, types } => constructor_type(name, types)?,
            E::DirectInit { .. } | E::DefaultInit => hint
                .cloned()
                .ok_or_else(|| invalid("ACLの型を指定してください"))?,
            E::Call {
                name,
                method: true,
                types,
            } if types.is_empty() => return self.acl_dsu_method(scope, n, name, protected),
            _ => return Err(invalid("ACLのメソッドには位置引数を使ってください")),
        };
        scope.effects.annotation(&ty);
        let cpp = ty.cpp().ok_or_else(|| invalid("未対応のACL型です"))?;
        let arg = match n.args.as_slice() {
            [] => return Ok(Value::new(format!("{cpp}{{}}"), ty)),
            [arg] => arg,
            _ => return Err(invalid(format!("{ty} の初期値は1つ指定してください"))),
        };
        let v = self.expr(scope, arg, None, protected)?;
        if ty.name == "atcoder::dsu" && v.ty != ty {
            let count = Self::checked_acl_index(v, arg)?;
            return snapshots(scope, &[count], ty, |args| {
                let n = &args[0];
                format!(
                    r#"([&]() {{ if (static_cast<unsigned long long>({n}) > 2147483647ULL) throw ::std::out_of_range("atcoder::dsu size"); int count = static_cast<int>({n}); return {cpp}{{::atcoder::dsu(count), count}}; }}())"#
                )
            });
        }
        if !v.ty.is_integer() && v.ty != ty {
            return Err(invalid(format!("{ty} の初期値は整数か同じ型にしてください")).at(arg.site));
        }
        Ok(Value::new(format!("{cpp}({})", v.code), ty))
    }

    fn acl_index(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let value = self.expr(scope, arg, None, protected)?;
        Self::checked_acl_index(value, arg)
    }

    fn checked_acl_index(value: Value, arg: &Expr<'_>) -> Result<Value> {
        if !signed_or_unsigned(&value.ty)
            || value
                .integer
                .is_some_and(|n| !(0..=i32::MAX as i128).contains(&n))
        {
            return Err(
                invalid("ACLの引数には0以上でintの範囲に収まる整数を指定してください").at(arg.site),
            );
        }
        Ok(value)
    }

    fn acl_dsu_method(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (arity, ty) = match name {
            "merge" => (2, Type::named("i32")),
            "same" => (2, Type::named("bool")),
            "leader" | "size" => (1, Type::named("i32")),
            "groups" => (0, vector(vector(Type::named("i32")))),
            _ => {
                return Err(invalid(format!(
                    "atcoder::dsu に対応するメソッドを確認してください ({name})"
                )));
            }
        };
        if n.args.len() != arity + 1 {
            return Err(invalid(format!(
                "atcoder::dsu の {name} は引数を{arity}個取ります"
            )));
        }
        let owner = self.expr(scope, &n.args[0], None, protected)?;
        if owner.ty.name != "atcoder::dsu" {
            return Err(invalid("atcoder::dsu の変数を指定してください"));
        }
        // Even same(), size() and groups() may compress paths.
        owner
            .writable_in(scope, protected)
            .map_err(|e| e.at(n.args[0].site))?;
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut indices = vec![];
        for arg in &n.args[1..] {
            indices.push(self.acl_index(scope, arg, &guarded)?);
        }
        // Bind the receiver by reference, snapshot indices left to right.
        let receiver = scope.fresh("dsu");
        let args = indices
            .iter()
            .map(|_| scope.fresh("index"))
            .collect::<Vec<_>>();
        let mut code = format!("([&]() {{ auto&& {receiver} = {}; ", owner.code);
        for (arg, value) in args.iter().zip(indices) {
            code.push_str(&format!(r#"auto {arg} = {}; if (static_cast<unsigned long long>({arg}) >= static_cast<unsigned long long>({receiver}.second)) throw ::std::out_of_range("atcoder::dsu index"); "#, value.code));
        }
        let params = args
            .iter()
            .map(|a| format!("static_cast<int>({a})"))
            .collect::<Vec<_>>()
            .join(", ");
        code.push_str(&format!("return {receiver}.first.{name}({params}); }}())"));
        Ok(Value::new(code, ty))
    }

    fn acl_product(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Acl { name, types } = &n.kind else {
            unreachable!()
        };
        let [a, b] = n.args.as_slice() else {
            return Err(invalid(format!("atcoder::{name}(a, b) と書いてください")));
        };
        let x = self.expr(scope, a, None, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(x.origins.iter().cloned());
        let y = self.expr(scope, b, None, &guarded)?;
        if x.ty != y.ty || x.ty.name != "vec" || x.ty.args.len() != 1 {
            return Err(
                invalid("ACLの畳み込みには同じ要素型のvectorを2本渡してください").at(b.site),
            );
        }
        let item = &x.ty.args[0];
        let (suffix, limit) = match (*name, types.as_slice()) {
            ("convolution_ll", []) if item.name == "i64" => (String::new(), 1_u32 << 24),
            ("convolution", [] | [_]) => {
                let (suffix, modulus) = if let Some(m) = item.modulus().filter(|_| types.is_empty())
                {
                    (String::new(), m)
                } else if signed_or_unsigned(item) {
                    if let Some(raw) = types.first() {
                        let m = raw
                            .parse::<u32>()
                            .map_err(|_| invalid("畳み込みの法を確認してください"))?;
                        (format!("<{m}>"), m)
                    } else {
                        (String::new(), 998244353)
                    }
                } else {
                    return Err(invalid(
                        "整数のvectorか、同じ固定法modintのvectorを指定してください",
                    ));
                };
                if modulus > i32::MAX as u32 || !crate::annotation::prime(modulus) {
                    return Err(invalid("ACLの畳み込みの法はintの範囲の素数にしてください"));
                }
                (suffix, 1_u32 << (modulus - 1).trailing_zeros())
            }
            _ => {
                return Err(invalid(
                    "convolution_ll にはlong longのvectorを2本渡してください",
                ));
            }
        };
        let ty = x.ty.clone();
        let cpp = ty
            .cpp()
            .ok_or_else(|| invalid("ACLの戻り値の型を確認してください"))?;
        ordered_with_borrow(scope, &[x, y], ty, true, |args| {
            let (x, y) = (&args[0], &args[1]);
            format!(
                r#"([&]() {{ if ({x}.empty() || {y}.empty()) return {cpp}{{}}; if ({x}.size() > {limit}U || {y}.size() > {limit}U || {x}.size() + {y}.size() - 1 > {limit}U) throw ::std::length_error("atcoder::{name} length"); auto result = ::atcoder::{name}{suffix}({x}, {y}); static_assert(::std::is_same_v<decltype(result), {cpp}>); return result; }}())"#
            )
        })
    }
}
