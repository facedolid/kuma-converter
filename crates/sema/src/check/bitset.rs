//! Explicitly typed fixed-width construction is distinct from a declaration
//! initializer. Validate the complete string or integer before narrowing.
use super::{Checker, Result, vector::element_cast};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    // The const char* overload takes an explicit extent. Passing a
    // std::string selects position, optional count, and optional 0/1 chars.
    pub(super) fn standard_bitset_text(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let literal = matches!(node.args[0].kind, E::Literal { ty: "string", .. });
        let alphabet = if literal { 2 } else { 3 };
        if node.args.len() > alphabet + 2 {
            return Err(Diagnostic::new(
                "std::bitset の文字列に続く引数が多すぎます",
            ));
        }
        let mut args = Vec::new();
        for (i, arg) in node.args.iter().enumerate() {
            let v = self.expr(scope, arg, None, protected)?;
            let valid = if i == 0 {
                v.ty.name == "string"
            } else if i < alphabet {
                v.ty.is_integer()
            } else {
                v.ty.name == "char"
            };
            if !valid {
                return Err(Diagnostic::new("std::bitset には文字列、位置や長さを表す整数、必要なら0と1を表す文字を指定してください").at(arg.site));
            }
            args.push(v);
        }
        let cpp = ty.cpp().ok_or_else(|| unsupported("bitset width"))?;
        scope.effects.add("STOCK_VECTOR_INDEX");
        snapshots(scope, &args, ty.clone(), |names| {
            let text = &names[0];
            let mut call = names.to_vec();
            let check = |n: &str, limit: &str| {
                format!(
                    "::kuma_rt::checked_vector_index({n}, {limit}, true, \"std::bitset: invalid string position or count\")"
                )
            };
            if literal {
                call[0] = format!("{text}.data()");
                call[1] = check(&names[1], &format!("{text}.size() + 1"));
            } else {
                call[1] = check(&names[1], &format!("{text}.size()"));
                if names.len() > 2 {
                    call[2] = check(&names[2], "::std::numeric_limits<::std::size_t>::max()");
                }
            }
            format!("{cpp}({})", call.join(", "))
        })
    }

    pub(super) fn bitset_constructor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        widths: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if widths.len() != 1 || node.args.len() > 1 || matches!(node.kind, E::TypedOptions { .. }) {
            return Err(Diagnostic::new(
                "bitset<N>() または bitset<N>(初期値) と書いてください",
            ));
        }
        let ty = parse_type(&format!("bitset<{}>", widths[0]))?;
        let width = &ty.args[0].name;
        let cpp = ty.cpp().ok_or_else(|| unsupported("bitset width"))?;
        let Some(arg) = node.args.first() else {
            return Ok(Value::new(format!("{cpp}()"), ty));
        };
        let value = self.expr(scope, arg, None, protected)?;
        let code = if value.ty == ty && matches!(node.kind, E::StandardInit { .. }) {
            format!("{cpp}({})", value.code)
        } else if value.ty.name == "string" {
            format!(
                "([](const std::string& s) {{ if (s.size() > {width}ULL || s.find_first_not_of(\"01\") != std::string::npos) \
                 throw std::invalid_argument(\"bitset: invalid binary string or width\"); return {cpp}(s); }}({}))",
                value.code
            )
        } else if value.ty.is_integer() {
            let checked =
                element_cast(scope, value, &Type::named("u128")).map_err(|e| e.at(arg.site))?;
            format!(
                "([](::u128 x) {{ {cpp} bits; for (unsigned i = 0; x; ++i, x >>= 1) {{ \
                 if (i >= {width}ULL) throw std::out_of_range(\"bitset: value exceeds width\"); \
                 if (x & 1) bits.set(i); }} return bits; }}({}))",
                checked.code
            )
        } else {
            return Err(
                Diagnostic::new("bitset<N> の初期値は01文字列か非負整数にしてください")
                    .at(arg.site),
            );
        };
        Ok(Value::new(code, ty))
    }
}

pub(super) fn method<'a>(node: &Expr<'a>) -> Option<(&'a str, u64)> {
    let (E::Call {
        name, method: true, ..
    }
    | E::KeywordCall {
        name, method: true, ..
    }) = node.kind
    else {
        return None;
    };
    // Only the earlier receiver candidates are visited. In particular the
    // dynamic bitset and general sequence overloads come later.
    let probes = match name {
        "size" => 14,
        "count" => 3,
        "all" | "set" | "reset" => 1,
        "test" | "any" | "none" | "flip" => 0,
        _ => return None,
    };
    Some((name, probes))
}

impl Checker<'_> {
    // A keyword or an invalid arity can be rejected by a generic overload
    // before it checks its receiver. Consult existing type information only.
    pub(super) fn bitset_source(&self, scope: &Scope, source: &Expr<'_>) -> bool {
        match (&source.kind, source.args.as_slice()) {
            (E::Member(field), [parent]) => super::extra_acl::family(scope, parent)
                .and_then(|name| name.strip_prefix("record:"))
                .and_then(|record| self.records.get(record).ok())
                .is_some_and(|record| {
                    record
                        .fields
                        .iter()
                        .any(|f| f.name == *field && f.ty.name == "bitset")
                }),
            (
                E::Call {
                    name: "input",
                    method: false,
                    types,
                },
                [],
            ) => matches!(types.as_slice(), [ty] if ty.starts_with("bitset<")),
            (
                E::Call {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if self.functions.contains_key(name) => {
                let sig = &self.functions[name].signature;
                scope.find(name).is_some_and(|symbol| {
                    symbol.ty.name == "function" && self.closures.get(&symbol.code).is_none()
                }) && sig.result.as_ref().is_some_and(|ty| ty.name == "bitset")
            }
            _ => super::extra_acl::family(scope, source) == Some("bitset"),
        }
    }

    pub(super) fn fixed_bitset_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if receiver.ty.name != "bitset" {
            return Err(unsupported(name));
        }
        let args = &node.args[1..];
        if !matches!(&node.kind, E::Call { types, .. } if types.is_empty())
            || !matches!(
                (name, args.len()),
                ("size" | "count" | "any" | "all" | "none", 0)
                    | ("test", 1)
                    | ("set", 0..=2)
                    | ("reset" | "flip", 0..=1)
            )
        {
            return Err(Diagnostic::new(format!(
                "bitset の {name} の引数を確認してください"
            )));
        }
        let mutation = matches!(name, "set" | "reset" | "flip");
        if mutation {
            receiver.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = Vec::with_capacity(args.len());
        for (index, arg) in args.iter().enumerate() {
            let target = Type::named(if index == 1 { "bool" } else { "i64" });
            values.push(
                self.expr(scope, arg, None, &guarded)?
                    .convert(&target, crate::infer::Context::Implicit)?,
            );
        }
        let owner = scope.fresh("bitset");
        let integer = matches!(name, "size" | "count");
        let ty = Type::named(if mutation {
            "void"
        } else if integer {
            "i64"
        } else {
            "bool"
        });
        let tail = crate::value::ordered(scope, &values, ty.clone(), |ns| {
            let call = format!("{owner}.{name}({})", ns.join(", "));
            if integer {
                format!("static_cast<long long>({call})")
            } else {
                call
            }
        })?;
        let ret = if mutation { "" } else { "return " };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {ret}{}; }}())",
                receiver.code, tail.code
            ),
            ty,
        ))
    }
}
