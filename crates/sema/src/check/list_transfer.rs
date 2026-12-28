//! Node transfers borrow both lists and keep positions as independent values.
//! Self-splice and self-merge are valid, including aliases through an index.
use super::{
    Checker, Result,
    dictionary::{accepts_key, check_key_work, key_check, ordered_keys, supports_key},
    graph::cpp,
    utility::{declared_type, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call {
        name, method: true, ..
    }
    | E::KeywordCall {
        name, method: true, ..
    }
    | E::TypedOptions {
        name, method: true, ..
    }) = n.kind
    else {
        return false;
    };
    if !matches!(name, "merge" | "splice") {
        return false;
    }
    // merge is also a free algorithm and an ACL / associative method.
    n.args.first().is_some_and(|recv| {
        declared_type(scope, recv).is_some_and(|ty| ty.name == "list")
            || matches!(recv.kind, E::Call { name: "list", method: false, .. }
                if scope.find("list").is_none())
    })
}

fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

impl Checker<'_> {
    pub(super) fn list_transfer(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, ordinary) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => (*name, false),
            _ => return Err(unsupported("list transfer")),
        };
        let args = &node.args;
        let receiver = self.expr(scope, &args[0], None, protected)?;
        if receiver.ty.name != "list" {
            return Err(unsupported(name));
        }
        let merge = name == "merge";
        let arity = if merge { 2..=3 } else { 3..=5 };
        if !ordinary || !arity.contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "list の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let mut guard = protected.clone();
        guard.extend(receiver.origins.iter().cloned());
        let mut values = vec![receiver];
        if !merge {
            let position = self.expr(scope, &args[1], None, &guard)?;
            if !position.ty.is_integer() {
                return Err(Diagnostic::new("splice の移動先は整数にしてください").at(args[1].site));
            }
            values.push(snapshot(position)?);
        }

        let from = &args[if merge { 1 } else { 2 }];
        let source = self.expr(scope, from, None, &guard)?;
        if source.ty != values[0].ty {
            return Err(
                Diagnostic::new(format!("{name} の両方の list の要素型を揃えてください"))
                    .at(from.site),
            );
        }
        // Protect the receiver during source evaluation. Check the resulting
        // lvalue against the caller's borrows, so both can share an owner.
        source
            .writable_in(scope, protected)
            .map_err(|e| e.at(from.site))?;
        guard.extend(source.origins.iter().cloned());
        values.push(source);
        if !merge {
            for arg in &args[3..] {
                let bound = self.expr(scope, arg, None, &guard)?;
                if !bound.ty.is_integer() {
                    return Err(
                        Diagnostic::new("splice の移動元位置は整数にしてください").at(arg.site)
                    );
                }
                let opt = Type::new("optional", vec![bound.ty]);
                values.push(Value::new(format!("{}{{{}}}", cpp(&opt)?, bound.code), opt));
            }
            return ordered_keys(scope, &values, Type::named("void"), true, |_, ns| {
                format!("::kuma_rt::checked_list_splice({})", ns.join(", "))
            });
        }

        let item = values[0].ty.args[0].clone();
        if let Some(arg) = args.get(2) {
            let params = [item.clone(), item.clone()];
            let (code, returned) = if self.is_local_arrow(scope, arg) {
                self.arrow_callback(scope, arg, &params, &guard, true)?
            } else {
                if self.expr(scope, arg, None, &guard)?.ty.name != "function" {
                    return Err(
                        Diagnostic::new("merge には2引数の比較関数を指定してください").at(arg.site),
                    );
                }
                self.named_callback(scope, arg, &params)?
            };
            if returned.name != "bool" {
                return Err(
                    Diagnostic::new("merge の比較関数は bool を返してください").at(arg.site)
                );
            }
            values.push(Value::new(code, Type::named("function")));
        } else {
            check_key_work(&self.records, &item)?;
            if !supports_key(Some(&self.records), &item) {
                return Err(Diagnostic::new(
                    "merge には要素の比較関数を指定してください",
                ));
            }
        }

        ordered_keys(scope, &values, Type::named("void"), true, |scope, ns| {
            let mut arguments = ns.join(", ");
            if ns.len() == 2 && !accepts_key(Some(&self.records), &item, false, false) {
                let check = key_check(&self.records, scope, &item, "item");
                if !check.is_empty() {
                    arguments += &format!(", std::less<>{{}}, [](const auto& item) {{ {check} }}");
                }
            }
            let call = format!("::kuma_rt::list_merge({arguments})");
            if !dynamic(&item) {
                return call;
            }
            // A self-merge is a no-op even when the dynamic modulus changed.
            let (dst, src) = (&ns[0], &ns[1]);
            format!(
                "([&]() {{ if (&{dst} != &{src}) ([&]() {{ ::kuma_rt::validate_current_modints({dst}); ::kuma_rt::validate_current_modints({src}); return {call}; }}()); }}())"
            )
        })
    }
}
