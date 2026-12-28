//! Difference-array constructors and updates. The bound storage and range
//! header are selected by Type::cpp and Effects::annotation respectively.
use super::{
    Checker, Result,
    utility::{declared_type, snapshot},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn family(name: &str) -> bool {
    matches!(name, "imos" | "imos2d")
}

pub(super) fn handles(checker: &Checker<'_>, scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. }
        | E::KeywordCall { name, method, .. }
        | E::TypedOptions { name, method, .. } => (name, method),
        _ => return false,
    };
    if !method {
        return family(name);
    }
    matches!(name, "add" | "build" | "size")
        && node.args.first().is_some_and(|source| match source.kind {
            E::Call {
                name,
                method: false,
                ..
            }
            | E::KeywordCall {
                name,
                method: false,
                ..
            }
            | E::TypedOptions {
                name,
                method: false,
                ..
            } => {
                if family(name) {
                    return true;
                }
                // A function's declared return type can be inspected without
                // executing the receiver or allocating another temporary.
                scope
                    .find(name)
                    .filter(|symbol| symbol.ty.name == "function")
                    .and_then(|symbol| checker.closures.named.get(&symbol.code))
                    .and_then(|target| checker.functions.get(target))
                    .and_then(|f| f.signature.result.as_ref())
                    .is_some_and(|ty| family(&ty.name))
            }
            _ => declared_type(scope, source).is_some_and(|ty| family(&ty.name)),
        })
}

// Signed i32 and i64 go to the checked provider unchanged. Other integer
// widths must be checked before narrowing, for both dimensions and endpoints.
fn index(ty: &Type, var: &str, family: &str, role: &str) -> String {
    if matches!(ty.name.as_str(), "i32" | "i64") {
        return var.to_owned();
    }
    format!(
        "static_cast<int>(::kuma_rt::checked_vector_index({var}, std::numeric_limits<int>::max(), true, \"{family}: invalid {role}\"))"
    )
}

impl Checker<'_> {
    pub(super) fn dispatch_imos(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if matches!(node.kind, E::DefaultInit | E::DirectInit { .. }) {
            let ty = hint
                .filter(|ty| family(&ty.name))
                .ok_or_else(|| unsupported("imos initializer"))?;
            scope.effects.annotation(ty);
            return match (&node.kind, node.args.as_slice()) {
                (E::DefaultInit, []) => Ok(Value::new("{}", ty.clone())),
                (E::DirectInit { .. }, []) => {
                    let cpp = ty.cpp().ok_or_else(|| unsupported(&ty.name))?;
                    Ok(Value::new(
                        format!("std::type_identity_t<{cpp}>{{}}"),
                        ty.clone(),
                    ))
                }
                (E::DirectInit { .. }, [arg]) => self.expr(scope, arg, Some(ty), protected),
                _ => Err(Diagnostic::new(
                    "この型の直接初期化には値を1つ指定してください",
                )),
            };
        }
        let (name, method, types, keyword) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                (*name, *method, &[][..], true)
            }
            _ => return Err(unsupported("imos")),
        };
        if !method {
            let matrix = name == "imos2d";
            let args = &node.args;
            if keyword
                || types.len() > 1
                || (!args.is_empty() && args.len() != if matrix { 2 } else { 1 })
            {
                let signature = if matrix {
                    "imos2d<T>([h, w])"
                } else {
                    "imos<T>([n])"
                };
                return Err(Diagnostic::new(format!("{signature} と書いてください")));
            }
            let element = if let [ty] = types {
                parse_type_with_records(ty, self.records.names())?
            } else {
                hint.filter(|ty| ty.name == name)
                    .and_then(|ty| ty.args.first())
                    .cloned()
                    .unwrap_or_else(|| Type::named("i64"))
            };
            if !element.is_numeric() && !element.is_modint() {
                return Err(Diagnostic::new(format!(
                    "{name} の型には整数・f64・ld・modintを使ってください"
                )));
            }
            let dims = args
                .iter()
                .map(|arg| self.expr(scope, arg, None, protected))
                .collect::<Result<Vec<_>>>()?;
            if dims.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} のサイズは整数にしてください"
                )));
            }
            let result = Type::new(name, vec![element]);
            scope.effects.annotation(&result);
            let cpp = result.cpp().ok_or_else(|| unsupported(name))?;
            return snapshots(scope, &dims, result, |ns| {
                let sizes = dims
                    .iter()
                    .zip(ns)
                    .map(|(v, var)| index(&v.ty, var, name, "dimension"))
                    .collect::<Vec<_>>();
                format!("{cpp}({})", sizes.join(", "))
            });
        }

        let Some((source, args)) = node.args.split_first() else {
            return Err(unsupported("imos receiver"));
        };
        // Earlier overloads (notably Aho-Corasick and subset_sum_counter)
        // visit the receiver too, affecting both temporary names and traces.
        let probes = match name {
            "add" => 2,
            "build" => 1,
            "size" => 11,
            _ => return Err(unsupported(name)),
        };
        let owner = self.receiver_with_probes(scope, node, source, protected, probes)?;
        let [element] = owner.ty.args.as_slice() else {
            return Err(unsupported("imos element"));
        };
        let family = owner.ty.name.clone();
        let matrix = family == "imos2d";
        let arity = match (name, matrix) {
            ("add", true) => 5,
            ("add", false) => 3,
            _ => 0,
        };
        if keyword || !types.is_empty() || args.len() != arity {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                owner.ty
            )));
        }
        if name == "add" {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut values = args
            .iter()
            .map(|a| self.expr(scope, a, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if let Some(delta) = values.pop() {
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new("いもす法の端点は整数にしてください"));
            }
            values = values
                .into_iter()
                .map(snapshot)
                .collect::<Result<Vec<_>>>()?;
            let delta =
                element_cast(scope, delta, element).map_err(|e| e.at(args[arity - 1].site))?;
            values.push(delta);
        }
        let dynamic = element.name == "dynamic_modint";
        let result = match name {
            "add" => Type::named("void"),
            "size" if matrix => Type::new("pair", vec![Type::named("i32"); 2]),
            "size" => Type::named("i32"),
            _ => {
                let row = Type::new("vec", vec![element.clone()]);
                if matrix {
                    Type::new("vec", vec![row])
                } else {
                    row
                }
            }
        };
        values.insert(0, owner);
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let storage = if dynamic {
                format!("{}.current()", ns[0])
            } else {
                ns[0].clone()
            };
            let arguments = (1..=arity)
                .map(|i| {
                    if i == arity {
                        ns[i].clone()
                    } else {
                        index(&values[i].ty, &ns[i], &family, "endpoint")
                    }
                })
                .collect::<Vec<_>>();
            let call = format!("{storage}.{name}({})", arguments.join(", "));
            if dynamic && name == "add" {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                    ns[arity]
                )
            } else {
                call
            }
        })
    }
}
