//! Orbit and doubling constructors own their transition sequences. Query
//! arguments are snapshots, even though the precomputed table is borrowed.
use super::{
    Checker, HeaderFeature, Result,
    dispatch_graph::{guarded, receiver_kind},
    graph::{cpp, integer_sources, vector},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const ORBIT: &str = "functional_graph_orbit";
const DOUBLING: &str = "functional_graph_doubling";

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if !method {
        return matches!(name, ORBIT | DOUBLING);
    }
    let expected = match name {
        "at" => ORBIT,
        "jump" | "size" | "bits" => DOUBLING,
        _ => return false,
    };
    let Some(source) = node.args.first() else {
        return false;
    };
    // These constructors resolve before local bindings of the same name.
    matches!(source.kind,E::Call{name,method:false,..}|E::KeywordCall{name,method:false,..} if name==expected)
        || receiver_kind(scope, source) == Some(expected)
}

impl Checker<'_> {
    pub(super) fn graph_functional(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, plain) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.is_empty()),
            E::KeywordCall { name, method, .. } => (*name, *method, false),
            _ => return Err(unsupported("functional graph")),
        };
        let args = node.args.as_slice();
        if !method {
            let result = Type::named(name);
            if name == DOUBLING && args.is_empty() && plain {
                scope
                    .effects
                    .header_features
                    .insert(HeaderFeature::FunctionalGraph);
                return Ok(Value::new(format!("{}{{}}", cpp(&result)?), result));
            }
            if !plain || !(args.len() == 2 || name == DOUBLING && args.len() == 1) {
                return Err(Diagnostic::new(format!(
                    "{name} の遷移列と整数引数を確認してください"
                )));
            }
            let default = empty_array(&args[0]).then(|| vector(Type::named("i64")));
            let transitions = self.expr(scope, &args[0], default.as_ref(), protected)?;
            if !integer_sources(&transitions.ty)
                || matches!(transitions.ty.name.as_str(), "zip_view" | "product_view")
            {
                return Err(
                    Diagnostic::new(format!("{name} の遷移先は整数の列にしてください"))
                        .at(args[0].site),
                );
            }
            let kind = transitions.ty.name.clone();
            let guard = guarded(protected, &transitions);
            let mut values = vec![transitions];
            if let Some(arg) = args.get(1) {
                let value = self.expr(scope, arg, None, &guard)?;
                if !value.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} の始点または段数は整数にしてください"
                    )));
                }
                values.push(value);
            }
            let target = if name == ORBIT {
                "::ac_graph_detail::checked_functional_orbit".to_owned()
            } else {
                cpp(&result)?
            };
            scope
                .effects
                .header_features
                .insert(HeaderFeature::FunctionalGraph);
            return ordered_with_borrow(scope, &values, result, true, |ns| {
                let mut params = ns.to_vec();
                let source = &ns[0];
                match kind.as_str() {
                    "SortedList" => params[0] = format!("{source}.snapshot()"),
                    "range" => {
                        params[0] = format!(
                            "::ac_graph_detail::checked_functional_next({source}, ::kuma_rt::sequence_length({source}))"
                        )
                    }
                    _ => {}
                }
                format!("{target}({})", params.join(", "))
            });
        }
        // Match earlier receiver inspections for container overloads.
        // Only the final receiver is evaluated in the generated program.
        let (arity, probes) = match name {
            "size" => (0, 6),
            "bits" => (0, 0),
            "at" => (1, 2),
            "jump" => (2, 0),
            _ => return Err(unsupported(name)),
        };
        let receiver = self.receiver_with_probes(scope, node, &args[0], protected, probes)?;
        if !plain || args.len() != arity + 1 {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                receiver.ty
            )));
        }
        let guard = guarded(protected, &receiver);
        let mut values = Vec::with_capacity(arity);
        for arg in &args[1..] {
            values.push(self.expr(scope, arg, None, &guard)?);
        }
        if values.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の頂点と移動回数は整数にしてください"
            )));
        }
        let suffix = match values.last().map(|v| v.ty.name.as_str()) {
            Some("i128" | "u128") => "_wide",
            Some("u32" | "u64") => "_unsigned",
            _ => "",
        };
        let mut operands = vec![receiver];
        for arg in values {
            operands.push(snapshot(arg)?);
        }
        ordered_with_borrow(scope, &operands, Type::named("i32"), true, |ns| {
            if name == "at" {
                format!(
                    "::ac_graph_detail::checked_functional_orbit_at{suffix}({})",
                    ns.join(", ")
                )
            } else {
                format!("{}.{name}{suffix}({})", ns[0], ns[1..].join(", "))
            }
        })
    }
}
