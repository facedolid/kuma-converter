//! Heavy-light decomposition. Bind the receiver once, then snapshot query
//! arguments in source order before checking vertices and producing segments.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::ordered_keys,
    dispatch_graph::guarded,
    graph::{adjacency_item, cpp, vector},
    graph_analysis::weight_arg,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const HLD: &str = "heavy_light";

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    // The return type of a nested function call is not necessarily available
    // until that expression is checked. These method names are unique to HLD.
    name == HLD || (method && matches!(name, "position" | "vertex_at" | "subtree" | "lca" | "path"))
}

impl Checker<'_> {
    pub(super) fn graph_hld(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, plain) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => (*name, false),
            _ => return Err(unsupported(HLD)),
        };
        if name == HLD {
            if !plain || !(1..=2).contains(&node.args.len()) {
                return Err(Diagnostic::new(
                    "heavy_light(tree[, root]) と書いてください",
                ));
            }
            let tree = self.graph_input(scope, &node.args[0], name, protected)?;
            let entry = adjacency_item(&tree.ty);
            let convert = tree.ty.name != "graph"
                && (tree.ty.name != "vec"
                    || tree.ty.args[0].name != "vec"
                    || entry
                        .as_ref()
                        .is_some_and(|t| matches!(t.name.as_str(), "tuple" | "pair")));
            let weight = weight_arg(entry.as_ref())?;
            let root = if let Some(arg) = node.args.get(1) {
                let root = self.expr(scope, arg, None, &guarded(protected, &tree))?;
                if !root.ty.is_integer() {
                    return Err(Diagnostic::new("heavy_light の根は整数にしてください"));
                }
                if matches!(root.ty.name.as_str(), "i32" | "i64") {
                    root
                } else {
                    Value::new(
                        format!(
                            "static_cast<int>(::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), false, \"heavy_light: root out of range\"))",
                            root.code
                        ),
                        Type::named("i32"),
                    )
                }
            } else {
                Value::new("0", Type::named("i32"))
            };
            scope
                .effects
                .header_features
                .insert(HeaderFeature::TreeQueries);
            return ordered_with_borrow(scope, &[tree, root], Type::named(HLD), true, |names| {
                let source = if convert {
                    format!(
                        "::ac_graph_detail::checked_to_graph{weight}({}, false)",
                        names[0]
                    )
                } else {
                    names[0].clone()
                };
                format!(
                    "::ac_graph_detail::checked_heavy_light({source}, {})",
                    names[1]
                )
            });
        }
        let invalid = || Diagnostic::new("heavy_light のメソッドの引数を確認してください");
        let (source, args) = node.args.split_first().ok_or_else(invalid)?;
        let owner = self.expr(scope, source, None, protected)?;
        if owner.ty.name != HLD {
            if matches!(node.kind, E::KeywordCall { .. } | E::TypedOptions { .. }) {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            return self.rejected_api_call(scope, name, &node.args, protected);
        }
        let arity = match name {
            "path" => 2..=3,
            "lca" => 2..=2,
            _ => 1..=1,
        };
        if !plain || !arity.contains(&args.len()) {
            return Err(invalid());
        }
        let guard = guarded(protected, &owner);
        let operands = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guard))
            .collect::<Result<Vec<_>>>()?;
        let indices = *arity.start();
        if !operands[..indices].iter().all(|v| v.ty.is_integer())
            || operands.get(indices).is_some_and(|v| v.ty.name != "bool")
        {
            return Err(Diagnostic::new(
                "heavy_light の頂点・位置は整数、path の辺モードはboolにしてください",
            ));
        }
        let recv = scope.fresh(HLD);
        let int = Type::named("i32");
        let result = match name {
            "path" => vector(Type::new(
                "tuple",
                vec![int.clone(), int, Type::named("bool")],
            )),
            "subtree" => Type::new("pair", vec![int; 2]),
            _ => int,
        };
        let storage = cpp(&result)?;
        let query = ordered_keys(scope, &operands, result.clone(), false, |scope, ns| {
            let mut checked: Vec<_> = ns[..indices]
                .iter()
                .map(|n| format!("::ac_graph_detail::checked_heavy_light_index({n})"))
                .collect();
            if let Some(edges) = ns.get(indices) {
                checked.push(edges.clone());
            }
            let call = format!("{recv}.{name}({})", checked.join(", "));
            if name != "path" {
                return call;
            }
            let path = scope.fresh("hld_path");
            let out = scope.fresh("hld_result");
            format!(
                "([&]() {{ auto {path} = {call}; {storage} {out}; \
                {out}.reserve({path}.size()); for (const auto& segment : {path}) \
                {out}.emplace_back(segment.l, segment.r, segment.reversed); return {out}; }}())"
            )
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ const auto& {recv} = {}; return {}; }}())",
                owner.code, query.code
            ),
            result,
        ))
    }
}
