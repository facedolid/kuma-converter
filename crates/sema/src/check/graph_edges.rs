//! Typed edge-list construction. Evaluate positional arguments and options in
//! source order, then arrange their bound names in runtime argument order.
use super::{
    Checker, Result,
    dictionary::source_type,
    graph::{cpp, snapshot, vector, weight},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn graph_from_edges(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid = || Diagnostic::new("graph_from_edges の入力とオプションを確認してください");
        let args = node.args.as_slice();
        let (types, args, mut keywords) = match &node.kind {
            E::Call { types, .. } => (types.as_slice(), args, vec![]),
            E::KeywordCall { keywords, .. } => (
                &[][..],
                args,
                keywords.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
            ),
            E::TypedOptions {
                types, keywords, ..
            } => {
                let (pos, values) =
                    args.split_at(args.len().checked_sub(keywords.len()).ok_or_else(invalid)?);
                (
                    types.as_slice(),
                    pos,
                    keywords.iter().copied().zip(values).collect(),
                )
            }
            _ => return Err(invalid()),
        };
        let forced = if let [name] = types {
            let ty = parse_type(name)?;
            if !ty.is_numeric() {
                return Err(Diagnostic::new(
                    "graph_from_edges には整数・f64・ld の重み型を指定してください",
                ));
            }
            Some(ty)
        } else {
            hint.filter(|ty| ty.name == "graph").map(weight)
        };
        let [count, edges, extra @ ..] = args else {
            return Err(invalid());
        };
        let options = ["directed", "index_base"];
        if types.len() > 1
            || extra.len() > 2
            || keywords
                .iter()
                .any(|(key, _)| !options[extra.len()..].contains(key))
        {
            return Err(invalid());
        }
        let n = self.expr(scope, count, None, protected)?;
        if !n.ty.is_integer() {
            return Err(
                Diagnostic::new("graph_from_edges の頂点数は整数にしてください").at(count.site),
            );
        }
        let n = snapshot(n)?;
        let empty = (matches!(edges.kind, E::Array) && edges.args.is_empty()).then(|| {
            vector(Type::new(
                "tuple",
                vec![
                    Type::named("i64"),
                    Type::named("i64"),
                    forced.clone().unwrap_or_else(|| Type::named("i64")),
                ],
            ))
        });
        let mut source = self.expr(scope, edges, empty.as_ref(), protected)?;
        let bad_edges = || {
            Diagnostic::new("辺は (u, v[, cost[, id]]) の列にし、端点とIDは整数にしてください")
                .at(edges.site)
        };
        if !source_type(&source.ty) {
            return Err(bad_edges());
        }
        let row = source.ty.loop_element().map_err(|_| bad_edges())?;
        if !matches!(row.name.as_str(), "tuple" | "pair")
            || !(2..=4).contains(&row.args.len())
            || !row.args[..2].iter().all(Type::is_integer)
            || row.args.get(2).is_some_and(|ty| !ty.is_numeric())
            || row.args.get(3).is_some_and(|ty| !ty.is_integer())
        {
            return Err(bad_edges());
        }
        let cost = row.args.get(2);
        let target = forced
            .as_ref()
            .or(cost.filter(|t| t.name != "i32"))
            .cloned()
            .unwrap_or_else(|| Type::named("i64"));
        let mut cast = String::new();
        if let (Some(from), Some(to)) = (cost, forced.as_ref())
            && from != to
            && (!from.is_integer() || to.is_integer())
        {
            let convert = element_cast(scope, Value::new("cost", from.clone()), to)
                .map_err(|e| e.at(edges.site))?;
            if from.is_integer() {
                cast = format!(", []({} cost) {{ return {}; }}", cpp(from)?, convert.code);
            }
        }
        let view = matches!(
            source.ty.name.as_str(),
            "zip_view" | "enumerate_view" | "product_view"
        );
        if source.ty.name == "SortedList" {
            source.code = format!("({}).snapshot()", source.code);
            source.ty = vector(row);
        }
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let mut args = vec![n, source];
        let mut slots = [None, None];
        // Older syntax snapshots store options in a map sorted by name.
        // Keep temporaries and side effects in the user's evaluation order.
        keywords.sort_by_key(|(_, v)| (v.site.line, v.site.column));
        for (key, value) in options.into_iter().zip(extra).chain(keywords) {
            let input = self.expr(scope, value, None, &guarded)?;
            if key == "directed" && input.ty.name != "bool" {
                return Err(Diagnostic::new("directed は bool にしてください").at(value.site));
            }
            if key == "index_base" && !input.ty.is_integer() {
                return Err(Diagnostic::new("index_base は整数にしてください").at(value.site));
            }
            slots[usize::from(key == "index_base")] = Some(args.len());
            args.push(snapshot(input)?);
        }
        let (ty, template) = if target.name == "i64" {
            (Type::named("graph"), String::new())
        } else {
            let template = format!("<{}>", cpp(&target)?);
            (Type::new("graph", vec![target]), template)
        };
        scope.effects.uses_graph_path = true;
        ordered_with_borrow(scope, &args, ty, true, |names| {
            let directed = slots[0].map_or("false", |i| names[i].as_str());
            let base = slots[1].map_or("0LL", |i| names[i].as_str());
            let call = format!(
                "::ac_graph_detail::checked_graph_from_edges{template}({}, {}, {directed}, {base}{cast})",
                names[0], names[1]
            );
            if view {
                format!(
                    "([&]() {{ if (::kuma_rt::bounded_sequence_length({}, static_cast<::i128>(std::numeric_limits<int>::max()) + 1) > std::numeric_limits<int>::max()) throw std::length_error(\"graph_from_edges: too many edges\"); return {call}; }}())",
                    names[1]
                )
            } else {
                call
            }
        })
    }
}
