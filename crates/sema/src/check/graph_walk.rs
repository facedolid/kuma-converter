//! Checked graph walks on a graph, adjacency rows or a vertex count and edges.
//! Options are evaluated in source order and rearranged only at the call site.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::source_type,
    dispatch_graph::{guarded, weighted_empty},
    graph::{adjacency_item, cpp, ints, vector},
    graph_analysis::weight_arg,
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow},
};
use std::collections::BTreeSet;

pub(crate) fn builtin(name: &str) -> bool {
    matches!(
        name,
        "find_cycle"
            | "try_find_cycle"
            | "euler_trail"
            | "try_euler_trail"
            | "low_link"
            | "is_tree"
            | "topological_sort"
            | "bipartite_coloring"
    )
}

pub(super) fn handles(name: &str, method: bool, arity: usize) -> bool {
    match name {
        "topological_sort" | "bipartite_coloring" => !method && arity >= 2,
        "find_cycle" | "try_find_cycle" | "euler_trail" | "try_euler_trail" | "low_link"
        | "is_tree" => true,
        _ => false,
    }
}

fn output(name: &str) -> Type {
    match name {
        "topological_sort" | "bipartite_coloring" => Type::new("optional", vec![ints()]),
        "find_cycle" => Type::named("graph_cycle_result"),
        "low_link" => Type::named("low_link_result"),
        "euler_trail" => Type::named("euler_trail_result"),
        "is_tree" => Type::named("bool"),
        _ => unreachable!(),
    }
}

struct Walk<'a, 's> {
    name: &'a str,
    args: &'a [Expr<'s>],
    keywords: &'a [(&'s str, Expr<'s>)],
    untyped: bool,
}

#[derive(Default)]
struct Slots {
    directed: Option<usize>,
    start: Option<usize>,
    base: Option<usize>,
}

impl Slots {
    fn direction<'a>(&self, names: &'a [String]) -> &'a str {
        self.directed.map_or("false", |i| &names[i])
    }
    fn start<'a>(&self, names: &'a [String]) -> &'a str {
        self.start.map_or("-1LL", |i| &names[i])
    }
}

impl Walk<'_, '_> {
    fn options(
        &self,
        checker: &mut Checker<'_>,
        scope: &mut Scope,
        values: &mut Vec<Value>,
        protected: &BTreeSet<String>,
    ) -> Result<Slots> {
        let adjacency = values.len() == 1;
        let mut slots = Slots::default();
        let mut keywords: Vec<_> = self.keywords.iter().collect();
        keywords.sort_by_key(|(_, v)| (v.site.line, v.site.column));
        let positional = adjacency
            .then(|| self.args.get(1))
            .flatten()
            .map(|arg| ("start", arg));
        for (key, arg) in positional
            .into_iter()
            .chain(keywords.into_iter().map(|(key, arg)| (*key, arg)))
        {
            let value = checker.expr(scope, arg, None, protected)?;
            let (slot, valid, expected) = match key {
                "directed" => (&mut slots.directed, value.ty.name == "bool", " bool "),
                "start" => (&mut slots.start, value.ty.is_integer(), "整数"),
                "index_base" => (&mut slots.base, value.ty.is_integer(), "整数"),
                _ => unreachable!(),
            };
            if !valid {
                let message = if adjacency {
                    format!("{key} には{expected}を指定してください")
                } else {
                    format!("{key} は{expected}にしてください")
                };
                return Err(Diagnostic::new(message).at(arg.site));
            }
            *slot = Some(values.len());
            values.push(snapshot(value)?);
        }
        Ok(slots)
    }

    fn graph(
        &self,
        checker: &mut Checker<'_>,
        scope: &mut Scope,
        graph: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = self.name;
        scope.effects.uses_graph = true;
        if name != "euler_trail" {
            if !self.untyped || self.args.len() != 1 || !self.keywords.is_empty() {
                return Err(Diagnostic::new(format!("{name}(g) と書いてください")));
            }
            return Ok(Value::new(
                format!("::ac_graph_detail::checked_{name}({})", graph.code),
                output(name),
            ));
        }
        if !self.untyped
            || self.args.len() > 2
            || self.keywords.iter().any(|(k, _)| *k != "start")
            || (self.args.len() == 2 && !self.keywords.is_empty())
        {
            return Err(Diagnostic::new("euler_trail(g[, start]) と書いてください"));
        }
        let arg = self
            .args
            .get(1)
            .or_else(|| self.keywords.first().map(|(_, v)| v));
        let start = if let Some(arg) = arg {
            checker.expr(scope, arg, None, &guarded(protected, &graph))?
        } else {
            Value::new("-1LL", Type::named("i64"))
        };
        if !start.ty.is_integer() {
            return Err(Diagnostic::new("euler_trail の始点は整数にしてください"));
        }
        ordered_with_borrow(scope, &[graph, start], output(name), true, |ns| {
            format!(
                "::ac_graph_detail::checked_euler_trail({}, {})",
                ns[0], ns[1]
            )
        })
    }

    fn adjacency(
        &self,
        checker: &mut Checker<'_>,
        scope: &mut Scope,
        source: Value,
        entry: Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = self.name;
        let euler = name == "euler_trail";
        if !self.untyped
            || self.args.len() > if euler { 2 } else { 1 }
            || self.keywords.iter().any(|(key, _)| match *key {
                "start" => !euler || self.args.len() > 1,
                "directed" => name == "low_link",
                _ => true,
            })
        {
            return Err(Diagnostic::new(format!(
                "{name} の隣接リストとオプションを確認してください"
            )));
        }
        let guard = guarded(protected, &source);
        let mut values = vec![source];
        let slots = self.options(checker, scope, &mut values, &guard)?;
        let weight = weight_arg(Some(&entry))?;
        scope.effects.uses_graph = true;
        let invoke = |ns: &[String]| {
            let suffix = if euler {
                format!(", {}", slots.start(ns))
            } else {
                String::new()
            };
            format!(
                "::ac_graph_detail::checked_{name}(::ac_graph_detail::checked_to_graph{weight}({}, {}){suffix})",
                ns[0],
                slots.direction(ns)
            )
        };
        if values.len() == 1 {
            return Ok(Value::new(
                invoke(std::slice::from_ref(&values[0].code)),
                output(name),
            ));
        }
        ordered_with_borrow(scope, &values, output(name), true, invoke)
    }

    fn edges(
        &self,
        checker: &mut Checker<'_>,
        scope: &mut Scope,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = self.name;
        let optional = matches!(name, "topological_sort" | "bipartite_coloring");
        let fixed = optional || name == "low_link";
        let euler = name == "euler_trail";
        if !self.untyped
            || self.args.len() != 2
            || self.keywords.iter().any(|(key, _)| match *key {
                "directed" => fixed,
                "start" => !euler,
                "index_base" => false,
                _ => true,
            })
        {
            let hint = if fixed {
                "[, index_base=整数]"
            } else if euler {
                "[, directed=bool, start=頂点, index_base=整数]"
            } else {
                "[, directed=bool, index_base=整数]"
            };
            return Err(Diagnostic::new(format!(
                "{name}(n, edges{hint}) と書いてください"
            )));
        }
        let count = checker.expr(scope, &self.args[0], None, protected)?;
        if !count.ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} の頂点数は整数にしてください"))
                    .at(self.args[0].site),
            );
        }
        let list = &self.args[1];
        let empty =
            empty_array(list).then(|| vector(Type::new("pair", vec![Type::named("i64"); 2])));
        let mut edges = checker.expr(scope, list, empty.as_ref(), protected)?;
        let invalid = || {
            Diagnostic::new(format!(
                "{name} の辺は (u, v[, cost[, id]]) の列にし、端点とIDは整数にしてください"
            ))
            .at(list.site)
        };
        if !source_type(&edges.ty) {
            return Err(invalid());
        }
        let row = edges.ty.loop_element().map_err(|_| invalid())?;
        if !matches!(row.name.as_str(), "tuple" | "pair")
            || !(2..=4).contains(&row.args.len())
            || !row.args[..2].iter().all(Type::is_integer)
            || row.args.get(2).is_some_and(|t| !t.is_numeric())
            || row.args.get(3).is_some_and(|t| !t.is_integer())
        {
            return Err(invalid());
        }
        if edges.ty.name == "SortedList" {
            edges.code = format!("({}).snapshot()", edges.code);
            edges.ty = vector(row);
        }
        let view = matches!(
            edges.ty.name.as_str(),
            "zip_view" | "enumerate_view" | "product_view"
        );
        let guard = guarded(protected, &edges);
        let mut values = vec![snapshot(count)?, edges];
        let slots = self.options(checker, scope, &mut values, &guard)?;
        scope.effects.uses_graph = true;
        ordered_with_borrow(scope, &values, output(name), true, |ns| {
            let call = if optional {
                let directed = name == "topological_sort";
                let base = slots.base.map_or("0LL", |i| ns[i].as_str());
                format!(
                    "::{name}(::ac_graph_detail::checked_walk_graph(::ac_graph_detail::checked_walk_size({}, \"{name}\"), {}, {directed}, {base}, \"{name}\"))",
                    ns[0], ns[1]
                )
            } else {
                let mut args = vec![ns[0].as_str(), ns[1].as_str()];
                if !fixed {
                    args.push(slots.direction(ns));
                }
                if euler {
                    args.push(slots.start(ns));
                }
                if let Some(i) = slots.base {
                    args.push(&ns[i]);
                }
                format!("::ac_graph_detail::checked_{name}({})", args.join(", "))
            };
            if !view {
                return call;
            }
            let limit = "std::numeric_limits<int>::max()";
            format!(
                "([&]() {{ if (::kuma_rt::bounded_sequence_length({}, static_cast<::i128>({limit}) + 1) > {limit}) throw std::length_error(\"{name}: too many edges\"); return {call}; }}())",
                ns[1]
            )
        })
    }
}

impl Checker<'_> {
    pub(super) fn graph_walk<'s>(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'s>,
        requested: &str,
        untyped: bool,
        keywords: &[(&'s str, Expr<'s>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = requested.strip_prefix("try_").unwrap_or(requested);
        let args = match &node.kind {
            E::TypedOptions { keywords, .. } => {
                &node.args[..node.args.len().saturating_sub(keywords.len())]
            }
            _ => node.args.as_slice(),
        };
        let walk = Walk {
            name,
            args,
            keywords,
            untyped,
        };
        if let ("is_tree", [arg]) = (name, walk.args) {
            if !untyped || !keywords.is_empty() {
                return Err(Diagnostic::new("is_tree(g) と書いてください"));
            }
            let default = weighted_empty(arg).then(|| vector(vector(Type::named("i64"))));
            let g = self.expr(scope, arg, default.as_ref(), protected)?;
            let boolean = output(name);
            if g.ty.name == "graph" {
                return Ok(Value::new(
                    format!("::is_tree(({}).native())", g.code),
                    boolean,
                ));
            }
            let entry = adjacency_item(&g.ty).ok_or_else(|| {
                Diagnostic::new("is_tree には数値の重みを持つ隣接リストを渡してください")
                    .at(arg.site)
            })?;
            let weight = weight_arg(Some(&entry))?;
            scope.effects.uses_graph = true;
            if g.ty.name == "vec"
                && g.ty.args[0].name == "vec"
                && weight.is_empty()
                && entry.name != "tuple"
            {
                scope
                    .effects
                    .header_features
                    .insert(HeaderFeature::AdjacencyTreeCheck);
                return Ok(Value::new(
                    format!("::ac_graph_detail::checked_is_tree({})", g.code),
                    boolean,
                ));
            }
            return ordered_with_borrow(scope, &[g], boolean, true, |ns| {
                format!(
                    "([&]() {{ try {{ return ::is_tree(::ac_graph_detail::checked_to_graph{weight}({}, false).native()); }} catch (const std::invalid_argument&) {{ return false; }} }}())",
                    ns[0]
                )
            });
        }
        let method = matches!(
            node.kind,
            E::Call { method: true, .. }
                | E::KeywordCall { method: true, .. }
                | E::TypedOptions { method: true, .. }
        );
        let value = if matches!(name, "find_cycle" | "euler_trail" | "low_link")
            && let Some(arg) = walk.args.first()
        {
            // The reference probes the first type before selecting the edge-list
            // overload. A second lowering preserves temporary IDs, but only its
            // final expression is emitted, so count() runs exactly once.
            let g = if matches!(arg.kind, E::Array) {
                self.graph_input(scope, arg, name, protected)?
            } else {
                self.expr(scope, arg, None, protected)?
            };
            if let Some(entry) = adjacency_item(&g.ty) {
                walk.adjacency(self, scope, g, entry, protected)?
            } else if g.ty.name == "graph" {
                walk.graph(self, scope, g, protected)?
            } else if !method {
                walk.edges(self, scope, protected)?
            } else {
                return self.rejected_api_call(scope, name, walk.args, protected);
            }
        } else if method {
            return self.rejected_api_call(scope, name, walk.args, protected);
        } else {
            walk.edges(self, scope, protected)?
        };
        if name == requested {
            return Ok(value);
        }
        let ty = Type::new("optional", vec![value.ty]);
        let local = scope.fresh("walk");
        Ok(Value::new(
            format!(
                "([&]() -> {} {{ auto {local} = {}; if (!{local}.found) return std::nullopt; return {local}; }}())",
                cpp(&ty)?,
                value.code
            ),
            ty,
        ))
    }
}
