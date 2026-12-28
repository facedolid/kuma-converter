//! Checked graph operations and projections of owned graph results.
use super::{
    Checker, Result,
    facts::{Fact, Facts},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    sequence::IndexRead,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

const PATH: &str = "shortest_path_result";
pub(super) const SCC: &str = "strongly_connected_components_result";
pub(super) const CC: &str = "connected_components_result";

pub(super) fn component(ty: &str) -> bool {
    matches!(ty, CC | SCC)
}

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "graph" | "add_edge" | "grundy_dag" | "strongly_connected_components"
    )
}

pub(super) fn vector(item: Type) -> Type {
    Type::new("vec", vec![item])
}
pub(super) fn ints() -> Type {
    vector(Type::named("i32"))
}
pub(super) fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}
pub(super) fn weight(ty: &Type) -> Type {
    ty.args
        .first()
        .cloned()
        .unwrap_or_else(|| Type::named("i64"))
}
pub(super) fn snapshot(value: Value) -> Result<Value> {
    let code = format!("static_cast<{}>({})", cpp(&value.ty)?, value.code);
    Ok(Value { code, ..value })
}

impl Checker<'_> {
    pub(super) fn graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call {
            name,
            method,
            types,
        } = &node.kind
        else {
            return Err(unsupported("graph"));
        };
        match *name {
            "graph" if !method => self.construct_graph(scope, node, types, hint, protected),
            "add_edge" if *method => self.add_edge(scope, node, !types.is_empty(), protected),
            "grundy_dag" | "strongly_connected_components" => {
                if !types.is_empty() || node.args.len() != 1 {
                    let args = "g";
                    return Err(Diagnostic::new(format!("{name}({args}) と書いてください")));
                }
                self.graph_algorithm(scope, node, name, protected)
            }
            _ => Err(api_error(name)),
        }
    }

    pub(super) fn construct_graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid = || Diagnostic::new("graph の入力とオプションを確認してください");
        if types.len() > 1 {
            return Err(invalid());
        }
        let result = if let Some(t) = types.first() {
            let cost = parse_type(t)?;
            if !cost.is_numeric() {
                return Err(Diagnostic::new(
                    "graph には整数・f64・ld の重み型を指定してください",
                ));
            }
            if cost.name == "i64" {
                Type::named("graph")
            } else {
                Type::new("graph", vec![cost])
            }
        } else {
            hint.filter(|ty| ty.name == "graph")
                .cloned()
                .unwrap_or_else(|| Type::named("graph"))
        };
        let mut args = node.args.as_slice();
        let directed = match &node.kind {
            E::TypedOptions { keywords, .. } => {
                if keywords.as_slice() != ["directed"] || args.is_empty() {
                    return Err(invalid());
                }
                let (last, pos) = args.split_last().ok_or_else(invalid)?;
                args = pos;
                Some(last)
            }
            E::KeywordCall { keywords, .. } => match keywords.as_slice() {
                [("directed", arg)] if node.args.len() <= 1 => Some(arg),
                _ => return Err(invalid()),
            },
            _ => node.args.get(1),
        };
        if node.args.len() > 2 {
            return Err(invalid());
        }
        scope.effects.uses_graph_path = true;
        let mut values = Vec::with_capacity(node.args.len());
        if let Some(arg) = args.first() {
            let direct = matches!(node.kind, E::DirectInit { .. }) && node.args.len() == 1;
            let reader = match &arg.kind {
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
                    matches!(*name, "read_weighted_tree" | "read_weighted_graph")
                        && scope.find(name).is_none()
                }
                _ => false,
            };
            let size = self.expr(scope, arg, (direct && reader).then_some(&result), protected)?;
            if direct && size.ty.name == "graph" {
                if size.ty != result {
                    return Err(
                        Diagnostic::new("graph のコピー元と宣言の重み型を揃えてください")
                            .at(arg.site),
                    );
                }
                size.ty.owned(false).map_err(|e| e.at(arg.site))?;
                return Ok(size);
            }
            if !size.ty.is_integer() {
                return Err(Diagnostic::new("graph の頂点数は整数にしてください").at(arg.site));
            }
            values.push(snapshot(size)?);
        }
        if let Some(arg) = directed {
            let directed = self.expr(scope, arg, None, protected)?;
            if directed.ty.name != "bool" {
                return Err(Diagnostic::new("directed は bool にしてください").at(arg.site));
            }
            values.push(snapshot(directed)?);
        }
        let ty = cpp(&result)?;
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let size = if args.is_empty() { "0LL" } else { &ns[0] };
            let directed = if directed.is_some() {
                ns.last().map_or("false", String::as_str)
            } else {
                "false"
            };
            format!("{ty}({size}, {directed})")
        })
    }

    fn add_edge(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((owner, args)) = node.args.split_first() else {
            return Err(api_error("add_edge"));
        };
        let graph = self.expr(scope, owner, None, protected)?;
        if graph.ty.name != "graph" {
            return Err(api_error("add_edge"));
        }
        if typed || !(2..=4).contains(&args.len()) {
            return Err(Diagnostic::new(
                "graph の add_edge の引数を確認してください",
            ));
        }
        graph.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(graph.origins.iter().cloned());
        let cost = weight(&graph.ty);
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        // Reject an invalid edge id before trying to narrow a valid cost.
        for (i, value) in values.iter().enumerate() {
            let real_cost = i == 2
                && matches!(
                    (cost.name.as_str(), value.ty.name.as_str()),
                    ("ld", "f64" | "ld") | ("f64", "f64")
                );
            if !value.ty.is_integer() && !real_cost {
                return Err(Diagnostic::new(format!(
                    "{} の add_edge の引数型を確認してください",
                    graph.ty
                ))
                .at(args[i].site));
            }
        }
        // Snapshots preserve argument order. Cast the already bound cost so
        // a checked integer conversion never evaluates the input twice.
        let owner = scope.fresh("tmp");
        let mut body = format!("([&]() {{ auto&& {owner} = {}; ", graph.code);
        let mut names = Vec::with_capacity(args.len());
        for (i, value) in values.into_iter().enumerate() {
            let name = scope.fresh("tmp");
            let value = snapshot(value)?;
            write!(body, "auto&& {name} = {}; ", value.code).unwrap();
            let operand = if i != 2 {
                name
            } else if cost.is_integer() {
                let supplied = Value {
                    code: name,
                    ..value
                };
                element_cast(scope, supplied, &cost)
                    .map_err(|e| e.at(args[i].site))?
                    .code
            } else {
                format!("static_cast<{}>({name})", cpp(&cost)?)
            };
            names.push(operand);
        }
        write!(body, "return {owner}.add_edge({}); }}())", names.join(", ")).unwrap();
        Ok(Value::new(body, Type::named("i32")))
    }

    fn graph_algorithm(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let first = &node.args[0];
        let literal = matches!(first.kind, E::Array);
        let graph = if literal {
            self.adjacency_literal(scope, first, protected)?
        } else {
            self.expr(scope, first, None, protected)?
        };
        let native = graph.ty.name == "graph";
        let mut to_graph = String::new();
        let mut weighted = false;
        if !native {
            let Some(entry) = adjacency_item(&graph.ty) else {
                let what = if name == "grundy_dag" && !literal {
                    "隣接リスト"
                } else {
                    "数値の重みを持つ隣接リスト"
                };
                return Err(Diagnostic::new(format!(
                    "{name} には graph または{what}を渡してください"
                ))
                .at(first.site));
            };
            weighted = matches!(entry.name.as_str(), "pair" | "tuple");
            if weighted && !matches!(entry.args[1].name.as_str(), "i32" | "i64") {
                to_graph = format!("<{}>", cpp(&entry.args[1])?);
            }
        }
        let convert =
            |source: &str| format!("::ac_graph_detail::checked_to_graph{to_graph}({source}, true)");
        match name {
            "strongly_connected_components" => {
                scope.effects.uses_graph = true;
                let result = Type::named(SCC);
                let routine = cpp(&result)?;
                ordered_with_borrow(scope, &[graph], result, true, |ns| {
                    let source = if native {
                        ns[0].clone()
                    } else {
                        convert(&ns[0])
                    };
                    format!("{routine}({source})")
                })
            }
            _ => {
                scope.effects.uses_graph = true;
                let result = Type::new("pair", vec![Type::named("bool"), ints()]);
                if !native && (weighted || graph.ty.name != "vec" || graph.ty.args[0].name != "vec")
                {
                    return Ok(Value::new(
                        format!(
                            "::ac_graph_detail::checked_grundy_dag({}.native())",
                            convert(&graph.code)
                        ),
                        result,
                    ));
                }
                ordered_with_borrow(scope, &[graph], result, true, |ns| {
                    let suffix = if native { ".native()" } else { "" };
                    format!("::ac_graph_detail::checked_grundy_dag({}{suffix})", ns[0])
                })
            }
        }
    }

    // Adjacency rows form a C++ initializer list. Infer an empty row from its
    // neighbours, or default to vec<i64> if the entire graph has no edges.
    pub(super) fn adjacency_literal(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.adjacency_with_default(scope, node, protected, false)
    }

    pub(super) fn adjacency_with_default(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        weighted_empty: bool,
    ) -> Result<Value> {
        let mut rows = Vec::new();
        let mut known = Vec::new();
        for row in &node.args {
            let value = if matches!(row.kind, E::Array) {
                if row.args.is_empty() {
                    rows.push("{}".to_owned());
                    continue;
                }
                let values = row
                    .args
                    .iter()
                    .map(|child| self.expr(scope, child, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                for v in &values {
                    v.ty.owned(false).map_err(|e| e.at(row.site))?;
                }
                let types = values.iter().map(|v| v.ty.clone()).collect::<Vec<_>>();
                let item = infer::common_type(&types).map_err(|e| e.at(row.site))?;
                let entries = values
                    .into_iter()
                    .map(|v| v.convert(&item, Context::Implicit).map(|v| v.code))
                    .collect::<Result<Vec<_>>>()
                    .map_err(|e| e.at(row.site))?;
                let value = Value::new(format!("{{{}}}", entries.join(", ")), vector(item));
                self.record(row, &value);
                value
            } else {
                self.expr(scope, row, None, protected)?
            };
            known.push(value.ty);
            rows.push(value.code);
        }
        let row = if known.is_empty() {
            vector(if weighted_empty {
                Type::new("pair", vec![Type::named("i64"); 2])
            } else {
                Type::named("i64")
            })
        } else {
            infer::common_type(&known).map_err(|e| e.at(node.site))?
        };
        let ty = vector(row);
        let value = Value::new(format!("{}{{{}}}", cpp(&ty)?, rows.join(", ")), ty);
        self.record(node, &value);
        Ok(value)
    }
}

fn api_error(name: &str) -> Diagnostic {
    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}")).with_code("KUMA_API")
}

pub(super) fn integer_sources(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "vec"
            | "array"
            | "list"
            | "deque"
            | "SortedList"
            | "set"
            | "window_row"
            | "range"
            | "multiset"
            | "unordered_set"
            | "unordered_multiset"
            | "zip_view"
            | "product_view"
    ) && ty.loop_element().is_ok_and(|item| item.is_integer())
}

pub(super) fn adjacency_item(ty: &Type) -> Option<Type> {
    if !matches!(ty.name.as_str(), "vec" | "array" | "deque" | "list") {
        return None;
    }
    let row = ty.args.first()?;
    if !matches!(
        row.name.as_str(),
        "vec"
            | "array"
            | "deque"
            | "list"
            | "window_row"
            | "set"
            | "dict"
            | "multiset"
            | "multimap"
            | "unordered_set"
            | "unordered_map"
            | "unordered_multiset"
            | "unordered_multimap"
    ) {
        return None;
    }
    let item = row.loop_element().ok()?;
    let weighted = matches!(
        (item.name.as_str(), item.args.as_slice()),
        ("tuple" | "pair", [vertex, cost]) if vertex.is_integer() && cost.is_numeric()
    );
    (item.is_integer() || weighted).then_some(item)
}

pub(super) fn field(owner: Value, name: &str) -> Result<Value> {
    let ty = &owner.ty;
    let method = match (ty.name.as_str(), name) {
        ("graph", "n") => ("size", Type::named("i32")),
        ("graph", "directed") => ("directed", Type::named("bool")),
        ("graph", "edges" | "adj") => {
            let int = Type::named("i32");
            let edges = vector(Type::new(
                "tuple",
                vec![int.clone(), int.clone(), weight(ty), int],
            ));
            (
                name,
                if name == "edges" {
                    edges
                } else {
                    vector(edges)
                },
            )
        }
        (PATH, "dist") => (
            "distances",
            vector(Type::new("pair", vec![Type::named("bool"), weight(ty)])),
        ),
        (PATH, "parent") => ("parents", ints()),
        (PATH, "parent_edge") => ("parent_edges", ints()),
        (SCC | CC, "id" | "groups") => {
            let result = if name == "id" { ints() } else { vector(ints()) };
            return Ok(Value::new(
                format!("static_cast<{}>(({}).{name})", cpp(&result)?, owner.code),
                result,
            ));
        }
        (PATH | SCC | CC, _) => {
            return Err(Diagnostic::new(format!(
                "{ty} のフィールドがありません: {name}"
            )));
        }
        ("graph", _) => {
            return Err(Diagnostic::new(format!(
                "構造体のフィールドがありません: {name}"
            )));
        }
        _ => return Err(unsupported(name)),
    };
    Ok(Value::new(
        format!("({}).{}()", owner.code, method.0),
        method.1,
    ))
}

pub(super) fn count(receiver: Value, arity: usize) -> Result<Value> {
    if arity != 1 {
        return Err(Diagnostic::new(format!(
            "{} の count の引数を確認してください",
            receiver.ty
        )));
    }
    Ok(Value::new(
        format!("({}).count()", receiver.code),
        Type::named("i32"),
    ))
}

// Preserve checked indexing (including negative offsets) and value semantics.
// Distances can skip a full materialization only for a proven BFS result.
pub(super) enum IndexedField {
    Path(String, &'static str),
    Components(String),
    GridDistance(String),
}

pub(super) fn index_field(facts: &Facts, scope: &Scope, node: &Expr<'_>) -> Option<IndexedField> {
    if !facts.active() || !facts.extended() {
        return None;
    }
    let (E::Member(field), [owner]) = (&node.kind, node.args.as_slice()) else {
        return None;
    };
    let E::Name(name) = owner.kind else {
        return None;
    };
    let sym = scope.independent(name)?;
    let method = match (sym.ty.name.as_str(), *field) {
        ("comb", "fac" | "ifac") if sym.ty.args.first().is_some_and(Type::is_integer) => {
            return Some(IndexedField::Components(format!(
                "std::as_const({}.{field}())",
                sym.code
            )));
        }
        ("grid_bfs_result", "dist") => return Some(IndexedField::GridDistance(sym.code.clone())),
        ("grid_bfs_result", "parent" | "parent_edge") => {
            return Some(IndexedField::Components(format!(
                "std::as_const({}.native().{field})",
                sym.code
            )));
        }
        (PATH, "dist") if facts.known(scope, name) == Some(Fact::Bfs) => "distance",
        (PATH | "bellman_ford_result", "parent") => "parent",
        ("bellman_ford_result", "negative") => "negative",
        ("lowest_common_ancestor", "depth") => "depth",
        (PATH | "bellman_ford_result", "parent_edge") => "parent_edge",
        (SCC | CC, "id" | "groups")
        | ("dfs_result", _)
        | ("tree_info", "parent" | "parent_edge" | "depth" | "order" | "subtree_size")
        | ("tree_diameter_result", "path")
        | ("minimum_spanning_forest", "edge_ids")
        | ("functional_graph_info", "cycle_id" | "distance_to_cycle" | "cycle_entry" | "cycles")
        | ("functional_graph_orbit", "route")
        | ("low_link_result", "order" | "low" | "bridges" | "articulation_points")
        | ("euler_trail_result" | "graph_cycle_result", "vertices" | "edge_ids") => {
            return Some(IndexedField::Components(format!(
                "std::as_const({}.{field})",
                sym.code
            )));
        }
        _ => return None,
    };
    let owner = if !sym.ty.args.is_empty()
        && matches!(
            sym.ty.name.as_str(),
            "bellman_ford_result" | "lowest_common_ancestor"
        ) {
        format!("{}.first", sym.code)
    } else {
        sym.code.clone()
    };
    Some(IndexedField::Path(owner, method))
}

impl IndexedField {
    pub(super) fn read(
        self,
        scope: &mut Scope,
        mut sequence: Value,
        index: Value,
    ) -> Result<IndexRead> {
        match self {
            Self::GridDistance(owner) => {
                let ty = sequence.ty.loop_element()?;
                let code = format!(
                    "([&]() -> std::pair<bool, long long> {{ const auto& p = {owner}.native(); const auto d = kuma_rt::checked_index(p.dist, {}); return {{d != p.inf, d == p.inf ? 0LL : d}}; }}())",
                    index.code
                );
                Ok(IndexRead {
                    value: Value::new(code, ty),
                    stock_index: true,
                    vector_slot: false,
                })
            }
            Self::Path(owner, method) => {
                let ty = sequence.ty.loop_element()?;
                let code = format!(
                    "{owner}.{method}(kuma_rt::checked_index(std::views::iota(0, {owner}.size()), {}))",
                    index.code
                );
                Ok(IndexRead {
                    value: Value::new(code, ty),
                    stock_index: true,
                    vector_slot: false,
                })
            }
            Self::Components(code) => {
                sequence.code = code;
                crate::sequence::index(scope, sequence, index)
            }
        }
    }
}
