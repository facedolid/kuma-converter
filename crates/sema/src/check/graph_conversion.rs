//! Grid/graph conversion and checked grid coordinates. The grid helpers
//! take the board by reference, preserving its origins through callbacks.
use super::{
    Checker, Result,
    dispatch_graph::{guarded, weighted_empty},
    graph::{adjacency_item, cpp, vector, weight},
    utility::{declared_type, empty_array, grid_board, item, point, snapshot},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const BFS: &str = "grid_bfs_result";

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    match name {
        "to_graph_from_matrix" => method,
        "graph_from_grid" | "grid_from_graph" | "grid_passable" | "grid_id" | "grid_rc"
        | "grid_bfs" | "to_graph" => true,
        "distance" | "reachable" | "path_to" | "height" | "width" | "distances" if method => {
            node.args.first().is_some_and(|arg| {
                declared_type(scope, arg).is_some_and(|ty| ty.name == BFS)
                    || matches!(
                        arg.kind,
                        E::Call {
                            name: "grid_bfs" | "grid_bfs_if",
                            ..
                        } | E::KeywordCall {
                            name: "grid_bfs" | "grid_bfs_if",
                            ..
                        }
                    )
            })
        }
        _ => false,
    }
}

// One helper is shared by all cost types. Check every row before reading
// the symmetric element, including the declared width of a zero-row matrix.
fn matrix_graph_builder(name: &str) -> String {
    format!(
        r#"template<class Cost>
static auto {name}(const auto& input, bool directed) {{
    const int n = ::ac_graph_detail::checked_walk_size(input.size(), "to_graph_from_matrix");
    const auto require_square = [n](auto size) {{
        if (size != static_cast<decltype(size)>(n))
            throw std::invalid_argument("to_graph_from_matrix: expected a square matrix");
    }};
    if constexpr (requires {{ input.column_count(); }}) require_square(input.column_count());
    for (int row = 0; row < n; ++row) require_square(input[row].size());

    ::ac_graph_detail::CheckedGraphAs<Cost> graph(n, directed);
    for (int row = 0; row < n; ++row) {{
        for (int col = directed ? 0 : row; col < n; ++col) {{
            const Cost cost = input[row][col];
            if (cost != Cost{{}}) graph.add_edge(row, col, cost);
            if (!directed && col != row && cost != input[col][row])
                throw std::invalid_argument("to_graph_from_matrix: expected a symmetric matrix");
        }}
    }}
    return graph;
}}"#
    )
}

fn expand(source: &str, ty: &Type) -> [String; 2] {
    if ty.name == "Point" {
        [format!("{source}[0]"), format!("{source}[1]")]
    } else {
        [
            format!("std::get<0>({source})"),
            format!("std::get<1>({source})"),
        ]
    }
}

fn coordinates() -> Type {
    Type::new("pair", vec![Type::named("i32"); 2])
}

fn invoke(
    scope: &mut Scope,
    name: &str,
    values: Vec<Value>,
    ty: Type,
    directions: Option<Type>,
) -> Result<Value> {
    let values = values
        .into_iter()
        .map(|v| {
            if v.ty.is_integer() || v.ty.name == "char" || name == "grid_id" {
                snapshot(v)
            } else {
                Ok(v)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let forward = if let Some(element) = directions.as_ref() {
        let kind = values.last().unwrap().ty.name.as_str();
        if matches!(
            kind,
            "range"
                | "enumerate_view"
                | "zip_view"
                | "product_view"
                | "dict"
                | "multimap"
                | "unordered_map"
                | "unordered_multimap"
        ) {
            Some(cpp(element)?)
        } else {
            None
        }
    } else {
        None
    };
    scope.effects.uses_graph_grid = true;
    ordered_with_borrow(scope, &values, ty, true, |ns| {
        let mut args = ns.to_vec();
        if name == "grid_id" && args.len() == 2 {
            args.splice(0..1, expand(&ns[0], &values[0].ty));
        } else if name == "grid_bfs" {
            if point(&values[1].ty) {
                args.splice(1..2, expand(&ns[1], &values[1].ty));
            } else if values[1].ty.name == "SortedList" {
                args[1].push_str(".values_view()");
            }
        }
        if directions.is_some()
            && let Some(last) = args.last_mut()
        {
            if values.last().unwrap().ty.name == "SortedList" {
                last.push_str(".snapshot()");
            } else if let Some(element) = forward {
                *last = format!("::kuma_rt::forward_values<{element}>({last})");
            }
        }
        format!("::ac_graph_detail::checked_{name}({})", args.join(", "))
    })
}

impl Checker<'_> {
    pub(super) fn graph_conversion(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, plain) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.is_empty()),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                (*name, *method, false)
            }
            _ => return Err(unsupported("graph conversion")),
        };
        let args = &node.args;
        match name {
            "to_graph" => self.adjacency_graph(scope, node, hint, protected),
            "to_graph_from_matrix" => self.matrix_graph(scope, node, protected),
            "height" | "width" | "reachable" | "distance" | "path_to" | "distances" => {
                self.grid_result_query(scope, node, name, plain, protected)
            }
            "grid_bfs" if !plain || !(2..=5).contains(&args.len()) => Err(Diagnostic::new(
                "grid_bfs の盤面、始点、通行条件と方向を確認してください",
            )),
            _ if !plain => Err(Diagnostic::new(format!(
                "{name} には位置引数を指定してください"
            ))),
            "grid_id" | "grid_rc" => {
                let id = name == "grid_id";
                if method || !(args.len() == 2 || id && args.len() == 3) {
                    return Err(Diagnostic::new(format!(
                        "{name} の座標・頂点番号と幅を確認してください"
                    )));
                }
                let values = args
                    .iter()
                    .map(|arg| self.expr(scope, arg, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                let pair = id && values.len() == 2;
                if pair && !point(&values[0].ty) {
                    return Err(Diagnostic::new("座標は整数の行・列の組にしてください"));
                }
                if !values[usize::from(pair)..]
                    .iter()
                    .all(|v| v.ty.is_integer())
                {
                    return Err(Diagnostic::new("座標・頂点番号・幅は整数にしてください"));
                }
                let ty = if id {
                    Type::named("i32")
                } else {
                    coordinates()
                };
                invoke(scope, name, values, ty, None)
            }
            "grid_from_graph" => self.render_grid(scope, args, protected),
            _ => self.board_conversion(scope, node, name, protected),
        }
    }

    fn matrix_graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid = || Diagnostic::new("A.to_graph_from_matrix([directed]) と書いてください");
        let (source, option) = match (&node.kind, node.args.as_slice()) {
            (E::Call { types, .. }, [source, rest @ ..]) if types.is_empty() && rest.len() <= 1 => {
                (source, rest.first())
            }
            (E::KeywordCall { keywords, .. }, [source]) => {
                let [("directed", option)] = keywords.as_slice() else {
                    return Err(invalid());
                };
                (source, Some(option))
            }
            _ => return Err(invalid()),
        };
        let matrix = if matches!(source.kind, E::Array)
            && (source.args.is_empty() || source.args.iter().any(empty_array))
        {
            let value = self.adjacency_literal(scope, source, protected)?;
            if value.ty.args[0].name != "vec" {
                return Err(Diagnostic::new(
                    "空の行を含む配列リテラルでは、各行を可変長配列にしてください",
                )
                .at(source.site));
            }
            value
        } else {
            self.expr(scope, source, None, protected)?
        };
        let invalid_matrix = || {
            Diagnostic::new(
                "to_graph_from_matrix は整数・f64・ld の二次元配列または matrix に使ってください",
            )
            .at(source.site)
        };
        let row = match matrix.ty.name.as_str() {
            "matrix" => &matrix.ty,
            "vec" | "array" => matrix
                .ty
                .args
                .first()
                .filter(|t| matches!(t.name.as_str(), "vec" | "array"))
                .ok_or_else(invalid_matrix)?,
            _ => return Err(invalid_matrix()),
        };
        let cost = row
            .args
            .first()
            .filter(|t| t.is_numeric())
            .ok_or_else(invalid_matrix)?;
        let directed = if let Some(arg) = option {
            let value = self.expr(scope, arg, None, &guarded(protected, &matrix))?;
            if value.ty.name != "bool" {
                return Err(Diagnostic::new("directed は bool にしてください").at(arg.site));
            }
            value
        } else {
            Value::new("false", Type::named("bool"))
        };
        let ty = if cost.name == "i64" {
            Type::named("graph")
        } else {
            Type::new("graph", vec![cost.clone()])
        };
        scope.effects.uses_graph_path = true;
        if let Some(site) = &mut self.graph_fold
            && let Some(code) = site.observe(scope, node, &matrix)
        {
            return Ok(Value::new(code, ty));
        }
        let cost = cpp(cost)?;
        let helper = self.helper(
            scope,
            node.site,
            "graph_from_matrix",
            "graph_from_matrix",
            matrix_graph_builder,
        );
        ordered_with_borrow(scope, &[matrix, directed], ty, true, |ns| {
            format!("{helper}<{cost}>({}, {})", ns[0], ns[1])
        })
    }

    fn adjacency_graph(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid = || Diagnostic::new("to_graph の入力とオプションを確認してください");
        let (method, types, required, keywords) = match &node.kind {
            E::Call { method, types, .. } => {
                (*method, types.as_slice(), node.args.as_slice(), None)
            }
            E::KeywordCall {
                method, keywords, ..
            } => {
                let [("directed", arg)] = keywords.as_slice() else {
                    return Err(invalid());
                };
                (*method, &[][..], node.args.as_slice(), Some(arg))
            }
            E::TypedOptions {
                method,
                types,
                keywords,
                ..
            } => {
                let Some((arg, rest)) = node.args.split_last() else {
                    return Err(invalid());
                };
                if keywords.as_slice() != ["directed"] {
                    return Err(invalid());
                }
                (*method, types.as_slice(), rest, Some(arg))
            }
            _ => return Err(invalid()),
        };
        let forced = if let [name] = types {
            let ty = parse_type(name)?;
            if !ty.is_numeric() {
                return Err(Diagnostic::new(
                    "to_graph には整数・f64・ld の重み型を指定してください",
                ));
            }
            Some(ty)
        } else {
            hint.filter(|ty| ty.name == "graph").map(weight)
        };
        if types.len() > 1
            || required.is_empty()
            || required.len() + usize::from(keywords.is_some()) > 2
        {
            return Err(invalid());
        }
        let arg = &required[0];
        let source = if weighted_empty(arg) {
            self.expr(
                scope,
                arg,
                Some(&vector(vector(Type::named("i64")))),
                protected,
            )?
        } else if matches!(arg.kind, E::Array) && arg.args.iter().any(empty_array) {
            self.graph_input(scope, arg, "to_graph", protected)?
        } else {
            self.expr(scope, arg, None, protected)?
        };
        // Only method syntax on a flat integer sequence is a successor graph.
        let successor = method
            && matches!(source.ty.name.as_str(), "vec" | "array")
            && source.ty.args.first().is_some_and(Type::is_integer);
        let edge = if successor {
            source.ty.args[0].clone()
        } else {
            adjacency_item(&source.ty).ok_or_else(|| {
                Diagnostic::new(
                    "to_graph には整数または (行き先, 重み) の隣接リストを渡してください",
                )
                .at(arg.site)
            })?
        };
        let cost = edge.args.get(1);
        let target = forced
            .as_ref()
            .or(cost.filter(|ty| ty.name != "i32"))
            .cloned()
            .unwrap_or_else(|| Type::named("i64"));
        let mut cast = String::new();
        if let (Some(from), Some(to)) = (cost, forced.as_ref())
            && from != to
            && (!from.is_integer() || to.is_integer())
        {
            let converted = element_cast(scope, Value::new("cost", from.clone()), to)
                .map_err(|err| err.at(arg.site))?;
            if from.is_integer() {
                cast = format!(", []({} cost) {{ return {}; }}", cpp(from)?, converted.code);
            }
        }
        let mut values = vec![source];
        if let Some(direction) = required.get(1).or(keywords) {
            let value = self.expr(scope, direction, None, &guarded(protected, &values[0]))?;
            if value.ty.name != "bool" {
                return Err(Diagnostic::new("directed は bool にしてください").at(direction.site));
            }
            values.push(snapshot(value)?);
        }
        let (ty, template) = if target.name == "i64" {
            (Type::named("graph"), String::new())
        } else {
            let template = format!("<{}>", cpp(&target)?);
            (Type::new("graph", vec![target]), template)
        };
        scope.effects.uses_graph_path = true;
        ordered_with_borrow(scope, &values, ty, true, |ns| {
            let routine = if successor {
                "checked_successor_graph"
            } else {
                "checked_to_graph"
            };
            let directed = ns
                .get(1)
                .map_or(if successor { "true" } else { "false" }, String::as_str);
            format!(
                "::ac_graph_detail::{routine}{template}({}, {directed}{cast})",
                ns[0]
            )
        })
    }

    fn board_conversion(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let bfs = name == "grid_bfs";
        if !bfs && !(1..=if name == "graph_from_grid" { 3 } else { 2 }).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "{name} の盤面・通行条件・移動方向を確認してください"
            )));
        }
        let hint = empty_array(&args[0]).then(|| vector(Type::named("string")));
        let raw = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let board = grid_board(scope, raw, name).map_err(|e| e.at(args[0].site))?;
        let row = &board.ty.args[0];
        let strings = row.name == "string";
        let cell = if strings {
            Type::named("char")
        } else {
            row.args[0].clone()
        };
        let mut guard = guarded(protected, &board);
        let mut values = vec![board];
        let points = vector(Type::new("tuple", vec![Type::named("i64"); 2]));
        if bfs {
            let start = self.expr(
                scope,
                &args[1],
                empty_array(&args[1]).then_some(&points),
                &guard,
            )?;
            let origins = start.origins.clone();
            if start.ty.is_integer() && args.len() >= 3 {
                let column = self.expr(scope, &args[2], None, &guard)?;
                if !column.ty.is_integer() {
                    return Err(
                        Diagnostic::new("grid_bfs の始点の列は整数にしてください").at(args[2].site)
                    );
                }
                values.extend([start, column]);
            } else if point(&start.ty) {
                values.push(snapshot(start)?);
            } else if item(&start.ty).is_some_and(|t| t.is_integer() || point(&t)) {
                values.push(start);
            } else {
                return Err(Diagnostic::new(
                    "grid_bfs の始点は行と列、座標の組、座標の列、または頂点番号の列にしてください",
                )
                .at(args[1].site));
            }
            guard.extend(origins);
        }
        let tail = &args[values.len()..];
        if tail.len() > 2 {
            return Err(Diagnostic::new(format!(
                "{name} の通行条件と方向を確認してください"
            )));
        }
        let site = tail.first().filter(|_| bfs).unwrap_or(node).site;
        let invalid = || {
            Diagnostic::new(
                "通行条件には bool を返す関数を指定してください。文字盤面では壁文字も使えます",
            )
            .at(site)
        };
        let predicate = if let Some(arg) = tail.first() {
            if self.is_local_arrow(scope, arg) {
                let (code, ty) = self.expression_callback(scope, arg, &cell, &guard, false)?;
                checked_predicate(code, ty).map_err(|e| e.at(site))?
            } else {
                let value = self.expr(scope, arg, None, &guard)?;
                if strings && value.ty.name == "char" {
                    value
                } else if value.ty.name == "function" {
                    let (code, ty) = self.search_callback(scope, arg, &cell)?;
                    checked_predicate(code, ty).map_err(|e| e.at(site))?
                } else {
                    return Err(invalid());
                }
            }
        } else if strings {
            Value::new("'#'", Type::named("char"))
        } else {
            return Err(invalid());
        };
        values.push(predicate);
        let mut directions = None;
        if let Some(arg) = tail.get(1) {
            let dirs = self.expr(scope, arg, empty_array(arg).then_some(&points), &guard)?;
            let Some(element) = item(&dirs.ty).filter(point) else {
                return Err(
                    Diagnostic::new("移動方向には整数の組の列を指定してください").at(arg.site),
                );
            };
            directions = Some(element);
            values.push(dirs);
        }
        let result = match name {
            "graph_from_grid" => Type::named("graph"),
            "grid_bfs" => Type::named(BFS),
            _ => vector(Type::named("bool")),
        };
        invoke(scope, name, values, result, directions)
    }

    fn render_grid(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = "grid_from_graph";
        if !(2..=6).contains(&args.len()) {
            return Err(Diagnostic::new(
                "grid_from_graph(g, 盤面) または (g, 高さ, 幅) と書いてください",
            ));
        }
        let g = self.expr(scope, &args[0], None, protected)?;
        if g.ty.name != "graph" {
            return Err(
                Diagnostic::new("grid_from_graph には graph を渡してください").at(args[0].site),
            );
        }
        let board = vector(Type::named("string"));
        let mask = vector(Type::named("bool"));
        let graph_guard = guarded(protected, &g);
        let raw = self.expr(
            scope,
            &args[1],
            matches!(args[1].kind, E::Array).then_some(&board),
            &graph_guard,
        )?;
        let dimensions = raw.ty.is_integer();
        let shape = if dimensions {
            raw
        } else {
            if item(&raw.ty).is_none_or(|t| t.name != "string") {
                return Err(Diagnostic::new(
                    "grid_from_graph の盤面には文字列の列を指定してください",
                )
                .at(args[1].site));
            }
            grid_board(scope, raw, name).map_err(|e| e.at(args[1].site))?
        };
        let mut guard = guarded(&graph_guard, &shape);
        let mut values = vec![g, shape];
        for (i, arg) in args.iter().enumerate().skip(2) {
            let hint = (dimensions && i == 3 && empty_array(arg)).then_some(&mask);
            let value = self.expr(scope, arg, hint, &guard)?;
            if value.ty == mask {
                guard.extend(value.origins.iter().cloned());
            }
            values.push(value);
        }
        // A board is followed only by optional display characters. With
        // dimensions the fourth argument can instead be a mask or callback.
        let mut chars = 2;
        if dimensions {
            if values.get(2).is_none_or(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(
                    "grid_from_graph の盤面または整数の高さ・幅を確認してください",
                ));
            }
            chars = 3;
            if let Some(v) = values.get(3) {
                if v.ty == mask {
                    chars += 1;
                } else if v.ty.name == "function" {
                    let arg = &args[3];
                    let cell = Type::named("i32");
                    let (code, ty) = if self.is_local_arrow(scope, arg) {
                        let closure = self.local_value(scope, arg, v)?;
                        self.apply_callback(scope, &closure, &[cell], &graph_guard, None)?
                    } else {
                        self.search_callback(scope, arg, &cell)?
                    };
                    values[3] = checked_predicate(code, ty).map_err(|e| e.at(arg.site))?;
                    chars += 1;
                }
            }
        }
        if values.len() - chars > 2 || values[chars..].iter().any(|v| v.ty.name != "char") {
            return Err(Diagnostic::new(
                "grid_from_graph のマスクは bool の配列、床と壁は char にしてください",
            ));
        }
        invoke(scope, name, values, board, None)
    }

    fn grid_result_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        // Shortest-path results are checked before grid results. DFS also
        // tests reachable and path_to. Preserve preview slots and references,
        // emitting only the final receiver expression.
        let previews = match name {
            "reachable" | "path_to" => 2,
            "distance" => 1,
            _ => 0,
        };
        let result = self.receiver_with_probes(scope, node, &args[0], protected, previews)?;
        if result.ty.name != BFS {
            return Err(unsupported(name));
        }
        let simple = matches!(name, "height" | "width" | "distances");
        if !plain
            || if simple {
                args.len() != 1
            } else {
                !(2..=3).contains(&args.len())
            }
        {
            return Err(Diagnostic::new(format!(
                "{BFS} の {name} の引数を確認してください"
            )));
        }
        let guard = guarded(protected, &result);
        let mut values = vec![result];
        for arg in &args[1..] {
            values.push(self.expr(scope, arg, None, &guard)?);
        }
        let pair = values.len() == 2 && point(&values[1].ty);
        if !pair && (values.len() == 2 || values[1..].iter().any(|v| !v.ty.is_integer())) {
            return Err(Diagnostic::new(
                "盤面の座標は整数の行・列か、その組にしてください",
            ));
        }
        let result_ty = match name {
            "distance" => Type::new("pair", vec![Type::named("bool"), Type::named("i64")]),
            "reachable" => Type::named("bool"),
            "path_to" => vector(coordinates()),
            "distances" => vector(vector(Type::named("i64"))),
            _ => Type::named("i32"),
        };
        let mut bound = Vec::new();
        for (i, value) in values.into_iter().enumerate() {
            bound.push(if i == 0 { value } else { snapshot(value)? });
        }
        ordered_with_borrow(scope, &bound, result_ty, true, |ns| {
            let args = if pair {
                expand(&ns[1], &bound[1].ty).join(", ")
            } else {
                ns[1..].join(", ")
            };
            format!("{}.{name}({args})", ns[0])
        })
    }
}

fn checked_predicate(code: String, result: Type) -> Result<Value> {
    if result.name != "bool" {
        return Err(Diagnostic::new("通行条件は bool を返してください"));
    }
    Ok(Value::new(code, Type::named("function")))
}
