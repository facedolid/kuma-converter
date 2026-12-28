//! Sieve bounds, radix conversion, sequence repetition and grid distances.
//! Keep validation and temporary allocation in the source evaluation order.
use super::{Checker, Result, dictionary::ordered_keys};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, bind_ordered, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "mobius_sieve"
            | "totient_sieve"
            | "grid_bfs_dist"
            | "base_convert"
            | "repeat"
            | "direction_map4_grid"
            | "direction_map4_xy"
            | "directions4"
            | "directions4_grid"
            | "wrap_grid"
    )
}

fn vec_of(item: Type) -> Type {
    Type::new("vec", vec![item])
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

// Use declared types only for dispatch. Receiver evaluation, including
// index checks and any preview visits, stays in the ordinary checker.
pub(super) fn declared_type<'a>(scope: &'a Scope, arg: &'a Expr<'_>) -> Option<&'a Type> {
    match (&arg.kind, arg.args.as_slice()) {
        (E::Name(name), []) => Some(&scope.find(name)?.ty),
        (E::Resolved(v), _) => Some(&v.0.ty),
        (E::Index, [base, _]) => {
            let ty = declared_type(scope, base)?;
            match ty.name.as_str() {
                "array" | "vec" | "deque" => ty.args.first(),
                "dict" | "unordered_map" => ty.args.get(1),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(super) fn snapshot(value: Value) -> Result<Value> {
    Ok(Value::new(
        format!("static_cast<{}>({})", cpp(&value.ty)?, value.code),
        value.ty,
    ))
}

/// Called only after local name resolution. Explicit direction constants are
/// Kuma values, whereas the omitted direction argument is C++'s ::kGrid4.
pub(super) fn grid_constant(name: &str) -> Option<Value> {
    let (ty, items) = match name {
        "kGrid4" | "kGrid8" => {
            let pair = Type::new("pair", vec![Type::named("i32"); 2]);
            let points = if name == "kGrid4" {
                "{-1, 0}, {1, 0}, {0, -1}, {0, 1}"
            } else {
                "{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}"
            };
            (vec_of(pair), points)
        }
        "dx4" | "dy4" | "dx8" | "dy8" => {
            let (n, offsets) = match name {
                "dx4" => ("4", "1, 0, -1, 0"),
                "dy4" => ("4", "0, 1, 0, -1"),
                "dx8" => ("8", "1, 1, 0, -1, -1, -1, 0, 1"),
                _ => ("8", "0, 1, 1, 1, 0, -1, -1, -1"),
            };
            (
                Type::new("array", vec![Type::named("i32"), Type::named(n)]),
                offsets,
            )
        }
        _ => return None,
    };
    Some(Value::new(format!("{}{{{items}}}", ty.cpp()?), ty))
}

impl Checker<'_> {
    fn directions(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &[Expr<'_>],
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let grid = name.ends_with("_grid");
        let pair = Type::new("pair", vec![Type::named("i32"); 2]);
        if matches!(name, "direction_map4_grid" | "direction_map4_xy") {
            if typed || !args.is_empty() {
                return Err(Diagnostic::new(format!(
                    "{name}() は引数なしで呼び出してください"
                )));
            }
            let ty = Type::new("unordered_map", vec![Type::named("char"), pair]);
            let entries = if grid {
                "{{'U', {-1, 0}}, {'D', {1, 0}}, {'L', {0, -1}}, {'R', {0, 1}}}"
            } else {
                "{{'R', {1, 0}}, {'L', {-1, 0}}, {'U', {0, 1}}, {'D', {0, -1}}}"
            };
            return Ok(Value::new(format!("{}{entries}", cpp(&ty)?), ty));
        }
        if typed || args.len() > 1 {
            return Err(Diagnostic::new(format!(
                "{name}() または {name}(\"RDLU\") と書いてください"
            )));
        }
        let (letters, offsets) = if grid {
            ("\"UDLR\"", "{{{-1,0},{1,0},{0,-1},{0,1}}}")
        } else {
            ("\"RLUD\"", "{{{1,0},{-1,0},{0,1},{0,-1}}}")
        };
        let string = Type::named("string");
        let order = if let Some(arg) = args.first() {
            self.expr(scope, arg, Some(&string), protected)?
        } else {
            Value::new(letters, string.clone())
        };
        if order.ty != string {
            return Err(Diagnostic::new(format!(
                "{name} の順序は文字列で指定してください"
            )));
        }
        let item = if grid {
            pair
        } else {
            scope.effects.uses_point = true;
            Type::new("Point", vec![Type::named("i32"), Type::named("2")])
        };
        let ty = Type::new("array", vec![item, Type::named("4")]);
        let result = cpp(&ty)?;
        bind_ordered(scope, &[order], ty, false, |scope, ns| {
            let [order, out, seen, i, slot, table] =
                std::array::from_fn(|_| scope.fresh("direction"));
            let error = format!(
                "throw std::invalid_argument(\"{name}: order must be a permutation of RLUD\");"
            );
            format!(
                "([&]() {{ const auto& {order} = {}; if ({order}.size() != 4) {error} \
                const {result} {table}{offsets}; {result} {out}{{}}; unsigned {seen} = 0; \
                for (std::size_t {i} = 0; {i} < 4; ++{i}) {{ \
                auto {slot} = std::string_view{{{letters}}}.find({order}[{i}]); \
                if ({slot} == std::string_view::npos || ({seen} & (1u << {slot}))) {error} \
                {seen} |= 1u << {slot}; {out}[{i}] = {table}[{slot}]; \
                }} return {out}; }}())",
                ns[0]
            )
        })
    }

    fn wrap_grid(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [pos, height, width] = args else {
            return Err(Diagnostic::new(
                "wrap_grid(position, h, w) と書いてください",
            ));
        };
        let pos = self.expr(scope, pos, None, protected)?;
        let h = self.expr(scope, height, None, protected)?;
        let w = self.expr(scope, width, None, protected)?;
        let ty = pos.ty.clone();
        if !point(&ty) || !h.ty.is_integer() || !w.ty.is_integer() {
            return Err(Diagnostic::new(
                "wrap_grid の位置は整数の2次元座標、高さと幅は整数にしてください",
            ));
        }
        let result = cpp(&ty)?;
        let row = cpp(&ty.args[0])?;
        let col = if ty.name == "Point" {
            row.clone()
        } else {
            cpp(&ty.args[1])?
        };
        snapshots(scope, &[pos, h, w], ty.clone(), |ns| {
            let coords = grid_indices(&ns[0], &ty);
            let items=[row,col].into_iter().zip(coords).zip(&ns[1..]).map(|((scalar,x),limit)|{
                format!("([](unsigned __int128 v) {{ if (v > static_cast<unsigned __int128>(std::numeric_limits<{scalar}>::max())) \
                    throw std::overflow_error(\"wrap_grid: coordinate does not fit\"); return static_cast<{scalar}>(v); \
                    }}(::ac_detail::kuma_wrap<false, unsigned __int128>({x}, {limit})))")
            }).collect::<Vec<_>>().join(", ");
            format!(
                "([&]() {{ if ({} <= 0 || {} <= 0) throw std::invalid_argument(\"wrap_grid: height and width must be positive\"); \
                return {result}{{{items}}}; }}())",
                ns[1], ns[2]
            )
        })
    }

    pub(super) fn utility(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call {
            name,
            method,
            types,
        } = &node.kind
        else {
            return Err(unsupported("utility call"));
        };
        let args = &node.args;
        match *name {
            "direction_map4_grid" | "direction_map4_xy" | "directions4" | "directions4_grid"
                if !method =>
            {
                self.directions(scope, name, args, !types.is_empty(), protected)
            }
            "wrap_grid" if !method && types.is_empty() => self.wrap_grid(scope, args, protected),
            "mobius_sieve" | "totient_sieve" if !method => {
                if !types.is_empty() || args.len() != 1 {
                    return Err(Diagnostic::new(format!(
                        "{name} の上端または最小素因数表を確認してください"
                    )));
                }
                let number = self.expr(scope, &args[0], None, protected)?;
                if !number.ty.is_integer() {
                    return Err(
                        Diagnostic::new(format!("{name} の第1引数は整数にしてください"))
                            .at(args[0].site),
                    );
                }
                scope.effects.uses_math = true;
                Ok(Value::new(
                    format!(
                        "::{name}(::ac_detail::checked_kuma_sieve_bound({}))",
                        number.code
                    ),
                    vec_of(Type::named("i32")),
                ))
            }
            "repeat" if *method => {
                if !types.is_empty() || args.len() != 2 {
                    return Err(Diagnostic::new("repeat の引数を1個指定してください"));
                }
                let mut left = self.expr(scope, &args[0], None, protected)?;
                let count = self.expr(scope, &args[1], None, protected)?;
                let helper = match left.ty.name.as_str() {
                    "char" => {
                        left = Value::new(
                            format!("std::string(1, {})", left.code),
                            Type::named("string"),
                        );
                        "string_repeat"
                    }
                    "string" => "string_repeat",
                    "vec" => "vector_repeat",
                    _ => {
                        return Err(Diagnostic::new(
                            "repeat は char・文字列・配列に使ってください",
                        ));
                    }
                };
                if !count.ty.is_integer() {
                    return Err(Diagnostic::new("repeat の回数は整数にしてください"));
                }
                // The receiver and count are snapshots, even in an observing call.
                let result = left.ty.clone();
                ordered_keys(scope, &[left, count], result, false, |_, ns| {
                    format!("kuma_rt::{helper}({}, {})", ns[0], ns[1])
                })
            }
            "base_convert" => {
                if !types.is_empty() || !matches!(args.len(), 2 | 3) {
                    return Err(Diagnostic::new("base_convert の引数を確認してください"));
                }
                self.convert_radix(scope, args, protected)
            }
            "grid_bfs_dist" => {
                if !types.is_empty() || !(2..=5).contains(&args.len()) {
                    return Err(Diagnostic::new(
                        "grid_bfs_dist の盤面、始点、通行条件と方向を確認してください",
                    ));
                }
                self.grid_distance(scope, node, protected)
            }
            _ => {
                // Calling a method-only operation as a function (or vice
                // versa) still resolves every operand before the API error.
                let values = args
                    .iter()
                    .map(|arg| self.expr(scope, arg, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                for value in values {
                    value.ty.owned(false)?;
                }
                Err(
                    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                        .with_code("KUMA_API"),
                )
            }
        }
    }

    fn convert_radix(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let text = self.expr(scope, &args[0], None, protected)?;
        if text.ty.name != "string" {
            return Err(
                Diagnostic::new("base_convert の入力には文字列を渡してください").at(args[0].site),
            );
        }
        let mut guarded = protected.clone();
        guarded.extend(text.origins.iter().cloned());
        let base = self.expr(scope, &args[1], None, &guarded)?;
        let output = Type::named("string");
        if args.len() == 2 {
            if !matches!((base.ty.name.as_str(),base.ty.args.as_slice()),
                ("dict", [key, value]) if key.name=="char" && value.is_integer())
            {
                return Err(Diagnostic::new(
                    "桁値表には char をキー、整数を値にした辞書を指定してください",
                )
                .at(args[1].site));
            }
            return ordered_with_borrow(scope, &[text, base], output, true, |ns| {
                format!(
                    "::ac_detail::radix::checked_digit_map_convert({}, {})",
                    ns[0], ns[1]
                )
            });
        }
        let target = self.expr(scope, &args[2], None, &guarded)?;
        if !base.ty.is_integer() || !target.ty.is_integer() {
            return Err(Diagnostic::new("base_convert の基数は整数にしてください"));
        }
        ordered_with_borrow(
            scope,
            &[text, snapshot(base)?, snapshot(target)?],
            output,
            true,
            |ns| {
                let (text, from, to) = (&ns[0], &ns[1], &ns[2]);
                format!(
                    "([&]() {{ if ({from} < 2 || {from} > 36 || {to} < 2 || {to} > 36) \
                throw std::invalid_argument(\"base_convert: bases must be in [2, 36]\"); \
                return ::base_convert({text}, static_cast<int>({from}), static_cast<int>({to})); }}())"
                )
            },
        )
    }

    fn grid_distance(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let board_hint = empty_array(&args[0]).then(|| vec_of(Type::named("string")));
        let raw = self.expr(scope, &args[0], board_hint.as_ref(), protected)?;
        let board = grid_board(scope, raw, "grid_bfs_dist").map_err(|err| err.at(args[0].site))?;
        let row = &board.ty.args[0];
        let strings = row.name == "string";
        let cell = if strings {
            Type::named("char")
        } else {
            row.args[0].clone()
        };
        let mut guarded = protected.clone();
        guarded.extend(board.origins.iter().cloned());

        // Two integers are (row, col); a pair or Point is a single start.
        // A sequence of coordinates or flattened vertex IDs is multi-source.
        let points = vec_of(Type::new("tuple", vec![Type::named("i64"); 2]));
        let start = self.expr(
            scope,
            &args[1],
            empty_array(&args[1]).then_some(&points),
            &guarded,
        )?;
        let mut values = vec![board];
        if start.ty.is_integer() && args.len() >= 3 {
            let col = self.expr(scope, &args[2], None, &guarded)?;
            if !col.ty.is_integer() {
                return Err(
                    Diagnostic::new("grid_bfs_dist の始点の列は整数にしてください")
                        .at(args[2].site),
                );
            }
            values.extend([start, col]);
        } else {
            if !point(&start.ty) && !item(&start.ty).is_some_and(|t| t.is_integer() || point(&t)) {
                return Err(Diagnostic::new("grid_bfs_dist の始点は行と列、座標の組、座標の列、または頂点番号の列にしてください").at(args[1].site));
            }
            values.push(snapshot(start)?);
        }

        let tail = &args[values.len()..];
        if tail.len() > 2 {
            return Err(Diagnostic::new(
                "grid_bfs_dist の通行条件と方向を確認してください",
            ));
        }
        let passable = if let Some(arg) = tail.first() {
            self.passable(scope, arg, &cell, strings, &guarded)?
        } else if strings {
            Value::new("'#'", Type::named("char"))
        } else {
            return Err(invalid_passable());
        };
        values.push(passable);
        if let Some(arg) = tail.get(1) {
            let directions =
                self.expr(scope, arg, empty_array(arg).then_some(&points), &guarded)?;
            if !item(&directions.ty).is_some_and(|t| point(&t)) {
                return Err(
                    Diagnostic::new("移動方向には整数の組の列を指定してください").at(arg.site),
                );
            }
            values.push(directions);
        }
        let values = values
            .into_iter()
            .map(|v| {
                if v.ty.is_integer() || v.ty.name == "char" {
                    snapshot(v)
                } else {
                    Ok(v)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        scope.effects.uses_graph_grid = true;
        grid_call(scope, &values, tail.len() == 2, "grid_bfs_dist")
    }

    fn passable(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        cell: &Type,
        strings: bool,
        guarded: &BTreeSet<String>,
    ) -> Result<Value> {
        let (code, result) = if self.is_local_arrow(scope, arg) {
            self.expression_callback(scope, arg, cell, guarded, false)?
        } else {
            let value = self.expr(scope, arg, None, guarded)?;
            match value.ty.name.as_str() {
                "char" if strings => return Ok(value),
                "function" => self.search_callback(scope, arg, cell)?,
                _ => return Err(invalid_passable().at(arg.site)),
            }
        };
        if result.name != "bool" {
            return Err(Diagnostic::new("通行条件は bool を返してください").at(arg.site));
        }
        Ok(Value::new(code, Type::named("function")))
    }
}

fn invalid_passable() -> Diagnostic {
    Diagnostic::new("通行条件には bool を返す関数を指定してください。文字盤面では壁文字も使えます")
}

pub(super) fn empty_array(arg: &Expr<'_>) -> bool {
    matches!(arg.kind, E::Array) && arg.args.is_empty()
}

pub(super) fn point(ty: &Type) -> bool {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("Point", [t, n]) => t.is_integer() && n.name == "2",
        ("tuple" | "pair", [a, b]) => a.is_integer() && b.is_integer(),
        _ => false,
    }
}

pub(super) fn grid_indices(p: &str, ty: &Type) -> [String; 2] {
    if ty.name == "Point" {
        [format!("{p}[0]"), format!("{p}[1]")]
    } else {
        [format!("std::get<0>({p})"), format!("std::get<1>({p})")]
    }
}

pub(super) fn item(ty: &Type) -> Option<Type> {
    match ty.name.as_str() {
        "vec" | "array" | "list" | "matrix" | "deque" | "SortedList" | "set" | "dict"
        | "string" | "window_row" | "multiset" | "multimap" | "unordered_map"
        | "unordered_multimap" | "unordered_set" | "unordered_multiset" | "range"
        | "enumerate_view" | "zip_view" | "product_view" => ty.loop_element().ok(),
        _ => None,
    }
}

pub(super) fn grid_call(
    scope: &mut Scope,
    values: &[Value],
    custom: bool,
    operation: &str,
) -> Result<Value> {
    let last = &values[values.len() - 1].ty;
    let forwarded = if custom
        && matches!(
            last.name.as_str(),
            "range"
                | "enumerate_view"
                | "zip_view"
                | "product_view"
                | "dict"
                | "multimap"
                | "unordered_map"
                | "unordered_multimap"
        ) {
        Some(cpp(&last.loop_element()?)?)
    } else {
        None
    };
    let output = if operation == "grid_bfs_if" {
        Type::named("grid_bfs_result")
    } else {
        vec_of(vec_of(Type::named("i64")))
    };
    ordered_with_borrow(scope, values, output, true, |ns| {
        let mut args = ns.to_vec();
        let start = &values[1].ty;
        if point(start) {
            args.splice(1..2, grid_indices(&ns[1], start));
        } else if start.name == "SortedList" {
            args[1].push_str(".values_view()");
        }
        if !custom && operation != "grid_bfs_if" {
            args.push(if operation == "grid_bfs_dist_if" {
                "std::array{std::pair{-1, 0}, std::pair{1, 0}, std::pair{0, -1}, std::pair{0, 1}}"
                    .to_owned()
            } else {
                "::kGrid4".to_owned()
            });
        } else if custom && let Some(name) = args.last_mut() {
            if last.name == "SortedList" {
                name.push_str(".snapshot()");
            } else if let Some(ty) = forwarded {
                *name = format!("::kuma_rt::forward_values<{ty}>({name})");
            }
        }
        if operation == "grid_bfs_if" {
            format!(
                "::ac_graph_detail::checked_grid_bfs_if({})",
                args.join(", ")
            )
        } else if operation == "grid_bfs_dist_if" {
            format!("::kuma_rt::checked_grid_bfs_dist_if({})", args.join(", "))
        } else {
            format!(
                "::ac_graph_detail::checked_grid_bfs({}, true).distances()",
                args.join(", ")
            )
        }
    })
}

// Borrow the original board even if its rows have to be copied. This keeps
// mutations in later arguments from invalidating the checked source.
pub(super) fn grid_board(scope: &mut Scope, source: Value, operation: &str) -> Result<Value> {
    if let ("matrix", [cell]) = (source.ty.name.as_str(), source.ty.args.as_slice()) {
        return Ok(Value {
            origins: source.origins,
            ..Value::new(
                format!("({}).values", source.code),
                vec_of(vec_of(cell.clone())),
            )
        });
    }
    let invalid = || {
        Diagnostic::new(format!(
            "{operation} の盤面には文字列の列、行の列、または matrixを指定してください"
        ))
    };
    let row = item(&source.ty).ok_or_else(invalid)?;
    if source.ty.name == "vec" && matches!(row.name.as_str(), "string" | "vec") {
        return Ok(source);
    }
    let origins = source.origins.clone();
    let sorted = source.ty.name == "SortedList";
    let mut board = if row.name == "string" {
        ordered_keys(scope, &[source], vec_of(row), true, |scope, ns| {
            let owner = &ns[0];
            let rows = view(owner, sorted);
            let count = scope.fresh("count");
            let limit = "static_cast<::i128>(std::numeric_limits<int>::max()) + 1";
            format!(
                "([&]() {{ const auto {count} = ::kuma_rt::bounded_sequence_length({owner}, {limit}); \
                if ({count} >= {limit}) throw std::length_error(\"{operation}: size too large\"); \
                return ::kuma_rt::sequence_as_vector<std::string>({rows}, {count}); }}())"
            )
        })?
    } else {
        let cell = item(&row).ok_or_else(invalid)?;
        let element = cpp(&cell)?;
        let output = vec_of(vec_of(cell));
        let storage = cpp(&output)?;
        ordered_keys(scope, &[source], output, true, |scope, ns| {
            let owner = &ns[0];
            let result = scope.fresh("rows");
            let line = scope.fresh("row");
            let h = scope.fresh("height");
            let w = scope.fresh("width");
            let rows = view(owner, sorted);
            let items = view(&line, row.name == "SortedList");
            format!(
                "([&]() {{ {storage} {result}; \
                const auto {h} = ::kuma_rt::acl_sequence_length({owner}); \
                if ({h} > std::numeric_limits<int>::max()) throw std::length_error(\"matrix: dimensions exceed INT_MAX\"); \
                {result}.reserve(static_cast<std::size_t>({h})); \
                for (const auto& {line} : {rows}) {{ const auto {w} = ::kuma_rt::acl_sequence_length({line}); \
                if ({w} > std::numeric_limits<int>::max()) throw std::length_error(\"matrix: dimensions exceed INT_MAX\"); \
                if (!{result}.empty() && {w} != {result}.front().size()) \
                throw std::invalid_argument(\"Matrix: rows must have the same length\"); \
                if ({result}.empty()) ::ac_graph_detail::checked_grid_cell_count({h}, {w}); \
                {result}.emplace_back(::kuma_rt::sequence_as_vector<{element}>({items}, {w})); }} \
                return {result}; }}())"
            )
        })?
    };
    board.origins = origins;
    Ok(board)
}

fn view(name: &str, sorted: bool) -> String {
    if sorted {
        format!("{name}.values_view()")
    } else {
        name.to_owned()
    }
}
