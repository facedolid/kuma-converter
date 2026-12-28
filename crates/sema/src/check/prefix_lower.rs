//! One-dimensional prefix values and rectangular sums over either nested
//! vectors or a Prefix2D object. The vector representation is user-mutable.
use super::{Checker, Result, dictionary::ordered_keys, facts::Fact};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E, Resolved},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || ty.is_modint()
}

fn summable(ty: &Type) -> bool {
    scalar(ty) || matches!(ty.name.as_str(), "tuple" | "pair") && ty.args.iter().all(summable)
}

fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

fn vector_item(ty: &Type) -> Option<&Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("vec", [item]) => Some(item),
        _ => None,
    }
}

fn grid_item(ty: &Type) -> Option<&Type> {
    vector_item(vector_item(ty)?).filter(|item| scalar(item))
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn build_linear(scope: &mut Scope, sequence: Value, source: &Expr<'_>) -> Result<Value> {
    if !matches!(
        sequence.ty.name.as_str(),
        "vec"
            | "array"
            | "deque"
            | "list"
            | "set"
            | "multiset"
            | "SortedList"
            | "window_row"
            | "unordered_set"
            | "unordered_multiset"
            | "range"
            | "enumerate_view"
            | "zip_view"
            | "product_view"
    ) {
        return Err(Diagnostic::new(
            "prefix_sum は長さを取得できる一次元の列に使ってください",
        ));
    }
    let item = sequence.ty.loop_element().map_err(|e| e.at(source.site))?;
    if !summable(&item) {
        return Err(Diagnostic::new(
            "prefix_sum は数値・modint、またはそれらの組の列に対応しています",
        ));
    }
    let routine = if sequence.ty.name == "vec" {
        "checked_prefix_sum".to_owned()
    } else {
        format!("checked_prefix_sum_values<{}>", cpp(&item)?)
    };
    ordered_with_borrow(
        scope,
        &[sequence],
        Type::new("vec", vec![item]),
        true,
        |ns| format!("::kuma_rt::{routine}({})", ns[0]),
    )
}

fn build_grid(scope: &mut Scope, name: &str, grid: Value) -> Result<Value> {
    let item = grid_item(&grid.ty).ok_or_else(|| {
        Diagnostic::new(format!("{name} は2次元の数値・modint配列に使ってください"))
    })?;
    if name == "prefix_sum2d" {
        return Ok(Value::new(
            format!("::kuma_rt::checked_prefix_sum2d({})", grid.code),
            grid.ty,
        ));
    }
    let output = Type::new("prefix2d", vec![item.clone()]);
    let ctor = cpp(&output)?;
    ordered_with_borrow(scope, &[grid], output, true, |ns| {
        format!("{ctor}({})", ns[0])
    })
}

enum Table {
    Linear,
    Rectangle { proven: bool },
    Owned,
}

impl Checker<'_> {
    fn prefix_bounds(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        table: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Vec<Value>> {
        // Check all endpoint expressions first. A later name/borrow
        // error takes precedence over an earlier non-integer bound.
        let mut guarded = protected.clone();
        guarded.extend(table.origins.iter().cloned());
        let bounds = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if !bounds.iter().all(|b| b.ty.is_integer()) {
            return Err(Diagnostic::new("range_sum の端点は整数にしてください"));
        }
        Ok(bounds)
    }

    pub(super) fn range_sum_edges(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        edges: &[bool],
        method: bool,
        kwargs: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        if kwargs || !matches!(args.len(), 3 | 5 | 7) || edges.len() > args.len() - 1 {
            return Err(Diagnostic::new(
                "range_sum の端点と開閉指定の個数を確認してください",
            ));
        }
        let table = self.expr(scope, &args[0], None, protected)?;
        let bounds = self.prefix_bounds(scope, &args[1..], &table, protected)?;
        let owner = scope.fresh("range_sum_table");
        let mut code = format!("([&]() {{ auto&& {owner} = {}; ", table.code);
        let mut normalized = Vec::with_capacity(args.len());
        let resolved = |arg: &Expr<'_>, value| Expr {
            site: arg.site,
            kind: E::Resolved(Resolved(Box::new(value))),
            args: vec![],
        };
        normalized.push(resolved(&args[0], Value::new(owner, table.ty)));

        // Flags are (left, right) pairs per axis. Endpoints arrive instead
        // as all starts followed by all ends. Omitted axes repeat the first.
        let rank = bounds.len() / 2;
        let first = [
            edges.first().copied().unwrap_or(true),
            edges.get(1).copied().unwrap_or(false),
        ];
        for (i, (bound, arg)) in bounds.iter().zip(&args[1..]).enumerate() {
            let name = scope.fresh("range_sum_bound");
            write!(code, "{} {name} = {}; ", cpp(&bound.ty)?, bound.code).unwrap();
            let side = i / rank;
            let closed = edges
                .get(2 * (i % rank) + side)
                .copied()
                .unwrap_or(first[side]);
            let shift = if side == 0 { !closed } else { closed };
            let endpoint = if shift || !matches!(bound.ty.name.as_str(), "i32" | "i64") {
                format!("::kuma_rt::checked_prefix_endpoint({name}, {shift})")
            } else {
                name
            };
            normalized.push(resolved(arg, Value::new(endpoint, Type::named("i64"))));
        }

        let call = Expr {
            site: node.site,
            kind: E::Call {
                name: "range_sum",
                method,
                types: vec![],
            },
            args: normalized,
        };
        let result = if rank == 3 {
            self.prefix3d(scope, &call, "range_sum", false, protected)?
        } else {
            self.prefix_lower(scope, &call, "range_sum", protected)?
        };
        write!(code, "return {}; }}())", result.code).unwrap();
        Ok(Value::new(code, result.ty))
    }

    pub(super) fn prefix_lower(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { types, .. } = &node.kind else {
            return Err(unsupported(name));
        };
        let args = node.args.as_slice();
        match name {
            "prefix_sum" => {
                if args.len() != 1 || !types.is_empty() {
                    return Err(Diagnostic::new("prefix_sum の引数を確認してください"));
                }
                let source = &args[0];
                let hint = (matches!(source.kind, E::Array) && source.args.is_empty())
                    .then(|| Type::new("vec", vec![Type::named("i64")]));
                let seq = self.expr(scope, source, hint.as_ref(), protected)?;
                build_linear(scope, seq, source)
            }
            "prefix_sum2d" | "prefix2d" => {
                if args.len() != 1 || !types.is_empty() {
                    return Err(Diagnostic::new(format!(
                        "{name}(2次元配列) と書いてください"
                    )));
                }
                let grid = self.expr(scope, &args[0], None, protected)?;
                build_grid(scope, name, grid)
            }
            "range_sum" => {
                if !matches!(args.len(), 3 | 5) || !types.is_empty() {
                    return Err(Diagnostic::new("range_sum(累積和, l, r) と書いてください"));
                }
                let table = self.expr(scope, &args[0], None, protected)?;
                let (shape, item) = if args.len() == 3 {
                    let item = vector_item(&table.ty).filter(|t| summable(t)).ok_or_else(|| {
                        Diagnostic::new("range_sum は1次元の数値・modint、またはそれらの組の累積和に使ってください")
                    })?;
                    (Table::Linear, item)
                } else if let ("prefix2d", [item]) =
                    (table.ty.name.as_str(), table.ty.args.as_slice())
                {
                    (Table::Owned, item)
                } else {
                    let item = grid_item(&table.ty).ok_or_else(|| {
                        Diagnostic::new(
                            "range_sum の矩形版は2次元の数値・modint累積和に使ってください",
                        )
                    })?;
                    let proven = self.facts.get(scope, &args[0], &table) == Some(Fact::Prefix2d);
                    (Table::Rectangle { proven }, item)
                };
                let bounds = self.prefix_bounds(scope, &args[1..], &table, protected)?;
                query(scope, shape, item, &table.code, &bounds)
            }
            _ => Err(unsupported(name)),
        }
    }
}

fn query(
    scope: &mut Scope,
    shape: Table,
    item: &Type,
    code: &str,
    bounds: &[Value],
) -> Result<Value> {
    let owner = scope.fresh(if matches!(shape, Table::Linear) {
        "prefix"
    } else {
        "prefix2d"
    });
    let ty = cpp(item)?;
    // Snapshot each endpoint exactly once, then narrow non-i32/i64 operands.
    let tail = ordered_keys(scope, bounds, item.clone(), false, |scope, ns| {
        let mut checks = String::new();
        let mut names = ns.to_vec();
        for (bound, name) in bounds.iter().zip(&mut names) {
            if !matches!(bound.ty.name.as_str(), "i32" | "i64") {
                let checked = scope.fresh("prefix_endpoint");
                write!(
                    checks,
                    "const long long {checked} = ::kuma_rt::checked_prefix_endpoint({name}); "
                )
                .unwrap();
                *name = checked;
            }
        }
        match shape {
            Table::Owned => {
                let call = format!("{owner}.sum({})", names.join(", "));
                if checks.is_empty() {
                    call
                } else {
                    format!("([&]() {{ {checks}return {call}; }}())")
                }
            }
            Table::Linear => {
                let (left, right) = (&names[0], &names[1]);
                let empty = if dynamic(item) {
                    format!(
                        "if ({left} == {right}) ::kuma_rt::validate_current_modints({owner}[{left}]); "
                    )
                } else {
                    String::new()
                };
                format!(
                    "([&]() -> {ty} {{ {checks}if ({left} < 0 || {left} > {right} || \
                    static_cast<unsigned long long>({right}) >= {owner}.size()) \
                    throw std::out_of_range(\"range_sum: require 0 <= l <= r < prefix size\"); \
                    {empty}if ({left} == {right}) return {{}}; \
                    return ::kuma_rt::checked_prefix_value<true>({owner}[{right}], {owner}[{left}]); }}())"
                )
            }
            Table::Rectangle { proven } => {
                let (y1, x1, y2, x2) = (&names[0], &names[1], &names[2], &names[3]);
                let zero = if item.is_modint() {
                    format!("{ty}{{}}")
                } else {
                    "0".to_owned()
                };
                // A known prefix table skips only the shape and border scans.
                let validate = if proven {
                    String::new()
                } else {
                    format!(
                        "for (const auto& row : {owner}) if (row.size() != width) \
                        throw std::invalid_argument(\"range_sum: rows must have equal length\"); \
                        for (const auto& value : {owner}.front()) if (value != {zero}) \
                        throw std::invalid_argument(\"range_sum: prefix border must be zero\"); \
                        for (const auto& row : {owner}) if (row.front() != {zero}) \
                        throw std::invalid_argument(\"range_sum: prefix border must be zero\"); "
                    )
                };
                let empty = if item.name == "dynamic_modint" {
                    format!(
                        "if ({y1} == {y2} || {x1} == {x2}) {{ \
                        (void){owner}[{y1}][{x1}].val(); (void){owner}[{y2}][{x2}].val(); }} "
                    )
                } else {
                    String::new()
                };
                format!(
                    "([&]() {{ {checks}if ({owner}.empty() || {owner}.front().empty()) \
                    throw std::invalid_argument(\"range_sum: empty prefix table\"); \
                    const auto width = {owner}.front().size(); {validate}\
                    if ({y1} < 0 || {x1} < 0 || {y1} > {y2} || {x1} > {x2} || \
                    static_cast<unsigned long long>({y2}) >= {owner}.size() || \
                    static_cast<unsigned long long>({x2}) >= width) \
                    throw std::out_of_range(\"range_sum: invalid rectangle bounds\"); \
                    {empty}return ::kuma_rt::prefix_rectangle({owner}, {y1}, {x1}, {y2}, {x2}); }}())"
                )
            }
        }
    })?;
    Ok(Value::new(
        format!(
            "([&]() {{ auto&& {owner} = {code}; return {}; }}())",
            tail.code
        ),
        tail.ty,
    ))
}
