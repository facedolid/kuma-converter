//! Checked grid bounds, rectangle iteration and nested reductions.
use super::{
    Checker, Result,
    dispatch_views::reduce_axis,
    graph::{cpp, vector},
    utility::{declared_type, empty_array, point, snapshot},
    vector::element_cast,
    windows,
};
use crate::{
    Diagnostic, Location, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

const BOUNDS: &str = "grid_bounds_result";

// The pinned KumaGridBounds type has no ADL descriptor in the header.
pub(crate) const DESCRIPTOR: &str = r#"#ifdef kuma_gen_struct_format
namespace ac_detail::grid {
template<class F> void kuma_describe(const KumaGridBounds& v, F&& visit) {
    visit("GridBoundsResult", [&](auto field) {
        field("found", v.found); field("top", v.top); field("left", v.left);
        field("bottom", v.bottom); field("right", v.right);
    });
}
}
#endif"#;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    match name {
        "in_grid" | "out_grid" | "grid_bounds_if" | "for_rect" | "fill_rect" | "any_rect"
        | "all_rect" | "count_rect" => true,
        "row_sums" | "col_sums" => !method,
        "contains" if method => node.args.first().is_some_and(|arg| {
            declared_type(scope, arg).is_some_and(|ty| ty.name == BOUNDS)
                || matches!(
                    arg.kind,
                    E::Call {
                        name: "grid_bounds_if",
                        ..
                    }
                )
        }),
        _ => false,
    }
}

pub(super) fn field(owner: Value, name: &str) -> Result<Value> {
    let ty = match name {
        "found" => Type::named("bool"),
        "top" | "left" | "bottom" | "right" => Type::named("i32"),
        _ => {
            return Err(Diagnostic::new(format!(
                "{} のフィールドがありません: {name}",
                owner.ty
            )));
        }
    };
    Ok(Value::new(
        format!("static_cast<{}>(({}).{name})", cpp(&ty)?, owner.code),
        ty,
    ))
}

fn cell_type(board: &Type) -> Option<Type> {
    let row = board.args.first()?;
    match board.name.as_str() {
        "matrix" => Some(row.clone()),
        "vec" | "array" | "deque" => match row.name.as_str() {
            "string" => Some(Type::named("char")),
            "vec" | "array" | "deque" => row.args.first().cloned(),
            _ => None,
        },
        _ => None,
    }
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

fn position(scope: &mut Scope, name: &str, values: &[Value]) -> Result<Value> {
    let contains = name == "contains";
    let start = usize::from(contains);
    let pair = values.len() == if contains { 2 } else { 3 };
    if pair && !point(&values[start].ty) {
        return Err(Diagnostic::new("座標は整数の行・列の組にしてください"));
    }
    if values[start + usize::from(pair)..]
        .iter()
        .any(|v| !v.ty.is_integer())
    {
        return Err(if contains {
            Diagnostic::new("座標は整数にしてください")
        } else {
            Diagnostic::new(format!("{name} の座標と大きさは整数にしてください"))
        });
    }
    snapshots(scope, values, Type::named("bool"), |ns| {
        let mut args = ns[start..].to_vec();
        if pair {
            args.splice(0..1, expand(&ns[start], &values[start].ty));
        }
        if contains {
            format!("{}.contains({})", ns[0], args.join(", "))
        } else {
            format!(
                "([&]() {{ if ({} < 0 || {} < 0) throw std::out_of_range(\"{name}: invalid dimensions\"); return ::{name}({}); }}())",
                args[2],
                args[3],
                args.join(", ")
            )
        }
    })
}

impl Checker<'_> {
    pub(super) fn grid_rect(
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
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                if !matches!(*name, "row_sums" | "col_sums") {
                    return Err(super::math_call::keyword(scope, node));
                }
                (*name, *method, false)
            }
            _ => return Err(unsupported("grid rectangle")),
        };
        let args = &node.args;
        let default = vector(vector(Type::named("i64")));
        let bad_args = || Diagnostic::new(format!("{name} の座標や処理の引数を確認してください"));
        if matches!(name, "row_sums" | "col_sums") {
            if !plain || args.len() != 1 {
                return Err(Diagnostic::new(format!("{name}(a) と書いてください")));
            }
            let arg = &args[0];
            let source = self.expr(scope, arg, empty_array(arg).then_some(&default), protected)?;
            let mut axis = Value::new(
                if name == "row_sums" { "1LL" } else { "0LL" },
                Type::named("i64"),
            );
            axis.integer = Some(i128::from(name == "row_sums"));
            return self.grid_axis(scope, name, source, axis, arg, arg, node.site);
        }
        if matches!(name, "contains" | "in_grid" | "out_grid") {
            let mut values = Vec::new();
            if name == "contains" {
                if !plain || !matches!(args.len(), 2 | 3) {
                    return Err(Diagnostic::new(
                        "外接矩形の contains には整数の行・列か、その組を渡してください",
                    ));
                }
                values.push(self.receiver(scope, node, &args[0], protected)?);
            } else if !plain || method || !matches!(args.len(), 3 | 4) {
                return Err(bad_args());
            }
            for arg in &args[values.len()..] {
                values.push(self.expr(scope, arg, None, protected)?);
            }
            return position(scope, name, &values);
        }

        let visit = name == "for_rect";
        let bounds = name == "grid_bounds_if";
        let fill = name == "fill_rect";
        let arity = if bounds {
            2
        } else if visit {
            5
        } else {
            6
        };
        if !plain || args.len() != arity || visit && method {
            return Err(bad_args());
        }
        let mut values = Vec::new();
        let mut guarded = protected.clone();
        let parameters = if visit {
            vec![Type::named("i32"); 2]
        } else {
            let arg = &args[0];
            let mut board =
                self.expr(scope, arg, empty_array(arg).then_some(&default), protected)?;
            let cell = cell_type(&board.ty).ok_or_else(|| {
                Diagnostic::new(format!(
                    "{name} には添字でアクセスできる二次元の盤面か matrix を渡してください"
                ))
                .at(arg.site)
            })?;
            if fill {
                board.writable_in(scope, protected)?;
            }
            guarded.extend(board.origins.iter().cloned());
            if board.ty.name == "matrix" {
                board = Value {
                    origins: board.origins,
                    ..Value::new(
                        format!("({}).values", board.code),
                        vector(vector(cell.clone())),
                    )
                };
            }
            values.push(board);
            vec![cell]
        };
        // Capture all four coordinates before invoking the predicate. A later
        // coordinate expression can change an earlier coordinate variable.
        if !bounds {
            let coords = args[values.len()..arity - 1]
                .iter()
                .map(|arg| self.expr(scope, arg, None, &guarded))
                .collect::<Result<Vec<_>>>()?;
            if coords.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の座標と大きさは整数にしてください"
                )));
            }
            for coord in coords {
                values.push(snapshot(coord)?);
            }
        }
        let last = &args[arity - 1];
        if fill {
            let item = self.expr(scope, last, None, &guarded)?;
            let item = element_cast(scope, item, &parameters[0]).map_err(|e| e.at(last.site))?;
            item.ty.owned(false).map_err(|e| e.at(last.site))?;
            values.push(snapshot(item)?);
            return ordered_with_borrow(scope, &values, Type::named("void"), true, |ns| {
                format!("::ac_detail::grid::checked_fill_rect({})", ns.join(", "))
            });
        }
        let (code, returned) = if self.is_local_arrow(scope, last) {
            self.arrow_callback(scope, last, &parameters, &guarded, !visit)?
        } else {
            if self.expr(scope, last, None, &guarded)?.ty.name != "function" {
                return Err(
                    Diagnostic::new(format!("{name} にはコールバックを渡してください"))
                        .at(last.site),
                );
            }
            self.named_callback(scope, last, &parameters)?
        };
        if !visit && returned.name != "bool" {
            return Err(
                Diagnostic::new(format!("{name} の述語は bool を返してください")).at(last.site),
            );
        }
        if bounds {
            scope.effects.uses_grid_bounds = true;
            return ordered_with_borrow(scope, &values, Type::named(BOUNDS), true, |ns| {
                format!(
                    "::ac_detail::grid::checked_grid_bounds_if({}, {code})",
                    ns[0]
                )
            });
        }
        if visit {
            return ordered_with_borrow(scope, &values, Type::named("void"), true, |ns| {
                let endpoints = ns
                    .iter()
                    .map(|v| format!("::ac_detail::grid::checked_rect_endpoint({v})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "([&]() {{ const std::array bounds{{{endpoints}}}; ::for_rect(bounds[0], bounds[1], bounds[2], bounds[3], {code}); }}())"
                )
            });
        }
        let ty = Type::named(if name == "count_rect" { "i64" } else { "bool" });
        ordered_with_borrow(scope, &values, ty, true, |ns| {
            let wide = ns.join(", ");
            let narrowed = ns[1..]
                .iter()
                .map(|v| format!("static_cast<int>({v})"))
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "([&]() {{ ::ac_detail::grid::check_kuma_rect({wide}); return ::{name}({}, {narrowed}, {code}); }}())",
                ns[0]
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn grid_axis(
        &mut self,
        scope: &mut Scope,
        name: &str,
        source: Value,
        selected: Value,
        input: &Expr<'_>,
        axis: &Expr<'_>,
        site: Location,
    ) -> Result<Value> {
        // Only a direct sliding-window expression permits carrying a sum
        // across successive rows. The checked fallback remains in the lambda.
        if matches!(name, "axis_sum" | "row_sums")
            && selected.integer == Some(1)
            && self.facts.active()
            && windows::direct(scope, input)
        {
            let leaf = source.ty.iter_element()?.iter_element()?;
            if leaf.is_integer() {
                scope.effects.add("AXIS_SUM");
                let tmp = scope.fresh("tmp");
                let sum = self.rolling_helper(scope, site, false);
                let cpp = cpp(&leaf)?;
                return Ok(Value::new(
                    format!(
                        "([&]() {{ auto&& {tmp} = {}; return {tmp}.map({sum}<{cpp}>([](const auto& row) {{ return ::kuma_gen_axis_sum<0>(row); }})); }}())",
                        source.code
                    ),
                    vector(leaf),
                ));
            }
        }
        reduce_axis(scope, name, source, selected, input, axis)
    }
}
