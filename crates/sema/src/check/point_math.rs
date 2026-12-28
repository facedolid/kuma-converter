//! Coordinate algorithms accept packed points or groups of numeric arguments.
//! Keep the original storage shape for checked access and result construction.
use super::{Checker, Result, graph::cpp};
use crate::{
    Diagnostic, Location, Type, infer,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, bind_ordered, ordered_with_borrow, snapshots},
};
use std::{collections::BTreeSet, fmt::Write};

#[path = "point_measure.rs"]
mod measures;
#[path = "point_order.rs"]
mod order;
#[path = "point_projection.rs"]
mod projection;
#[path = "point_runtime.rs"]
mod runtime;

pub(super) fn handles(name: &str) -> bool {
    order::handles(name)
        || measures::measure(name)
        || matches!(
            name,
            "ccw"
                | "projection_point"
                | "reflection_point"
                | "vector_norm"
                | "vector_norm_squared"
                | "argument"
                | "argument_deg"
                | "oriented_angle"
                | "oriented_angle_deg"
                | "angle_between"
                | "angle_between_deg"
                | "make_vec"
                | "point_line_distance"
                | "point_segment_distance"
        )
}

struct Coordinates<'a> {
    shape: &'a str,
    dimension: usize,
    scalars: Vec<Type>,
}

impl<'a> Coordinates<'a> {
    fn new(name: &str, values: &'a [Value], groups: usize) -> Result<Self> {
        if values.len() != groups {
            return Ok(Self {
                shape: "",
                dimension: values.len() / groups,
                scalars: values.iter().map(|v| v.ty.clone()).collect(),
            });
        }
        let shape = values[0].ty.name.as_str();
        if !matches!(shape, "vec" | "array" | "Point" | "pair" | "tuple")
            || values.iter().any(|v| v.ty.name != shape)
        {
            return Err(Diagnostic::new(format!(
                "{name} には同じ形式のPoint・組・配列を指定してください"
            )));
        }
        let count = |ty: &Type| match shape {
            "vec" => 0,
            "array" | "Point" => ty.args[1].name.parse::<usize>().unwrap_or(0),
            _ => ty.args.len(),
        };
        let dimension = count(&values[0].ty);
        if values.iter().any(|v| count(&v.ty) != dimension) {
            return Err(Diagnostic::new(if name == "make_vec" {
                if matches!(shape, "array" | "Point") {
                    "make_vec の固定次元を揃えてください".into()
                } else {
                    "make_vec の座標数を揃えてください".into()
                }
            } else {
                format!("{name} には次元が同じ座標を指定してください")
            }));
        }
        let scalars = values
            .iter()
            .flat_map(|v| {
                if matches!(shape, "array" | "Point" | "vec") {
                    &v.ty.args[..1]
                } else {
                    &v.ty.args[..]
                }
            })
            .cloned()
            .collect();
        Ok(Self {
            shape,
            dimension,
            scalars,
        })
    }
    fn indexed(&self) -> bool {
        matches!(self.shape, "Point" | "array" | "vec")
    }
    fn coord(&self, names: &[String], owner: usize, i: usize) -> String {
        if self.shape.is_empty() {
            return names[owner * self.dimension + i].clone();
        }
        let n = &names[owner];
        if self.indexed() {
            format!("{n}[{i}]")
        } else {
            format!("std::get<{i}>({n})")
        }
    }
    fn validate(&self, name: &str) -> Result<()> {
        if self.scalars.iter().all(Type::is_numeric) {
            Ok(())
        } else {
            Err(Diagnostic::new(format!(
                "{name} の座標には整数・f64・ld を指定してください"
            )))
        }
    }
}

impl Checker<'_> {
    fn point_difference(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(
            scope,
            site,
            "point_difference",
            "point_difference",
            runtime::difference,
        )
    }
    fn projection_frame(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(
            scope,
            site,
            "point_projection_frame",
            "point_projection_frame",
            runtime::projection_frame,
        )
    }
    pub(super) fn point_math(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if order::handles(name) {
            return self.point_order(scope, node, name, protected);
        }
        let size = node.args.len();
        let plain = matches!(&node.kind,E::Call{types,method:false,..} if types.is_empty());
        let (valid, usage) = match name {
            "ccw" | "projection_point" | "reflection_point" => (
                matches!(size, 3 | 6),
                format!("{name} には2次元の点を3つ、または座標値を6つ渡してください"),
            ),
            _ if measures::measure(name) => measures::validate_arity(name, size),
            "vector_norm" | "vector_norm_squared" => (
                (1..=3).contains(&size),
                format!("{name}(v) または座標を2個か3個指定してください"),
            ),
            "argument" | "argument_deg" => (
                matches!(size, 1 | 2),
                format!("{name}(p) または {name}(x, y) と書いてください"),
            ),
            "make_vec" => (
                matches!(size, 2 | 4 | 6),
                "make_vec(from, to) または2次元・3次元の座標を2組指定してください".into(),
            ),
            "point_line_distance" | "point_segment_distance" => (
                matches!(size, 3 | 6 | 9),
                format!("{name}(p, a, b) または2次元・3次元の座標を3組指定してください"),
            ),
            _ => (
                matches!(size, 2 | 4),
                format!("{name}(u, v) または2次元の座標を2組指定してください"),
            ),
        };
        if !valid || !plain {
            return Err(Diagnostic::new(usage));
        }
        let values = node
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        match name {
            "ccw" | "projection_point" | "reflection_point" => {
                self.point_plane_operation(scope, node.site, name, &values)
            }
            "make_vec" => self.make_vector_between(scope, node.site, &values),
            "point_line_distance" | "point_segment_distance" => {
                self.projection_distance(scope, node.site, name, &values)
            }
            _ if measures::measure(name) => self.point_measure(scope, node.site, name, &values),
            "vector_norm" | "vector_norm_squared" => self.norm(scope, node.site, name, &values),
            _ => point_angle(scope, name, &values),
        }
    }

    fn make_vector_between(
        &mut self,
        scope: &mut Scope,
        site: Location,
        values: &[Value],
    ) -> Result<Value> {
        let points = Coordinates::new("make_vec", values, 2)?;
        points.validate("make_vec")?;
        let shape = if points.shape.is_empty() {
            if values.len() == 4 { "pair" } else { "tuple" }
        } else {
            points.shape
        };
        let common = |types: &[Type]| {
            let has = |n: &str| types.iter().any(|t| t.name == n);
            if has("ld") || (has("f64") && types.iter().any(|t| t.is_integer() && !t.is_number())) {
                return Ok(Type::named("ld"));
            }
            if has("u128") && (has("i32") || has("i64") || has("i128")) {
                return Ok(Type::named("i128"));
            }
            infer::common_type(types)
        };
        let (a, b) = points.scalars.split_at(points.scalars.len() / 2);
        let mut fields = if shape == "pair" {
            vec![common(&points.scalars)?; 2]
        } else {
            a.iter()
                .zip(b)
                .map(|(x, y)| common(&[x.clone(), y.clone()]))
                .collect::<Result<Vec<_>>>()?
        };
        let types = fields.iter().map(cpp).collect::<Result<Vec<_>>>()?;
        if matches!(shape, "array" | "Point") {
            fields.push(values[0].ty.args[1].clone());
        }
        let result = Type::new(shape, fields);
        let target = cpp(&result)?;
        let helper = self.point_difference(scope, site);
        snapshots(scope, values, result, |names| {
            let diff = |src: &str, dst: &str, t: &str| {
                format!(
                    "{helper}<false, {t}>({dst}, {src}, \"make_vec: coordinate difference out of range\")"
                )
            };
            if !points.indexed() {
                let parts = types
                    .iter()
                    .enumerate()
                    .map(|(i, t)| diff(&points.coord(names, 0, i), &points.coord(names, 1, i), t))
                    .collect::<Vec<_>>();
                return format!("{target}{{{}}}", parts.join(", "));
            }
            let (x, y) = (&names[0], &names[1]);
            let check = if shape == "vec" {
                format!(
                    "if ({x}.size() != {y}.size()) throw std::invalid_argument(\"make_vec: coordinate lengths differ\"); "
                )
            } else {
                String::new()
            };
            let init = if shape == "vec" {
                format!("({x}.size())")
            } else {
                "{}".into()
            };
            let delta = diff(&format!("{x}[i]"), &format!("{y}[i]"), &types[0]);
            format!(
                "([&]() {{ {check}{target} out{init}; for (size_t i = 0; i < {x}.size(); ++i) out[i] = {delta}; return out; }}())"
            )
        })
    }

    fn projection_distance(
        &mut self,
        scope: &mut Scope,
        site: Location,
        name: &str,
        values: &[Value],
    ) -> Result<Value> {
        let coords = Coordinates::new(name, values, 3)?;
        coords.validate(name)?;
        let segment = name == "point_segment_distance";
        let diff = self.point_difference(scope, site);
        bind_ordered(scope, values, Type::named("ld"), false, |scope, ns| {
            let mut parts = String::new();
            let n = if coords.shape == "vec" {
                let len = format!("{}.size()", ns[0]);
                write!(parts,"if ({len} != {}.size() || {len} != {}.size()) throw std::invalid_argument(\"{name}: coordinate lengths differ\"); ",ns[1],ns[2]).unwrap();
                len
            } else {
                coords.dimension.to_string()
            };
            for (label, l, r) in [("ab", 2, 1), ("ap", 0, 1), ("bp", 0, 2)]
                .into_iter()
                .take(if segment { 3 } else { 2 })
            {
                if coords.indexed() {
                    write!(
                        parts,
                        "auto {label} = [&](size_t i) {{ return {diff}({}[i], {}[i]); }}; ",
                        ns[l], ns[r]
                    )
                    .unwrap();
                } else {
                    let parts_i = (0..coords.dimension)
                        .map(|i| {
                            format!(
                                "{diff}({}, {})",
                                coords.coord(ns, l, i),
                                coords.coord(ns, r, i)
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    write!(parts,"const std::array<long double, {n}> {label}_values{{{parts_i}}}; auto {label} = [&](size_t i) {{ return {label}_values[i]; }}; ").unwrap();
                }
            }
            let frame = self.projection_frame(scope, site);
            let helper = self.helper(scope, site, "point_projection", "point_projection", |id| {
                runtime::projection(id, &frame)
            });
            let end = if segment { "bp" } else { "nullptr" };
            format!("([&]() {{ {parts}return {helper}<{segment}>({n}, ab, ap, {end}); }}())")
        })
    }
}

fn point_angle(scope: &mut Scope, name: &str, values: &[Value]) -> Result<Value> {
    let single = name.starts_with("argument");
    let c = Coordinates::new(name, values, if single { 1 } else { 2 })?;
    if c.shape != "vec" && c.dimension != 2 {
        return Err(Diagnostic::new(format!(
            "{name} には2次元の座標を指定してください"
        )));
    }
    if !c.scalars.iter().all(|t| t.is_number() || t.name == "ld") {
        return Err(Diagnostic::new(format!(
            "{name} の座標には i32・i64・f64・ld を指定してください"
        )));
    }
    let integer = c.scalars.iter().all(Type::is_integer);
    let emit = |ns: &[String]| {
        let mut body = String::new();
        if c.shape == "vec" {
            let test = ns
                .iter()
                .map(|n| format!("{n}.size() != 2"))
                .collect::<Vec<_>>()
                .join(" || ");
            write!(body,"if ({test}) throw std::invalid_argument(\"{name}: expected two-dimensional coordinates\"); ").unwrap();
        }
        let [x, y] = [c.coord(ns, 0, 0), c.coord(ns, 0, 1)];
        if single {
            let scale = if name.ends_with("_deg") {
                " * (180.0L / ::PI)"
            } else {
                ""
            };
            return format!(
                "([&]() {{ {body}const auto x = static_cast<long double>({x}); const auto y = static_cast<long double>({y}); if (!std::isfinite(x) || !std::isfinite(y)) throw std::domain_error(\"{name}: coordinates must be finite\"); return std::atan2(y, x){scale}; }}())"
            );
        }
        let [u, v] = [c.coord(ns, 1, 0), c.coord(ns, 1, 1)];
        if integer {
            write!(body,"const auto cross = static_cast<::i128>({x}) * {v} - static_cast<::i128>({y}) * {u}; ").unwrap();
        }
        for (label, value) in ["ux", "uy", "vx", "vy"].into_iter().zip([x, y, u, v]) {
            write!(
                body,
                "long double {label} = static_cast<long double>({value}); "
            )
            .unwrap();
        }
        body.push_str("const auto su = std::max(std::abs(ux), std::abs(uy)); const auto sv = std::max(std::abs(vx), std::abs(vy)); ");
        if !integer {
            write!(body,"if (!std::isfinite(ux) || !std::isfinite(uy) || !std::isfinite(vx) || !std::isfinite(vy)) throw std::domain_error(\"{name}: coordinates must be finite\"); ").unwrap();
        }
        body.push_str("if (su == 0 || sv == 0) return 0.0L; ");
        body.push_str(if integer {
            "const auto det = static_cast<long double>(cross); "
        } else {
            "ux /= su; uy /= su; vx /= sv; vy /= sv; const auto det = ux * vy - uy * vx; "
        });
        let angle = if name.starts_with("angle_between") {
            "std::abs(angle)"
        } else {
            "angle"
        };
        let scale = if name.ends_with("_deg") {
            " * (180.0L / std::acos(-1.0L))"
        } else {
            ""
        };
        format!(
            "([&]() {{ {body}const auto angle = std::atan2(det, ux * vx + uy * vy); return {angle}{scale}; }}())"
        )
    };
    if single && values.len() == 1 {
        ordered_with_borrow(scope, values, Type::named("ld"), true, emit)
    } else {
        snapshots(scope, values, Type::named("ld"), emit)
    }
}
