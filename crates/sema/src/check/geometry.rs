//! V2 geometry overloads take checked numeric coordinates and immutable shapes.
//! Resolve their domains before emitting the small required set of functions.
use super::Result;
use crate::{
    Diagnostic, Type, parse_type,
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

#[path = "geometry_catalog.rs"]
mod catalog;
#[path = "geometry_runtime.rs"]
mod runtime;
pub(super) use catalog::signature;

pub(crate) fn shape(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "Line2" => ("line", "linear"),
        "Segment2" => ("segment", "linear"),
        "Circle" => ("circle", "disk"),
        "Affine2" => ("affine", "affine"),
        "Sphere" => ("sphere", "sphere"),
        "Cuboid" => ("cuboid", "cuboid"),
        _ => return None,
    })
}

fn point(dim: usize) -> Type {
    Type::new("tuple", vec![Type::named("ld"); dim])
}
fn vector(t: Type) -> Type {
    Type::new("vec", vec![t])
}

fn fields(ty: &Type) -> Vec<(&'static str, Type)> {
    let number = || Type::named("ld");
    match ty.name.as_str() {
        "geo:Line2" | "geo:Segment2" => vec![("a", point(2)), ("b", point(2))],
        "geo:Circle" => vec![("center", point(2)), ("radius", number())],
        "geo:Sphere" => vec![("center", point(3)), ("radius", number())],
        "geo:Cuboid" => vec![("low", point(3)), ("high", point(3))],
        "geo:Affine2" => ["a", "b", "c", "d", "tx", "ty"]
            .into_iter()
            .map(|n| (n, number()))
            .collect(),
        _ => vec![],
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

pub(super) fn field(owner: Value, name: &str) -> Result<Value> {
    let (_, ty) = fields(&owner.ty)
        .into_iter()
        .find(|(n, _)| *n == name)
        .ok_or_else(|| Diagnostic::new(format!("{} のフィールドがありません: {name}", owner.ty)))?;
    Ok(Value::new(
        format!("static_cast<{}>(({}).{name})", cpp(&ty)?, owner.code),
        ty,
    ))
}

pub(crate) fn output(scope: &mut Scope, v: Value) -> Result<Value> {
    let seq = v.ty.name == "vec";
    let ty = if seq { &v.ty.args[0] } else { &v.ty };
    let fields = fields(ty);
    let row = Type::new("tuple", fields.iter().map(|(_, t)| t.clone()).collect());
    let product = cpp(&row)?;
    let unpack = |object: &str| {
        let values = fields
            .iter()
            .map(|(n, _)| format!("{object}.{n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{product}{{{values}}}")
    };
    if !seq {
        return ordered_with_borrow(scope, &[v], row, true, |ns| unpack(&ns[0]));
    }
    let result = vector(row);
    let cpp = cpp(&result)?;
    ordered_with_borrow(scope, &[v], result, true, |ns| {
        let source = &ns[0];
        format!(
            "([&]() {{ {cpp} out; out.reserve({source}.size()); for (const auto& shape : {source}) out.push_back({}); return out; }}())",
            unpack("shape")
        )
    })
}

fn domain(ty: &Type) -> &'static str {
    if ty.is_numeric() {
        return "number";
    }
    if let Some((role, _)) = ty.name.strip_prefix("geo:").and_then(shape) {
        return role;
    }
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("vec", [child]) if domain(child) == "point" => "polygon",
        ("vec", [t]) if t.is_numeric() => "point",
        ("Point" | "array", [t, n]) if t.is_numeric() && n.name == "2" => "point",
        ("Point" | "array", [t, n]) if t.is_numeric() && n.name == "3" => "point3",
        ("pair" | "tuple", [a, b]) if a.is_numeric() && b.is_numeric() => "point",
        ("tuple", [a, b, c]) if a.is_numeric() && b.is_numeric() && c.is_numeric() => "point3",
        _ => "invalid",
    }
}

fn argument(n: &str, ty: &Type, role: &str) -> String {
    match role {
        "number" => format!("kuma_gen_geometry::number({n})"),
        "polygon" if ty.args[0] == point(2) => format!(
            "([&]() -> const auto& {{ for (auto [u,v] : {n}) {{ kuma_gen_geometry::number(u); kuma_gen_geometry::number(v); }} return {n}; }}())"
        ),
        "polygon" => {
            let pt = argument("p", &ty.args[0], "point");
            format!(
                "([&]() {{ kuma_gen_geometry::Points out; out.reserve({n}.size()); for (const auto& p : {n}) out.push_back({pt}); return out; }}())"
            )
        }
        "point" | "point3" => {
            let dim = if role == "point" { 2 } else { 3 };
            let parts = (0..dim)
                .map(|i| {
                    if matches!(ty.name.as_str(), "tuple" | "pair") {
                        format!("std::get<{i}>({n})")
                    } else {
                        format!("{n}[{i}]")
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            let value = format!("kuma_gen_geometry::{role}({parts})");
            if ty.name == "vec" {
                format!(
                    "([&]() {{ if ({n}.size() != {dim}) throw std::invalid_argument(\"geometry: expected {dim} coordinates\"); return {value}; }}())"
                )
            } else {
                value
            }
        }
        _ => n.to_owned(),
    }
}

pub(super) fn lower(scope: &mut Scope, name: &str, values: &[Value]) -> Result<Value> {
    let (usage, overloads) = signature(name).ok_or_else(|| unsupported(name))?;
    let solid = matches!(name, "sphere" | "cuboid")
        || values
            .iter()
            .any(|v| matches!(v.ty.name.as_str(), "geo:Sphere" | "geo:Cuboid"));
    let roles = values
        .iter()
        .map(|v| {
            let role = domain(&v.ty);
            if role == "point" && solid && v.ty.name == "vec" {
                "point3"
            } else {
                role
            }
        })
        .collect::<Vec<_>>();
    let lookup = |roles: &[&str]| {
        let key = roles.join(" ");
        overloads.iter().find(|(r, _, _)| *r == key)
    };
    let mut chosen = lookup(&roles);
    let mut reverse = false;
    if chosen.is_none() {
        let mut shapes = roles
            .iter()
            .map(|r| {
                if matches!(*r, "line" | "segment") {
                    "edge"
                } else {
                    *r
                }
            })
            .collect::<Vec<_>>();
        chosen = lookup(&shapes);
        if chosen.is_none()
            && matches!(
                name,
                "intersection_points" | "intersects" | "shape_distance"
            )
        {
            shapes.reverse();
            chosen = lookup(&shapes);
            reverse = true;
        }
    }
    let Some(&(_, result, section)) = chosen else {
        let actual = values
            .iter()
            .map(|v| v.ty.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Diagnostic::new(format!(
            "{usage} の引数を確認してください。受け取った型は ({actual}) です"
        )));
    };
    let result = parse_type(result)?;
    scope.effects.geometry_sections.insert(section);
    let emit = |names: &[String]| {
        let mut args = names
            .iter()
            .enumerate()
            .map(|(i, n)| argument(n, &values[i].ty, roles[i]))
            .collect::<Vec<_>>();
        // Only re-order the already materialized arguments, never the expressions.
        if reverse {
            args.reverse();
        }
        format!("kuma_gen_geometry::{name}({})", args.join(", "))
    };
    if values.len() == 1 && values[0].lvalue {
        ordered_with_borrow(scope, values, result, true, emit)
    } else {
        snapshots(scope, values, result, emit)
    }
}

/// Dependency edges point to earlier sections. A single reverse walk finds
/// the transitive closure, and a forward walk emits stable definition order.
pub(super) fn render(selected: &BTreeSet<&'static str>) -> String {
    if selected.is_empty() {
        return String::new();
    }
    let mut needed = selected.clone();
    for &(name, requires, _) in runtime::SECTIONS.iter().rev() {
        if needed.contains(name) {
            needed.extend(requires.iter().copied());
        }
    }
    let mut fragments = vec!["namespace kuma_gen_geometry {"];
    for &(name, _, body) in runtime::SECTIONS {
        if needed.remove(name) {
            fragments.push(body);
        }
    }
    debug_assert!(needed.is_empty());
    fragments.push("}");
    fragments.join("\n")
}
