//! Three-point classification and projection. Mixed packed forms are allowed.
use super::{Checker, Location, Result, Scope, Type, Value, cpp, measures, order, snapshots};
use crate::Diagnostic;

fn orientation(integer: bool, helper: &str, labels: &[&str; 6]) -> String {
    if !integer {
        return format!(
            "const auto dx = {helper}(bx, ax), dy = {helper}(by, ay), ex = {helper}(px, ax), ey = {helper}(py, ay); \
             const auto ab2 = dx * dx + dy * dy, ap2 = ex * ex + ey * ey; \
             const auto scale = 1 + std::sqrt(ab2) + std::sqrt(ap2); const auto scale2 = scale * scale; \
             if (!std::isfinite(scale2)) throw std::overflow_error(\"ccw: scale out of range\"); \
             const auto eps = ::EPS * scale2, side = dx * ey - dy * ex; \
             if (side > eps) return 1; if (side < -eps) return -1; \
             if (dx * ex + dy * ey < -eps) return 2; return ab2 + eps < ap2 ? -2 : 0;"
        );
    }
    let mut lines = labels
        .iter()
        .map(|v| format!("const auto {v}_key = {helper}::coordinate({v});"))
        .collect::<Vec<_>>();
    measures::orientation(&mut lines, helper, "side", true, (0, 1), |i, j| {
        format!("{}_key", labels[2 * i + j])
    });
    lines.push("if (const int sign = side.sign()) return sign; \
        if (ax_key == bx_key && ay_key == by_key) return ax_key == px_key && ay_key == py_key ? 0 : -2; \
        const bool use_x = ax_key != bx_key; \
        const auto a = use_x ? ax_key : ay_key, b = use_x ? bx_key : by_key, p = use_x ? px_key : py_key; \
        const bool ascending = a < b; if (ascending ? p < a : a < p) return 2; \
        return (ascending ? b < p : p < b) ? -2 : 0;".into());
    lines.join(" ")
}

fn projection(difference: &str, frame: &str, ty: &str, name: Option<&str>) -> String {
    let (capture, nonfinite, overflow) = if let Some(n) = name {
        (
            "",
            format!("\"{n}: non-finite projection\""),
            format!("\"{n}: result out of range\""),
        )
    } else {
        ("nonfinite", "nonfinite".into(), "overflow".into())
    };
    let mut code = format!(
        "long double x = ax, y = ay; const long double dx = {difference}(bx, ax), dy = {difference}(by, ay); \
         if (dx != 0 || dy != 0) {{ const long double ex = {difference}(px, ax), ey = {difference}(py, ay); \
         const auto ab = [&](std::size_t i) {{ return i == 0 ? dx : dy; }}; \
         const auto ap = [&](std::size_t i) {{ return i == 0 ? ex : ey; }}; \
         const auto fail = [{capture}] {{ throw std::overflow_error({nonfinite}); }}; \
         const auto [scale, projection] = {frame}(2, ab, ap, fail); \
         x = std::fma(projection, dx / scale, x); y = std::fma(projection, dy / scale, y); }} "
    );
    if name.is_none() {
        code.push_str("if constexpr (Reflect) { ");
    }
    if name != Some("projection_point") {
        code.push_str("x = std::fma(2.0L, x, -static_cast<long double>(px)); y = std::fma(2.0L, y, -static_cast<long double>(py)); ");
    }
    if name.is_none() {
        code.push_str("} ");
    }
    code + &format!(
        "if (!std::isfinite(x) || !std::isfinite(y)) throw std::overflow_error({overflow}); return {ty}{{x, y}};"
    )
}

impl Checker<'_> {
    pub(super) fn point_plane_operation(
        &mut self,
        scope: &mut Scope,
        site: Location,
        name: &str,
        values: &[Value],
    ) -> Result<Value> {
        let packed = values.len() == 3;
        let mut fields = Vec::new();
        for v in values {
            if packed {
                fields.extend(order::coordinates(&v.ty).ok_or_else(|| {
                    Diagnostic::new(format!("{name} の点には2次元の座標を指定してください"))
                })?);
            } else {
                fields.push(&v.ty);
            }
        }
        if fields.iter().any(|t| !t.is_numeric()) {
            return Err(Diagnostic::new(format!(
                "{name} の座標には 整数・f64・ld を指定してください"
            )));
        }
        let integer = fields.iter().all(|t| t.is_integer());
        let (ty, labels, body) = if name == "ccw" {
            let helper = if integer {
                self.point_product(scope, site)
            } else {
                self.point_difference(scope, site)
            };
            let labels = ["ax", "ay", "bx", "by", "px", "py"];
            (
                Type::named("i32"),
                labels,
                orientation(integer, &helper, &labels),
            )
        } else {
            let diff = self.point_difference(scope, site);
            let frame = self.projection_frame(scope, site);
            scope.effects.uses_point = true;
            let ty = Type::new("Point", vec![Type::named("ld"), Type::named("2")]);
            let target = cpp(&ty)?;
            let labels = ["px", "py", "ax", "ay", "bx", "by"];
            let body = if self.share_projection {
                let id = "kuma_gen_project_point";
                self.define_helper(site,id.into(),id.into(),|id|{
                    let core=projection(&diff,&frame,&target,None);
                    format!("template<bool Reflect> static auto {id}(auto px, auto py, auto ax, auto ay, auto bx, auto by, const char* nonfinite, const char* overflow) {{ {core} }}")
                });
                let reflect = name == "reflection_point";
                format!(
                    "return {id}<{reflect}>({},\"{name}: non-finite projection\",\"{name}: result out of range\");",
                    labels.join(",")
                )
            } else {
                projection(&diff, &frame, &target, Some(name))
            };
            (ty, labels, body)
        };
        let call = snapshots(scope, values, ty, |ns| {
            let mut checks = Vec::new();
            let mut parts = Vec::new();
            for (n, v) in ns.iter().zip(values) {
                if packed {
                    if v.ty.name == "vec" {
                        checks.push(format!("if ({n}.size() != 2) throw std::invalid_argument(\"{name}: expected two-dimensional points\");"));
                    }
                    parts.extend(order::access(&v.ty, n));
                } else {
                    parts.push(n.clone());
                }
            }
            checks.extend(
                labels
                    .iter()
                    .zip(parts)
                    .map(|(l, x)| format!("const auto {l} = {x};")),
            );
            if !integer {
                let finite = labels
                    .iter()
                    .map(|v| format!("std::isfinite(static_cast<long double>({v}))"))
                    .collect::<Vec<_>>()
                    .join(" && ");
                checks.push(format!("if (!({finite})) throw std::domain_error(\"{name}: coordinates must be finite\");"));
            }
            format!("([&]() {{ {} {body} }}())", checks.join(" "))
        })?;
        if name != "ccw" && !self.probing && self.options.optimize {
            self.projection_sites.push(call.code.clone());
        }
        Ok(call)
    }
}
