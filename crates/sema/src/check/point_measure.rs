//! Exact integer products and shape-preserving point measures.
use super::{
    Checker, Coordinates, Location, Result, Scope, Type, Value, bind_ordered, cpp, infer, runtime,
};
use crate::Diagnostic;

pub(super) fn measure(name: &str) -> bool {
    matches!(
        name,
        "manhattan_distance"
            | "euclidean_distance"
            | "euclidean_distance_squared"
            | "dot_product"
            | "cross_product2d"
            | "cross_product3d"
    )
}

pub(super) fn validate_arity(name: &str, n: usize) -> (bool, String) {
    let ok = match name {
        "cross_product2d" => matches!(n, 2 | 3 | 4 | 6),
        "cross_product3d" => matches!(n, 2 | 6),
        _ => matches!(n, 2 | 4 | 6),
    };
    let text = if name == "cross_product2d" {
        format!("{name}(a, b)、{name}(origin, a, b)、または2次元の座標を2組か3組")
    } else {
        format!("{name}(a, b) または2点の座標")
    };
    (ok, format!("{text} の形式で指定してください"))
}

fn metric_type(name: &str, coords: &Coordinates<'_>) -> Result<Type> {
    let t = &coords.scalars;
    if matches!(name, "euclidean_distance" | "vector_norm") {
        return Ok(Type::named("ld"));
    }
    if t.iter().all(Type::is_integer) {
        let small = name == "manhattan_distance" && t.iter().all(|t| t.name == "i32");
        return Ok(Type::named(if small { "i32" } else { "i64" }));
    }
    if t.iter().any(|t| t.is_integer() && !t.is_number()) {
        return Ok(Type::named("ld"));
    }
    infer::common_type(t)
}

/// Expand det(b-a,p-a) into original-coordinate products to avoid signed
/// overflow when the difference between two coordinates does not fit in i128.
pub(super) fn orientation(
    lines: &mut Vec<String>,
    helper: &str,
    total: &str,
    origin: bool,
    axes: (usize, usize),
    coordinate: impl Fn(usize, usize) -> String,
) {
    let (x, y) = axes;
    lines.push(format!("{helper} {total};"));
    for (l, r) in [(0, 1), (1, 2), (2, 0)]
        .into_iter()
        .take(if origin { 3 } else { 1 })
    {
        lines.push(format!(
            "{total}.add_product({}, {}, false);",
            coordinate(l, x),
            coordinate(r, y)
        ));
        lines.push(format!(
            "{total}.add_product({}, {}, true);",
            coordinate(l, y),
            coordinate(r, x)
        ));
    }
}

impl Checker<'_> {
    pub(super) fn point_product(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(
            scope,
            site,
            "point_product_sum",
            "point_product_sum",
            runtime::product_sum,
        )
    }

    pub(super) fn norm(
        &mut self,
        scope: &mut Scope,
        site: Location,
        name: &str,
        values: &[Value],
    ) -> Result<Value> {
        let coords = Coordinates::new(name, values, 1)?;
        if coords.scalars.is_empty() || !coords.scalars.iter().all(Type::is_numeric) {
            return Err(Diagnostic::new(format!(
                "{name} の座標は整数・f64・ld にしてください"
            )));
        }
        let squared = name == "vector_norm_squared";
        let result = metric_type(name, &coords)?;
        let target = cpp(&result)?;
        let exact = result.is_integer().then(|| self.point_product(scope, site));
        bind_ordered(scope, values, result, false, |scope, ns| {
            let total = scope.fresh("norm");
            let mut lines = vec![if let Some(helper) = &exact {
                format!("{helper} {total};")
            } else {
                format!("{target} {total} = 0;")
            }];
            let sequence = matches!(coords.shape, "vec" | "array");
            let parts = if sequence {
                let coord = scope.fresh("coordinate");
                lines.push(format!("for (const auto& {coord} : {}) {{", ns[0]));
                vec![coord]
            } else {
                (0..coords.dimension)
                    .map(|i| coords.coord(ns, 0, i))
                    .collect()
            };
            for part in parts {
                if !squared {
                    lines.push(format!(
                        "{total} = std::hypot({total}, static_cast<long double>({part}));"
                    ));
                    continue;
                }
                let x = scope.fresh("norm_value");
                if let Some(helper) = &exact {
                    lines.push(format!("const auto {x} = {helper}::coordinate({part});"));
                    lines.push(format!("{total}.add_product({x}, {x}, false);"));
                } else {
                    lines.push(format!("const auto {x} = static_cast<{target}>({part});"));
                    lines.push(format!("{total} += {x} * {x};"));
                }
            }
            if sequence {
                lines.push("}".into());
            }
            let ret = if exact.is_some() {
                format!("{total}.as_i64(\"{name}: result out of range\")")
            } else {
                total
            };
            format!("([&]() {{ {} return {ret}; }}())", lines.join(" "))
        })
    }

    pub(super) fn point_measure(
        &mut self,
        scope: &mut Scope,
        site: Location,
        name: &str,
        values: &[Value],
    ) -> Result<Value> {
        let cross = match name {
            "cross_product2d" => 2,
            "cross_product3d" => 3,
            _ => 0,
        };
        let origin = cross == 2 && matches!(values.len(), 3 | 6);
        let c = Coordinates::new(name, values, if origin { 3 } else { 2 })?;
        if cross != 0 && c.shape != "vec" && c.dimension != cross {
            return Err(Diagnostic::new(format!(
                "{name} には{cross}次元の座標を指定してください"
            )));
        }
        if c.scalars.is_empty() {
            return Err(Diagnostic::new(format!(
                "{name} の座標は空でなく、同じ次元にしてください"
            )));
        }
        c.validate(name)?;
        let result = metric_type(name, &c)?;
        let integer = result.is_integer();
        let target = cpp(&result)?;
        let work = if integer { "::u128" } else { target.as_str() };
        let message = format!("\"{name}: result out of range\"");
        if cross != 0 {
            let output = if cross == 2 {
                result.clone()
            } else {
                match c.shape {
                    "vec" => Type::new("vec", vec![result.clone()]),
                    "array" | "Point" => Type::new(c.shape, vec![result.clone(), Type::named("3")]),
                    _ => Type::new("tuple", vec![result.clone(); 3]),
                }
            };
            let out = cpp(&output)?;
            return bind_ordered(scope, values, output, false, |scope, ns| {
                let mut lines = Vec::new();
                if c.shape == "vec" {
                    let test = ns
                        .iter()
                        .map(|n| format!("{n}.size() != {cross}"))
                        .collect::<Vec<_>>()
                        .join(" || ");
                    let word = if cross == 2 { "two" } else { "three" };
                    lines.push(format!("if ({test}) throw std::invalid_argument(\"{name}: expected {word}-dimensional coordinates\");"));
                }
                let exact = integer.then(|| self.point_product(scope, site));
                let mut components = Vec::new();
                let axes = if cross == 2 {
                    &[(0, 1)][..]
                } else {
                    &[(1, 2), (2, 0), (0, 1)][..]
                };
                for &(a, b) in axes {
                    let det = scope.fresh("cross");
                    if let Some(key) = &exact {
                        orientation(&mut lines, key, &det, origin, (a, b), |k, i| {
                            format!("{key}::coordinate({})", c.coord(ns, k, i))
                        });
                        components.push(format!("{det}.as_i64({message})"));
                    } else {
                        let wide =
                            origin && c.scalars.iter().any(|t| t.is_integer() && !t.is_number());
                        let diff = wide.then(|| self.point_difference(scope, site));
                        let axis = |k: usize, i| {
                            let cast =
                                |side| format!("static_cast<{work}>({})", c.coord(ns, side, i));
                            if let Some(d) = &diff {
                                format!("{d}({}, {})", c.coord(ns, k + 1, i), c.coord(ns, 0, i))
                            } else if origin {
                                format!("({} - {})", cast(k + 1), cast(0))
                            } else {
                                cast(k)
                            }
                        };
                        lines.push(format!(
                            "const auto {det} = {} * {} - {} * {};",
                            axis(0, a),
                            axis(1, b),
                            axis(0, b),
                            axis(1, a)
                        ));
                        components.push(format!("static_cast<{target}>({det})"));
                    }
                }
                let ret = if cross == 2 {
                    components.remove(0)
                } else {
                    format!("{out}{{{}}}", components.join(", "))
                };
                format!("([&]() {{ {} return {ret}; }}())", lines.join(" "))
            });
        }
        let dot = name == "dot_product";
        let squared = name == "euclidean_distance_squared";
        let euclidean = name == "euclidean_distance";
        let sequence = matches!(c.shape, "vec" | "array");
        let double = result.name == "f64";
        bind_ordered(scope, values, result, false, |scope, ns| {
            let exact = (dot && integer).then(|| self.point_product(scope, site));
            let total = scope.fresh(if dot { "dot" } else { "distance" });
            let mut lines = vec![if let Some(exact) = &exact {
                format!("{exact} {total};")
            } else {
                format!("{work} {total} = 0;")
            }];
            let diff = (!dot && !double).then(|| self.point_difference(scope, site));
            let index = sequence.then(|| scope.fresh("axis"));
            if let Some(i) = &index {
                if c.shape == "vec" {
                    lines.push(format!("if ({}.size() != {}.size()) throw std::invalid_argument(\"{name}: coordinate lengths differ\");",ns[0],ns[1]));
                }
                lines.push(format!(
                    "for (std::size_t {i} = 0; {i} < {}.size(); ++{i}) {{",
                    ns[0]
                ));
            }
            for axis in 0..if sequence { 1 } else { c.dimension } {
                let [a, b] = [0, 1].map(|k| {
                    index
                        .as_ref()
                        .map_or_else(|| c.coord(ns, k, axis), |i| format!("{}[{i}]", ns[k]))
                });
                if dot {
                    lines.push(if let Some(key)=&exact{format!("{total}.add_product({key}::coordinate({a}), {key}::coordinate({b}), false);")}
                    else{format!("{total} += static_cast<{work}>({a}) * static_cast<{work}>({b});")});
                    continue;
                }
                let delta = scope.fresh("delta");
                if integer {
                    let helper = diff.as_ref().unwrap();
                    lines.push(format!(
                        "const auto {delta} = {helper}<true>({a}, {b}, {message});"
                    ));
                    let remaining = format!(
                        "static_cast<::u128>(std::numeric_limits<{target}>::max()) - {total}"
                    );
                    let test = if squared {
                        format!("{delta} != 0 && {delta} > ({remaining}) / {delta}")
                    } else {
                        format!("{delta} > {remaining}")
                    };
                    lines.push(format!("if ({test}) throw std::overflow_error({message});"));
                } else {
                    let value = if let Some(d) = &diff {
                        format!("{d}({a}, {b})")
                    } else {
                        format!("static_cast<{work}>({a}) - static_cast<{work}>({b})")
                    };
                    lines.push(format!("const auto {delta} = {value};"));
                }
                lines.push(if euclidean {
                    format!("{total} = std::hypot({total}, static_cast<long double>({delta}));")
                } else if squared {
                    format!("{total} += {delta} * {delta};")
                } else if integer {
                    format!("{total} += {delta};")
                } else {
                    format!("{total} += std::abs({delta});")
                });
            }
            if sequence {
                lines.push("}".into());
            }
            let ret = if exact.is_some() {
                format!("{total}.as_i64({message})")
            } else {
                format!("static_cast<{target}>({total})")
            };
            format!("([&]() {{ {} return {ret}; }}())", lines.join(" "))
        })
    }
}
