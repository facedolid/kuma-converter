//! Positional call expansion. Take each snapshot before evaluating the next
//! operand, even when a later operand writes to the original aggregate.
use super::{Checker, Result, capture, spread};
use crate::{
    Diagnostic, Type, call,
    functions::{Mode, Parameter},
    output,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_CALL_SPREAD")
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

// capture::builtin_name also includes geometry and v2-only free functions.
// Those extra names are not reserved for call_spread in cbcc10deff.
#[rustfmt::skip]
const EXTRA_NAMES: &[&str] = &[
    "accumulate", "acos", "apply_transform", "area", "asin", "atan", "atan2", "bit_length",
    "bounding_rectangle", "centroid", "circle", "circumcircle", "clear_bit", "closest_pair",
    "common_tangents", "compose_transform", "contains_point", "convex_hull", "cos", "cuboid",
    "direction_map4_xy", "graphical_print", "identity_transform", "incircle",
    "intersection_points", "intersects", "inverse_transform", "law_of_cosines_angle",
    "law_of_cosines_angle_deg", "law_of_cosines_side", "law_of_cosines_side_deg",
    "law_of_sines_angle", "law_of_sines_angle_deg", "law_of_sines_side", "law_of_sines_side_deg",
    "line", "line_coefficients", "minmax", "nonempty_subsets", "perimeter", "point_shape_distance",
    "polar_less", "polar_point", "polar_point_deg", "polar_sorted", "rectangle",
    "rotation_transform", "rotation_transform_deg", "scaling_transform", "segment",
    "segment_length", "set_bit", "shape_distance", "shear_transform", "sin", "sphere", "sqrt",
    "square", "subsets", "surface_area", "tan", "tangent_points", "to_polar", "to_polar_deg",
    "toggle_bit", "trace", "translation_transform", "volume", "wrap_grid",
];

fn reserved(name: &str) -> bool {
    capture::builtin_name(name) && !EXTRA_NAMES.contains(&name)
}

#[derive(Default)]
struct Arguments {
    lines: Vec<String>,
    types: Vec<Type>,
    args: Vec<(String, Mode)>,
    mutable: BTreeSet<String>,
}

impl Arguments {
    fn push(
        &mut self,
        scope: &mut Scope,
        ty: Type,
        expr: String,
        mode: Mode,
        snapshot: bool,
    ) -> Result<()> {
        let arg = scope.fresh("call_spread_arg");
        let kind = cpp(&ty)?;
        let decl = match (snapshot, mode) {
            (false, Mode::Ref) => format!("{kind}&"),
            (false, Mode::Const) => format!("const {kind}&"),
            _ => kind,
        };
        self.lines.push(format!("{decl} {arg} = {expr};"));
        self.types.push(ty);
        self.args.push((arg, mode));
        Ok(())
    }

    fn ordinary(
        &mut self,
        scope: &mut Scope,
        part: &Expr<'_>,
        source: Value,
        params: &[Option<Parameter>],
        guarded: &mut BTreeSet<String>,
    ) -> Result<()> {
        let param = parameter(params, self.types.len(), &source.ty);
        let mode = param.map_or(Mode::Value, |p| p.mode);
        source.ty.owned(false).map_err(|e| e.at(part.site))?;
        if mode != Mode::Value {
            let is_name = matches!(part.kind, E::Name(_));
            call::checked_arguments(
                scope,
                std::iter::once((param, false)),
                1,
                part.site,
                guarded,
                |_, _, _, _| {
                    Ok(call::Argument {
                        value: source.clone(),
                        location: part.site,
                        is_name,
                    })
                },
            )?;
            if mode == Mode::Ref {
                self.mutable.extend(source.origins.iter().cloned());
            } else if !source.origins.is_disjoint(&self.mutable) {
                return Err(
                    Diagnostic::new("const参照と変更可能な参照の所有元が重複しています")
                        .at(part.site),
                );
            }
            guarded.extend(source.origins);
        }
        self.push(scope, source.ty, source.code, mode, false)?;
        Ok(())
    }

    fn expand(
        &mut self,
        scope: &mut Scope,
        part: &Expr<'_>,
        source: Value,
        params: &[Option<Parameter>],
        suffix: &[Expr<'_>],
        records: &super::records::Records<'_>,
    ) -> Result<()> {
        let available = params.len().checked_sub(self.types.len());
        let dynamic = source.ty.name == "vec";
        let elements = match (source.ty.name.as_str(), source.ty.args.as_slice()) {
            ("pair" | "tuple", items) => items.to_vec(),
            ("array", [item, len]) => {
                let size = len
                    .name
                    .parse::<usize>()
                    .map_err(|_| unsupported("array size"))?;
                if available.is_none_or(|n| size > n) {
                    return Err(
                        error("固定長配列の要素数が展開先の残りの引数数を超えています")
                            .at(part.site),
                    );
                }
                vec![item.clone(); size]
            }
            ("vec", [item]) => {
                if suffix.iter().any(|p| matches!(p.kind, E::SpreadElement)) {
                    return Err(unsupported("multiple spreads after vec").at(part.site));
                }
                let size = available
                    .and_then(|n| n.checked_sub(suffix.len()))
                    .ok_or_else(|| {
                        error("展開後の要素の数と型を引数に揃えてください").at(part.site)
                    })?;
                vec![item.clone(); size]
            }
            _ => {
                return Err(
                    error("関数の引数には pair、tuple、固定長配列、vec を展開できます")
                        .with_hint(format!("指定された式の型は {} です。", source.ty))
                        .at(part.site),
                );
            }
        };
        let owner = scope.fresh("call_spread_source");
        let qualifier = if elements.is_empty() && !dynamic {
            "[[maybe_unused]] auto&&"
        } else {
            "auto&&"
        };
        self.lines
            .push(format!("{qualifier} {owner} = {};", source.code));
        if dynamic {
            self.lines.push(format!("if ({owner}.size() != {}) throw std::length_error(\"call spread: array length does not match parameter count\");", elements.len()));
        }
        for (index, ty) in elements.into_iter().enumerate() {
            let mode = parameter(params, self.types.len(), &ty).map_or(Mode::Value, |p| p.mode);
            if mode == Mode::Ref {
                return Err(error(
                    "展開した要素は変更可能な参照引数に渡せません。変数を個別に渡してください",
                )
                .at(part.site));
            }
            if !spread::storage(records, &ty)? {
                return Err(
                    error(format!("展開した引数の要素型には対応していません: {ty}")).at(part.site),
                );
            }
            let access = if dynamic {
                format!("{owner}[{index}]")
            } else {
                format!("std::get<{index}>({owner})")
            };
            self.push(scope, ty, access, mode, true)?;
        }
        Ok(())
    }

    fn validate(&self, params: &[Option<Parameter>]) -> Result<()> {
        if params.len() == self.types.len()
            && params
                .iter()
                .zip(&self.types)
                .all(|(p, t)| p.as_ref().is_none_or(|p| p.ty == *t))
        {
            return Ok(());
        }
        let targets = params
            .iter()
            .map(|p| {
                p.as_ref()
                    .map_or_else(|| "推論".to_string(), |p| p.ty.to_string())
            })
            .collect::<Vec<_>>()
            .join(", ");
        let actual = self
            .types
            .iter()
            .map(Type::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        Err(error(format!(
            "展開後の要素の数と型を引数 ({targets}) に揃えてください"
        ))
        .with_hint(format!("展開後の型は ({actual}) です。")))
    }
}

fn argument<'n, 'a>(part: &'n Expr<'a>) -> Result<(&'n Expr<'a>, bool)> {
    if matches!(part.kind, E::SpreadElement) {
        Ok((
            part.args
                .first()
                .ok_or_else(|| unsupported("spread operand"))?,
            true,
        ))
    } else {
        Ok((part, false))
    }
}

fn parameter<'p>(params: &'p [Option<Parameter>], i: usize, ty: &Type) -> Option<&'p Parameter> {
    params.get(i)?.as_ref().filter(|p| p.ty == *ty)
}

// Fixed arities allow a single dynamic vector to fill the remaining
// positions. Numeric overloads still run their ordinary type and range checks.
fn builtin_arity(name: &str) -> Option<usize> {
    Some(match name {
        "len" | "size" | "sum" | "sum_sq" | "sum_cu" | "is_prime" | "prime_factorize"
        | "divisors" | "divisor_count" | "divisor_sum" | "euler_phi" | "gcd_range" => 1,
        "min" | "max" | "gcd" | "lcm" | "ceil_div" | "floor_div" | "ipow" | "nth_root"
        | "exact_nth_root" | "primes_in_range" | "extended_gcd" | "nCr" | "nHr" | "nPr" => 2,
        "between" | "arith_sum" | "geom_sum" => 3,
        _ => return None,
    })
}

impl Checker<'_> {
    fn stage_parameters(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        params: &[Option<Parameter>],
        protected: &BTreeSet<String>,
    ) -> Result<(Arguments, BTreeSet<String>)> {
        let mut staged = Arguments::default();
        let mut guarded = protected.clone();
        for (position, part) in node.args.iter().enumerate() {
            let (expr, expand) = argument(part)?;
            let source = self.expr(scope, expr, None, &guarded)?;
            if !expand {
                staged.ordinary(scope, part, source, params, &mut guarded)?;
                continue;
            }
            staged.expand(
                scope,
                part,
                source,
                params,
                &node.args[position + 1..],
                &self.records,
            )?;
        }
        staged.validate(params)?;
        Ok((staged, guarded))
    }

    pub(super) fn spread_args(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::CallSpread {
            callee, keywords, ..
        } = &node.kind
        else {
            return Err(unsupported("spread call"));
        };
        let invalid =
            || error("... で呼び出せるのは名前付き関数、ローカルアロー、対応する組み込み関数です");
        let Some(symbol) = scope.find(name) else {
            if let Some(arity) = builtin_arity(name).filter(|_| keywords.is_empty()) {
                let (mut staged, guarded) =
                    self.stage_parameters(scope, node, &vec![None; arity], protected)?;
                let args = staged
                    .args
                    .into_iter()
                    .zip(staged.types)
                    .map(|((symbol, _), ty)| {
                        super::reference::resolved(*callee, Value::new(symbol, ty))
                    })
                    .collect();
                let call = Expr {
                    site: *callee,
                    kind: E::Call {
                        name,
                        method: false,
                        types: vec![],
                    },
                    args,
                };
                let result = self.expr(scope, &call, None, &guarded)?;
                let ret = if result.ty.name == "void" {
                    ""
                } else {
                    "return "
                };
                staged.lines.push(format!("{ret}{};", result.code));
                return Ok(Value::new(
                    format!("([&]() {{ {} }}())", staged.lines.join(" ")),
                    result.ty,
                ));
            }
            return match name {
                "print" => self.print_spread(scope, node, keywords, protected),
                "all_equal" | "any_equal" => {
                    let (lines, chunks) = self.stage_variadic(scope, node, name, protected)?;
                    self.equality_spread(scope, name, lines, chunks)
                }
                "YN" | "pr" | "println" | "print_fixed" | "inv_mod" | "pow_mod" | "mul_mod" => {
                    Err(unsupported("builtin spread"))
                }
                _ => Err(invalid()),
            };
        };
        if symbol.ty.name != "function" || reserved(name) {
            return Err(invalid());
        }
        let closure = self.closures.get(&symbol.code);
        let target = self
            .closures
            .named
            .get(&symbol.code)
            .copied()
            .unwrap_or(name);
        let params = if let Some(c) = &closure {
            c.annotations.clone()
        } else {
            self.functions
                .get(target)
                .ok_or_else(invalid)?
                .signature
                .params
                .iter()
                .cloned()
                .map(Some)
                .collect()
        };
        let (mut staged, guarded) = self.stage_parameters(scope, node, &params, protected)?;
        let (code, result) = if let Some(c) = closure {
            if params.iter().flatten().any(|p| p.mode == Mode::Ref) {
                return Err(unsupported("spread arrow ref"));
            }
            let (code, ty) = self.apply_callback(scope, &c, &staged.types, &guarded, None)?;
            (format!("({code})"), ty)
        } else {
            self.resolve(scope, target)?;
            let sig = &self.functions[target].signature;
            (
                sig.code.clone(),
                sig.result
                    .clone()
                    .ok_or_else(|| unsupported("spread result"))?,
            )
        };
        let ret = if result.name == "void" { "" } else { "return " };
        let args = staged
            .args
            .into_iter()
            .map(|(arg, mode)| {
                if mode == Mode::Value {
                    format!("std::move({arg})")
                } else {
                    arg
                }
            })
            .collect::<Vec<_>>();
        staged
            .lines
            .push(format!("{ret}{code}({});", args.join(", ")));
        scope.record_use(name, *callee);
        Ok(Value::new(
            format!("([&]() {{ {} }}())", staged.lines.join(" ")),
            result,
        ))
    }

    fn stage_variadic(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        callee: &str,
        protected: &BTreeSet<String>,
    ) -> Result<(Vec<String>, Vec<super::compare_values::Chunk>)> {
        let mut lines = Vec::new();
        let mut chunks = Vec::new();
        for part in &node.args {
            let (arg, spread) = argument(part)?;
            let source = self.expr(scope, arg, None, protected)?;
            source.ty.owned(false).map_err(|e| e.at(part.site))?;
            let name = scope.fresh("variadic_spread_source");
            let mut qualifier = "";
            match (spread, source.ty.name.as_str(), source.ty.args.as_slice()) {
                (false, _, _) => chunks.push((name.clone(), source.ty.clone(), false)),
                (true, "array", [_, n]) if n.name == "0" => qualifier = "[[maybe_unused]] ",
                (true, "array" | "vec", [_, ..]) => {
                    chunks.push((name.clone(), source.ty.clone(), true))
                }
                (true, "pair" | "tuple", items) => {
                    for (i, t) in items.iter().enumerate() {
                        chunks.push((format!("std::get<{i}>({name})"), t.clone(), false));
                    }
                }
                _ => {
                    return Err(error(format!(
                        "{callee} の引数には pair、tuple、固定長配列、vec を展開できます"
                    ))
                    .at(part.site));
                }
            }
            lines.push(format!(
                "{qualifier}{} {name} = {};",
                cpp(&source.ty)?,
                source.code
            ));
        }
        Ok((lines, chunks))
    }

    fn print_spread(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        keywords: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (mut lines, chunks) = self.stage_variadic(scope, node, "print", protected)?;
        let emit = scope.fresh("print_spread_emit");
        let mut output = Vec::new();
        for (expr, ty, many) in chunks {
            let ty = if many { ty.args[0].clone() } else { ty };
            output::check(&ty, false)?;
            scope.effects.uses_struct_format |= self.records.describes(&ty, false);
            output.push(if many {
                format!("for (const auto& item : {expr}) {emit}(item);")
            } else {
                format!("{emit}({expr});")
            });
        }
        let options = scope.fresh("print_spread_options");
        lines.push(format!("::kuma_rt::PrintOptions {options};"));
        for (key, val) in self.output_options(scope, keywords, protected)? {
            lines.push(format!("{options}.{key} = {};", val.code));
        }
        lines.push(format!(
            "::kuma_rt::print_with({options}, [&]([[maybe_unused]] const auto& {emit}) {{ {} }});",
            output.join(" ")
        ));
        Ok(Value::new(
            format!("([&]() {{ {} }}())", lines.join(" ")),
            Type::named("void"),
        ))
    }
}
