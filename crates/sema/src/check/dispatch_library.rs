//! Provider-backed calls. Probe a method only when its receiver is known,
//! after resolving user functions and records in the main call checker.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::{key_supported, nested_check, ordered_keys},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn vector(item: Type) -> Type {
    Type::new("vec", vec![item])
}

fn receiver<'a>(scope: &'a Scope, node: &'a Expr<'_>) -> Option<&'a str> {
    if super::matrix::matrix_receiver(scope, node) {
        return Some("matrix");
    }
    match &node.kind {
        E::Name(name) => Some(&scope.find(name)?.ty.name),
        E::Resolved(value) => Some(&value.0.ty.name),
        E::Call {
            name,
            method: false,
            ..
        } if scope.find(name).is_none() => Some(name),
        _ => None,
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let E::Call { name, method, .. } = node.kind else {
        return false;
    };
    if !method {
        return super::dispatch_matrix::operator(name)
            || matches!(
                name,
                "matrix"
                    | "gauss_jordan"
                    | "coordinate_compressor"
                    | "interval_set"
                    | "in_mset"
                    | "in_mmap"
                    | "subset_sum_counter"
            );
    }
    matches!(
        (node.args.first().and_then(|e| receiver(scope, e)), name),
        (Some("matrix"), "get")
            | (Some("coordinate_compressor"), "values" | "size")
            | (
                Some("multimap" | "multiset" | "in_mmap" | "in_mset"),
                "size" | "empty"
            )
            | (Some("unordered_set"), "insert" | "contains")
            | (
                Some("interval_set"),
                "contains" | "insert" | "erase" | "intersects"
            )
            | (
                Some("subset_sum_counter"),
                "count" | "add" | "erase" | "target"
            )
    )
}

pub(super) fn matrix_binary(scope: &mut Scope, op: &str, a: Value, b: Value) -> Result<Value> {
    if a.ty != b.ty {
        return Err(Diagnostic::new("行列の要素型を揃えてください"));
    }
    let element = &a.ty.args[0];
    if !element.is_numeric() && !element.is_modint() {
        return Err(Diagnostic::new(
            "行列の演算には数値またはmodintを使ってください",
        ));
    }
    let dynamic = element.name == "dynamic_modint";
    let routine = match op {
        "*" => "matrix_product",
        "+" => "matrix_add<false>",
        "-" => "matrix_add<true>",
        _ => return Err(unsupported(op)),
    };
    scope.effects.header_features.insert(HeaderFeature::Matrix);
    let ty = a.ty.clone();
    super::dispatch_matrix::operator_call(
        scope,
        &[a, b],
        ty,
        &format!("kuma_shaped_{routine}"),
        dynamic,
        true,
        false,
    )
}

fn negative(ty: &Type, var: &str) -> String {
    if ty.name.starts_with('i') {
        format!("{var} < 0 || ")
    } else {
        String::new()
    }
}

impl Checker<'_> {
    pub(super) fn matrix_rows(
        &mut self,
        scope: &mut Scope,
        source: Option<&Expr<'_>>,
        explicit: Option<Type>,
        gaussian: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = if gaussian { "f64" } else { "i64" };
        let element = explicit.clone().unwrap_or_else(|| Type::named(default));
        let Some(arg) = source else {
            self.matrix_element(&element)?;
            let ty = Type::new("matrix", vec![element]);
            scope.effects.annotation(&ty);
            return Ok(Value::new(format!("{}{{}}", cpp(&ty)?), ty));
        };
        let empty = matches!(arg.kind, E::Array) && arg.args.iter().all(empty_array);
        let expected = (explicit.is_some() || empty).then(|| vector(vector(element)));
        let source = self.expr(scope, arg, expected.as_ref(), protected)?;
        let Some(row) = source.ty.args.first().filter(|_| source.ty.name == "vec") else {
            if !gaussian && source.ty.loop_element().is_err() {
                return Err(Diagnostic::new(
                    "matrix には行を並べた配列、同じ型の行列、または行数と列数を指定してください",
                )
                .at(arg.site));
            }
            return Err(unsupported("matrix rows"));
        };
        let Some(item) = row.args.first().filter(|_| row.name == "vec") else {
            // Other iterable rows require a copy. A scalar cannot form a row.
            if !gaussian && row.loop_element().is_err() {
                return Err(
                    Diagnostic::new("matrix の各行には走査できる列を使ってください").at(arg.site),
                );
            }
            return Err(unsupported("matrix row"));
        };
        if explicit.as_ref().is_some_and(|t| t != item) {
            return Err(Diagnostic::new("matrix の型引数と要素型を揃えてください").at(arg.site));
        }
        let dynamic = !gaussian && self.matrix_element(item)?;
        if gaussian && !matches!(item.name.as_str(), "f64" | "ld") {
            return Err(Diagnostic::new(
                "gauss_jordan には対応する数値型の行の列または matrix を渡してください",
            )
            .at(arg.site));
        }
        let result = Type::new(
            if gaussian {
                "gauss_jordan_result"
            } else {
                "matrix"
            },
            vec![item.clone()],
        );
        let ty = cpp(item)?;
        scope.effects.annotation(&result);
        ordered_with_borrow(scope, &[source], result, true, |ns| {
            if gaussian {
                format!(
                    "::ac_detail::matrix::kuma_gauss_jordan<{ty}>({}, -1LL, ::EPS)",
                    ns[0]
                )
            } else {
                super::matrix::checked(
                    dynamic,
                    &ns[0],
                    format!("::ac_detail::matrix::make_kuma_matrix<{ty}>({})", ns[0]),
                )
            }
        })
    }

    pub(super) fn dispatch_library(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call {
            name,
            types,
            method,
        } = &node.kind
        else {
            unreachable!()
        };
        let args = node.args.as_slice();
        if !*method && matches!(*name, "in_mset" | "in_mmap") {
            return self.multi_input(scope, node, name, types, protected);
        }
        if *method {
            // The earlier dictionary projection probe consumes one set of
            // temporary names before coordinate_compressor.values() matches.
            let probes = u64::from(
                (*name == "values" && handles(scope, node))
                    || (matches!(*name, "size" | "empty")
                        && matches!(
                            receiver(scope, &args[0]),
                            Some("multimap" | "multiset" | "in_mmap" | "in_mset")
                        )),
            );
            let owner = self.receiver_with_probes(scope, node, &args[0], protected, probes)?;
            let args = &args[1..];
            let invalid = || {
                Diagnostic::new(format!(
                    "{} の {name} の引数を確認してください",
                    owner.ty.name
                ))
            };
            if !types.is_empty() {
                return Err(invalid());
            }
            let mut guarded = protected.clone();
            guarded.extend(owner.origins.iter().cloned());
            return match owner.ty.name.as_str() {
                "matrix" => {
                    let [row, col] = args else {
                        return Err(invalid());
                    };
                    let ty = owner.ty.args[0].clone();
                    let element = cpp(&ty)?;
                    let mut values = vec![owner];
                    for arg in [row, col] {
                        let index = self.expr(scope, arg, None, &guarded)?;
                        if !index.ty.is_integer() {
                            return Err(Diagnostic::new("matrix の添字には整数を使ってください")
                                .at(arg.site));
                        }
                        values.push(snapshot(index)?);
                    }
                    scope.effects.add("STOCK_VECTOR_INDEX");
                    ordered_keys(scope, &values, ty, true, |scope, ns| {
                        let i = scope.fresh("matrix_row");
                        let j = scope.fresh("matrix_column");
                        let (m, r, c) = (&ns[0], &ns[1], &ns[2]);
                        format!(
                            "([&]() {{ const auto {i} = ::kuma_rt::checked_vector_index({r}, {m}.rows, false, \"matrix: invalid index\"); const auto {j} = ::kuma_rt::checked_vector_index({c}, {m}.cols, false, \"matrix: invalid index\"); return static_cast<{element}>({m}.at(static_cast<int>({i}), static_cast<int>({j}))); }}())"
                        )
                    })
                }
                "multimap" | "multiset" => {
                    if !args.is_empty() {
                        return Err(invalid());
                    }
                    let (ty, cast) = if *name == "size" {
                        ("i64", "long long")
                    } else {
                        ("bool", "bool")
                    };
                    ordered_with_borrow(scope, &[owner], Type::named(ty), true, |ns| {
                        format!(
                            "([&]() {{ return static_cast<{cast}>({}.{name}()); }}())",
                            ns[0]
                        )
                    })
                }
                "coordinate_compressor" => {
                    if !args.is_empty() {
                        return Err(invalid());
                    }
                    let recv = scope.fresh("coordinate_compressor");
                    let (result, call) = if *name == "values" {
                        let vec = vector(owner.ty.args[0].clone());
                        let get = format!("{}({recv}.values())", cpp(&vec)?);
                        (vec, get)
                    } else {
                        (Type::named("i32"), format!("{recv}.size()"))
                    };
                    let inner = ordered_with_borrow(scope, &[], result.clone(), true, |_| call)?;
                    Ok(Value::new(
                        format!(
                            "([&]() {{ auto&& {recv} = {}; return {}; }}())",
                            owner.code, inner.code
                        ),
                        result,
                    ))
                }
                "unordered_set" => {
                    let [arg] = args else { return Err(invalid()) };
                    let insert = *name == "insert";
                    if insert {
                        owner.writable_in(scope, protected)?;
                        scope.effects.header_features.insert(HeaderFeature::Hash);
                    }
                    let key = &owner.ty.args[0];
                    let value = self
                        .expr(scope, arg, Some(key), &guarded)?
                        .convert(key, Context::Implicit)
                        .map_err(|e| e.at(arg.site))?;
                    ordered_with_borrow(
                        scope,
                        &[owner, snapshot(value)?],
                        Type::named("bool"),
                        true,
                        |ns| {
                            let (s, x) = (&ns[0], &ns[1]);
                            let action = if insert {
                                format!(
                                    "::ac_detail::algorithm::check_hash_key_growth<true>({s}, {x}); return static_cast<bool>({s}.emplace({x}).second)"
                                )
                            } else {
                                format!("return static_cast<bool>({s}.contains({x}))")
                            };
                            format!(
                                "([&]() {{ ::ac_detail::validate_ordered_finite({x}); {action}; }}())"
                            )
                        },
                    )
                }
                "interval_set" => {
                    if !(args.len() == 2 || *name == "contains" && args.len() == 1) {
                        return Err(invalid());
                    }
                    let mutating = matches!(*name, "insert" | "erase");
                    if mutating {
                        owner.writable_in(scope, protected)?;
                    }
                    let endpoint = owner
                        .ty
                        .args
                        .first()
                        .cloned()
                        .unwrap_or_else(|| Type::named("i64"));
                    let result = if mutating {
                        owner
                            .ty
                            .args
                            .get(1)
                            .cloned()
                            .unwrap_or_else(|| Type::named("i64"))
                    } else {
                        Type::named("bool")
                    };
                    let mut values = vec![owner];
                    for arg in args {
                        let v = self.expr(scope, arg, None, &guarded)?;
                        if !v.ty.is_integer() {
                            return Err(Diagnostic::new("interval_set の端点は整数にしてください"));
                        }
                        if let Some(n) = v.integer
                            && matches!(v.ty.name.as_str(), "i32" | "i64")
                            && match endpoint.name.as_str() {
                                "i32" => i32::try_from(n).is_err(),
                                "u32" => u32::try_from(n).is_err(),
                                "u64" => u64::try_from(n).is_err(),
                                _ => false,
                            }
                        {
                            return Err(Diagnostic::new(format!(
                                "interval_set の端点が {endpoint} の範囲外です"
                            ))
                            .at(arg.site));
                        }
                        values.push(snapshot(v)?);
                    }
                    let target = cpp(&endpoint)?;
                    ordered_with_borrow(scope, &values, result, true, |ns| {
                        let ends=values[1..].iter().zip(&ns[1..]).map(|(v,n)| if v.ty==endpoint {n.clone()} else {format!("::ac_detail::algorithm::checked_interval_endpoint<{target}>({n})")}).collect::<Vec<_>>();
                        format!("{}.{name}({})", ns[0], ends.join(", "))
                    })
                }
                "subset_sum_counter" => {
                    if args.len() != usize::from(*name != "target") {
                        return Err(invalid());
                    }
                    if *name == "target" {
                        return ordered_with_borrow(
                            scope,
                            &[owner],
                            Type::named("i32"),
                            true,
                            |ns| format!("{}.target()", ns[0]),
                        );
                    }
                    let mutating = *name != "count";
                    if mutating {
                        owner.writable_in(scope, protected)?;
                    }
                    let value = self.expr(scope, &args[0], None, &guarded)?;
                    if !value.ty.is_integer() {
                        return Err(Diagnostic::new(
                            "subset_sum_counter の値と和は整数にしてください",
                        ));
                    }
                    let checked = *name == "add" && owner.ty.args[0].is_integer();
                    let result = if mutating {
                        Type::named("void")
                    } else {
                        owner.ty.args[0].clone()
                    };
                    let values = [owner, value];
                    ordered_with_borrow(scope, &values, result, true, |ns| {
                        let (s, x) = (&ns[0], &ns[1]);
                        let below = if mutating {
                            format!("{x} < 1 || ")
                        } else {
                            negative(&values[1].ty, x)
                        };
                        let index = format!("static_cast<int>({x})");
                        let call = if checked {
                            format!("kuma_checked_subset_sum_add({s}, {index})")
                        } else {
                            format!(
                                "{}{s}.{name}({index})",
                                if mutating { "" } else { "return " }
                            )
                        };
                        format!(
                            "([&]() {{ if ({below}{x} > {s}.target()) throw std::out_of_range(\"subset_sum_counter: value or sum out of range\"); {call}; }}())"
                        )
                    })
                }
                _ => Err(unsupported(name)),
            };
        }
        // Identity returns a matrix even though its constructor has a different name.
        let hint =
            hint.filter(|t| t.name == *name || (*name == "matrix_identity" && t.name == "matrix"));
        if *name == "interval_set" {
            if !args.is_empty() || types.len() > 2 {
                return Err(Diagnostic::new(
                    "interval_set<T[, Count]>() と書いてください",
                ));
            }
            let ty = if types.is_empty() {
                hint.cloned().unwrap_or_else(|| Type::named(*name))
            } else {
                parse_type(&format!("interval_set<{}>", types.join(",")))?
            };
            scope.effects.annotation(&ty);
            return Ok(Value::new(format!("{}()", cpp(&ty)?), ty));
        }
        if super::dispatch_matrix::operator(name) {
            return self.matrix_operator(scope, name, args, types, hint, protected);
        }
        if types.len() > 1 {
            return Err(unsupported(name));
        }
        let explicit = types
            .first()
            .map(|s| parse_type(s))
            .transpose()?
            .or_else(|| hint?.args.first().cloned());
        match *name {
            "matrix" | "gauss_jordan" => {
                let gaussian = *name == "gauss_jordan";
                if gaussian && (explicit.is_some() || args.len() != 1) || args.len() > 1 {
                    return Err(unsupported(name));
                }
                self.matrix_rows(scope, args.first(), explicit, gaussian, protected)
            }
            "coordinate_compressor" => {
                if args.len() > 1 {
                    return Err(Diagnostic::new(
                        "coordinate_compressor<T>([列]) と書いてください",
                    ));
                }
                let source = if let Some(arg) = args.first() {
                    let expected = explicit
                        .clone()
                        .or_else(|| empty_array(arg).then(|| Type::named("i64")))
                        .map(vector);
                    Some(self.expr(scope, arg, expected.as_ref(), protected)?)
                } else {
                    None
                };
                let element = if let Some(v) = &source {
                    let Some(item) = v.ty.args.first().filter(|_| v.ty.name == "vec") else {
                        return Err(unsupported("coordinate source"));
                    };
                    if explicit.as_ref().is_some_and(|t| t != item)
                        || explicit.is_none() && item.name == "i32"
                    {
                        return Err(unsupported("coordinate conversion"));
                    }
                    item.clone()
                } else {
                    explicit.unwrap_or_else(|| Type::named("i64"))
                };
                if !key_supported(&element) {
                    return Err(unsupported("coordinate key"));
                }
                let ty = Type::new(*name, vec![element.clone()]);
                let compressor = cpp(&ty)?;
                scope.effects.annotation(&ty);
                let Some(source) = source else {
                    return Ok(Value::new(format!("{compressor}{{}}"), ty));
                };
                ordered_keys(scope, &[source], ty, true, |scope, ns| {
                    let v = &ns[0];
                    let check = nested_check(scope, &element, "x");
                    let finite = if check.is_empty() {
                        String::new()
                    } else {
                        format!("for (const auto& x : {v}) {{ {check} }} ")
                    };
                    format!(
                        "([&]() {{ if ({v}.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::length_error(\"coordinate_compressor: size too large\"); {finite}return {compressor}({v}); }}())"
                    )
                })
            }
            "subset_sum_counter" => {
                if !(1..=2).contains(&args.len()) {
                    return Err(Diagnostic::new(
                        "subset_sum_counter<T>(target[, memory_limit_bytes]) と書いてください",
                    ));
                }
                let element = explicit.unwrap_or_else(|| Type::named("mint998244353"));
                if !element.is_integer() && !element.is_modint() {
                    return Err(Diagnostic::new(
                        "subset_sum_counter の要素型は整数またはmodintにしてください",
                    ));
                }
                if element.name == "dynamic_modint" {
                    return Err(unsupported("dynamic subset counter"));
                }
                let mut values = Vec::new();
                for (i, arg) in args.iter().enumerate() {
                    let v = self.expr(scope, arg, None, protected)?;
                    if !v.ty.is_integer() {
                        return Err(Diagnostic::new(if i == 0 {
                            "subset_sum_counter の最大和は整数にしてください"
                        } else {
                            "subset_sum_counter のメモリ上限は整数にしてください"
                        })
                        .at(arg.site));
                    }
                    values.push(v);
                }
                let ty = Type::new(*name, vec![element]);
                let container = cpp(&ty)?;
                scope.effects.annotation(&ty);
                ordered(scope, &values, ty, |ns| {
                    let target = &ns[0];
                    let below = negative(&values[0].ty, target);
                    let mut check = format!(
                        "if ({below}{target} >= std::numeric_limits<int>::max()) throw std::out_of_range(\"subset_sum_counter: target must be in [0, INT_MAX)\"); "
                    );
                    let mut arguments = format!("static_cast<int>({target})");
                    if let Some(limit) = ns.get(1) {
                        let below = negative(&values[1].ty, limit);
                        check += &format!(
                            "if ({below}static_cast<::u128>({limit}) > std::numeric_limits<std::size_t>::max()) throw std::out_of_range(\"subset_sum_counter: invalid memory limit\"); "
                        );
                        arguments += &format!(", static_cast<std::size_t>({limit})");
                    }
                    format!("([&]() {{ {check}return {container}({arguments}); }}())")
                })
            }
            _ => Err(unsupported(name)),
        }
    }
}
