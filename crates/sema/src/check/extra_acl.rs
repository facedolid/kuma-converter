//! Checked ACL graph and range operations. Positions and capacities
//! may have different widths, so validate them before ordering the call.
use super::{Checker, HeaderFeature, Result, utility::snapshot, vector::element_cast};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn vector(item: Type) -> Type {
    Type::new("vec", vec![item])
}

fn ordinary(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

fn graph_feature(kind: &str) -> Option<HeaderFeature> {
    Some(match kind {
        "two_sat" => HeaderFeature::TwoSat,
        "scc_graph" => HeaderFeature::SccGraph,
        "max_flow" => HeaderFeature::MaxFlow,
        "min_cost_flow" => HeaderFeature::MinCostFlow,
        _ => return None,
    })
}

pub(super) fn family<'a>(scope: &'a Scope, source: &'a Expr<'_>) -> Option<&'a str> {
    match source.kind {
        E::Name(n) => Some(&scope.find(n)?.ty.name),
        E::Call {
            name,
            method: false,
            ..
        } if scope.find(name).is_none() => Some(range_add_factory(name).unwrap_or(name)),
        E::Index => {
            let E::Name(n) = source.args.first()?.kind else {
                return None;
            };
            let ty = &scope.find(n)?.ty;
            match ty.name.as_str() {
                "vec" | "array" | "deque" => Some(&ty.args.first()?.name),
                "dict" => Some(&ty.args.get(1)?.name),
                _ => None,
            }
        }
        E::Resolved(ref v) => Some(&v.0.ty.name),
        _ => None,
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>, hint: Option<&Type>) -> bool {
    let E::Call { name, method, .. } = node.kind else {
        return matches!(node.kind, E::DirectInit { .. } | E::DefaultInit)
            && hint.is_some_and(|t| graph_feature(&t.name).is_some());
    };
    if !method {
        return graph_feature(name).is_some()
            || preset(name)
            || range_add_factory(name).is_some()
            || name == "make_sum_segtree";
    }
    match node.args.first().and_then(|a| family(scope, a)) {
        Some("segment_tree" | "make_sum_segtree") => matches!(name, "size" | "all_prod"),
        Some(k) if preset(k) => {
            matches!(
                name,
                "size" | "get" | "sum" | "min" | "max" | "all_prod" | "prod"
            ) || (k.starts_with("range_add_") && matches!(name, "add" | "apply" | "set"))
                || (k.starts_with("range_assign_") && name == "assign")
        }
        Some("two_sat") => matches!(name, "satisfiable" | "answer" | "add_clause"),
        Some("scc_graph") => matches!(name, "add_edge" | "scc" | "size"),
        Some(owner @ ("max_flow" | "min_cost_flow")) => {
            matches!(
                name,
                "add_edge" | "get_edge" | "edge_flow" | "edges" | "flow"
            ) || if owner == "max_flow" {
                matches!(name, "change_edge" | "min_cut" | "slope")
            } else {
                name == "slope"
            }
        }
        _ => false,
    }
}

fn checked_index(arg: &str, allow_max: bool, message: &str) -> String {
    format!(
        r#"::kuma_rt::checked_vector_index({arg}, std::numeric_limits<int>::max(), {allow_max}, "{message}")"#
    )
}

impl Checker<'_> {
    pub(super) fn extra_acl(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice()),
            E::DefaultInit | E::DirectInit { .. } => (
                hint.ok_or_else(|| unsupported("ACL type"))?.name.as_str(),
                false,
                &[][..],
            ),
            _ => return Err(unsupported("ACL constructor")),
        };
        let args = node.args.as_slice();
        if !method {
            if preset(name) || range_add_factory(name).is_some() || name == "make_sum_segtree" {
                return self.range_storage(scope, node, hint, protected);
            }
            let count = match name {
                "max_flow" => 1,
                "min_cost_flow" => 2,
                _ => 0,
            };
            if args.len() > 1 || (!types.is_empty() && types.len() != count) {
                return Err(Diagnostic::new(format!("{name}([n]) と書いてください")));
            }
            let ty = if !types.is_empty() {
                parse_type(&format!("{name}<{}>", types.join(",")))?
            } else if let Some(t) = hint.filter(|t| t.name == name) {
                t.clone()
            } else {
                parse_type(name)?
            };
            scope
                .effects
                .header_features
                .insert(graph_feature(name).ok_or_else(|| unsupported(name))?);
            let storage = cpp(&ty)?;
            let direct = matches!(node.kind, E::DirectInit { .. });
            let Some(arg) = args.first() else {
                let code = if direct {
                    format!("std::type_identity_t<{storage}>{{}}")
                } else {
                    format!("{storage}(0)")
                };
                return Ok(Value::new(code, ty));
            };
            let value = self.expr(scope, arg, None, protected)?;
            if direct && value.ty.name == name {
                if value.ty != ty {
                    return Err(Diagnostic::new(format!(
                        "{name} のコピー元と宣言の型を揃えてください"
                    ))
                    .at(arg.site));
                }
                value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                return Ok(value);
            }
            if !value.ty.is_integer() {
                let quantity = if name == "two_sat" {
                    "変数の数"
                } else {
                    "頂点数"
                };
                return Err(
                    Diagnostic::new(format!("{name} の{quantity}は整数にしてください"))
                        .at(arg.site),
                );
            }
            let size = if ordinary(&value.ty) {
                value.code
            } else {
                let quantity = if name == "two_sat" {
                    "variable"
                } else {
                    "vertex"
                };
                checked_index(
                    &value.code,
                    name == "max_flow",
                    &format!("{name}: invalid {quantity} count"),
                )
            };
            return Ok(Value::new(format!("{storage}({size})"), ty));
        }
        let Some((receiver, arguments)) = args.split_first() else {
            return Err(unsupported(name));
        };
        let owner = family(scope, receiver).ok_or_else(|| unsupported(name))?;
        if preset(owner) || matches!(owner, "segment_tree" | "make_sum_segtree") {
            let probes = match (owner, name) {
                ("segment_tree" | "make_sum_segtree", "size") => 22,
                ("segment_tree" | "make_sum_segtree", "all_prod") => 1,
                (_, "size") => 19,
                (_, "get") => 2,
                (_, "sum") => 1,
                (_, "add") => 4,
                (_, "set") => 3,
                _ => 0,
            };
            let value = self.receiver_with_probes(scope, node, receiver, protected, probes)?;
            return self.range_query(scope, node, value, protected);
        }
        let probes = match (owner, name) {
            ("max_flow", "slope") => 1,
            ("scc_graph", "size") => 7,
            ("scc_graph", "add_edge") => 1,
            ("max_flow" | "min_cost_flow", "add_edge") => 2,
            _ => 0,
        };
        let value = self.receiver_with_probes(scope, node, receiver, protected, probes)?;
        let kind = value.ty.name.as_str();
        let count = arguments.len();
        let typed = !types.is_empty();
        let update = matches!(
            name,
            "satisfiable" | "add_clause" | "add_edge" | "change_edge" | "flow" | "slope"
        );
        let signature = match (kind, name) {
            ("scc_graph", "size" | "scc" | "add_edge") => {
                if typed || count != if update { 2 } else { 0 } {
                    return Err(Diagnostic::new(format!(
                        "scc_graph の {name} の引数を確認してください"
                    )));
                }
                None
            }
            ("two_sat", "satisfiable" | "answer" | "add_clause") => {
                if typed || count != if name == "add_clause" { 4 } else { 0 } {
                    let form = match name {
                        "add_clause" => "add_clause(i, f, j, g)",
                        "answer" => "answer()",
                        _ => "satisfiable()",
                    };
                    return Err(Diagnostic::new(format!("s.{form} の形で使ってください")));
                }
                None
            }
            ("max_flow" | "min_cost_flow", _) => Some(flow_method(&value.ty, name, count, typed)?),
            _ => return Err(unsupported(name)),
        };
        if update {
            value.writable_in(scope, protected)?
        }
        let mut guarded = protected.clone();
        guarded.extend(value.origins.iter().cloned());
        let values = arguments
            .iter()
            .map(|a| self.expr(scope, a, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if let Some(result) = signature {
            return flow(scope, name, value, arguments, values, result);
        }
        if kind == "scc_graph" {
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new("scc_graph の頂点は整数にしてください"));
            }
            let wide = values.iter().any(|v| !ordinary(&v.ty));
            let result = match name {
                "size" => Type::named("i32"),
                "scc" => vector(vector(Type::named("i32"))),
                _ => Type::named("void"),
            };
            let mut operands = vec![value];
            for v in values {
                operands.push(snapshot(v)?);
            }
            return ordered_with_borrow(scope, &operands, result, true, |ns| {
                let graph = &ns[0];
                let endpoints=ns[1..].iter().map(|v|if wide{
                    format!(r#"::kuma_rt::checked_vector_index({v}, {graph}.size(), false, "scc_graph: invalid vertex")"#)
                }else{v.clone()}).collect::<Vec<_>>();
                format!("{graph}.{name}({})", endpoints.join(", "))
            });
        }
        if name != "add_clause" {
            let ty = if name == "answer" {
                vector(Type::named("bool"))
            } else {
                Type::named("bool")
            };
            return Ok(Value::new(format!("({}).{name}()", value.code), ty));
        }
        for (i, v) in values.iter().enumerate() {
            if if i % 2 == 0 {
                !v.ty.is_integer()
            } else {
                v.ty.name != "bool"
            } {
                return Err(Diagnostic::new(
                    "add_clause は添字に整数、リテラルの値に bool を取ります",
                )
                .at(arguments[i].site));
            }
        }
        let recv = scope.fresh("two_sat");
        let call = snapshots(scope, &values, Type::named("void"), |ns| {
            let mut names = ns.to_vec();
            for i in [0, 2] {
                if !ordinary(&values[i].ty) {
                    names[i] =
                        checked_index(&names[i], false, "two_sat: variable index out of range")
                }
            }
            format!("{recv}.add_clause({})", names.join(", "))
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {recv} = {}; {}; }}())",
                value.code, call.code
            ),
            call.ty,
        ))
    }
}

fn flow_method(ty: &Type, name: &str, n: usize, typed: bool) -> Result<Type> {
    let costed = ty.name == "min_cost_flow";
    let cap = ty
        .args
        .first()
        .cloned()
        .unwrap_or_else(|| Type::named("i64"));
    let cost = ty
        .args
        .get(1)
        .cloned()
        .unwrap_or_else(|| Type::named("i64"));
    let index = Type::named("i32");
    let mut fields = vec![index.clone(), index.clone(), cap.clone(), cap.clone()];
    if costed {
        fields.push(cost.clone())
    }
    let edge = Type::new("tuple", fields);
    let pair = Type::new("pair", vec![cap.clone(), cost]);
    let (valid, signature, result) = match name {
        "add_edge" if costed => (n == 4, "add_edge(from, to, capacity, cost)", index),
        "add_edge" => (n == 3, "add_edge(from, to, capacity)", index),
        "change_edge" if !costed => (
            n == 3,
            "change_edge(id, capacity, flow)",
            Type::named("void"),
        ),
        "flow" if costed => ((2..=3).contains(&n), "flow(source, sink[, limit])", pair),
        "flow" => ((2..=3).contains(&n), "flow(s, t[, limit])", cap),
        "slope" if !costed => {
            return Err(
                Diagnostic::new("現在は未対応の関数・メソッドです: slope").with_code("KUMA_API")
            );
        }
        "slope" => (
            (2..=3).contains(&n),
            "slope(source, sink[, limit])",
            vector(pair),
        ),
        "edge_flow" => (n == 1, "edge_flow(id)", cap),
        "get_edge" => (n == 1, "get_edge(id)", edge),
        "edges" => (n == 0, "edges()", vector(edge)),
        "min_cut" if !costed => (n == 1, "min_cut(source)", vector(Type::named("bool"))),
        _ => return Err(unsupported(name)),
    };
    if !valid || typed {
        return Err(Diagnostic::new(format!(
            "g.{signature} の形で使ってください"
        )));
    }
    Ok(result)
}

fn flow(
    scope: &mut Scope,
    name: &str,
    owner: Value,
    args: &[Expr<'_>],
    mut values: Vec<Value>,
    result: Type,
) -> Result<Value> {
    let kind = owner.ty.name.as_str();
    let costed = kind == "min_cost_flow";
    if values.iter().any(|v| !v.ty.is_integer()) {
        return Err(Diagnostic::new(if costed {
            "min_cost_flow の頂点・辺ID・容量・費用・上限には整数を指定してください"
        } else {
            "max_flow の頂点・辺ID・容量・流量・上限には整数を指定してください"
        }));
    }
    let positions = if name == "change_edge" { 1 } else { 2 };
    let default = Type::named("i64");
    for (i, value) in values.iter_mut().enumerate().skip(positions) {
        let target = owner.ty.args.get(usize::from(i == 3)).unwrap_or(&default);
        *value = element_cast(scope, value.clone(), target).map_err(|e| e.at(args[i].site))?;
    }
    let recv = scope.fresh(kind);
    let routine = if costed && matches!(name, "flow" | "slope") && values.len() == 2 {
        format!("{name}_all")
    } else {
        name.to_owned()
    };
    let call = snapshots(scope, &values, result, |ns| {
        let mut names = ns.to_vec();
        for (i, v) in values.iter().enumerate().take(positions) {
            if !ordinary(&v.ty) {
                let index = if matches!(name, "change_edge" | "get_edge" | "edge_flow") {
                    "edge ID"
                } else {
                    "vertex"
                };
                names[i] = checked_index(&names[i], false, &format!("{kind}: invalid {index}"));
            }
        }
        format!("{recv}.{routine}({})", names.join(", "))
    })?;
    Ok(Value::new(
        format!(
            "([&]() {{ auto&& {recv} = {}; return {}; }}())",
            owner.code, call.code
        ),
        call.ty,
    ))
}

fn range_add_factory(name: &str) -> Option<&'static str> {
    Some(match name {
        "make_range_add_sum_segtree" => "range_add_range_sum",
        "make_range_add_min_segtree" => "range_add_range_min",
        "make_range_add_max_segtree" => "range_add_range_max",
        _ => return None,
    })
}

fn preset(kind: &str) -> bool {
    matches!(
        kind,
        "range_add_range_sum"
            | "range_add_range_min"
            | "range_add_range_max"
            | "range_assign_range_sum"
            | "range_assign_range_min"
    )
}

fn range_index(code: &str, ty: &Type, kind: &str, what: &str) -> String {
    match ty.name.as_str() {
        "u32" | "u64" => format!("::kuma_rt::numeric_cast<long long>({code})"),
        "i128" | "u128" => format!(
            "static_cast<int>({})",
            checked_index(code, true, &format!("{kind}: invalid {what}"))
        ),
        _ => code.to_owned(),
    }
}

impl Checker<'_> {
    fn range_storage(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { name, types, .. } = &node.kind else {
            return Err(unsupported("range storage"));
        };
        let name = *name;
        let tree = name == "make_sum_segtree";
        let factory = range_add_factory(name);
        let kind = if tree {
            "segment_tree"
        } else {
            factory.unwrap_or(name)
        };
        if node.args.len() != 1 || types.len() > 1 {
            return Err(Diagnostic::new(if tree || factory.is_some() {
                format!("{name}(列) と書いてください")
            } else {
                format!("{name}(n) または {name}(列) と書いてください")
            }));
        }
        let arg = &node.args[0];
        let target = if let Some(t) = types.first() {
            Some(parse_type(t)?)
        } else {
            hint.filter(|t| t.name == kind)
                .and_then(|t| t.args.first().cloned())
        };
        if !tree && target.as_ref().is_some_and(|t| !t.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の要素型には整数型を指定してください"
            )));
        }
        let default = Type::named("i64");
        let expected = target.as_ref().unwrap_or(&default);
        let value = if matches!(arg.kind, E::Array) && target.is_some() && expected.is_integer() {
            let mut elements = Vec::new();
            for item in &arg.args {
                let x = self.expr(scope, item, Some(expected), protected)?;
                elements.push(element_cast(scope, x, expected).map_err(|e| e.at(item.site))?);
            }
            let ty = vector(expected.clone());
            let storage = cpp(&ty)?;
            let v = snapshots(scope, &elements, ty, |ns| {
                format!("{storage}{{{}}}", ns.join(", "))
            })?;
            self.record(arg, &v);
            v
        } else {
            let empty = (matches!(arg.kind, E::Array) && arg.args.is_empty())
                .then(|| vector(expected.clone()));
            self.expr(scope, arg, empty.as_ref(), protected)?
        };
        if factory.is_some() && value.ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} には整数の列を渡してください")).at(arg.site),
            );
        }
        let mut element = expected.clone();
        let value = if tree || !value.ty.is_integer() {
            super::range_tables::check_source(scope, arg, value, name, target.as_ref())?
        } else {
            value
        };
        if value.ty.name == "vec" {
            let item = value.ty.args[0].clone();
            if tree {
                if !item.is_numeric() && !item.is_modint() {
                    return Err(Diagnostic::new(format!(
                        "{name} には数値または固定法modintの列を指定してください"
                    ))
                    .at(arg.site));
                }
                if item.name == "dynamic_modint" {
                    return Err(unsupported("dynamic modulus segment tree"));
                }
                let scalar = cpp(&item)?;
                let sum = if item.is_integer() {
                    format!("&::ac_detail::algorithm::checked_segment_sum<{scalar}>")
                } else {
                    format!("+[]({scalar} a, {scalar} b) -> {scalar} {{ return a + b; }}")
                };
                let ty = Type::new(kind, vec![item]);
                scope.effects.annotation(&ty);
                let storage = cpp(&ty)?;
                return ordered_with_borrow(scope, &[value], ty, true, |ns| {
                    format!("{storage}({}, static_cast<{scalar}>(0), {sum})", ns[0])
                });
            }
            if !item.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{name} の初期値には対応する整数型の列を指定してください"
                ))
                .at(arg.site));
            }
            if target.is_none() && (factory.is_some() || !ordinary(&item)) {
                element = item;
            }
        }
        let ty = if element == default {
            Type::named(kind)
        } else {
            Type::new(kind, vec![element])
        };
        scope.effects.annotation(&ty);
        let input = range_index(&value.code, &value.ty, kind, "length");
        Ok(Value::new(format!("{}({input})", cpp(&ty)?), ty))
    }

    fn range_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { name, types, .. } = &node.kind else {
            return Err(unsupported("range query"));
        };
        let name = *name;
        let kind = receiver.ty.name.as_str();
        let tree = kind == "segment_tree";
        let adding = kind.starts_with("range_add_");
        let reduction = kind.rsplit('_').next().unwrap_or_default();
        let operation = if name == "apply" && adding {
            "add"
        } else if name == "prod" && adding {
            reduction
        } else {
            name
        };
        let count = match operation {
            "size" => 0,
            "all_prod" if tree || adding => 0,
            "get" if adding => 1,
            "set" if adding => 2,
            "add" if adding => 3,
            "assign" if kind.starts_with("range_assign_") => 3,
            _ if preset(kind) && operation == reduction => 2,
            _ => return Err(unsupported(name)),
        };
        if !types.is_empty() || node.args.len() != count + 1 {
            let display = if tree {
                kind.to_owned()
            } else {
                receiver.ty.to_string()
            };
            return Err(Diagnostic::new(format!(
                "{display} の {name} の引数を確認してください"
            )));
        }
        let update = matches!(operation, "add" | "assign" | "set");
        if update {
            receiver.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = node.args[1..]
            .iter()
            .map(|x| self.expr(scope, x, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        let indices_count = count - usize::from(update);
        if values[..indices_count].iter().any(|x| !x.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{} の添字と端点には整数を使ってください",
                receiver.ty
            )));
        }
        if update {
            let last = &mut values[indices_count];
            let site = node.args[count].site;
            let element = receiver
                .ty
                .args
                .first()
                .cloned()
                .unwrap_or_else(|| Type::named("i64"));
            if !adding {
                if !last.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{} の代入値には整数を使ってください",
                        receiver.ty
                    ))
                    .at(site));
                }
                *last = element_cast(scope, last.clone(), &element).map_err(|e| e.at(site))?;
            } else if ordinary(&element) {
                if !ordinary(&last.ty) {
                    return Err(Diagnostic::new(format!(
                        "{} の更新値には i32・i64 を使ってください",
                        receiver.ty
                    ))
                    .at(site));
                }
                if element.name == "i32" {
                    *last = last
                        .clone()
                        .convert(&element, crate::infer::Context::Implicit)
                        .map_err(|e| e.at(site))?;
                }
            } else if !last.ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{} の更新値には整数を使ってください",
                    receiver.ty
                ))
                .at(site));
            } else if operation == "set" {
                *last = element_cast(scope, last.clone(), &element).map_err(|e| e.at(site))?;
            }
        }
        let result = if update {
            Type::named("void")
        } else if name == "size" {
            Type::named("i32")
        } else {
            receiver
                .ty
                .args
                .first()
                .cloned()
                .unwrap_or_else(|| Type::named("i64"))
        };
        if result.name == "dynamic_modint" {
            return Err(unsupported(name));
        }
        let scalar = cpp(&result)?;
        let recv = scope.fresh(kind);
        let call = snapshots(scope, &values, result, |ns| {
            if tree {
                return format!("([&]() {{ return {recv}.checked_range().{name}(); }}())");
            }
            let indices = values
                .iter()
                .zip(ns)
                .enumerate()
                .map(|(i, (v, n))| {
                    if i < indices_count {
                        range_index(n, &v.ty, kind, "index")
                    } else {
                        n.clone()
                    }
                })
                .collect::<Vec<_>>();
            let mut code = format!("{recv}.{operation}({})", indices.join(", "));
            if name == "prod" && matches!(operation, "min" | "max") {
                let l = &indices[0];
                let r = &indices[1];
                let identity = if operation == "min" { "max" } else { "lowest" };
                code = format!(
                    "(({l} == {r} && 0 <= {l} && {r} <= {recv}.size()) ? std::numeric_limits<{scalar}>::{identity}() : {code})"
                );
            }
            if !update
                && name != "size"
                && receiver.ty.args.first().is_some_and(|t| t.name == "i32")
            {
                code = format!("::kuma_rt::numeric_cast<int>({code})")
            }
            code
        })?;
        let prefix = if update { "" } else { "return " };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {recv} = {}; {prefix}{}; }}())",
                receiver.code, call.code
            ),
            call.ty,
        ))
    }
}
