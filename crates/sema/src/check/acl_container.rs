//! Pure v2 spells disjoint sets as union_find and Fenwick trees as fenwick.
//! Querying the leader can compress a path, so even same() needs a writable owner.
use super::{Checker, Result, dictionary::ordered_keys, vector::element_cast};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn fenwick(name: &str) -> bool {
    matches!(name, "fenwick" | "range_fenwick")
}
fn family(name: &str) -> bool {
    matches!(name, "union_find" | "weighted_union_find") || fenwick(name)
}

// Do not capture dict.get, vec.sum, or calls on shadowing user functions.
fn owner_family<'a>(scope: &'a Scope, source: &'a Expr<'_>) -> Option<&'a str> {
    let kind = match &source.kind {
        E::Name(name) => scope.find(name)?.ty.name.as_str(),
        E::Call {
            name,
            method: false,
            ..
        } if scope.find(name).is_none() => name,
        E::Resolved(value) => value.0.ty.name.as_str(),
        E::Index => {
            let E::Name(n) = source.args.first()?.kind else {
                return None;
            };
            let owner = &scope.find(n)?.ty;
            match owner.name.as_str() {
                "vec" | "array" | "deque" => owner.args.first()?.name.as_str(),
                "dict" => owner.args.get(1)?.name.as_str(),
                _ => return None,
            }
        }
        _ => return None,
    };
    family(kind).then_some(kind)
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let E::Call { name, method, .. } = node.kind else {
        return false;
    };
    if !method {
        return family(name) || matches!(name, "dsu" | "fenwick_tree");
    }
    let Some(kind) = node.args.first().and_then(|x| owner_family(scope, x)) else {
        return false;
    };
    if fenwick(kind) {
        matches!(
            name,
            "size" | "add" | "get" | "sum" | "set" | "lower_bound_prefix" | "total"
        )
    } else {
        matches!(
            name,
            "size"
                | "count"
                | "unite"
                | "same"
                | "find"
                | "leader"
                | "groups"
                | "merge"
                | "component_size"
                | "diff"
                | "potential"
        )
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn api_error(name: &str) -> Diagnostic {
    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}")).with_code("KUMA_API")
}

fn ordinary(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || ty.is_modint()
}

fn typed(scope: &mut Scope, spelling: &str) -> Result<Type> {
    let ty = parse_type(spelling)?;
    scope.effects.annotation(&ty);
    Ok(ty)
}

// Earlier overloads inspect the receiver before one is selected. This affects
// both generated temporary numbers and the editor's ordered list of uses.
fn probes(kind: &str, name: &str) -> u64 {
    if fenwick(kind) {
        match name {
            "size" => 20,
            "add" => 5,
            "set" => 4,
            "get" => 3,
            "sum" => 2,
            _ => 0,
        }
    } else {
        match name {
            "size" => 23,
            "count" => 5,
            "merge" if kind == "weighted_union_find" => 2,
            "leader" | "groups" if kind == "weighted_union_find" => 1,
            "diff" | "potential" if kind == "union_find" => 1,
            "merge" => 1,
            _ => 0,
        }
    }
}

impl Checker<'_> {
    // The general API fallback checks all argument expressions, then
    // ownership, before it reports an unknown method or constructor.
    pub(super) fn rejected_api_call(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        for value in values {
            value.ty.owned(false)?;
        }
        Err(api_error(name))
    }

    pub(super) fn acl_container(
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
            E::DirectInit { .. } => (
                hint.ok_or_else(|| unsupported("ACL type"))?.name.as_str(),
                false,
                &[][..],
            ),
            _ => return Err(unsupported("ACL container")),
        };
        if !method {
            let hint = hint.filter(|ty| ty.name == name);
            return match name {
                "union_find" | "weighted_union_find" => {
                    self.union_constructor(scope, node, name, types, hint, protected)
                }
                "fenwick" | "range_fenwick" => {
                    self.fenwick_constructor(scope, node, name, types, hint, protected)
                }
                _ => self.rejected_api_call(scope, name, &node.args, protected),
            };
        }
        let Some((source, args)) = node.args.split_first() else {
            return Err(unsupported(name));
        };
        let kind = owner_family(scope, source).ok_or_else(|| unsupported(name))?;
        let extra = probes(kind, name);
        let owner = self.receiver_with_probes(scope, node, source, protected, extra)?;
        let kind = owner.ty.name.as_str();
        let ranged = kind == "range_fenwick";
        let arity = args.len();
        let invalid = || Diagnostic::new(format!("{kind} の {name} の引数を確認してください"));
        if kind == "union_find" && name == "groups" {
            if !types.is_empty() || arity != 0 {
                return Err(Diagnostic::new("union_find の groups() は引数を取りません"));
            }
            let row = Type::new("vec", vec![Type::named("i32")]);
            return Ok(Value::new(
                format!("({}).groups()", owner.code),
                Type::new("vec", vec![row]),
            ));
        }
        let required = match (kind, name) {
            ("union_find", "merge" | "unite" | "same") => 2,
            ("union_find", "leader" | "find" | "component_size") => 1,
            ("union_find", "size") if arity > 0 => 1,
            ("weighted_union_find", "unite") => 3,
            ("weighted_union_find", "same" | "diff") => 2,
            ("weighted_union_find", "find" | "potential" | "component_size") => 1,
            ("union_find" | "weighted_union_find", "size" | "count") => 0,
            ("fenwick" | "range_fenwick", "size" | "total") => 0,
            ("fenwick" | "range_fenwick", "get") | ("fenwick", "lower_bound_prefix") => 1,
            ("range_fenwick", "lower_bound_prefix") => return Err(invalid()),
            ("fenwick" | "range_fenwick", "sum") => {
                if arity == 1 {
                    1
                } else {
                    2
                }
            }
            ("range_fenwick", "add") => 3,
            ("fenwick", "add") | ("fenwick" | "range_fenwick", "set") => 2,
            _ => return self.rejected_api_call(scope, name, args, protected),
        };
        if !types.is_empty() || arity != required {
            return Err(invalid());
        }
        let mutating = matches!(name, "add" | "set");
        if (fenwick(kind) && mutating) || (!fenwick(kind) && required > 0) {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        let element = owner
            .ty
            .args
            .first()
            .cloned()
            .unwrap_or_else(|| Type::named("i64"));
        let fen = fenwick(kind);
        let converts = mutating
            || name == "lower_bound_prefix"
            || kind == "weighted_union_find" && name == "unite";
        let indices = arity - usize::from(converts);
        if values[..indices].iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(if fen {
                format!("{kind} の添字と端点は整数にしてください")
            } else {
                format!("{name} の添字は整数にしてください")
            }));
        }
        if name == "lower_bound_prefix" && !element.is_numeric() {
            return Err(Diagnostic::new(
                "lower_bound_prefix には整数・f64・ld の fenwick を使ってください",
            ));
        }
        if converts {
            let last = values.pop().ok_or_else(invalid)?;
            let at_operand = !fen || (element.is_integer() && last.ty.is_integer());
            let converted = element_cast(scope, last, &element).map_err(|e| {
                if at_operand {
                    e.at(args[indices].site)
                } else {
                    e
                }
            })?;
            values.push(converted);
        }
        let recv = scope.fresh(kind);
        let storage = if element.name == "dynamic_modint" {
            format!("{recv}.current()")
        } else {
            recv.clone()
        };
        let result = match name {
            "add" | "set" => Type::named("void"),
            "unite" | "same" => Type::named("bool"),
            "diff" | "potential" | "total" | "get" | "sum" => element.clone(),
            _ => Type::named("i32"),
        };
        let element_cpp = cpp(&element)?;
        let call = ordered_keys(scope, &values, result, false, |scope, ns| {
            if kind == "union_find" {
                return union_operation(scope, &recv, name, ns);
            }
            let mut args = ns.to_vec();
            let mut check = String::new();
            if fen {
                if name == "sum" || ranged && name == "add" {
                    let (left, right) = if indices == 1 {
                        ("0", &ns[0])
                    } else {
                        (ns[0].as_str(), &ns[1])
                    };
                    write!(
                        check,
                        "if ({left} < 0 || {right} < 0 || \
                        static_cast<::u128>({left}) > static_cast<::u128>({right}) || {right} > {storage}.size()) \
                        throw std::out_of_range(\"{kind}: invalid interval\"); "
                    ).unwrap();
                    if name == "sum" && matches!(element.name.as_str(), "f64" | "ld") {
                        write!(
                            check,
                            "if ({left} == {right}) return std::type_identity_t<{element_cpp}>{{}}; "
                        ).unwrap();
                    }
                } else if indices > 0 {
                    let index = &ns[0];
                    write!(
                        check,
                        "if ({index} < 0 || {index} >= {storage}.size()) \
                        throw std::out_of_range(\"{kind}: invalid index\"); "
                    )
                    .unwrap();
                } else if name == "lower_bound_prefix"
                    && matches!(element.name.as_str(), "f64" | "ld")
                {
                    write!(
                        check,
                        "if (!std::isfinite({})) \
                        throw std::domain_error(\"fenwick: prefix target must be finite\"); ",
                        ns[0]
                    )
                    .unwrap();
                }
                for idx in &mut args[..indices] {
                    *idx = format!("static_cast<int>({idx})");
                }
            } else {
                for (idx, v) in args[..indices].iter_mut().zip(&values) {
                    if !ordinary(&v.ty) {
                        *idx = format!(
                            "::kuma_rt::checked_vector_index({idx}, std::numeric_limits<int>::max(), false, \"weighted_union_find: invalid index\")"
                        );
                    }
                }
            }
            let mut code = format!("{storage}.{name}({})", args.join(", "));
            if converts && element.name == "dynamic_modint" {
                code = format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({}); return {code}; }}())",
                    ns[indices]
                );
            }
            if fen {
                let ret = if mutating { "" } else { "return " };
                format!("([&]() {{ {check}{ret}{code}; }}())")
            } else {
                code
            }
        })?;
        let ret = if mutating { "" } else { "return " };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {recv} = {}; {ret}{}; }}())",
                owner.code, call.code
            ),
            call.ty,
        ))
    }

    fn union_constructor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let weighted = name == "weighted_union_find";
        if node.args.len() > 1 || types.len() > usize::from(weighted) {
            let type_arg = if weighted { "<T>" } else { "" };
            return Err(Diagnostic::new(format!(
                "{name}{type_arg}([n]) と書いてください"
            )));
        }
        let result = if let Some(raw) = types.first() {
            let ty = typed(scope, raw)?;
            if !scalar(&ty) {
                return Err(Diagnostic::new(
                    "weighted_union_find の差分型には整数・f64・ld・modintを指定してください",
                ));
            }
            if ty.name == "i64" {
                Type::named(name)
            } else {
                Type::new(name, vec![ty])
            }
        } else {
            hint.cloned().unwrap_or_else(|| Type::named(name))
        };
        scope.effects.uses_union_find = true;
        let ty = cpp(&result)?;
        let Some(arg) = node.args.first() else {
            return Ok(Value::new(format!("{ty}{{}}"), result));
        };
        let size = self.expr(scope, arg, None, protected)?;
        if matches!(node.kind, E::DirectInit { .. }) && size.ty.name == result.name {
            if size.ty != result {
                return Err(Diagnostic::new(
                    "コピー元の重み付きUnion-Findと宣言の差分型を揃えてください",
                )
                .at(arg.site));
            }
            size.ty.owned(false).map_err(|e| e.at(arg.site))?;
            return Ok(size);
        }
        if !size.ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} の要素数は整数にしてください")).at(arg.site),
            );
        }
        let count = if !weighted {
            format!("::kuma_rt::checked_input_dimension({})", size.code)
        } else if ordinary(&size.ty) {
            size.code
        } else {
            format!(
                "::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), true, \"weighted_union_find: invalid element count\")",
                size.code
            )
        };
        Ok(Value::new(format!("{ty}({count})"), result))
    }

    fn fenwick_constructor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() > 1 || types.len() > 1 {
            return Err(Diagnostic::new(format!(
                "{name}([個数 または 列]) と書いてください"
            )));
        }
        let element = if let Some(raw) = types.first() {
            Some(typed(scope, raw)?)
        } else {
            hint.and_then(|t| t.args.first()).cloned()
        };
        if element.as_ref().is_some_and(|t| !scalar(t)) {
            return Err(Diagnostic::new(format!(
                "{name} の要素型には整数・f64・ld・modintを指定してください"
            )));
        }
        scope.effects.uses_fenwick = true;
        let default = element.clone().unwrap_or_else(|| Type::named("i64"));
        let mut result = Type::new(name, vec![default.clone()]);
        if matches!(default.name.as_str(), "i128" | "u128") {
            scope.effects.add("WIDE_FENWICK");
        }
        let Some(arg) = node.args.first() else {
            return Ok(Value::new(format!("{}{{}}", cpp(&result)?), result));
        };
        let value = if matches!(arg.kind, E::DirectInit { .. }) {
            self.table_source(
                scope,
                arg,
                element.as_ref(),
                &default,
                default.name == "ld",
                protected,
            )?
        } else if matches!(arg.kind, E::Array) && element.as_ref().is_some_and(Type::is_integer) {
            let mut entries = Vec::with_capacity(arg.args.len());
            for item in &arg.args {
                let v = self.expr(scope, item, Some(&default), protected)?;
                entries.push(element_cast(scope, v, &default).map_err(|e| e.at(item.site))?);
            }
            let vec = Type::new("vec", vec![default]);
            let storage = cpp(&vec)?;
            let values = ordered_keys(scope, &entries, vec, false, |_, ns| {
                format!("{storage}{{{}}}", ns.join(", "))
            })?;
            self.record(arg, &values);
            values
        } else {
            let hint = (matches!(arg.kind, E::Array)
                && (arg.args.is_empty() || default.name == "ld"))
                .then(|| Type::new("vec", vec![default]));
            self.expr(scope, arg, hint.as_ref(), protected)?
        };
        if matches!(node.kind, E::DirectInit { .. }) && value.ty == result {
            value.ty.owned(false).map_err(|e| e.at(arg.site))?;
            return Ok(value);
        }
        if value.ty.is_integer() {
            let ty = cpp(&result)?;
            return ordered(scope, &[value], result, |ns| {
                format!("{ty}(::kuma_rt::checked_input_dimension({}))", ns[0])
            });
        }
        let invalid = || {
            Diagnostic::new(format!(
                "{name} には整数の要素数か、対応する数値・modintの列を渡してください"
            ))
        };
        let incoming = match value.ty.name.as_str() {
            "vec" | "array" | "list" | "deque" | "SortedList" | "window_row" | "range" | "set"
            | "multiset" | "unordered_set" | "unordered_multiset" | "zip_view" | "product_view" => {
                value.ty.loop_element().map_err(|e| e.at(arg.site))?
            }
            _ => return Err(invalid()),
        };
        let item = element.unwrap_or_else(|| {
            if ordinary(&incoming) {
                Type::named("i64")
            } else {
                incoming.clone()
            }
        });
        if !(item == incoming && scalar(&incoming) || item.is_integer() && incoming.is_integer()) {
            return Err(invalid());
        }
        if matches!(item.name.as_str(), "i128" | "u128") {
            scope.effects.add("WIDE_FENWICK");
        }
        result.args[0] = item.clone();
        let ty = cpp(&result)?;
        if value.ty.name == "vec" && item == incoming {
            return ordered_with_borrow(scope, &[value], result, true, |ns| {
                let rows = &ns[0];
                format!(
                    "([&]() {{ if ({rows}.size() >= static_cast<size_t>(std::numeric_limits<int>::max())) \
                    throw std::length_error(\"{name}: size too large\"); return {ty}({rows}); }}())"
                )
            });
        }

        // Bound the sequence before copying or narrowing any elements. Keep
        // the original owner alive for the entire traversal of its view.
        let owner = scope.fresh("tmp");
        let count = scope.fresh("count");
        let rows = if value.ty.name == "SortedList" {
            format!("{owner}.values_view()")
        } else {
            owner.clone()
        };
        let item_cpp = cpp(&item)?;
        let data = if item == incoming {
            format!("::kuma_rt::sequence_as_vector<{item_cpp}>({rows}, {count})")
        } else {
            let output = scope.fresh("converted_values");
            let entry = scope.fresh("element");
            let cast = element_cast(scope, Value::new(&entry, incoming), &item)
                .map_err(|e| e.at(arg.site))?;
            format!(
                "([&]() {{ std::vector<{item_cpp}> {output}; {output}.reserve(static_cast<std::size_t>({count})); \
                for (const auto& {entry} : {rows}) {output}.emplace_back({}); return {output}; }}())",
                cast.code
            )
        };
        let code = format!(
            "([&]() {{ auto&& {owner} = {}; return {ty}(([&]() {{ \
            const auto {count} = ::kuma_rt::bounded_sequence_length({owner}, std::numeric_limits<int>::max()); \
            if ({count} >= std::numeric_limits<int>::max()) throw std::length_error(\"{name}: size too large\"); \
            return {data}; }}())); }}())",
            value.code
        );
        Ok(Value::new(code, result))
    }
}

fn union_operation(scope: &mut Scope, owner: &str, name: &str, args: &[String]) -> String {
    let method = match name {
        "leader" => "find",
        "size" if !args.is_empty() => "component_size",
        _ => name,
    };
    let mut indices = Vec::with_capacity(args.len());
    let mut checks = String::new();
    for value in args {
        let index = scope.fresh("index");
        write!(
            checks,
            "int {index} = static_cast<int>(::kuma_rt::checked_vector_index(\
            {value}, {owner}.size(), false, \"union_find: invalid index\")); "
        )
        .unwrap();
        indices.push(index);
    }
    let operation = if method == "merge" {
        format!(
            "{owner}.unite({}); return {owner}.find({});",
            indices.join(", "),
            indices[0]
        )
    } else {
        format!("return {owner}.{method}({});", indices.join(", "))
    };
    format!("([&]() {{ {checks}{operation} }}())")
}
