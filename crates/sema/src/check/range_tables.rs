//! Static range tables and segment factories. Constructors borrow the source
//! until the operation and identity have been evaluated. Query indices always
//! use snapshots, including inside observing functions.
use super::{
    Checker, HeaderFeature, Result, dictionary,
    dispatch_graph::{guarded, receiver_kind},
    records::Records,
    utility::empty_array,
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    functions::{Mode, Parameter, Signature},
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::{BTreeMap, BTreeSet};

const SEG: &str = "segment_tree";
const DST: &str = "disjoint_sparse_table";
const SWAG: &str = "sliding_window_aggregation";
const SPARSE: &str = "sparse_table";
const STATIC: &str = "range_min_static";
const LAZY: &str = "lazy_segment_tree";

fn numeric(name: &str) -> Option<&'static str> {
    Some(match name {
        "make_sum_segtree" => "+",
        "make_gcd_segtree" => "gcd",
        "make_and_segtree" => "&",
        "make_or_segtree" => "|",
        "make_xor_segtree" => "^",
        _ => return None,
    })
}
fn extrema(name: &str) -> bool {
    matches!(name, "make_min_segtree" | "make_max_segtree")
}
fn factory(name: &str) -> bool {
    numeric(name).is_some() || extrema(name) || name == "make_segtree"
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    if !method {
        return scope.find(name).is_none()
            && (matches!(name, DST | SWAG | SPARSE | STATIC | LAZY) || factory(name));
    }
    let Some(owner) = node.args.first().and_then(|src| receiver_kind(scope, src)) else {
        return false;
    };
    match owner {
        STATIC => matches!(name, "size" | "min"),
        SWAG => matches!(
            name,
            "size"
                | "empty"
                | "front"
                | "back"
                | "prod"
                | "push_back"
                | "pop_front"
                | "clear"
                | "reserve"
        ),
        SPARSE => matches!(name, "size" | "query" | "idempotent_query" | "build"),
        DST => matches!(
            name,
            "size" | "empty" | "query" | "build" | "get" | "prod" | "all_prod"
        ),
        _ if owner == SEG || owner == LAZY || factory(owner) => {
            matches!(
                name,
                "size" | "set" | "get" | "prod" | "all_prod" | "max_right" | "min_left"
            ) || owner == LAZY && name == "apply"
        }
        _ => false,
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}
fn empty_vector(item: &Type) -> Result<Value> {
    let ty = Type::new("vec", vec![item.clone()]);
    Ok(Value::new(format!("{}{{}}", cpp(&ty)?), ty))
}
pub(super) fn check_source(
    scope: &mut Scope,
    arg: &Expr<'_>,
    value: Value,
    name: &str,
    target: Option<&Type>,
) -> Result<Value> {
    if !dictionary::source_type(&value.ty) {
        return Err(
            Diagnostic::new(format!("{name} には走査できる列を渡してください")).at(arg.site),
        );
    }
    let item = value.ty.loop_element()?;
    let element = target.unwrap_or(&item);
    let converting = element != &item;
    if converting && (name == LAZY || !item.is_integer() || !element.is_integer()) {
        return Err(
            Diagnostic::new(format!("{name} の列の要素型は {element} に揃えてください"))
                .at(arg.site),
        );
    }
    if value.ty.name == "vec" && !converting {
        return Ok(value);
    }
    let t = cpp(element)?;
    let limit = match name {
        SPARSE | STATIC | "wavelet_matrix" | "weighted_wavelet_matrix" => {
            "(::i128{1} << 30)".to_owned()
        }
        DST => "(static_cast<::i128>(std::numeric_limits<int>::max()) + 1)".to_owned(),
        SWAG => {
            let t = cpp(&item)?;
            format!(
                "(static_cast<::i128>(::CheckedSlidingWindowAggregation<{t}, std::function<{t}({t}, {t})>>::initial_capacity()) + 1)"
            )
        }
        _ => "((::i128{1} << 29) + 1)".to_owned(),
    };
    let vec = Type::new("vec", vec![element.clone()]);
    let tmp = scope.fresh("tmp");
    let count = scope.fresh("count");
    let rows = if value.ty.name == "SortedList" {
        format!("{tmp}.values_view()")
    } else {
        tmp.clone()
    };
    let body = if converting {
        let output = scope.fresh("converted_values");
        let incoming = scope.fresh("element");
        let converted = element_cast(scope, Value::new(&incoming, item.clone()), element)?;
        format!(
            "([&]() {{ std::vector<{t}> {output}; {output}.reserve(static_cast<std::size_t>({count})); for (const auto& {incoming} : {rows}) {output}.emplace_back({}); return {output}; }}())",
            converted.code
        )
    } else {
        format!("::kuma_rt::sequence_as_vector<{t}>({rows}, {count})")
    };
    let code = format!(
        "([&]() {{ auto&& {tmp} = {}; return ([&]() {{ const auto {count} = ::kuma_rt::bounded_sequence_length({tmp}, {limit}); if ({count} >= {limit}) throw std::length_error(\"{name}: size too large\"); return {body}; }}()); }}())",
        value.code
    );
    Ok(Value {
        origins: value.origins,
        ..Value::new(code, vec)
    })
}

impl Checker<'_> {
    pub(super) fn range_tables(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types, options) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                (*name, *method, &[][..], true)
            }
            E::DirectInit { .. } | E::DefaultInit => {
                let ty = hint
                    .filter(|t| matches!(t.name.as_str(), DST | SWAG | SPARSE))
                    .ok_or_else(|| unsupported("range initializer"))?;
                if matches!(node.kind, E::DirectInit { .. }) && node.args.is_empty() {
                    return Ok(Value::new(
                        format!("std::type_identity_t<{}>{{}}", cpp(ty)?),
                        ty.clone(),
                    ));
                }
                (ty.name.as_str(), false, &[][..], false)
            }
            _ => return Err(unsupported("range table")),
        };
        if method {
            return self.table_method(scope, node, name, options || !types.is_empty(), protected);
        }
        if name == LAZY {
            if options || node.args.len() != 6 || !matches!(types.len(), 0 | 2) {
                return Err(Diagnostic::new(
                    "lazy_segment_tree(列または長さ, op, e, mapping, composition, id) と書いてください",
                ));
            }
            return self.lazy_table(scope, node, types, protected);
        }
        let args = node.args.as_slice();
        let empty_queue = name == SWAG
            && args.len() == 2
            && (args[0].is_arrow()
                || matches!(args[0].kind,E::Name(n) if scope.find(n).is_some_and(|v|v.ty.name=="function")));
        let named = name == "make_segtree"
            || name == SPARSE && args.len() >= 2
            || (matches!(name, DST | SWAG) || extrema(name)) && args.len() >= 3
            || empty_queue;
        let bad = options || types.len() > 1;
        if named {
            if bad || args.len() != if name == SPARSE || empty_queue { 2 } else { 3 } {
                return Err(Diagnostic::new(if name == SPARSE {
                    "sparse_table(列, 演算関数) と書いてください".to_owned()
                } else {
                    format!("{name}(列, 演算関数, 単位元) と書いてください")
                }));
            }
            let declared = if matches!(node.kind, E::DirectInit { .. }) {
                hint.and_then(|t| t.args.first()).cloned()
            } else {
                types
                    .first()
                    .map(|t| parse_type_with_records(t, self.records.names()))
                    .transpose()?
            };
            let family = if factory(name) { SEG } else { name };
            let op = &args[args.len()
                - if name == SPARSE || factory(name) {
                    1
                } else {
                    2
                }];
            let target = declared.as_ref().or_else(|| {
                if self.is_local_arrow(scope, op) {
                    hint.filter(|t| t.name == family)?.args.first()
                } else {
                    None
                }
            });
            return self.named_table(scope, node, name, target, protected);
        }
        if bad
            || (name == STATIC || numeric(name).is_some()) && args.len() != 1
            || extrema(name) && args.is_empty()
        {
            return Err(Diagnostic::new(match name {
                SPARSE => "sparse_table<T>([列]) と書いてください".to_owned(),
                STATIC => "range_min_static<T>(列) と書いてください".to_owned(),
                _ if extrema(name) => format!("{name}(列[, 単位元[, 比較関数]]) と書いてください"),
                _ if numeric(name).is_some() => format!("{name}(列) と書いてください"),
                _ => format!("{name} の型指定と引数を確認してください"),
            }));
        }
        let family = if factory(name) { SEG } else { name };
        let declared = types
            .first()
            .map(|t| parse_type_with_records(t, self.records.names()))
            .transpose()?;
        let target = declared
            .as_ref()
            .or_else(|| hint.filter(|h| h.name == family)?.args.first());
        let mut identity =
            if extrema(name) && target.is_none() && args.len() == 2 && empty_array(&args[0]) {
                Some(self.expr(scope, &args[1], None, protected)?)
            } else {
                None
            };
        let default = Type::named("i64");
        let fallback = target
            .or_else(|| identity.as_ref().map(|v| &v.ty))
            .unwrap_or(&default);
        let source = if let Some(arg) = args.first() {
            let force = target.is_some()
                && !factory(name)
                && !(name == SWAG && args.len() == 1 && !matches!(arg.kind, E::Array));
            let value = self.table_source(scope, arg, target, fallback, force, protected)?;
            if matches!(node.kind, E::DirectInit { .. })
                && args.len() == 1
                && hint == Some(&value.ty)
            {
                value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                return Ok(value);
            }
            if name == SWAG
                && args.len() == 1
                && (!dictionary::source_type(&value.ty) || value.ty.name == "string")
            {
                let element = target.cloned().unwrap_or_else(|| value.ty.clone());
                identity = Some(element_cast(scope, value, &element).map_err(|e| e.at(arg.site))?);
                empty_vector(&element)?
            } else if name == SWAG && !dictionary::source_type(&value.ty) {
                return Err(Diagnostic::new(
                    "sliding_window_aggregation の構築には配列を使ってください",
                )
                .at(arg.site));
            } else {
                check_source(scope, arg, value, name, target)?
            }
        } else {
            empty_vector(fallback)?
        };
        let item = source.ty.args[0].clone();
        let ty = Type::new(family, vec![item.clone()]);
        let tree = cpp(&ty)?;
        let t = cpp(&item)?;
        scope.effects.annotation(&ty);
        if matches!(name, STATIC | SPARSE) {
            if !dictionary::supports_key(Some(&self.records), &item) {
                return Err(if name == STATIC {
                    Diagnostic::new("range_min_static の要素型には比較できる所有値を使ってください")
                        .at(args[0].site)
                } else {
                    Diagnostic::new("sparse_table の既定演算には比較できる所有値を使ってください")
                });
            }
            let check = if name == STATIC
                || !dictionary::accepts_key(Some(&self.records), &item, false, false)
            {
                dictionary::key_check(&self.records, scope, &item, "item")
            } else {
                String::new()
            };
            let validate = if check.is_empty() {
                String::new()
            } else {
                format!(
                    ", [](const auto& items) {{ for (const auto& item : items) {{ {check} }} }}"
                )
            };
            if name == STATIC {
                return Ok(Value::new(format!("{tree}({}{validate})", source.code), ty));
            }
            let method = if validate.is_empty() {
                "minimum"
            } else {
                "minimum_with_validator"
            };
            let build = |v: &str| format!("{tree}::{method}({v}{validate})");
            if args.is_empty() {
                return Ok(Value::new(build(&source.code), ty));
            }
            return ordered_with_borrow(scope, &[source], ty, true, |ns| build(&ns[0]));
        }
        if let Some(op) = numeric(name) {
            if op == "+" && !item.is_numeric() && !item.is_modint() {
                return Err(Diagnostic::new(format!(
                    "{name} には数値または固定法modintの列を指定してください"
                ))
                .at(args[0].site));
            }
            if op != "+" && !item.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} には整数の列を指定してください"))
                        .at(args[0].site),
                );
            }
            let identity = if op == "&" { -1 } else { 0 };
            let combine = match op {
                "+" if item.is_integer() => {
                    format!("&::ac_detail::algorithm::checked_segment_sum<{t}>")
                }
                "gcd" => format!("&::ac_detail::algorithm::checked_segment_gcd<{t}>"),
                _ => format!("+[]({t} a, {t} b) -> {t} {{ return a {op} b; }}"),
            };
            return ordered_with_borrow(scope, &[source], ty, true, |ns| {
                let call = format!("{tree}({}, static_cast<{t}>({identity}), {combine})", ns[0]);
                if op == "gcd" && !item.name.starts_with('u') {
                    format!(
                        "([&]() {{ for (const auto value : {}) if (value < 0) throw std::invalid_argument(\"make_gcd_segtree: values must be nonnegative\"); return {call}; }}())",
                        ns[0]
                    )
                } else {
                    call
                }
            });
        }
        if extrema(name) && !dictionary::accepts_key(Some(&self.records), &item, false, false) {
            return Err(Diagnostic::new(format!(
                "{name} には順序づけられる要素型または比較関数を指定してください"
            )));
        }
        if let Some(arg) = args.get(1) {
            let supplied = match identity {
                Some(value) => value,
                None => self.expr(
                    scope,
                    arg,
                    (!extrema(name)).then_some(&item),
                    &guarded(protected, &source),
                )?,
            };
            identity = Some(element_cast(scope, supplied, &item).map_err(|e| e.at(arg.site))?);
        }
        let combine = if extrema(name) {
            let minimum = name == "make_min_segtree";
            if identity.is_none() {
                let limits = format!("std::numeric_limits<{t}>");
                let unit = match item.name.as_str() {
                    "f64" | "ld" => {
                        format!("{}{limits}::infinity()", if minimum { "" } else { "-" })
                    }
                    _ if item.is_integer() || item.name == "char" => {
                        format!("{limits}::{}()", if minimum { "max" } else { "lowest" })
                    }
                    _ => {
                        return Err(Diagnostic::new(format!(
                            "{name} には単位元を指定してください"
                        )));
                    }
                };
                identity = Some(Value::new(unit, item.clone()));
            }
            let cmp = if minimum { "b, a" } else { "a, b" };
            format!("+[]({t} a, {t} b) -> {t} {{ return std::less<>{{}}({cmp}) ? b : a; }}")
        } else if item.is_integer() {
            scope
                .effects
                .header_features
                .insert(HeaderFeature::SegmentTree);
            format!(
                "+[]({t} a, {t} b) -> {t} {{ {t} sum; if (__builtin_add_overflow(a, b, &sum)) throw std::overflow_error(\"{name}: sum does not fit the element type\"); return sum; }}"
            )
        } else if item.is_numeric() || item.is_modint() || item.name == "string" {
            format!("+[]({t} a, {t} b) -> {t} {{ return a + b; }}")
        } else {
            return Err(Diagnostic::new(format!(
                "{name} の既定演算には数値・文字列・固定法modintを使ってください"
            )));
        };
        let unit =
            identity.unwrap_or_else(|| Value::new(format!("std::type_identity_t<{t}>{{}}"), item));
        ordered_with_borrow(scope, &[source, unit], ty, true, |ns| {
            format!("{tree}({}, {}, {combine})", ns[0], ns[1])
        })
    }

    // Resolve names through lexical lookup first. A local variable with the
    // same spelling as a global function is not a callable operation.
    fn table_function<'a>(
        &self,
        scope: &mut Scope,
        op: &Expr<'a>,
        message: String,
    ) -> Result<&'a str> {
        let invalid = || Diagnostic::new(&message).at(op.site);
        let E::Name(key) = op.kind else {
            return Err(if op.is_arrow() {
                unsupported("range operation arrow").at(op.site)
            } else {
                invalid()
            });
        };
        let symbol = scope.lookup(key).map_err(|e| e.at(op.site))?;
        if self.closures.get(&symbol.code).is_some() {
            return Err(unsupported("range operation capture").at(op.site));
        }
        let binding = symbol.code.clone();
        scope.record_use(key, op.site);
        if !self.functions.contains_key(key)
            || !scope.with_globals(|s| s.find(key).is_some_and(|v| v.code == binding))
        {
            return Err(invalid());
        }
        Ok(key)
    }

    // A nested brace list in a typed initializer denotes a vector source.
    // Keep its items in the original tree so editor positions survive.
    pub(super) fn table_source(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        target: Option<&Type>,
        fallback: &Type,
        force: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(arg.kind, E::DirectInit { .. }) {
            return self.tree_source(scope, arg, target, fallback, force, protected);
        }
        let checked = target.is_some_and(Type::is_integer);
        let hinted =
            (checked || force || arg.args.is_empty()).then_some(target.unwrap_or(fallback));
        let mut items = Vec::with_capacity(arg.args.len());
        for item in &arg.args {
            let value = self.vector_element(scope, item, hinted, protected)?;
            items.push(if checked {
                element_cast(scope, value, target.unwrap_or(fallback))
                    .map_err(|e| e.at(item.site))?
            } else {
                value
            });
        }
        let vec = hinted.map(|t| Type::new("vec", vec![t.clone()]));
        let result = Value::array(scope, items, vec.as_ref()).map_err(|e| e.at(arg.site))?;
        self.record(arg, &result);
        Ok(result)
    }

    fn named_table(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        declared: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        let factory = factory(name);
        let sparse = name == SPARSE;
        let empty = name == SWAG && args.len() == 2;
        let op = &args[args.len() - if sparse || factory { 1 } else { 2 }];
        let id = &args[if factory { 1 } else { args.len() - 1 }];
        let arity =
            || Diagnostic::new(format!("{name} の演算関数は同型の引数2個が必要です")).at(op.site);
        let mut identity = None;
        let (arrow, named, hint) = if self.is_local_arrow(scope, op) {
            let closure = self.local_callback(scope, op, protected)?;
            if closure.annotations.len() != 2
                || matches!(closure.node.kind, E::PatternLambda { .. })
            {
                return Err(arity());
            }
            for symbol in closure.captures.values() {
                if super::projections::has_dynamic(&symbol.ty) {
                    return Err(unsupported("range operation dynamic capture").at(op.site));
                }
                if !symbol.ty.is_modint()
                    && !dictionary::supports_key(Some(&self.records), &symbol.ty)
                {
                    return Err(Diagnostic::new(format!(
                        "{name} のアロー演算で捕捉できない型です: {}",
                        symbol.ty
                    ))
                    .at(op.site));
                }
            }
            let mut hint = declared.cloned().or_else(|| {
                closure
                    .annotations
                    .iter()
                    .flatten()
                    .next()
                    .map(|p| p.ty.clone())
            });
            if hint.is_none() && !sparse && (empty || empty_array(&args[0])) {
                let unit = self.expr(scope, id, None, protected)?;
                hint = Some(unit.ty.clone());
                identity = Some(unit);
            }
            (Some(closure), None, hint)
        } else {
            let key = self.table_function(
                scope,
                op,
                format!("{name} の演算には通常関数かアロー関数を指定してください"),
            )?;
            let [first, _] = self.functions[key].signature.params.as_slice() else {
                return Err(arity());
            };
            (None, Some(key), Some(first.ty.clone()))
        };
        let force = arrow.is_some()
            && hint.is_some()
            && matches!(args[0].kind, E::Array | E::DirectInit { .. });
        let fallback = hint.unwrap_or_else(|| Type::named("i64"));
        let source = if empty {
            empty_vector(&fallback)?
        } else {
            let value =
                self.table_source(scope, &args[0], declared, &fallback, force, protected)?;
            check_source(scope, &args[0], value, name, declared)?
        };
        let item = source.ty.args[0].clone();
        if declared.is_some_and(|t| t != &item) {
            return Err(Diagnostic::new(format!(
                "{name} の明示要素型を配列・演算関数と揃えてください"
            )));
        }
        if !item.is_modint() && !dictionary::supports_key(Some(&self.records), &item) {
            return Err(Diagnostic::new(format!(
                "{name} の要素型は対応する所有値または固定法modintにしてください"
            )));
        }
        let returned = if extrema(name) {
            Type::named("bool")
        } else {
            item.clone()
        };
        let mismatch = || {
            Diagnostic::new(format!(
                "{name} の関数は要素型を2つ受け取り、{returned} を返してください"
            ))
            .at(op.site)
        };
        let (callback, materialize) = if let Some(closure) = &arrow {
            let params = closure
                .node
                .arrow_names()
                .into_iter()
                .zip(&closure.annotations)
                .map(|(name, annotation)| {
                    annotation.clone().unwrap_or_else(|| Parameter {
                        name: name.to_owned(),
                        ty: item.clone(),
                        mode: Mode::Value,
                    })
                })
                .collect::<Vec<_>>();
            if params.iter().any(|p| p.ty != item || p.mode == Mode::Ref) {
                return Err(mismatch());
            }
            let code = self
                .segment_arrow(scope, closure, params, &returned, protected)
                .map_err(|e| e.at(op.site))?;
            (code, !closure.captures.is_empty())
        } else {
            let key = named.ok_or_else(arity)?;
            self.resolve(scope, key)?;
            let function = &self.functions[key];
            let sig = &function.signature;
            if sig
                .params
                .iter()
                .any(|p| p.ty != item || p.mode == Mode::Ref)
                || sig.result.as_ref() != Some(&returned)
            {
                return Err(mismatch());
            }
            self.check_table_operation(name, sig, function.body)
                .map_err(|e| e.at(op.site))?;
            (format!("&{}", sig.code), true)
        };
        let ty = Type::new(if factory { SEG } else { name }, vec![item.clone()]);
        scope.effects.annotation(&ty);
        let tree = cpp(&ty)?;
        // A named operation is a separate ordered operand, even for an
        // unqualified function pointer. Bind the operation in source order.
        if sparse {
            if !materialize {
                return ordered_with_borrow(scope, &[source], ty, true, |ns| {
                    format!("{tree}({}, {callback})", ns[0])
                });
            }
            let callback = Value::new(callback, Type::named("function"));
            return ordered_with_borrow(scope, &[source, callback], ty, true, |ns| {
                format!("{tree}({}, {})", ns[0], ns[1])
            });
        }
        let unit = match identity {
            Some(unit) => unit,
            None => self.expr(
                scope,
                id,
                arrow.as_ref().map(|_| &item),
                &guarded(protected, &source),
            )?,
        };
        let unit = element_cast(scope, unit, &item)?;
        let combine = if extrema(name) {
            let t = cpp(&item)?;
            let compare = if name == "make_min_segtree" {
                "b, a"
            } else {
                "a, b"
            };
            if materialize {
                format!(
                    "[compare = {callback}]({t} a, {t} b) -> {t} {{ return compare({compare}) ? b : a; }}"
                )
            } else {
                format!("+[]({t} a, {t} b) -> {t} {{ return ({callback})({compare}) ? b : a; }}")
            }
        } else {
            callback
        };
        if !materialize {
            return ordered_with_borrow(scope, &[source, unit], ty, true, |ns| {
                format!("{tree}({}, {}, {combine})", ns[0], ns[1])
            });
        }
        let operation = Value::new(combine, Type::named("function"));
        let (operands, unit, op) = if factory {
            ([source, unit, operation], 1, 2)
        } else {
            ([source, operation, unit], 2, 1)
        };
        ordered_with_borrow(scope, &operands, ty, true, |ns| {
            format!("{tree}({}, {}, {})", ns[0], ns[unit], ns[op])
        })
    }

    fn check_table_operation(
        &self,
        name: &str,
        sig: &Signature,
        body: &[Statement<'_>],
    ) -> Result<()> {
        let Some((
            Statement {
                kind:
                    S::Return {
                        value: Some(result),
                        ..
                    },
                ..
            },
            locals,
        )) = body.split_last()
        else {
            return Err(Diagnostic::new(format!(
                "{name} の演算関数は最後にreturn式が必要です"
            )));
        };
        let mut values = sig
            .params
            .iter()
            .map(|p| (p.name.clone(), p.ty.clone()))
            .collect::<BTreeMap<_, _>>();
        for stmt in locals {
            let bad = || {
                Diagnostic::new(format!(
                    "{name} の演算関数では検査可能な値のローカル宣言だけ使えます"
                ))
            };
            let S::Declare {
                names,
                annotation: None | Some("auto"),
                init,
                ..
            } = &stmt.kind
            else {
                return Err(bad());
            };
            let [local] = names.as_slice() else {
                return Err(bad());
            };
            if values.contains_key(*local)
                || super::capture::builtin_name(local)
                || self.records.contains(local)
                || self.functions.contains_key(*local)
            {
                return Err(Diagnostic::new(format!(
                    "{name} の演算関数で名前の重複は使えません"
                )));
            }
            let ty = projection(&self.records, &values, init)
                .or_else(|| numeric_local(&self.records, &values, init))
                .ok_or_else(|| {
                    Diagnostic::new(format!(
                        "{name} のローカル変数には検査可能な値や数値式を使ってください"
                    ))
                })?;
            values.insert((*local).to_owned(), ty);
        }
        if !safe_result(&self.records, &values, result) {
            return Err(Diagnostic::new(format!(
                "{name} の演算関数は引数と検査可能な演算だけを使ってください"
            )));
        }
        Ok(())
    }

    fn lazy_table(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let explicit = types
            .iter()
            .map(|t| parse_type_with_records(t, self.records.names()))
            .collect::<Result<Vec<_>>>()?;
        let ty = self.lazy_type(scope, &node.args[1..], explicit)?;
        self.lazy_initial(scope, &node.args[0], ty, false, protected)
    }

    /// The last five arguments are function names. Only the two preceding
    /// types may contain commas, so parse them together with the type parser.
    pub(super) fn lazy_annotation(
        &mut self,
        scope: &mut Scope,
        text: &str,
        site: crate::Location,
    ) -> Result<Type> {
        let invalid = || {
            Diagnostic::new("lazy_segment_tree の型には S, F と5つの演算関数名が必要です").at(site)
        };
        let inner = text
            .strip_prefix("lazy_segment_tree<")
            .and_then(|s| s.strip_suffix('>'))
            .ok_or_else(invalid)?;
        let mut tokens = inner.rsplitn(6, ',');
        let mut callbacks = tokens
            .by_ref()
            .take(5)
            .map(|name| Expr {
                site,
                kind: E::Name(name.trim()),
                args: vec![],
            })
            .collect::<Vec<_>>();
        let types = tokens.next().ok_or_else(invalid)?;
        callbacks.reverse();
        let fields = parse_type_with_records(&format!("tuple<{types}>"), self.records.names())?;
        if fields.args.len() != 2 {
            return Err(invalid());
        }
        self.lazy_type(scope, &callbacks, fields.args)
    }

    fn lazy_type(
        &mut self,
        scope: &mut Scope,
        callbacks: &[Expr<'_>],
        explicit: Vec<Type>,
    ) -> Result<Type> {
        if callbacks.len() != 5 {
            return Err(unsupported("lazy callback list"));
        }
        let mut functions = Vec::new();
        for (role, callback) in ["op", "e", "mapping", "composition", "id"]
            .into_iter()
            .zip(callbacks)
        {
            let key = self.table_function(
                scope,
                callback,
                format!("{role} にはトップレベルの通常関数名を指定してください"),
            )?;
            if self.functions[key].body.iter().any(direct_io) {
                return Err(Diagnostic::new(format!(
                    "lazy_segment_tree の {role} では入出力を行えません"
                ))
                .at(callback.site));
            }
            self.resolve(scope, key)?;
            functions.push((role, callback, self.functions[key].signature.clone()));
        }
        let result = |i: usize| {
            functions[i]
                .2
                .result
                .clone()
                .ok_or_else(|| unsupported("lazy callback result"))
        };
        let state = result(1)?;
        let tag = result(4)?;
        let mut ty = Type::new(LAZY, vec![state.clone(), tag.clone()]);
        if !explicit.is_empty() && explicit != ty.args {
            return Err(Diagnostic::new(
                "lazy_segment_tree の明示型 S, F は e と id の戻り値型に揃えてください",
            ));
        }
        for t in &ty.args {
            if !lazy_value(&self.records, t, &mut ty.modulus_guards) {
                return Err(Diagnostic::new(
                    "lazy_segment_tree の S と F は対応する所有値にしてください",
                ));
            }
        }
        let expected = [
            (vec![&state, &state], &state),
            (vec![], &state),
            (vec![&tag, &state], &state),
            (vec![&tag, &tag], &tag),
            (vec![], &tag),
        ];
        for ((role, site, sig), (params, returned)) in functions.into_iter().zip(expected) {
            if sig.params.len() != params.len()
                || sig.result.as_ref() != Some(returned)
                || sig
                    .params
                    .iter()
                    .zip(&params)
                    .any(|(p, t)| p.mode == Mode::Ref || &p.ty != *t)
            {
                let list = params
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                return Err(Diagnostic::new(format!(
                    "{role} の型は ({list}) -> {returned} にしてください。引数は値か const 参照です"
                ))
                .at(site.site));
            }
            ty.callbacks.push(format!("&::{}", sig.code));
        }
        scope
            .effects
            .header_features
            .insert(HeaderFeature::LazySegmentTree);
        Ok(ty)
    }

    pub(super) fn direct_lazy(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if matches!(node.kind, E::DefaultInit) {
            return Ok(Value::new(format!("{}(0LL)", cpp(ty)?), ty.clone()));
        }
        let [arg] = node.args.as_slice() else {
            return Err(Diagnostic::new(
                "遅延セグ木の直接初期化には列・長さ・同じ型の木のいずれかを1つ指定してください",
            ));
        };
        self.lazy_initial(scope, arg, ty.clone(), true, protected)
    }

    fn lazy_initial(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        ty: Type,
        direct: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let tree = cpp(&ty)?;
        let state = &ty.args[0];
        let array = Type::new("vec", vec![state.clone()]);
        let init = if direct && matches!(arg.kind, E::DirectInit { .. }) {
            self.table_source(scope, arg, Some(state), state, true, protected)?
        } else {
            let hint =
                (empty_array(arg) || direct && matches!(arg.kind, E::Array)).then_some(&array);
            self.expr(scope, arg, hint, protected)?
        };
        if direct && init.ty.name == LAZY {
            if init.ty != ty {
                return Err(Diagnostic::new(
                    "遅延セグ木のコピー元は演算関数を含めて同じ型にしてください",
                )
                .at(arg.site));
            }
            return Ok(init);
        }
        let source = match init.ty.name.as_str() {
            "i32" | "i64" => format!("static_cast<long long>({})", init.code),
            "u32" | "u64" => format!("::kuma_rt::numeric_cast<long long>({})", init.code),
            "i128" | "u128" => wide_index(&init.code, LAZY, "length"),
            _ => check_source(scope, arg, init, LAZY, Some(state))?.code,
        };
        Ok(Value::new(format!("{tree}({source})"), ty))
    }

    fn table_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (src, args) = node.args.split_first().ok_or_else(|| unsupported(name))?;
        let family = receiver_kind(scope, src).ok_or_else(|| unsupported(name))?;
        let probes = match (family, name) {
            (STATIC, "size") => 19,
            (SWAG, "size") => 21,
            (SWAG, "empty") => 8,
            (SWAG, "clear") => 4,
            (SWAG, "reserve" | "push_back" | "pop_front" | "prod") => 1,
            (SWAG, "front" | "back") => 2,
            (_, "size") => 22,
            (_, "empty") => 9,
            (_, "all_prod" | "query" | "apply") => 1,
            (_, "get") => 4,
            (_, "set") => 5,
            (_, "prod" | "build") => 2,
            _ => 0,
        };
        let receiver = self.receiver_with_probes(scope, node, src, protected, probes)?;
        let kind = receiver.ty.name.as_str();
        let element = receiver.ty.args.first().ok_or_else(|| unsupported(name))?;
        let count = args.len();
        let boundary = matches!(name, "max_right" | "min_left");
        let arity = match name {
            "get" | "build" | "reserve" | "push_back" => 1,
            "prod" if kind == SWAG => 0,
            "apply" if count == 3 => 3,
            "set" | "apply" | "prod" | "query" | "min" | "idempotent_query" | "max_right"
            | "min_left" => 2,
            _ => 0,
        };
        if typed || count != arity {
            if boundary {
                return Err(Diagnostic::new(format!(
                    "{kind} の {name} は端点と述語を指定してください"
                )));
            }
            let owner = if kind == STATIC {
                receiver.ty.to_string()
            } else {
                kind.to_owned()
            };
            return Err(Diagnostic::new(format!(
                "{owner} の {name} の引数を確認してください"
            )));
        }
        let mutate = matches!(
            name,
            "set" | "build" | "apply" | "clear" | "reserve" | "push_back" | "pop_front"
        );
        if mutate {
            receiver.writable_in(scope, protected)?;
        }
        let guarded = guarded(protected, &receiver);
        let dynamic = element.name == "dynamic_modint";
        if boundary {
            return self.table_boundary(scope, name, receiver, &args[0], &args[1], &guarded);
        }
        if name == "build" {
            let value =
                self.tree_source(scope, &args[0], Some(element), element, true, &guarded)?;
            let values = check_source(scope, &args[0], value, kind, Some(element))?;
            let rebuild = kind == SPARSE && dynamic;
            return ordered_with_borrow(
                scope,
                &[receiver, values],
                Type::named("void"),
                true,
                |ns| {
                    if rebuild {
                        return format!("{}.rebuild_without_identity({})", ns[0], ns[1]);
                    }
                    let data = storage(&ns[0], dynamic);
                    checked_call(dynamic, &ns[1], format!("{data}.build({})", ns[1]))
                },
            );
        }
        let target = match name {
            _ if mutate => Type::named("void"),
            "size" => Type::named(if kind == SWAG { "i64" } else { "i32" }),
            "empty" => Type::named("bool"),
            _ => element.clone(),
        };
        let mut values = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let payload = matches!(name, "apply" | "set" | "push_back") && i + 1 == count;
            let expected = if name == "apply" {
                receiver.ty.args.get(1).ok_or_else(|| unsupported(name))?
            } else {
                element
            };
            let mut value = self.expr(
                scope,
                arg,
                (kind == LAZY && payload).then_some(expected),
                &guarded,
            )?;
            if kind == LAZY && !payload && !value.ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{name} の添字と端点には整数を使ってください"
                ))
                .at(arg.site));
            }
            if payload && (kind == LAZY || kind == SWAG) {
                value = element_cast(scope, value, expected).map_err(|e| e.at(arg.site))?;
            }
            values.push(value);
        }
        if kind == SWAG {
            let method = if name == "reserve" {
                if !values[0].ty.is_integer() {
                    return Err(Diagnostic::new(
                        "reserve の容量には非負整数を指定してください",
                    ));
                }
                if ordinary(&values[0].ty) {
                    "reserve"
                } else {
                    "reserve_wide"
                }
            } else {
                name
            };
            values.insert(0, receiver);
            return ordered_with_borrow(scope, &values, target, true, |ns| {
                let recv = storage(&ns[0], dynamic);
                let call = format!("{recv}.{method}({})", ns[1..].join(", "));
                if name == "push_back" {
                    checked_call(dynamic, &ns[1], call)
                } else {
                    call
                }
            });
        }
        if kind == STATIC {
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{} の添字と端点には整数を使ってください",
                    receiver.ty
                )));
            }
        } else if kind != LAZY {
            if values.first().is_some_and(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の添字は整数にしてください"
                )));
            }
            if name == "set" {
                let value = values.pop().ok_or_else(|| unsupported(name))?;
                values.push(element_cast(scope, value, element).map_err(|e| e.at(args[1].site))?);
            } else if values.get(1).is_some_and(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の端点は整数にしてください"
                )));
            }
        }
        let recv = scope.fresh(kind);
        let call = snapshots(scope, &values, target, |ns| {
            if matches!(kind, LAZY | STATIC) {
                let args = values
                    .iter()
                    .zip(ns)
                    .enumerate()
                    .map(|(i, (v, s))| {
                        if mutate && i + 1 == count {
                            return s.clone();
                        }
                        match v.ty.name.as_str() {
                            "u32" | "u64" if kind == STATIC => {
                                format!("::kuma_rt::numeric_cast<long long>({s})")
                            }
                            "i128" | "u128" => wide_index(s, kind, "index"),
                            _ => s.clone(),
                        }
                    })
                    .collect::<Vec<_>>();
                return lazy_operation(&receiver.ty, &recv, name, &args);
            }
            let data = storage(&recv, dynamic);
            if kind == SPARSE && values.iter().all(|v| ordinary(&v.ty)) {
                return format!("{data}.{name}({})", ns.join(", "));
            }
            let check = match name {
                "set" | "get" => format!(
                    "if ({0} < 0 || {0} >= {data}.size()) throw std::out_of_range(\"{kind}: invalid index\"); ",
                    ns[0]
                ),
                "prod" | "query" | "idempotent_query" => {
                    let (op, error) = if kind == SPARSE {
                        (">=", "invalid nonempty interval")
                    } else {
                        (">", "invalid interval")
                    };
                    let (l, r) = (&ns[0], &ns[1]);
                    format!(
                        "if ({l} < 0 || {r} < 0 || {l} > {data}.size() || {r} > {data}.size() || static_cast<int>({l}) {op} static_cast<int>({r})) throw std::out_of_range(\"{kind}: {error}\"); "
                    )
                }
                _ => String::new(),
            };
            let call = if name == "set" {
                checked_call(
                    dynamic,
                    &ns[1],
                    format!("{data}.set_checked(static_cast<int>({}), {})", ns[0], ns[1]),
                )
            } else {
                let args = ns
                    .iter()
                    .map(|n| format!("static_cast<int>({n})"))
                    .collect::<Vec<_>>();
                format!("{data}.{name}({})", args.join(", "))
            };
            format!(
                "([&]() {{ {check}{}{call}; }}())",
                if mutate { "" } else { "return " }
            )
        })?;
        Ok(bind_receiver(&recv, &receiver.code, call))
    }

    fn boundary_arrow(
        &mut self,
        scope: &mut Scope,
        predicate: &Expr<'_>,
        item: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let mut arrow = self.local_callback(scope, predicate, protected)?;
        let closure = std::sync::Arc::make_mut(&mut arrow);
        let node = closure.node;
        let ([body], [annotation]) = (node.args.as_slice(), closure.annotations.as_slice()) else {
            return Err(
                Diagnostic::new("境界探索のアロー述語は x => 条件 の形にしてください")
                    .at(node.site),
            );
        };
        if matches!(node.kind, E::PatternLambda { .. }) {
            return Err(
                Diagnostic::new("境界探索のアロー述語は x => 条件 の形にしてください")
                    .at(node.site),
            );
        }
        if annotation
            .as_ref()
            .is_some_and(|p| p.mode == Mode::Ref || &p.ty != item)
        {
            return Err(Diagnostic::new(format!(
                "境界探索の述語は {item} を値か const 参照で受け取ってください"
            ))
            .at(node.site));
        }
        let param = node.arrow_names()[0];
        if !boundary_condition(body, param, &closure.captures) {
            return Err(Diagnostic::new(
                "境界探索のアロー述語には呼び出しや副作用のない条件式を指定してください",
            )
            .at(node.site));
        }
        let mut captures = Vec::new();
        for key in &closure.capture_order {
            let symbol = closure
                .captures
                .get_mut(key)
                .ok_or_else(|| unsupported("predicate capture"))?;
            if !symbol.ty.is_numeric() && !matches!(symbol.ty.name.as_str(), "bool" | "char") {
                return Err(Diagnostic::new(
                    "境界探索のアロー述語では整数・f64・ld・bool・char の値を捕捉できます",
                )
                .at(node.site));
            }
            let id = scope.fresh("predicate_capture");
            captures.push(format!("{id} = {}", symbol.code));
            symbol.origins = BTreeSet::from([id.clone()]);
            symbol.code = id;
            symbol.readonly = true;
            symbol.definition = None;
        }
        closure.capture_list = Some(format!("[{}]", captures.join(", ")));
        let (code, result) =
            self.apply_callback(scope, closure, std::slice::from_ref(item), protected, None)?;
        if result != Type::named("bool") {
            return Err(
                Diagnostic::new("境界探索のアロー述語は bool を返してください").at(node.site),
            );
        }
        Ok(code)
    }

    fn table_boundary(
        &mut self,
        scope: &mut Scope,
        name: &str,
        receiver: Value,
        index: &Expr<'_>,
        predicate: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let lazy = receiver.ty.name == LAZY;
        let endpoint = self.expr(scope, index, None, protected)?;
        if !endpoint.ty.is_integer() {
            return Err(if lazy {
                Diagnostic::new(format!("{name} の端点には整数を使ってください")).at(index.site)
            } else {
                Diagnostic::new(format!("{name} の端点は整数にしてください"))
            });
        }
        let item = &receiver.ty.args[0];
        let lazy_names = lazy.then(|| (scope.fresh(LAZY), scope.fresh("boundary")));
        let code = if self.is_local_arrow(scope, predicate) {
            self.boundary_arrow(scope, predicate, item, protected)?
        } else {
            let key = self.table_function(
                scope,
                predicate,
                format!("{name} の述語には通常関数名かアロー式を渡してください"),
            )?;
            self.resolve(scope, key)?;
            let function = &self.functions[key];
            let sig = &function.signature;
            if sig.params.len() != 1
                || sig.params[0].mode == Mode::Ref
                || &sig.params[0].ty != item
                || sig.result.as_ref() != Some(&Type::named("bool"))
            {
                let kind = if lazy {
                    format!(" {item} ")
                } else {
                    "要素型".to_owned()
                };
                return Err(Diagnostic::new(format!(
                    "{name} の述語は{kind}を値か const 参照で受け取り bool を返してください"
                ))
                .at(predicate.site));
            }
            if !matches!(function.body,[Statement{kind:S::Return{value:Some(e),..},..}] if predicate_safe(e,&sig.params[0].name,lazy))
            {
                let restriction = if lazy { "呼び出し" } else { "捕捉" };
                return Err(Diagnostic::new(format!(
                    "{name} の述語は{restriction}や副作用のない単一 return 式にしてください"
                ))
                .at(predicate.site));
            }
            if lazy {
                format!("&::{}", sig.code)
            } else {
                format!("&{}", sig.code)
            }
        };
        let ty = Type::named("i32");
        if let Some((recv, boundary)) = lazy_names {
            let offset = if matches!(endpoint.ty.name.as_str(), "i128" | "u128") {
                wide_index(&boundary, LAZY, "endpoint")
            } else {
                boundary.clone()
            };
            let call = lazy_operation(&receiver.ty, &recv, name, &[offset, code]);
            let t = cpp(&endpoint.ty)?;
            return Ok(Value::new(
                format!(
                    "([&]() {{ auto&& {recv} = {}; {t} {boundary} = {}; return {call}; }}())",
                    receiver.code, endpoint.code
                ),
                ty,
            ));
        }
        let recv = scope.fresh(SEG);
        let pred = scope.fresh("boundary_predicate");
        let data = storage(&recv, item.name == "dynamic_modint");
        let call = ordered(scope, &[endpoint], ty, |ns| {
            let x = &ns[0];
            format!(
                "([&]() {{ if ({x} < 0 || {x} > {data}.size()) throw std::out_of_range(\"segment_tree: invalid endpoint\"); const auto {pred} = {code}; if (!{pred}({data}.prod(0, 0))) throw std::invalid_argument(\"segment_tree: predicate must accept identity\"); return {data}.{name}(static_cast<int>({x}), {pred}); }}())"
            )
        })?;
        Ok(bind_receiver(&recv, &receiver.code, call))
    }
}

fn bind_receiver(recv: &str, source: &str, call: Value) -> Value {
    let prefix = if call.ty.name == "void" {
        ""
    } else {
        "return "
    };
    Value::new(
        format!(
            "([&]() {{ auto&& {recv} = {source}; {prefix}{}; }}())",
            call.code
        ),
        call.ty,
    )
}
fn ordinary(t: &Type) -> bool {
    matches!(t.name.as_str(), "i32" | "i64")
}
pub(super) fn wide_index(code: &str, family: &str, what: &str) -> String {
    format!(
        "static_cast<int>(::kuma_rt::checked_vector_index({code}, std::numeric_limits<int>::max(), true, \"{family}: invalid {what}\"))"
    )
}
fn storage(recv: &str, dynamic: bool) -> String {
    format!(
        "{recv}{}.checked_range()",
        if dynamic { ".current()" } else { "" }
    )
}
fn checked_call(dynamic: bool, arg: &str, call: String) -> String {
    if dynamic {
        format!("([&]() {{ ::kuma_rt::validate_current_modints({arg}); return {call}; }}())")
    } else {
        call
    }
}
fn lazy_operation(ty: &Type, recv: &str, name: &str, args: &[String]) -> String {
    let ns = args.join(", ");
    if ty.modulus_guards.is_empty() {
        return format!("{recv}.{name}({ns})");
    }
    let check = if matches!(name, "set" | "apply") {
        format!(
            "::kuma_rt::validate_current_modints({}); ",
            args.last().unwrap()
        )
    } else {
        String::new()
    };
    format!("{recv}.with_current([&](auto& storage) {{ {check}return storage.{name}({ns}); }})")
}

// A reduction may inspect its two arguments, known owning fields and literal
// tuple positions. Local arithmetic is deliberately narrower than the return
// expression. The ordinary function checker has already checked its types.
type Locals = BTreeMap<String, Type>;
fn projection(records: &Records<'_>, values: &Locals, node: &Expr<'_>) -> Option<Type> {
    match node.kind {
        E::Name(key) => values.get(key).cloned(),
        E::Member(field) => {
            let owner = projection(records, values, node.args.first()?)?;
            if matches!(owner.name.as_str(), "pair" | "tuple")
                && owner.args.len() == 2
                && matches!(field, "first" | "second")
            {
                return owner.args.get(usize::from(field == "second")).cloned();
            }
            let record = records.get(owner.name.strip_prefix("record:")?).ok()?;
            record
                .fields
                .iter()
                .find(|f| f.name == field)
                .map(|f| f.ty.clone())
        }
        E::Index => {
            let owner = projection(records, values, node.args.first()?)?;
            let E::Literal { ty: "i64", raw } = node.args.get(1)?.kind else {
                return None;
            };
            if !matches!(owner.name.as_str(), "pair" | "tuple")
                || !raw.bytes().all(|b| b.is_ascii_digit())
            {
                return None;
            }
            owner.args.get(raw.parse::<usize>().ok()?).cloned()
        }
        _ => None,
    }
}
fn numeric_local(records: &Records<'_>, values: &Locals, node: &Expr<'_>) -> Option<Type> {
    if let Some(ty) = projection(records, values, node) {
        return (ty.is_number() || ty.is_modint()).then_some(ty);
    }
    match node.kind {
        E::Literal {
            ty: "i32" | "i64" | "f64",
            ..
        } => Some(Type::named("i64")),
        E::Unary("+" | "-") | E::Binary("+" | "-" | "*" | "/" | "%") => {
            let mut result = None;
            for arg in &node.args {
                result = Some(numeric_local(records, values, arg)?);
            }
            result
        }
        _ => None,
    }
}

fn safe_result(records: &Records<'_>, values: &Locals, node: &Expr<'_>) -> bool {
    if projection(records, values, node).is_some() {
        return true;
    }
    let ok = match &node.kind {
        E::Literal {
            ty: "i32" | "i64" | "f64" | "bool" | "char" | "string",
            ..
        }
        | E::Conditional => true,
        E::Tuple => node.args.len() >= 2,
        E::Unary("+" | "-" | "~" | "!")
        | E::Binary(
            "+" | "-" | "*" | "%" | "&" | "|" | "^" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&"
            | "||",
        ) => true,
        E::Call {
            name,
            types,
            method: false,
        } => match *name {
            "modint" => types.len() == 1 && node.args.len() <= 1,
            "min" | "max" | "pair" => types.is_empty() && node.args.len() == 2,
            "mint998244353" | "mint1000000007" => types.is_empty() && node.args.len() == 1,
            _ => {
                types.is_empty()
                    && records
                        .get(name)
                        .is_ok_and(|r| r.fields.len() == node.args.len())
            }
        },
        _ => false,
    };
    ok && node.args.iter().all(|e| safe_result(records, values, e))
}

fn boundary_condition(
    node: &Expr<'_>,
    param: &str,
    captures: &BTreeMap<String, crate::scope::Symbol>,
) -> bool {
    let allowed = match &node.kind {
        E::Name(name) => *name == param || captures.contains_key(*name),
        E::Literal { .. }
        | E::Member(_)
        | E::Unary("!")
        | E::Binary("==" | "!=" | "<" | "<=" | ">" | ">=" | "&&" | "||")
        | E::CompareChain(_) => true,
        _ => false,
    };
    allowed
        && node
            .args
            .iter()
            .all(|arg| boundary_condition(arg, param, captures))
}

fn predicate_safe(node: &Expr<'_>, param: &str, lazy: bool) -> bool {
    let allowed = match &node.kind {
        E::Name(name) => *name == param,
        E::Literal { .. } | E::Member(_) | E::Binary("==" | "!=" | "<" | "<=" | ">" | ">=") => true,
        E::Unary("!") | E::Binary("&&" | "||") => lazy,
        E::Tuple
        | E::Unary("+" | "-" | "~")
        | E::Binary("+" | "-" | "*" | "%" | "&" | "|" | "^") => !lazy,
        E::Call {
            name: "min" | "max",
            method: false,
            types,
        } => !lazy && types.is_empty() && node.args.len() == 2,
        _ => false,
    };
    allowed && node.args.iter().all(|arg| predicate_safe(arg, param, lazy))
}

fn lazy_value(records: &Records<'_>, ty: &Type, guards: &mut Vec<Type>) -> bool {
    if ty.name == "dynamic_modint" && !guards.contains(ty) {
        guards.push(ty.clone());
    }
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records.get(name).is_ok_and(|r| {
            !r.fields.is_empty() && r.fields.iter().all(|f| lazy_value(records, &f.ty, guards))
        });
    }
    match ty.name.as_str() {
        "bool" | "char" | "string" => true,
        "array" => ty
            .args
            .first()
            .is_some_and(|t| lazy_value(records, t, guards)),
        "pair" | "tuple" | "optional" | "vec" | "deque" | "list" | "set" | "dict" | "multiset"
        | "multimap" | "unordered_map" | "unordered_multimap" | "unordered_set"
        | "unordered_multiset" => ty.args.iter().all(|t| lazy_value(records, t, guards)),
        _ => ty.is_numeric() || ty.is_modint(),
    }
}

fn io_expr(node: &Expr<'_>) -> bool {
    match &node.kind {
        E::Call { name, .. } | E::KeywordCall { name, .. } | E::TypedOptions { name, .. }
            if matches!(
                *name,
                "input"
                    | "print"
                    | "debug"
                    | "flush"
                    | "discard_line"
                    | "read_graph"
                    | "read_tree"
                    | "write_graph"
            ) =>
        {
            true
        }
        E::KeywordCall { keywords, .. } if keywords.iter().any(|(_, e)| io_expr(e)) => true,
        E::BlockLambda { body, .. } if body.iter().any(direct_io) => true,
        _ => node.args.iter().any(io_expr),
    }
}
fn direct_io(stmt: &Statement<'_>) -> bool {
    match &stmt.kind {
        S::Cpp23 { .. }
        | S::Write(_)
        | S::Return {
            direct_input: true, ..
        } => true,
        S::Declare { init, .. }
        | S::Reference { init, .. }
        | S::Assign { rhs: init, .. }
        | S::Expression(init) => io_expr(init),
        S::AssignTarget { lhs, rhs, .. } => io_expr(lhs) || io_expr(rhs),
        S::Return { value, .. } | S::Throw(value) | S::EntryReturn(value) => {
            value.as_ref().is_some_and(io_expr)
        }
        S::If {
            initializer,
            test,
            body,
            otherwise,
        } => {
            initializer.as_deref().is_some_and(direct_io)
                || io_expr(test)
                || body.iter().chain(otherwise).any(direct_io)
        }
        S::While {
            initializer,
            test,
            body,
            ..
        } => {
            initializer.as_deref().is_some_and(direct_io)
                || io_expr(test)
                || body.iter().any(direct_io)
        }
        S::CountedFor {
            initializers,
            condition_declaration,
            test,
            updates,
            body,
        } => {
            initializers
                .iter()
                .chain(updates)
                .chain(body)
                .any(direct_io)
                || condition_declaration.as_deref().is_some_and(direct_io)
                || test.as_ref().is_some_and(io_expr)
        }
        S::Rep { count, body, .. }
        | S::For {
            source: count,
            body,
            ..
        }
        | S::ReferenceFor {
            source: count,
            body,
            ..
        } => io_expr(count) || body.iter().any(direct_io),
        S::CaseBlock(body) | S::Main(body) | S::Function { body, .. } => body.iter().any(direct_io),
        S::Try {
            body,
            handlers,
            cleanup,
        } => {
            body.iter().any(direct_io)
                || handlers.iter().any(|h| h.body.iter().any(direct_io))
                || cleanup
                    .as_ref()
                    .is_some_and(|(_, b)| b.iter().any(direct_io))
        }
        S::Switch {
            initializer,
            subject,
            labels,
        } => {
            initializer.as_deref().is_some_and(direct_io)
                || io_expr(subject)
                || labels.iter().any(|label| label.body.iter().any(direct_io))
        }
        _ => false,
    }
}
