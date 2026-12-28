//! In-place compression, coordinate lookup and order statistics.
//! Keep key conversions checked, and bind mutable projections exactly once.
use super::{
    Checker, Result,
    dictionary::{self, key_check, ordered_keys},
    dispatch_graph::guarded,
    graph::{cpp, vector},
    range_tables::check_source,
    utility::declared_type,
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

const COORD: &str = "coordinate_compressor";
const SMALLEST: &str = "k_smallest_sum";
const WAVELET: &str = "wavelet_matrix";
const WEIGHTED: &str = "weighted_wavelet_matrix";

fn owner<'a>(scope: &'a Scope, source: &'a Expr<'_>) -> Option<&'a str> {
    match source.kind {
        E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        }
        | E::TypedOptions {
            name,
            method: false,
            ..
        } if scope.find(name).is_none() => Some(name),
        _ => Some(&declared_type(scope, source)?.name),
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    if !method {
        return matches!(name, COORD | SMALLEST | WAVELET | WEIGHTED | "compress")
            && scope.find(name).is_none();
    }
    if matches!(name, "has_index" | "in_range") {
        return true;
    }
    // indices() is unique to coordinate compressors. An inferred arrow
    // return type becomes known only after type-checking its receiver.
    if name == "indices"
        && node.args.first().is_some_and(|src| {
            matches!(src.kind, E::Call { method: false, .. }) && owner(scope, src).is_none()
        })
    {
        return true;
    }
    match node.args.first().and_then(|src| owner(scope, src)) {
        Some(COORD) => matches!(
            name,
            "size" | "index" | "indices" | "lower_bound" | "upper_bound" | "value" | "values"
        ),
        Some(SMALLEST) => matches!(
            name,
            "insert" | "erase_one" | "size" | "sum" | "kth" | "try_kth"
        ),
        Some(WAVELET) => matches!(name, "size" | "kth"),
        Some(WEIGHTED) => matches!(name, "size" | "kth" | "sum_le"),
        _ => false,
    }
}

// Earlier overloads query the same receiver before committing to this
// one. Their visits affect editor references and generated local names.
fn probes(kind: &str, name: &str) -> u64 {
    match (kind, name) {
        (SMALLEST, "size") => 13,
        (SMALLEST, "insert") => 3,
        (SMALLEST, "erase_one") | (COORD, "values") | (WAVELET | WEIGHTED, "kth") => 1,
        (COORD, "size") => 18,
        (WAVELET | WEIGHTED, "size") => 19,
        _ => 0,
    }
}

impl Checker<'_> {
    fn has_index(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let source = &node.args[0];
        let owner = self.expr(scope, source, None, protected)?;
        let sequence = |name: &str| matches!(name, "vec" | "array" | "deque" | "string");
        let kind = owner.ty.name.as_str();
        if !sequence(kind) && kind != "Point" {
            return Err(Diagnostic::new(
                "has_index は配列・固定長配列・deque・文字列・Point に使ってください",
            ));
        }
        let grid = !matches!(kind, "string" | "Point")
            && owner.ty.args.first().is_some_and(|row| sequence(&row.name));
        if node.args.len() == 3 && !grid {
            return Err(Diagnostic::new(
                "has_index(r, c) には行ごとに添字でアクセスできる配列が必要です",
            ));
        }
        let guarded = guarded(protected, &owner);
        let mut values = vec![owner];
        for index in &node.args[1..] {
            values.push(self.expr(scope, index, None, &guarded)?);
        }
        let coord = &values[1].ty;
        let pair =
            grid && values.len() == 2 && matches!(coord.name.as_str(), "pair" | "tuple" | "Point");
        if pair {
            if coord.name != "Point" && coord.args.len() != 2 {
                return Err(Diagnostic::new(
                    "has_index(p) の座標は (行, 列) の2要素にしてください",
                )
                .at(node.args[1].site));
            }
            if !super::utility::point(coord) {
                return Err(
                    Diagnostic::new("has_index(p) の行・列には整数を指定してください")
                        .at(node.args[1].site),
                );
            }
        } else if values[1..].iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(
                "has_index の添字には整数を指定してください",
            ));
        }
        ordered_with_borrow(scope, &values, Type::named("bool"), true, |ns| {
            let indices = if pair {
                super::utility::grid_indices(&ns[1], coord).join(", ")
            } else {
                ns[1..].join(", ")
            };
            format!("::kuma_rt::has_index({}, {indices})", ns[0])
        })
    }

    pub(super) fn sequence_index(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types, options) = match &n.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                (*name, *method, &[][..], true)
            }
            _ => return Err(unsupported("sequence index")),
        };
        if method && name == "has_index" {
            if options || !types.is_empty() || !matches!(n.args.len(), 2 | 3) {
                return Err(Diagnostic::new(
                    "has_index(i) または has_index(r, c) を使ってください",
                ));
            }
            return self.has_index(scope, n, protected);
        }
        if method && name == "in_range" {
            if options || !types.is_empty() || n.args.len() != 2 {
                return Err(Diagnostic::new("x.in_range(整数範囲) と書いてください"));
            }
            let x = self.expr(scope, &n.args[0], None, protected)?;
            let range = self.expr(scope, &n.args[1], None, protected)?;
            if !x.ty.is_integer() || range.ty.name != "range" {
                return Err(Diagnostic::new(
                    "in_range は整数に使い、引数に整数範囲を指定してください",
                ));
            }
            return snapshots(scope, &[x, range], Type::named("bool"), |ns| {
                format!("{}.contains({})", ns[1], ns[0])
            });
        }
        if !method && self.records.contains(name) {
            if matches!(n.kind, E::Call { .. }) {
                scope.record_use(name, n.site);
            }
            return self.construct_record(scope, n, name, false, protected);
        }
        if method {
            let (source, args) = n.args.split_first().ok_or_else(|| unsupported(name))?;
            let extra = owner(scope, source).map_or(0, |kind| probes(kind, name));
            let receiver = self.receiver_with_probes(scope, n, source, protected, extra)?;
            let kind = receiver.ty.name.as_str();
            if name == "indices" && kind != COORD {
                return Err(unsupported(name));
            }
            let arity = match (kind, name) {
                (SMALLEST, "insert" | "erase_one") => 1,
                (COORD, "index" | "indices" | "lower_bound" | "upper_bound" | "value") => 1,
                (WAVELET | WEIGHTED, "kth" | "sum_le") => 3,
                _ => 0,
            };
            if options || !types.is_empty() || args.len() != arity {
                let owner = if matches!(kind, WAVELET | WEIGHTED) {
                    receiver.ty.to_string()
                } else {
                    kind.to_owned()
                };
                return Err(Diagnostic::new(format!(
                    "{owner} の {name} の引数を確認してください"
                )));
            }
            let guard = guarded(protected, &receiver);
            return match kind {
                SMALLEST => {
                    if arity != 0 {
                        receiver.writable_in(scope, protected)?;
                    }
                    let item = receiver
                        .ty
                        .args
                        .first()
                        .cloned()
                        .unwrap_or_else(|| Type::named("i64"));
                    let mut values = vec![receiver];
                    if let Some(arg) = args.first() {
                        let value = self.expr(scope, arg, None, &guard)?;
                        values.push(element_cast(scope, value, &item).map_err(|e| e.at(arg.site))?);
                    }
                    let result = match name {
                        "insert" => Type::named("void"),
                        "erase_one" => Type::named("bool"),
                        "size" => Type::named("i64"),
                        "sum" => item,
                        "kth" => Type::new("pair", vec![Type::named("bool"), item]),
                        "try_kth" => Type::new("optional", vec![item]),
                        _ => return Err(unsupported(name)),
                    };
                    ordered_with_borrow(scope, &values, result, true, |ns| {
                        format!("{}.{name}({})", ns[0], ns[1..].join(", "))
                    })
                }
                COORD => self.coordinate_query(scope, receiver, name, args, &guard),
                WAVELET | WEIGHTED => self.wavelet_query(scope, receiver, name, args, &guard),
                _ => Err(unsupported(kind)),
            };
        }
        let args = n.args.as_slice();
        if name == "compress" {
            if options || !types.is_empty() || args.len() != 1 {
                return Err(Diagnostic::new("compress(配列) と書いてください"));
            }
            let source = self.expr(scope, &args[0], None, protected)?;
            return compress(scope, source, protected);
        }
        if options || types.len() > 1 || args.len() > 1 || name != COORD && args.is_empty() {
            return Err(Diagnostic::new(match name {
                COORD => "coordinate_compressor<T>([列]) と書いてください".to_owned(),
                SMALLEST => "k_smallest_sum<T>(k) と書いてください".to_owned(),
                _ => format!("{name}(列) または {name}<T>(列) と書いてください"),
            }));
        }
        let declared = types
            .first()
            .map(|spelling| parse_type_with_records(spelling, self.records.names()))
            .transpose()?;
        let hint = hint.filter(|ty| ty.name == name);
        let target = declared.as_ref().or_else(|| hint?.args.first());
        match name {
            SMALLEST => {
                let result = match declared {
                    Some(t) if !t.is_numeric() => {
                        return Err(Diagnostic::new(
                            "k_smallest_sum の要素型には i32・i64・i128・u32・u64・u128・f64・ld を使ってください",
                        ));
                    }
                    Some(t) if t.name != "i64" => Type::new(name, vec![t]),
                    Some(_) => Type::named(name),
                    None => hint.cloned().unwrap_or_else(|| Type::named(name)),
                };
                let count = self.expr(scope, &args[0], None, protected)?;
                if !count.ty.is_integer() {
                    return Err(Diagnostic::new("k_smallest_sum の k は整数にしてください")
                        .at(args[0].site));
                }
                let storage = cpp(&result)?;
                Ok(Value::new(
                    format!(
                        "{storage}(::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), true, \"k_smallest_sum: k must be in [0, INT_MAX]\"))",
                        count.code
                    ),
                    result,
                ))
            }
            COORD => self.coordinate_storage(scope, args.first(), target, protected),
            WAVELET | WEIGHTED => {
                if target.is_some_and(|t| !t.is_integer()) {
                    return Err(Diagnostic::new(format!(
                        "{name} の型引数は整数型にしてください"
                    )));
                }
                let arg = &args[0];
                let src =
                    self.tree_source(scope, arg, target, &Type::named("i64"), false, protected)?;
                let src = check_source(scope, arg, src, name, target)?;
                if !src.ty.args[0].is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} には整数型の列を指定してください"
                    ))
                    .at(arg.site));
                }
                let ty = Type::new(name, src.ty.args);
                scope.effects.annotation(&ty);
                Ok(Value::new(format!("{}({})", cpp(&ty)?, src.code), ty))
            }
            _ => Err(unsupported(name)),
        }
    }

    fn wavelet_query(
        &mut self,
        scope: &mut Scope,
        receiver: Value,
        name: &str,
        args: &[Expr<'_>],
        guard: &BTreeSet<String>,
    ) -> Result<Value> {
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, guard))
            .collect::<Result<Vec<_>>>()?;
        if values.iter().any(|v| !v.ty.is_integer()) {
            let parameters = if name == "sum_le" {
                "端点と上限値"
            } else {
                "端点と順位"
            };
            return Err(Diagnostic::new(format!(
                "{} の{parameters}には整数を使ってください",
                receiver.ty
            )));
        }
        let family = &receiver.ty.name;
        let recv = scope.fresh(family);
        let ty = match name {
            "size" => Type::named("i32"),
            "sum_le" => Type::named("i64"),
            _ => receiver.ty.args[0].clone(),
        };
        let call = snapshots(scope, &values, ty, |ns| {
            let arguments=values.iter().zip(ns).enumerate().map(|(i,(v,n))|{
                if name=="sum_le"&&i==2{return n.clone();}
                match v.ty.name.as_str(){
                    "u32"|"u64"=>format!("::kuma_rt::numeric_cast<long long>({n})"),
                    "i128"|"u128"=>{
                        let role=if i==2{"rank"}else{"interval"};
                        format!("static_cast<int>(::kuma_rt::checked_vector_index({n}, std::numeric_limits<int>::max(), true, \"{family}: invalid {role}\"))")
                    }
                    _=>n.clone(),
                }
            }).collect::<Vec<_>>();
            format!("{recv}.{name}({})", arguments.join(", "))
        })?;
        Ok(bind(&recv, &receiver.code, call))
    }

    fn coordinate_storage(
        &mut self,
        scope: &mut Scope,
        arg: Option<&Expr<'_>>,
        target: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = Type::named("i64");
        let (source, actual) = if let Some(arg) = arg {
            let value = self.tree_source(
                scope,
                arg,
                target,
                target.unwrap_or(&default),
                target.is_some(),
                protected,
            )?;
            if !dictionary::source_type(&value.ty) {
                return Err(Diagnostic::new(
                    "coordinate_compressor には走査できる列を渡してください",
                )
                .at(arg.site));
            }
            let item = value.ty.loop_element()?;
            (Some(value), item)
        } else {
            (None, default.clone())
        };
        // The default coordinate domain widens i32 values to i64. Returned
        // indices and the number of distinct keys remain signed i32.
        let element = target.unwrap_or(if actual.name == "i32" {
            &default
        } else {
            &actual
        });
        let key = if matches!(element.name.as_str(), "queue" | "stack") {
            &element.args[0]
        } else {
            element
        };
        if !dictionary::supports_key(Some(&self.records), key) {
            return Err(Diagnostic::new(
                "coordinate_compressor の要素型には比較可能な所有値を使ってください",
            ));
        }
        if source.is_some() && &actual != element && !(actual.is_integer() && element.is_integer())
        {
            return Err(Diagnostic::new(
                "coordinate_compressor の要素型と列の要素型を揃えてください",
            ));
        }
        let ty = Type::new(COORD, vec![element.clone()]);
        let storage = cpp(&ty)?;
        scope.effects.annotation(&ty);
        let Some(value) = source else {
            return Ok(Value::new(format!("{storage}{{}}"), ty));
        };
        let tmp = scope.fresh("tmp");
        let check = key_check(&self.records, scope, element, "x");
        let finite = |source: &str| {
            if check.is_empty() {
                String::new()
            } else {
                format!("for (const auto& x : {source}) {{ {check} }} ")
            }
        };
        let code = if value.ty.name == "vec" && &actual == element {
            let finite = finite(&tmp);
            format!(
                "([&]() {{ if ({tmp}.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::length_error(\"coordinate_compressor: size too large\"); {finite}return {storage}({tmp}); }}())"
            )
        } else {
            let source = rows(&tmp, &value.ty);
            let count = scope.fresh("count");
            let data = scope.fresh("values");
            let t = cpp(element)?;
            let convert = if &actual == element {
                format!("::kuma_rt::sequence_as_vector<{t}>({source}, {count})")
            } else {
                let output = scope.fresh("converted_values");
                let item = scope.fresh("element");
                let converted = element_cast(scope, Value::new(&item, actual.clone()), element)?;
                format!(
                    "([&]() {{ std::vector<{t}> {output}; {output}.reserve(static_cast<std::size_t>({count})); for (const auto& {item} : {source}) {output}.emplace_back({}); return {output}; }}())",
                    converted.code
                )
            };
            let finite = finite(&data);
            format!(
                "([&]() {{ const auto {count} = ::kuma_rt::acl_sequence_length({tmp}); if ({count} > std::numeric_limits<int>::max()) throw std::length_error(\"coordinate_compressor: size too large\"); auto {data} = {convert}; {finite}return {storage}(std::move({data})); }}())"
            )
        };
        Ok(bind(&tmp, &value.code, Value::new(code, ty)))
    }

    fn coordinate_query(
        &mut self,
        scope: &mut Scope,
        receiver: Value,
        name: &str,
        args: &[Expr<'_>],
        guard: &BTreeSet<String>,
    ) -> Result<Value> {
        let element = &receiver.ty.args[0];
        let array = vector(element.clone());
        let recv = scope.fresh(COORD);
        if name == "indices" {
            let arg = &args[0];
            let infer =
                element.is_integer() && matches!(arg.kind, E::Array) && !arg.args.is_empty();
            let value = self.expr(scope, arg, (!infer).then_some(&array), guard)?;
            if !dictionary::source_type(&value.ty) {
                return Err(
                    Diagnostic::new("indices の引数には走査できる列を指定してください")
                        .at(arg.site),
                );
            }
            let actual = value.ty.loop_element()?;
            if &actual != element && !(actual.is_integer() && element.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "indices の列の要素型は {element} に揃えてください"
                ))
                .at(arg.site));
            }
            let tmp = scope.fresh("tmp");
            let source = rows(&tmp, &value.ty);
            let finite = key_check(&self.records, scope, element, "x");
            let (binding, conversion) = if &actual == element {
                ("x", String::new())
            } else {
                let key = element_cast(scope, Value::new("entry", actual.clone()), element)
                    .map_err(|e| e.at(arg.site))?;
                ("entry", format!("const auto x = {}; ", key.code))
            };
            let (item, reserve) = if value.ty.name == "vec" {
                (
                    "auto".to_owned(),
                    format!("result.reserve({source}.size()); "),
                )
            } else {
                (
                    cpp(&actual)?,
                    format!(
                        "const auto limit = result.max_size(); const auto n = ::kuma_rt::bounded_sequence_length({tmp}, static_cast<::i128>(limit) + 1); if (n > limit) throw std::length_error(\"coordinate_compressor: too many queries\"); result.reserve(static_cast<std::size_t>(n)); "
                    ),
                )
            };
            let code = format!(
                "([&]() {{ std::vector<int> result; {reserve}for (const {item}& {binding} : {source}) {{ {conversion}{finite}int i = {recv}.lower_bound(x); if (i == {recv}.size() || {recv}.values()[i] != x) throw std::out_of_range(\"coordinate_compressor: value not found\"); result.push_back(i); }} return result; }}())"
            );
            let result = bind(
                &tmp,
                &value.code,
                Value::new(code, vector(Type::named("i32"))),
            );
            return Ok(bind(&recv, &receiver.code, result));
        }
        let mut values = Vec::new();
        if let Some(arg) = args.first() {
            if name == "value" {
                let index = self.expr(scope, arg, Some(&Type::named("i64")), guard)?;
                if !index.ty.is_integer() {
                    return Err(Diagnostic::new(
                        "coordinate_compressor の添字には整数を使ってください",
                    )
                    .at(arg.site));
                }
                values.push(index);
            } else {
                let value = self.expr(scope, arg, Some(element), guard)?;
                values.push(element_cast(scope, value, element).map_err(|e| e.at(arg.site))?);
            }
        }
        let result = match name {
            "values" => array,
            "value" => element.clone(),
            _ => Type::named("i32"),
        };
        let storage = cpp(&result)?;
        let call = ordered_keys(scope, &values, result, true, |scope, ns| {
            match name {
                "size" => return format!("{recv}.size()"),
                "values" => return format!("{storage}({recv}.values())"),
                "value" => {
                    return format!(
                        "{recv}.values()[::kuma_rt::checked_vector_index({}, {recv}.values().size(), false, \"coordinate_compressor: invalid index\")]",
                        ns[0]
                    );
                }
                _ => {}
            }
            let x = &ns[0];
            let finite = key_check(&self.records, scope, element, x);
            match name {
                "lower_bound" => format!("([&]() {{ {finite}return {recv}.lower_bound({x}); }}())"),
                "upper_bound" => format!(
                    "([&]() {{ {finite}const auto& v = {recv}.values(); return static_cast<int>(std::upper_bound(v.begin(), v.end(), {x}) - v.begin()); }}())"
                ),
                _ => format!(
                    "([&]() {{ {finite}int i = {recv}.lower_bound({x}); if (i == {recv}.size() || {recv}.values()[i] != {x}) throw std::out_of_range(\"coordinate_compressor: value not found\"); return i; }}())"
                ),
            }
        })?;
        Ok(bind(&recv, &receiver.code, call))
    }
}

fn bind(name: &str, source: &str, result: Value) -> Value {
    Value::new(
        format!(
            "([&]() {{ auto&& {name} = {source}; return {}; }}())",
            result.code
        ),
        result.ty,
    )
}
fn rows(name: &str, ty: &Type) -> String {
    if ty.name == "SortedList" {
        format!("{name}.values_view()")
    } else {
        name.to_owned()
    }
}

fn compress(scope: &mut Scope, source: Value, protected: &BTreeSet<String>) -> Result<Value> {
    let Some(element) = source
        .ty
        .args
        .first()
        .filter(|t| source.ty.name == "vec" && (t.is_numeric() || t.name == "char"))
    else {
        return Err(Diagnostic::new(
            "compress は整数・f64・ld・char の配列に使ってください",
        ));
    };
    source.writable_in(scope, protected)?;
    let code = match element.name.as_str() {
        "char" => format!("::kuma_rt::compress_bytes({})", source.code),
        "i128" | "u128" | "u32" | "u64" => format!("::compress({})", source.code),
        _ => {
            let recv = scope.fresh("compress_source");
            let t = cpp(element)?;
            let check = if matches!(element.name.as_str(), "f64" | "ld") {
                let digits = format!(
                    "std::min(std::numeric_limits<{t}>::digits, std::numeric_limits<std::size_t>::digits)"
                );
                format!(
                    "if (static_cast<::u128>({recv}.size()) > ((static_cast<::u128>(1) << {digits}) + 1)) throw std::out_of_range(\"compress: array too large\"); for (const auto& value : {recv}) ::ac_detail::validate_ordered_finite(value); "
                )
            } else {
                format!(
                    "if (static_cast<unsigned long long>({recv}.size()) > static_cast<unsigned long long>(std::numeric_limits<{t}>::max()) + 1ULL) throw std::out_of_range(\"compress: array too large\"); "
                )
            };
            format!(
                "([&]() {{ auto& {recv} = {}; {check}return ::compress({recv}); }}())",
                source.code
            )
        }
    };
    Ok(Value::new(code, Type::named("bool")))
}
