//! Finite views and reductions without callbacks. Borrowed pairwise rows
//! live only inside their loop, whereas combination views own their inputs.
use super::{
    Checker, Result,
    dictionary::{key_supported, nested_check, ordered_keys},
    utility::{empty_array, item, snapshot},
};
use crate::{
    Diagnostic, Type,
    binding::Pattern,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match &node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => (*name, *method),
        _ => return false,
    };
    if !method && scope.find(name).is_some() {
        return false;
    }
    match name {
        "pairwise_view"
        | "combination_indices"
        | "combinations"
        | "set_bits"
        | "submasks"
        | "kth_largest"
        | "kth_smallest" => method,
        "axis_sum" | "axis_min" | "axis_max" | "bit_length" | "set_bit" | "clear_bit"
        | "toggle_bit" => !method,
        "has_bit"
        | "bit_count"
        | "mex"
        | "range_min"
        | "range_max"
        | "range_minmax"
        | "range_span"
        | "try_range_min"
        | "try_range_max"
        | "try_range_minmax"
        | "try_range_span"
        | "enumerate_view"
        | "partition_point_idx"
        | "zip_view"
        | "pairwise"
        | "run_length_decode"
        | "run_length_encode" => true,
        _ => false,
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn vector(ty: Type) -> Type {
    Type::new("vec", vec![ty])
}

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string")
}

fn ordered_item(ty: &Type) -> bool {
    match ty.name.as_str() {
        "tuple" | "pair" | "optional" => ty.args.iter().all(ordered_item),
        "Point" | "descending_integral_key" => ty.args.first().is_some_and(Type::is_integer),
        _ => scalar(ty),
    }
}

fn equality_item(ty: &Type, key: bool) -> bool {
    match ty.name.as_str() {
        "vec" | "tuple" | "pair" | "optional" => ty.args.iter().all(|t| equality_item(t, key)),
        "array" | "list" | "deque" if !key => equality_item(&ty.args[0], false),
        "set" if !key => equality_item(&ty.args[0], true),
        "dict" if !key => equality_item(&ty.args[0], true) && equality_item(&ty.args[1], false),
        _ => scalar(ty) || !key && ty.is_modint(),
    }
}

fn contains_dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(contains_dynamic)
}

fn tuple_view(kind: &str) -> bool {
    matches!(kind, "zip_view" | "enumerate_view" | "product_view")
}

impl Checker<'_> {
    pub(super) fn dispatch_views(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, typed, kwargs) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty(), &[][..]),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (*name, *method, false, keywords.as_slice()),
            _ => return Err(unsupported("view operation")),
        };
        let args = &node.args;
        let extra = typed || !kwargs.is_empty();
        match name {
            "pairwise_view" => Err(Diagnostic::new(
                "pairwise_view は for または lazy(...) の入力に直接使ってください",
            )),
            "has_bit" | "bit_count" | "bit_length" | "set_bit" | "clear_bit" | "toggle_bit"
                if !method =>
            {
                let query = match name {
                    "bit_count" => Some("popcount"),
                    "bit_length" => Some("bit_width"),
                    _ => None,
                };
                if extra || args.len() != if query.is_some() { 1 } else { 2 } {
                    let signature = if query.is_some() { "x" } else { "mask, i" };
                    return Err(Diagnostic::new(format!(
                        "{name}({signature}) と書いてください"
                    )));
                }
                let values = args
                    .iter()
                    .map(|a| self.expr(scope, a, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                for (v, arg) in values.iter().zip(args) {
                    if !v.ty.is_integer() {
                        return Err(
                            Diagnostic::new(format!("{name} の引数は整数にしてください"))
                                .at(arg.site),
                        );
                    }
                }
                let ty = cpp(&values[0].ty)?;
                if let Some(routine) = query {
                    return ordered(scope, &values, Type::named("i32"), |n| {
                        format!(
                            "static_cast<int>(std::{routine}(static_cast<std::make_unsigned_t<{ty}>>({})))",
                            n[0]
                        )
                    });
                }
                let (result, width) = if matches!(values[0].ty.name.as_str(), "i128" | "u128") {
                    (Type::named("u128"), 128)
                } else {
                    (Type::named("u64"), 64)
                };
                let target = cpp(&result)?;
                let op = match name {
                    "set_bit" => "|",
                    "clear_bit" => "& ~",
                    "toggle_bit" => "^",
                    _ => "&",
                };
                let result = if name == "has_bit" {
                    Type::named("bool")
                } else {
                    result
                };
                ordered(scope, &values, result, |n| {
                    let (mask, index) = (&n[0], &n[1]);
                    let expression = format!(
                        "static_cast<{target}>({mask}) {op} (static_cast<{target}>(1) << static_cast<int>({index}))"
                    );
                    let code = if name == "has_bit" {
                        format!("({expression}) != 0")
                    } else {
                        expression
                    };
                    format!(
                        "([&]() {{ if (static_cast<unsigned __int128>({index}) >= {width}) throw std::out_of_range(\"{name}: bit position must be 0..{}\"); return {code}; }}())",
                        width - 1
                    )
                })
            }
            "has_bit" | "bit_count" | "set_bits" | "submasks" => {
                if extra || args.is_empty() {
                    return Err(Diagnostic::new(format!(
                        "{name} の引数は位置指定で渡してください"
                    )));
                }
                let mask = self.expr(scope, &args[0], None, protected)?;
                mask.ty.owned(false)?;
                if !matches!(mask.ty.name.as_str(), "i32" | "i64" | "u32" | "u64") {
                    return Err(
                        Diagnostic::new(format!("{} には {name} を使えません", mask.ty))
                            .with_code("KUMA_API"),
                    );
                }
                if name == "has_bit" {
                    if args.len() != 2 {
                        return Err(Diagnostic::new("has_bit(i) と書いてください"));
                    }
                    let index = self.expr(scope, &args[1], None, protected)?;
                    if !matches!(index.ty.name.as_str(), "i32" | "i64") {
                        return Err(
                            Diagnostic::new("has_bit の位置は整数にしてください").at(args[1].site)
                        );
                    }
                    return ordered(scope, &[mask, index], Type::named("bool"), |n| {
                        format!("kuma_rt::mask_has_bit({}, {})", n[0], n[1])
                    });
                }
                if args.len() != 1 {
                    return Err(Diagnostic::new(format!("{name}() と書いてください")));
                }
                let ty = cpp(&mask.ty)?;
                let result = if name == "bit_count" {
                    Type::named("i32")
                } else {
                    Type::new(format!("{name}_view"), vec![mask.ty.clone()])
                };
                ordered(scope, &[mask], result, |n| {
                    format!("kuma_rt::mask_{name}<{ty}>({})", n[0])
                })
            }
            "combination_indices" | "combinations" => {
                if extra || args.len() != 2 {
                    return Err(Diagnostic::new(format!("配列.{name}(k) と書いてください")));
                }
                let mut source = self.expr(scope, &args[0], None, protected)?;
                if source.ty.name != "vec" {
                    return Err(Diagnostic::new(format!("{name} は配列に使ってください"))
                        .with_code("KUMA_API")
                        .at(args[0].site));
                }
                source.ty.owned(false).map_err(|e| e.at(args[0].site))?;
                let k = self.expr(scope, &args[1], None, protected)?;
                if !k.ty.is_integer() {
                    return Err(
                        Diagnostic::new("組合せの個数 k は整数にしてください").at(args[1].site)
                    );
                }
                let indices = name == "combination_indices";
                let row = if indices {
                    vector(Type::named("i64"))
                } else {
                    source.ty.clone()
                };
                let view = Type::new(format!("{name}_view"), vec![row]);
                let ctor = cpp(&view)?;
                // A mutating k must observe the receiver only after the snapshot.
                let borrow = !indices && source.lvalue && args[1].pure();
                if indices {
                    source = Value::new(
                        format!("static_cast<unsigned long long>(({}).size())", source.code),
                        Type::named("u64"),
                    );
                }
                let kind = k.ty.name.clone();
                let count_cpp = cpp(&k.ty)?;
                ordered_keys(scope, &[source, k], view, borrow, |_, n| {
                    let source = if indices || borrow {
                        n[0].clone()
                    } else {
                        format!("std::move({})", n[0])
                    };
                    let mut count = n[1].clone();
                    if matches!(kind.as_str(), "i128" | "u128" | "u64") {
                        count = format!("std::min<{count_cpp}>({count}, 9223372036854775807LL)");
                        if kind == "i128" {
                            count = format!("std::max<::i128>(-1, {count})");
                        }
                    }
                    if !matches!(kind.as_str(), "i32" | "i64") {
                        count = format!("static_cast<long long>({count})");
                    }
                    format!("{ctor}({source}, {count})")
                })
            }
            "enumerate_view" => {
                let start = match (args.as_slice(), kwargs) {
                    ([_], []) => None,
                    ([_, start], []) | ([_], [("start", start)]) => Some(start),
                    _ => return Err(Diagnostic::new("enumerate(a, start=0) と書いてください")),
                };
                let source = self.expr(scope, &args[0], None, protected)?;
                let item = source.ty.iter_element()?;
                let start = if let Some(arg) = start {
                    let n = self.expr(scope, arg, None, protected)?;
                    if matches!(n.ty.name.as_str(), "i32" | "i64") {
                        n.convert(&Type::named("i64"), crate::infer::Context::Implicit)?
                    } else if n.ty.is_integer() {
                        scope.effects.add("ENUMERATE_START");
                        Value::new(
                            format!("::kuma_rt::checked_enumerate_start({})", n.code),
                            Type::named("i64"),
                        )
                    } else {
                        return Err(Diagnostic::new("enumerateの開始番号は整数にしてください"));
                    }
                } else {
                    Value::new("0LL", Type::named("i64"))
                };
                let result = Type::new("enumerate_view", vec![source.ty.clone(), item]);
                let ctor = cpp(&result)?;
                scope.effects.add("ENUMERATE_VIEW");
                ordered(scope, &[source, start], result, |ns| {
                    format!("{ctor}{{std::move({}), {}}}", ns[0], ns[1])
                })
            }
            "partition_point_idx" => {
                let [input, test] = args.as_slice() else {
                    return Err(unsupported(name));
                };
                if extra || !test.is_arrow() {
                    return Err(unsupported(name));
                }
                let source = self.expr(scope, input, None, protected)?;
                if !tuple_view(&source.ty.name) {
                    return Err(unsupported(name));
                }
                let mut guarded = protected.clone();
                guarded.extend(source.origins.iter().cloned());
                let (predicate, result) = self.expression_callback(
                    scope,
                    test,
                    &source.ty.loop_element()?,
                    &guarded,
                    true,
                )?;
                if result.name != "bool" {
                    return Err(unsupported("partition predicate"));
                }
                ordered_with_borrow(scope, &[source], Type::named("i32"), true, |ns| {
                    format!(
                        "::kuma_rt::checked_view_partition(std::as_const({}), {predicate})",
                        ns[0]
                    )
                })
            }
            "zip_view" => {
                if args.len() < 2 || !matches!(kwargs, [] | [("strict", _)]) {
                    return Err(Diagnostic::new(
                        "zip(a, b, ..., strict=false) と書いてください",
                    ));
                }
                let mut values = args
                    .iter()
                    .map(|a| self.expr(scope, a, None, protected))
                    .collect::<Result<Vec<_>>>()?;
                let elements = values
                    .iter()
                    .map(|v| v.ty.iter_element())
                    .collect::<Result<Vec<_>>>()?;
                let strict = if let [(_, arg)] = kwargs {
                    self.expr(scope, arg, None, protected)?
                } else {
                    Value::new("false", Type::named("bool"))
                };
                if strict.ty.name != "bool" {
                    return Err(Diagnostic::new("zipのstrictにはboolを指定してください"));
                }
                let mut types = vec![Type::new("tuple", elements)];
                types.extend(values.iter().map(|v| v.ty.clone()));
                let result = Type::new("zip_view", types);
                let ctor = cpp(&result)?;
                scope.effects.add("ZIP_VIEW");
                values.push(strict);
                ordered(scope, &values, result, |n| {
                    let inputs = n[..args.len()]
                        .iter()
                        .map(|a| format!("std::move({a})"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{ctor}{{{}, {inputs}}}", n[args.len()])
                })
            }
            "axis_sum" | "axis_min" | "axis_max" => {
                let axis = match (args.as_slice(), kwargs) {
                    ([_, axis], []) | ([_], [("axis", axis)]) if !typed => axis,
                    _ => return Err(Diagnostic::new(format!("{name}(a, axis) と書いてください"))),
                };
                let source = self.view_operand(scope, &args[0], protected)?;
                let mut guarded = protected.clone();
                guarded.extend(source.origins.iter().cloned());
                let dim = self.expr(scope, axis, None, &guarded)?;
                if !dim.ty.is_integer() {
                    return Err(Diagnostic::new("軸は0始まりの整数にしてください").at(axis.site));
                }
                self.grid_axis(scope, name, source, dim, &args[0], axis, node.site)
            }
            "mex" => {
                if extra || args.len() != 1 {
                    return Err(Diagnostic::new("mex(整数の列) と書いてください"));
                }
                // interval_set.mex is probed before sequence mex.
                let values =
                    self.receiver_with_probes(scope, node, &args[0], protected, u64::from(method))?;
                if !item(&values.ty).is_some_and(|t| t.is_integer()) {
                    return Err(Diagnostic::new("mex は整数の列に使ってください"));
                }
                let range = values.ty.name == "range";
                let sorted = values.ty.name == "SortedList";
                let optimized = self.integer_vector(scope, &args[0], &values);
                ordered_keys(scope, &[values], Type::named("i32"), true, |scope, n| {
                    let source = &n[0];
                    if range {
                        return format!("::kuma_rt::checked_range_mex({source})");
                    }
                    let sequence = if sorted {
                        format!("{source}.values_view()")
                    } else {
                        source.to_owned()
                    };
                    let routine = if optimized {
                        self.helper(scope, node.site, "vector_mex", "vector_mex", |name| {
                            VECTOR_MEX.replace("HELPER", name)
                        })
                    } else {
                        "::mex".to_owned()
                    };
                    format!(
                        "([&]() {{ if ({source}.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::invalid_argument(\"mex: range is too large\"); return {routine}({sequence}); }}())"
                    )
                })
            }
            "kth_largest" | "kth_smallest" => {
                if extra || args.len() != 2 {
                    return Err(Diagnostic::new(format!("{name}(k) と書いてください")));
                }
                self.view_rank(scope, node, name, protected)
            }
            "run_length_encode" | "run_length_decode" => {
                if !kwargs.is_empty() {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                }
                let encode = name == "run_length_encode";
                if extra || args.len() != 1 {
                    return Err(Diagnostic::new(if encode {
                        "run_length_encode(列) と書いてください"
                    } else {
                        "run_length_decode(圧縮された配列) と書いてください"
                    }));
                }
                let source = if encode {
                    self.view_operand(scope, &args[0], protected)?
                } else {
                    self.expr(scope, &args[0], None, protected)?
                };
                runs(scope, source, encode)
            }
            "pairwise" => {
                if !kwargs.is_empty() || args.len() != 1 {
                    return Err(Diagnostic::new(
                        "pairwise(a) または a.pairwise() と書いてください",
                    ));
                }
                let source = self.view_operand(scope, &args[0], protected)?;
                let ty = pair_rows(&source.ty, false)?;
                let dynamic = contains_dynamic(&source.ty);
                ordered_with_borrow(scope, &[source], ty, true, |n| {
                    let call = format!("::kuma_rt::pairwise_copy({})", n[0]);
                    if dynamic {
                        format!(
                            "([&]() {{ ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                            n[0]
                        )
                    } else {
                        call
                    }
                })
            }
            _ => {
                if extra || args.len() != 1 {
                    return Err(Diagnostic::new(format!(
                        "{name}(一次元の列) と書いてください"
                    )));
                }
                let source = self.view_operand(scope, &args[0], protected)?;
                let (origin, source) =
                    if let Some(owner) = self.unordered_input(scope, &args[0], &source) {
                        self.facts.used_refinements = true;
                        (&args[0].args[0], owner)
                    } else {
                        (&args[0], source)
                    };
                let order = self.facts.order(scope, origin, &source);
                extrema(&self.records, scope, source, name, order).map_err(|e| e.at(args[0].site))
            }
        }
    }

    fn view_operand(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let hint = empty_array(arg).then(|| vector(Type::named("i64")));
        self.expr(scope, arg, hint.as_ref(), protected)
    }

    /// Keep the original owner alive in the for-init statement. The tuple
    /// represents a row only for binding, never a materialized input vector.
    pub(super) fn pairwise_loop(
        &mut self,
        scope: &mut Scope,
        source: &Expr<'_>,
        pattern: &Pattern<'_>,
        structured: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Option<(Value, String, String)>> {
        if !matches!(&source.kind,E::Call{name:"pairwise_view",method:true,types} if types.is_empty())
        {
            return Ok(None);
        }
        let [arg] = source.args.as_slice() else {
            return Ok(None);
        };
        if !matches!(pattern, Pattern::Tuple(fields,_) if matches!(fields.as_slice(),[Pattern::Name(..),Pattern::Name(..)]))
        {
            return Err(Diagnostic::new(
                "pairwise_view は for (x, y) in a.pairwise_view() と書いてください",
            ));
        }
        let mut source_value = self.view_operand(scope, arg, protected)?;
        source_value.ty = pair_rows(&source_value.ty, true).map_err(|e| e.at(source.site))?;
        let owner = scope.fresh("adjacent_source");
        let row = scope.fresh("adjacent_row");
        // Structured bindings refer to the iteration-local tuple copy.
        let row_type = if structured {
            let element = source_value.ty.loop_element()?;
            element
                .cpp()
                .ok_or_else(|| unsupported(&element.to_string()))?
        } else {
            "auto".to_owned()
        };
        let head = format!(
            "for (auto&& {owner} = {}; {row_type} {row} : ::kuma_rt::BorrowedPairwiseView{{{owner}}})",
            source_value.code
        );
        Ok(Some((source_value, row, head)))
    }

    fn integer_vector(&self, scope: &Scope, arg: &Expr<'_>, value: &Value) -> bool {
        self.facts.active()
            && value.ty.name == "vec"
            && value.ty.args[0].is_integer()
            && matches!(arg.kind,E::Name(name) if scope.independent(name).is_some_and(|s|s.code==value.code))
    }

    fn view_rank(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let source = self.view_operand(scope, &args[0], protected)?;
        let element = item(&source.ty)
            .filter(|t| selection_key(t, true))
            .ok_or_else(|| {
                Diagnostic::new(format!("{name} は対応する要素型の列に使ってください"))
            })?;
        let rank = self.expr(scope, &args[1], None, protected)?;
        if !rank.ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} の順位は整数にしてください"
            )));
        }
        let ty = cpp(&element)?;
        let largest = name == "kth_largest";
        let order = self.facts.order(scope, &args[0], &source);
        if order.is_none()
            && matches!(args[1].kind, E::Name(_) | E::Literal { .. })
            && self.integer_vector(scope, &args[0], &source)
        {
            let input = &source.code;
            let offset = format!("::kuma_rt::kth_offset({input}.size(), {})", rank.code);
            let body = if matches!(args[1].kind, E::Literal { .. }) && rank.integer == Some(1) {
                let op = if largest {
                    "max_element"
                } else {
                    "min_element"
                };
                format!("(void){offset}; return *std::ranges::{op}({input});")
            } else {
                let op = if largest { "greater" } else { "less" };
                format!(
                    "const auto offset = {offset}; auto copy = {input}; std::ranges::nth_element(copy, copy.begin() + offset, std::{op}<>{{}}); return copy[offset];"
                )
            };
            return Ok(Value::new(
                format!("([&]() -> {ty} {{ {body} }}())"),
                element,
            ));
        }
        let validation = if selection_key(&element, false) {
            String::new()
        } else {
            let check = nested_check(scope, &element, "projected");
            if check.is_empty() {
                ", [](const auto&) {}".to_owned()
            } else {
                format!(", [](const auto& projected) {{ {check}}}")
            }
        };
        let view = source.ty.name == "range" || tuple_view(&source.ty.name);
        let sorted = source.ty.name == "SortedList";
        ordered_with_borrow(scope, &[source, rank], element, true, |n| {
            let (input, k) = (&n[0], &n[1]);
            if let Some(order) = order {
                let mut offset = format!("::kuma_rt::kth_offset({input}.size(), {k})");
                if (order == "less") == largest {
                    offset = format!("{input}.size() - ({offset} + 1)");
                }
                return format!("{input}[{offset}]");
            }
            if view {
                return format!(
                    "::kuma_rt::kth_view<{largest}, {ty}>({input}, {k}, std::identity{{}}{validation})"
                );
            }
            let values = if sorted {
                format!("{input}.values_view()")
            } else {
                input.clone()
            };
            format!(
                "::kuma_rt::kth_by<{largest}, {ty}>({values}, {input}.size(), {k}, std::identity{{}}{validation})"
            )
        })
    }
}

fn pair_rows(ty: &Type, borrowed: bool) -> Result<Type> {
    let element = match (ty.name.as_str(), ty.args.as_slice()) {
        ("string", []) => Type::named("char"),
        ("vec", [t]) if ordered_item(t) || !borrowed && t.is_modint() => t.clone(),
        _ => {
            let name = if borrowed {
                "pairwise_view"
            } else {
                "pairwise"
            };
            return Err(Diagnostic::new(format!(
                "{name} は対応する所有値の配列か文字列に使ってください"
            )));
        }
    };
    Ok(vector(Type::new("tuple", vec![element; 2])))
}

fn selection_key(ty: &Type, compound: bool) -> bool {
    match ty.name.as_str() {
        "tuple" | "pair" => ty.args.iter().all(|t| selection_key(t, compound)),
        "optional" | "vec" | "array" | "deque" | "list" if compound => {
            selection_key(&ty.args[0], compound)
        }
        _ => scalar(ty),
    }
}

fn runs(scope: &mut Scope, source: Value, encode: bool) -> Result<Value> {
    if !encode {
        let bad = || {
            Diagnostic::new("run_length_decode は pair<対応する値型,整数型> の配列に使ってください")
        };
        let pair = source
            .ty
            .args
            .first()
            .filter(|t| source.ty.name == "vec" && t.name == "pair")
            .ok_or_else(bad)?;
        let [elem, count] = pair.args.as_slice() else {
            return Err(bad());
        };
        if !count.is_integer() || !equality_item(elem, false) {
            return Err(bad());
        }
        let result = vector(elem.clone());
        return ordered_with_borrow(scope, &[source], result, true, |n| {
            format!("::kuma_rt::checked_run_length_decode({})", n[0])
        });
    }
    let elem = item(&source.ty)
        .ok_or_else(|| Diagnostic::new("run_length_encode は対応する列に使ってください"))?;
    if !equality_item(&elem, false) {
        return Err(Diagnostic::new(
            "run_length_encode の要素は等価比較できる所有値にしてください",
        ));
    }
    let kind = &source.ty.name;
    let streaming = tuple_view(kind);
    let sorted = kind == "SortedList";
    let forward = streaming
        || matches!(
            kind.as_str(),
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        );
    let dynamic = contains_dynamic(&elem);
    let ty = cpp(&elem)?;
    let result = vector(Type::new("pair", vec![elem, Type::named("i32")]));
    ordered_with_borrow(scope, &[source], result, true, |n| {
        let input = &n[0];
        let values = if sorted {
            format!("{input}.snapshot()")
        } else if forward {
            format!("::kuma_rt::forward_values<{ty}>({input})")
        } else {
            input.clone()
        };
        let call = if streaming || dynamic {
            let check = if dynamic {
                "[](const auto& value) { ::kuma_rt::validate_current_modints(value); }"
            } else {
                "[](const auto&) {}"
            };
            format!("::ac_detail::run_length_encode_impl<{streaming}>({values}, {check})")
        } else {
            format!("::run_length_encode({values})")
        };
        if streaming {
            return call;
        }
        format!(
            "([&]() {{ if (::kuma_rt::sequence_length({input}) > std::numeric_limits<int>::max()) throw std::out_of_range(\"run_length_encode: input too large\"); return {call}; }}())"
        )
    })
}

/// The result always has one fewer axis, independent of which dimension
/// is selected. The checked runtime validates rectangularity and empty axes.
pub(super) fn reduce_axis(
    scope: &mut Scope,
    name: &str,
    source: Value,
    selected: Value,
    input: &Expr<'_>,
    axis: &Expr<'_>,
) -> Result<Value> {
    let kind = source.ty.name.as_str();
    let shaped = kind == "matrix";
    let rows = tuple_view(kind)
        || matches!(
            kind,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        );
    let (mut rank, mut leaf) = match kind {
        "matrix" => (2usize, source.ty.args[0].clone()),
        "SortedList" | "range" => (1, source.ty.loop_element()?),
        _ if rows => (1, source.ty.iter_element()?),
        _ => (0, source.ty.clone()),
    };
    while !shaped
        && matches!(
            leaf.name.as_str(),
            "vec"
                | "array"
                | "deque"
                | "list"
                | "set"
                | "multiset"
                | "Point"
                | "unordered_set"
                | "unordered_multiset"
                | "windows_view"
                | "window_row"
        )
    {
        rank += 1;
        leaf = leaf.loop_element()?;
    }
    if matches!(name, "row_sums" | "col_sums") && rank != 2 {
        return Err(Diagnostic::new(format!(
            "{name} には二次元の列または matrix を渡してください"
        ))
        .at(input.site));
    }
    let dimension = selected.integer;
    if rank == 0 || dimension.is_some_and(|d| !(0..rank as i128).contains(&d)) {
        return Err(
            Diagnostic::new(format!("{name} の軸は配列の階数未満にしてください")).at(axis.site),
        );
    }
    let sum = matches!(name, "axis_sum" | "row_sums" | "col_sums");
    let maximum = name == "axis_max";
    let supported = if sum {
        leaf.is_numeric() || leaf.is_modint() || matches!(leaf.name.as_str(), "bool" | "string")
    } else if shaped || matches!(leaf.name.as_str(), "optional" | "pair" | "tuple") {
        key_supported(&leaf)
    } else {
        ordered_item(&leaf)
    };
    if !supported {
        return Err(Diagnostic::new(format!("{name} の要素型は未対応です")).at(input.site));
    }
    let result = (1..rank).fold(leaf.clone(), |ty, _| vector(ty));
    let range = kind == "range";
    let sorted = kind == "SortedList";
    let dynamic = contains_dynamic(&source.ty);
    let mut operands = vec![source];
    if dimension.is_none() {
        operands.push(snapshot(selected)?);
    }
    let result_cpp = cpp(&result)?;
    let checks = if sum {
        String::new()
    } else {
        nested_check(scope, &leaf, "value")
    };
    let validator = if checks.is_empty() {
        "nullptr".to_owned()
    } else {
        format!("[](const auto& value) {{ {checks} }}")
    };
    let extra = if checks.is_empty() {
        String::new()
    } else {
        format!(", {validator}")
    };
    if !range {
        if sum {
            scope.effects.add("AXIS_SUM");
        } else if !shaped && !rows {
            scope.effects.add("AXIS_EXTREME");
        }
    }
    ordered_keys(scope, &operands, result, true, |scope, ns| {
        let source = &ns[0];
        let mut reduce = |dim: usize| {
            if range {
                let routine = match name {
                    "axis_sum" | "row_sums" | "col_sums" => "checked_range_axis_sum",
                    "axis_max" => "checked_range_axis_extreme<::kuma_rt::RangeExtrema::Max>",
                    _ => "checked_range_axis_extreme<::kuma_rt::RangeExtrema::Min>",
                };
                return format!("::kuma_rt::{routine}({source})");
            }
            let operand = if shaped {
                format!("{source}.values")
            } else if sorted {
                format!("{source}.snapshot()")
            } else {
                source.clone()
            };
            let call = if sum {
                let call = format!("::kuma_gen_axis_sum<{dim}>({operand})");
                if shaped && dim == 0 {
                    format!("({source}.rows == 0 ? {result_cpp}({source}.cols) : {call})")
                } else {
                    call
                }
            } else if shaped {
                format!(
                    "::ac_detail::matrix::kuma_shaped_axis_extreme<{dim}, {maximum}>({source}, {validator})"
                )
            } else if rows {
                let tmp = scope.fresh("axis_extreme");
                let minimum = !maximum;
                format!(
                    "([&]() {{ auto {tmp} = ::kuma_rt::checked_view_extrema<{result_cpp}, {minimum}, {maximum}>({operand}{extra}); if (!{tmp}) throw std::invalid_argument(\"{name}: reduced axis must be non-empty\"); return std::move(*{tmp}); }}())"
                )
            } else {
                format!("::kuma_gen_axis_extreme<{dim}, {maximum}>({operand}{extra})")
            };
            if dynamic {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({source}); return {call}; }}())"
                )
            } else {
                call
            }
        };
        if let Some(d) = dimension {
            return reduce(d as usize);
        }
        let cases = (0..rank)
            .map(|d| format!("case {d}: return {};", reduce(d)))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "([&]() {{ switch ({}) {{ {cases} default: throw std::out_of_range(\"{name}: axis out of range\"); }} }}())",
            ns[1]
        )
    })
}

fn extrema(
    records: &super::records::Records<'_>,
    scope: &mut Scope,
    source: Value,
    name: &str,
    order: Option<&str>,
) -> Result<Value> {
    let element = item(&source.ty)
        .ok_or_else(|| Diagnostic::new(format!("{name} には一次元の列を渡してください")))?;
    let target = name.strip_prefix("try_").unwrap_or(name);
    if target == "range_span" && !element.is_integer() {
        return Err(Diagnostic::new(format!(
            "{name} の要素には整数を使ってください"
        )));
    }
    let compound = element.name.starts_with("record:")
        || matches!(element.name.as_str(), "tuple" | "pair" | "optional");
    if compound {
        super::dictionary::check_key_work(records, &element)?;
    }
    if !(ordered_item(&element)
        || compound && super::dictionary::supports_key(Some(records), &element))
    {
        return Err(Diagnostic::new(format!(
            "{name} には順序づけられる要素を使ってください"
        )));
    }
    let elem_cpp = cpp(&element)?;
    let key = match target {
        "range_span" => Type::named("i64"),
        "range_minmax" => Type::new("pair", vec![element.clone(); 2]),
        _ => element.clone(),
    };
    let key_cpp = cpp(&key)?;
    let optional = target != name;
    let result = if optional {
        Type::new("optional", vec![key])
    } else {
        Type::new("pair", vec![Type::named("bool"), key])
    };
    let result_cpp = cpp(&result)?;
    let kind = source.ty.name.clone();
    ordered_keys(scope, &[source], result, true, |scope, n| {
        let actual = if kind == "SortedList" {
            format!("{}.snapshot()", n[0])
        } else {
            n[0].clone()
        };
        let validate = super::dictionary::key_check(records, scope, &element, "value");
        let mut check = String::new();
        let mut arguments = "input".to_owned();
        let routine = if kind == "range" {
            let op = match target {
                "range_min" => "Min",
                "range_max" => "Max",
                "range_minmax" => "MinMax",
                _ => "Span",
            };
            format!("::kuma_rt::range_extrema<::kuma_rt::RangeExtrema::{op}>")
        } else if target == "range_span" {
            "::kuma_rt::checked_range_span".to_owned()
        } else if tuple_view(&kind) {
            if !validate.is_empty() {
                arguments.push_str(&format!(", [](const auto& value) {{ {validate} }}"));
            }
            format!(
                "::kuma_rt::checked_view_extrema<{elem_cpp}, {}, {}>",
                target != "range_max",
                target != "range_min"
            )
        } else {
            if !validate.is_empty() {
                check = format!("for (const auto& value : input) {{ {validate} }} ");
            }
            format!("::{target}")
        };
        let call = if let Some(order) = order {
            let (low, high) = if order == "greater" {
                ("input.back()", "input.front()")
            } else {
                ("input.front()", "input.back()")
            };
            let value = match target {
                "range_span" => format!("{routine}(std::array{{{low}, {high}}})"),
                "range_min" => format!("std::optional{{{low}}}"),
                "range_max" => format!("std::optional{{{high}}}"),
                _ => format!("std::optional{{std::pair{{{low}, {high}}}}}"),
            };
            format!("(input.empty() ? std::optional<{key_cpp}>{{}} : {value})")
        } else {
            format!("{routine}({arguments})")
        };
        if optional {
            return format!(
                "([&]() {{ const auto& input = {actual}; {check}return {result_cpp}({call}); }}())"
            );
        }
        format!(
            "([&]() {{ const auto& input = {actual}; {check}auto result = {call}; const bool found = result.has_value(); return {result_cpp}{{found, std::move(result).value_or(std::type_identity_t<{key_cpp}>{{}})}}; }}())"
        )
    })
}

const VECTOR_MEX: &str = r#"int HELPER(const auto& values) {
    const auto limit = values.size();
    std::vector<char> present(limit + 1);
    for (auto value : values)
        if (static_cast<unsigned __int128>(value) <= limit)
            present[static_cast<std::size_t>(value)] = 1;
    return static_cast<int>(std::ranges::find(present, 0) - present.begin());
}"#;
