//! Higher-order reductions, scans and predicates over checked sequence values.
use super::{
    Checker, HeaderFeature, Result, dictionary::source_type, predicate_index::PredicateUse,
    reads::ReadType, utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    functions::Mode,
    infer::{self, Context},
    input, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => (name, method),
        _ => return false,
    };
    if !method && scope.find(name).is_some_and(|s| s.ty.name == "function") {
        return false;
    }
    match name {
        "average"
        | "variance"
        | "stddev"
        | "all_adjacent"
        | "any_adjacent"
        | "filter_adjacent"
        | "all_of"
        | "any_of"
        | "none_of"
        | "fold_left"
        | "fold_right"
        | "fold_left_first"
        | "fold_right_last"
        | "fold_left_with_iter"
        | "fold_left_first_with_iter"
        | "for_each" => true,
        "each_pair" | "each_pair_eq" | "each_ordered_pair" | "any_pair" | "all_pairs"
        | "prefix_scan" | "scan" | "in" | "rd" | "in_tuple" => !method,
        "frequencies" => matches!(node.kind, E::KeywordCall { .. }),
        _ => false,
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn view(kind: &str) -> bool {
    matches!(
        kind,
        "range" | "enumerate_view" | "zip_view" | "product_view"
    )
}

fn sized(kind: &str) -> bool {
    matches!(
        kind,
        "array"
            | "list"
            | "deque"
            | "set"
            | "multiset"
            | "SortedList"
            | "vec"
            | "range"
            | "unordered_set"
            | "unordered_multiset"
    )
}

fn prefix_item(ty: &Type) -> bool {
    ty.is_numeric()
        || ty.is_modint()
        || ty.name == "bool"
        || matches!(ty.name.as_str(), "pair" | "tuple") && ty.args.iter().all(prefix_item)
}

fn dynamic_modulus(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic_modulus)
}

fn forward(kind: &str, source: &str, item: &str, each: bool) -> String {
    if kind == "SortedList" {
        format!("{source}.snapshot()")
    } else if (view(kind) && (each || kind != "range"))
        || matches!(
            kind,
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        )
    {
        format!("::kuma_rt::forward_values<{item}>({source})")
    } else if each {
        format!("std::as_const({source})")
    } else {
        source.to_string()
    }
}

fn adjacent_width(arg: &Expr<'_>) -> Result<usize> {
    let E::Literal { ty: "i64", raw } = arg.kind else {
        return Err(Diagnostic::new("隣接窓の幅は2以上の整数リテラルにしてください").at(arg.site));
    };
    // Widths are parsed before numeric range checks. A width above usize::MAX
    // always exceeds the parameter count, so it is safe to saturate it here.
    let raw = raw.replace(['_', '\''], "");
    let digits = raw.trim_end_matches(['l', 'L']);
    let (base, text) = if digits.starts_with("0x") || digits.starts_with("0X") {
        (16, &digits[2..])
    } else if digits.starts_with("0b") || digits.starts_with("0B") {
        (2, &digits[2..])
    } else {
        (10, digits)
    };
    if raw.len() - digits.len() > 2 || text.is_empty() || !text.chars().all(|c| c.is_digit(base)) {
        return Err(
            Diagnostic::new("整数リテラルは符号付きi64です。unsigned接尾辞には未対応です")
                .at(arg.site),
        );
    }
    let width = usize::from_str_radix(text, base).unwrap_or(usize::MAX);
    if width < 2 {
        return Err(Diagnostic::new("隣接窓の幅は2以上にしてください").at(arg.site));
    }
    Ok(width)
}

fn bad_width(arg: &Expr<'_>) -> Diagnostic {
    Diagnostic::new("述語には窓の幅と同じ個数の引数を指定してください").at(arg.site)
}

impl Checker<'_> {
    pub(super) fn reduce_extra(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        _hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), false),
            E::KeywordCall { name, .. } => (*name, &[][..], true),
            _ => return Err(unsupported("reduction")),
        };
        let args = &node.args;
        if matches!(
            node.kind,
            E::Call { method: false, .. } | E::KeywordCall { method: false, .. }
        ) && scope.find(name).is_some()
        {
            scope.record_use(name, node.site);
            return Err(Diagnostic::new(format!(
                "{name} は関数として呼び出せません"
            )));
        }
        if kwargs && name != "prefix_scan" {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }

        let typed = !types.is_empty();
        match name {
            "scan" | "in" | "rd" | "in_tuple" => {
                self.scan_alias(scope, node, name, types, protected)
            }
            "each_pair" | "each_pair_eq" | "each_ordered_pair" | "all_pairs" | "any_pair" => {
                if typed || args.len() != 2 {
                    return Err(Diagnostic::new(format!("{name}(n, 関数) と書いてください")));
                }
                self.index_pairs(scope, args, name, protected)
            }
            "average" | "variance" | "stddev" => {
                if typed || args.len() != 1 {
                    return Err(Diagnostic::new(format!("{name}(数値列) と書いてください")));
                }
                self.sequence_statistic(scope, &args[0], name, protected)
            }
            "prefix_scan" => {
                if kwargs || args.len() != 3 {
                    return Err(Diagnostic::new(
                        "prefix_scan(a, initial, op) と書いてください",
                    ));
                }
                self.scan_prefix(scope, args, protected)
            }
            "for_each" => {
                if typed || !(2..=7).contains(&args.len()) {
                    return Err(Diagnostic::new(
                        "for_each の列、関数、射影の引数を確認してください",
                    ));
                }
                self.each_value(scope, args, protected)
            }
            "all_of" | "any_of" | "none_of" => {
                if typed || !(2..=3).contains(&args.len()) {
                    return Err(Diagnostic::new(format!(
                        "{name}(列, 述語[, 射影]) と書いてください"
                    )));
                }
                self.unary_test(scope, node, name, protected)
            }
            "all_adjacent" | "any_adjacent" | "filter_adjacent" => {
                if typed || !(2..=3).contains(&args.len()) {
                    return Err(Diagnostic::new(format!(
                        "{name}(列[, 幅], 述語) と書いてください"
                    )));
                }
                let width = if args.len() == 2 {
                    2
                } else {
                    adjacent_width(&args[1])?
                };
                self.adjacent_window(scope, args, name, width, protected)
            }
            _ => {
                let seeded = !name.contains("first") && !name.contains("last");
                if typed || args.len() != if seeded { 3 } else { 2 } {
                    return Err(Diagnostic::new(format!(
                        "{name} の列、初期値、関数の引数を確認してください"
                    )));
                }
                self.sequence_fold(scope, args, name, seeded, protected)
            }
        }
    }

    fn reduction_source(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let hint = empty_array(arg).then(|| Type::new("vec", vec![Type::named("i64")]));
        self.expr(scope, arg, hint.as_ref(), protected)
    }

    fn reduction_items(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<(Value, Type, BTreeSet<String>)> {
        let source = self.reduction_source(scope, arg, protected)?;
        if !source_type(&source.ty)
            || source.ty.name == "window_row" && !name.starts_with("fold_") && name != "for_each"
        {
            return Err(
                Diagnostic::new(format!("{name} には対応する列を渡してください")).at(arg.site),
            );
        }
        let element = source.ty.loop_element()?;
        let guarded = protected.union(&source.origins).cloned().collect();
        Ok((source, element, guarded))
    }

    fn scan_alias(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        if !types.is_empty() && !args.is_empty()
            || name == "rd" && types.len() != 1
            || name == "in_tuple" && !args.is_empty()
        {
            return Err(Diagnostic::new(format!(
                "{name} の型指定と入力先を確認してください"
            )));
        }
        if !types.is_empty() {
            let parsed = types
                .iter()
                .map(|s| parse_type(s))
                .collect::<Result<Vec<_>>>()?;
            let value =
                input::input_call(scope, self.options.filename, node.site, &parsed, &[], None)?;
            scope.effects.input(&parsed, &[], &value.ty);
            if name == "in_tuple" && parsed.len() == 1 {
                let result = Type::new("tuple", vec![value.ty]);
                return Ok(Value::new(
                    format!("{}{{{}}}", cpp(&result)?, value.code),
                    result,
                ));
            }
            return Ok(value);
        }
        if name == "in_tuple" {
            return Ok(Value::new("std::tuple<>{}", Type::named("tuple")));
        }
        let mut guarded = protected.clone();
        let mut values = Vec::new();
        let mut readers = Vec::new();
        for arg in args {
            let value = self.expr(scope, arg, None, &guarded)?;
            value
                .writable_in(scope, protected)
                .map_err(|e| e.at(arg.site))?;
            let reader = match self.read_type(scope, &value.ty)? {
                ReadType::Invalid => {
                    return Err(
                        Diagnostic::new(format!("{name} の入力先の型を確認してください"))
                            .at(arg.site),
                    );
                }
                ReadType::Existing => None,
                mode => {
                    if mode == ReadType::Stock {
                        scope.effects.add("STOCK_READ");
                    }
                    Some(cpp(&value.ty)?)
                }
            };
            guarded.extend(value.origins.iter().cloned());
            readers.push(reader);
            values.push(value)
        }
        ordered_with_borrow(scope, &values, Type::named("bool"), true, |ns| {
            let steps = ns
                .iter()
                .zip(readers)
                .map(|(arg, reader)| match reader {
                    Some(t) => format!("{arg} = ::kuma_rt::read<{t}>();"),
                    None => format!("::kuma_rt::scan_kuma_sequence({arg});"),
                })
                .collect::<Vec<_>>()
                .join(" ");
            input::guard(
                self.options.filename,
                node.site,
                &format!("([&]() {{ {steps} return true; }}())"),
            )
        })
    }

    fn index_pairs(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let count = self.expr(scope, &args[0], None, protected)?;
        if !matches!(count.ty.name.as_str(), "i32" | "i64") {
            return Err(
                Diagnostic::new(format!("{name} の要素数は整数にしてください")).at(args[0].site),
            );
        }
        let arg = &args[1];
        let value = self.expr(scope, arg, None, protected)?;
        if value.ty.name != "function" {
            return Err(Diagnostic::new(format!(
                "{name} には添字を2つ受け取る関数を指定してください"
            ))
            .at(arg.site));
        }
        let (code, ret) = self.step_callback(
            scope,
            arg,
            &value,
            &[Type::named("i32"), Type::named("i32")],
            protected,
            None,
        )?;
        let predicate = matches!(name, "all_pairs" | "any_pair");
        if predicate && ret.name != "bool" {
            return Err(
                Diagnostic::new(format!("{name} の述語は bool を返してください")).at(arg.site),
            );
        }
        scope
            .effects
            .header_features
            .insert(HeaderFeature::Enumeration);
        let count = Value::new(
            format!("static_cast<long long>({})", count.code),
            Type::named("i64"),
        );
        let lead = if predicate { "return " } else { "" };
        ordered(
            scope,
            &[count],
            Type::named(if predicate { "bool" } else { "void" }),
            |ns| {
                let n = &ns[0];
                format!(
                    "([&]() {{ if ({n} < 0 || {n} > std::numeric_limits<int>::max()) throw std::out_of_range(\"{name}: invalid count\"); {lead}::ac_detail::algorithm::{name}(static_cast<int>({n}), {code}); }}())"
                )
            },
        )
    }

    fn sequence_statistic(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let source = self.reduction_source(scope, arg, protected)?;
        let kind = source.ty.name.as_str();
        let element = sized(kind).then(|| source.ty.loop_element()).transpose()?;
        let Some(element) = element.filter(Type::is_numeric) else {
            return Err(
                Diagnostic::new(format!("{name} には一次元の数値列を渡してください")).at(arg.site),
            );
        };
        let result = Type::named(if element.name == "ld" { "ld" } else { "f64" });
        let snapshot = kind == "SortedList";
        let mode = if name == "average" { "mean" } else { name };
        ordered_with_borrow(scope, &[source], result, true, |ns| {
            let postfix = if snapshot { ".snapshot()" } else { "" };
            format!(
                "::ac_detail::kuma_statistic<::ac_detail::KumaStatistic::{mode}>({}{postfix}, \"{name}\")",
                ns[0]
            )
        })
    }

    fn scan_prefix(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let arg = &args[0];
        let source = self.reduction_source(scope, arg, protected)?;
        let kind = source.ty.name.as_str();
        let guarded = protected.union(&source.origins).cloned().collect();
        if !(sized(kind) || view(kind) || kind == "window_row") {
            return Err(Diagnostic::new(
                "prefix_scan は長さを取得できる一次元の列に使ってください",
            )
            .at(arg.site));
        }
        let element = source.ty.loop_element()?;
        if !prefix_item(&element) {
            return Err(Diagnostic::new(
                "prefix_scan は数値・bool・modint、またはそれらの組の列に使ってください",
            )
            .at(arg.site));
        }
        let init = self.expr(scope, &args[1], None, &guarded)?;
        if !prefix_item(&init.ty) {
            return Err(Diagnostic::new(
                "prefix_scan の初期値は数値・bool・modint、またはそれらの組にしてください",
            )
            .at(args[1].site));
        }
        let op = &args[2];
        let value = self.expr(scope, op, None, &guarded)?;
        if value.ty.name != "function" {
            return Err(
                Diagnostic::new("prefix_scan の第3引数は2引数の関数にしてください").at(op.site),
            );
        }
        let (code, result) = self.step_callback(
            scope,
            op,
            &value,
            &[init.ty.clone(), element.clone()],
            &guarded,
            None,
        )?;
        if result != init.ty {
            return Err(Diagnostic::new(
                "prefix_scan の演算の戻り値は初期値と同じ型にしてください",
            )
            .at(op.site));
        }
        let src = scope.fresh("scan_source");
        let initial = scope.fresh("scan_initial");
        let (a, b) = (dynamic_modulus(&element), dynamic_modulus(&init.ty));
        let routine = if kind != "vec" || a || b {
            format!(
                "::kuma_rt::prefix_scan_sequence<{}, {a}, {b}>",
                cpp(&element)?
            )
        } else {
            "::ac_detail::prefix_scan_values".into()
        };
        Ok(Value::new(
            format!(
                "([&]() {{ const auto& {src} = {}; {} {initial} = {}; return {routine}({src}, {initial}, {code}); }}())",
                source.code,
                cpp(&init.ty)?,
                init.code
            ),
            Type::new("vec", vec![result]),
        ))
    }

    fn adjacent_window(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        width: usize,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (source, element, guarded) = self.reduction_items(scope, &args[0], name, protected)?;
        let kind = source.ty.name.as_str();
        let op = args.last().unwrap();
        let value = self.expr(scope, op, None, &guarded)?;
        if value.ty.name != "function" {
            return Err(bad_width(op));
        }
        let arity = if self.is_local_arrow(scope, op) {
            self.local_value(scope, op, &value)?
                .node
                .arrow()
                .map(|params| params.len())
        } else if let E::Name(name) = op.kind {
            let actual = scope
                .find(name)
                .and_then(|s| self.closures.named.get(&s.code))
                .copied()
                .unwrap_or(name);
            self.functions.get(actual).map(|f| f.signature.params.len())
        } else {
            None
        };
        // Check the literal against the declaration before allocating repeated types.
        if arity != Some(width) {
            return Err(bad_width(op));
        }
        let (code, result) = self.step_callback(
            scope,
            op,
            &value,
            &vec![element.clone(); width],
            &guarded,
            Some(0),
        )?;
        if result.name != "bool" {
            return Err(Diagnostic::new("隣接窓の述語は bool を返してください").at(op.site));
        }
        let item = cpp(&element)?;
        let ty = if name == "filter_adjacent" {
            Type::new("vec", vec![element])
        } else {
            Type::named("bool")
        };
        ordered_with_borrow(scope, std::slice::from_ref(&source), ty, true, |ns| {
            let src = &ns[0];
            if view(kind) {
                let mode = match name {
                    "all_adjacent" => "All",
                    "any_adjacent" => "Any",
                    _ => "Filter",
                };
                format!(
                    "::kuma_rt::checked_view_adjacent<{item}, {width}, ::kuma_rt::AdjacentKind::{mode}>({src}, {code})"
                )
            } else {
                let actual = if kind == "SortedList" {
                    format!("{src}.snapshot()")
                } else {
                    format!("std::as_const({src})")
                };
                format!("::{name}<{width}>({actual}, {code})")
            }
        })
    }

    fn each_value(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let arg = &args[0];
        let (source, element, guarded) = self.reduction_items(scope, arg, "for_each", protected)?;
        let kind = source.ty.name.as_str();
        let op = &args[1];
        let value = self.reduction_source(scope, op, &guarded)?;
        if args.len() > 3 {
            return Err(Diagnostic::new(
                "for_each の列、関数、射影の個数を確認してください",
            ));
        }
        if value.ty.name != "function" {
            return Err(Diagnostic::new(
                "for_each には入力の要素を受け取る関数を指定してください",
            ));
        }
        let (projection, key) = if let Some(arg) = args.get(2) {
            let projection = self.expr(scope, arg, None, &guarded)?;
            if projection.ty.name != "function" {
                return Err(Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site));
            }
            let (code, key) = self.step_callback(
                scope,
                arg,
                &projection,
                std::slice::from_ref(&element),
                &guarded,
                Some(0),
            )?;
            key.owned(false).map_err(|e| e.at(arg.site))?;
            (format!(", {code}"), key)
        } else {
            (String::new(), element.clone())
        };
        let function = if let E::Name(name) = op.kind {
            Some(
                scope
                    .find(name)
                    .and_then(|s| self.closures.named.get(&s.code))
                    .copied()
                    .unwrap_or(name),
            )
        } else {
            None
        };
        let mutable = if self.is_local_arrow(scope, op) {
            let closure = self.local_value(scope, op, &value)?;
            matches!(closure.annotations.as_slice(), [Some(p)] if p.mode == Mode::Ref)
        } else if let Some(actual) = function {
            self.functions.get(actual).is_some_and(
                |f| matches!(f.signature.params.as_slice(), [p] if p.mode == Mode::Ref),
            )
        } else {
            false
        };
        let code = if mutable {
            if !projection.is_empty()
                || !matches!(kind, "vec" | "array" | "deque" | "list" | "string")
                || kind == "vec" && key.name == "bool"
            {
                return Err(Diagnostic::new(
                    "for_each の可変参照には要素を直接変更できる列を使ってください",
                )
                .at(arg.site));
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(arg.site))?;
            let mut item = Value::new("", key);
            item.lvalue = true;
            item.origins.insert(scope.fresh("element_ref"));
            if self.is_local_arrow(scope, op) {
                let closure = self.local_value(scope, op, &value)?;
                self.mutable_callback(scope, &closure, item, &guarded)?.0
            } else {
                let name = function.ok_or_else(|| unsupported("for_each callback"))?;
                let f = &self.functions[name];
                if f.signature.params[0].ty != item.ty {
                    return Err(
                        Diagnostic::new("参照引数の型は完全に一致させてください").at(f.site)
                    );
                }
                self.resolve(scope, name)?;
                self.functions[name].signature.code.clone()
            }
        } else {
            self.step_callback(scope, op, &value, &[key], &guarded, Some(0))?
                .0
        };
        let item = cpp(&element)?;
        ordered_with_borrow(
            scope,
            std::slice::from_ref(&source),
            Type::named("void"),
            true,
            |ns| {
                let src = if mutable {
                    ns[0].clone()
                } else {
                    forward(kind, &ns[0], &item, true)
                };
                format!("::for_each({src}, {code}{projection})")
            },
        )
    }

    fn unary_test(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        let (source, element, guarded) = self.reduction_items(scope, &args[0], name, protected)?;
        let kind = source.ty.name.as_str();
        let (predicate, projection) =
            self.predicate_callbacks(scope, args, &element, PredicateUse::Count, &guarded)?;
        super::dictionary::ordered_keys(
            scope,
            std::slice::from_ref(&source),
            Type::named("bool"),
            true,
            |scope, ns| {
                let src = &ns[0];
                if let Some(code) = self.threshold_reduce(scope, node, &source, src, &predicate) {
                    return code;
                }
                if !view(kind) {
                    let src = if kind == "SortedList" {
                        format!("{src}.snapshot()")
                    } else {
                        format!("std::as_const({src})")
                    };
                    let project = projection.map(|s| format!(", {s}")).unwrap_or_default();
                    return format!("::{name}({src}, {predicate}{project})");
                }
                let (prepare, item) = if let Some(projection) = projection {
                    (
                        format!("auto projection = {projection}; "),
                        "projection(item)",
                    )
                } else {
                    (String::new(), "item")
                };
                let invert = if name == "all_of" { "!" } else { "" };
                let hit = name == "any_of";
                format!(
                    "([&]() {{ auto predicate = {predicate}; {prepare}for (const auto& item : {src}) {{ if ({invert}predicate({item})) {{ return {hit}; }} }} return {}; }}())",
                    !hit
                )
            },
        )
    }

    fn sequence_fold(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        seeded: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (source, element, guarded) = self.reduction_items(scope, &args[0], name, protected)?;
        let op = args.last().unwrap();
        // A widened accumulator must type-check twice. Keep a second specialization
        // so that the first step can still take the original seed by value.
        let right = name.starts_with("fold_right");
        let indexed = name.ends_with("_with_iter");
        let mut values = vec![source];

        let seed = if seeded {
            let init = self.expr(scope, &args[1], None, &guarded)?;
            init.ty.owned(false).map_err(|e| e.at(args[1].site))?;
            let seed = init.ty.clone();
            values.push(init);
            seed
        } else {
            element.clone()
        };
        let kind = values[0].ty.name.as_str();
        let callback = self.expr(scope, op, None, &guarded)?;
        if callback.ty.name != "function" {
            return Err(Diagnostic::new("畳み込みには2引数の関数を指定してください").at(op.site));
        }
        let step = |this: &mut Self, scope: &mut Scope, acc: &Type| {
            let params = if right {
                [element.clone(), acc.clone()]
            } else {
                [acc.clone(), element.clone()]
            };
            if right && this.is_local_arrow(scope, op) {
                let closure = this.local_value(scope, op, &callback)?;
                this.apply_right_callback(scope, &closure, &params, &guarded)
            } else {
                this.step_callback(scope, op, &callback, &params, &guarded, Some(1))
            }
        };
        let (mut code, result) = step(self, scope, &seed)?;
        result.owned(false).map_err(|e| e.at(op.site))?;
        if seed != result {
            infer::coerce(&seed, &result, None, Context::Implicit)?;
            let (next, ret) = step(self, scope, &result)?;
            infer::coerce(&ret, &result, None, Context::Implicit).map_err(|e| e.at(op.site))?;
            code.push_str(", ");
            code.push_str(&next);
        }
        let (item, initial, output) = (cpp(&element)?, cpp(&seed)?, cpp(&result)?);
        let mut ty = if seeded {
            result
        } else {
            Type::new("optional", vec![result])
        };
        if indexed {
            ty = Type::new("pair", vec![Type::named("i64"), ty])
        }
        ordered_with_borrow(scope, &values, ty, true, |ns| {
            let src = forward(kind, &ns[0], &item, false);
            let contents = ns.get(1).map(String::as_str).unwrap_or("");
            format!(
                "::kuma_rt::sequence_fold<{right}, {seeded}, {indexed}, {item}, {output}>({src}, std::optional<{initial}>{{{contents}}}, {code})"
            )
        })
    }

    fn step_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        value: &Value,
        params: &[Type],
        guarded: &BTreeSet<String>,
        observe_from: Option<usize>,
    ) -> Result<(String, Type)> {
        if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, value)?;
            self.apply_callback(scope, &closure, params, guarded, observe_from)
        } else {
            self.named_callback(scope, arg, params)
        }
    }
}
