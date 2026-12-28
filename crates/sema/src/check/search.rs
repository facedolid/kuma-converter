//! Value searches on checked sequences. Borrow the receiver while resolving
//! the needle, then materialize each expression once in source order.
use super::{
    Checker, Result,
    dictionary::{check_key_work, key_check, ordered_keys},
};
use crate::{
    Diagnostic, Type,
    functions::Mode,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn nested(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "vec"
            | "array"
            | "deque"
            | "list"
            | "set"
            | "multiset"
            | "dict"
            | "multimap"
            | "unordered_set"
            | "unordered_multiset"
            | "unordered_map"
            | "unordered_multimap"
    )
}

pub(super) fn character_search(name: &str) -> bool {
    matches!(
        name,
        "find_first_of" | "find_last_of" | "find_first_not_of" | "find_last_not_of"
    )
}

fn string_search(
    scope: &mut Scope,
    name: &str,
    text: Value,
    needle: Value,
    position: Option<Value>,
) -> Result<Value> {
    let ch = needle.ty.name == "char";
    let signed = position
        .as_ref()
        .is_some_and(|v| matches!(v.ty.name.as_str(), "i32" | "i64" | "i128"));
    let mut values = vec![text, needle];
    values.extend(position);
    ordered_keys(scope, &values, Type::named("i32"), true, |scope, ns| {
        let source = &ns[0];
        let target = if ch {
            ns[1].clone()
        } else {
            format!("std::string_view({})", ns[1])
        };
        let mut check = String::new();
        let mut offset = String::new();
        if let Some(start) = ns.get(2) {
            if signed {
                check = format!(
                    "if ({start} < 0) throw std::out_of_range(\"{name}: negative position\"); "
                );
            }
            offset = format!(
                ", static_cast<std::size_t>(std::min<::u128>({start}, std::string_view::npos))"
            );
        }
        let found = scope.fresh("found");
        format!(
            "([&]() {{ {check}const auto {found} = std::string_view({source}).{name}({target}{offset}); return ::ac_detail::checked_range_index({found} == std::string_view::npos ? {source}.size() : {found}); }}())"
        )
    })
}

pub(super) fn comparable(records: &super::records::Records<'_>, ty: &Type, key: bool) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().all(|f| comparable(records, &f.ty, key)));
    }
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("array" | "deque" | "list", [element, ..]) if !key => comparable(records, element, false),
        ("vec" | "pair" | "tuple" | "optional", fields) => {
            !fields.is_empty() && fields.iter().all(|field| comparable(records, field, key))
        }
        ("set", [k]) if !key => comparable(records, k, true),
        ("dict", [k, v]) if !key => comparable(records, k, true) && comparable(records, v, false),
        _ => {
            ty.is_numeric()
                || matches!(ty.name.as_str(), "bool" | "char" | "string")
                || !key && ty.is_modint()
        }
    }
}

fn element(ty: &Type) -> Result<Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("deque" | "SortedList", [first, ..]) => Ok(first.clone()),
        _ => ty.iter_element(),
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    /// Named unary predicates and projections use the original declaration
    /// for parameter diagnostics. Mutable references cannot be callbacks.
    pub(super) fn search_callback(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        element: &Type,
    ) -> Result<(String, Type)> {
        self.named_callback(scope, callback, std::slice::from_ref(element))
    }

    pub(super) fn named_callback(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        elements: &[Type],
    ) -> Result<(String, Type)> {
        let E::Name(name) = callback.kind else {
            return Err(unsupported("search callback").at(callback.site));
        };
        let name = scope
            .find(name)
            .and_then(|s| self.closures.named.get(&s.code))
            .copied()
            .unwrap_or(name);
        let function = self
            .functions
            .get(name)
            .ok_or_else(|| unsupported(name).at(callback.site))?;
        let site = function.site;
        let params = &function.signature.params;
        if params.len() != elements.len() {
            return Err(Diagnostic::new(format!(
                "引数は {} 個必要です（指定は {} 個）",
                params.len(),
                elements.len()
            ))
            .at(site));
        }
        for (param, element) in params.iter().zip(elements) {
            if param.mode != Mode::Value && element != &param.ty {
                return Err(Diagnostic::new("参照引数の型は完全に一致させてください").at(site));
            }
            if param.mode == Mode::Ref {
                return Err(Diagnostic::new(
                    "コールバックには値またはconst参照引数を使ってください",
                )
                .at(site));
            }
            infer::coerce(element, &param.ty, None, Context::Implicit).map_err(|e| e.at(site))?;
        }
        self.resolve(scope, name)?;
        let sig = &self.functions[name].signature;
        let result = sig
            .result
            .clone()
            .ok_or_else(|| unsupported(name).at(site))?;
        Ok((sig.code.clone(), result))
    }

    fn string_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        sequence: Value,
        mut key: Value,
        mut guarded: BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        if sequence.ty.name != "string" || !matches!(key.ty.name.as_str(), "string" | "char") {
            return Err(Diagnostic::new(format!(
                "{name} には文字列と、検索する文字列または char を指定してください"
            )));
        }
        if key.ty.name == "char" {
            key = Value::new(
                format!("static_cast<char>({})", key.code),
                Type::named("char"),
            );
        }
        guarded.extend(key.origins.iter().cloned());
        let position = args
            .get(2)
            .map(|arg| {
                let offset = self.expr(scope, arg, None, &guarded)?;
                if !offset.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} の検索開始位置は整数にしてください"
                    ))
                    .at(arg.site));
                }
                Ok(offset)
            })
            .transpose()?;
        string_search(scope, name, sequence, key, position)
    }

    pub(super) fn search(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (method, typed, keywords) = match &node.kind {
            E::Call { method, types, .. } => (*method, !types.is_empty(), &[][..]),
            E::KeywordCall {
                method, keywords, ..
            } => (*method, false, keywords.as_slice()),
            _ => return Err(unsupported(name)),
        };
        if method && character_search(name) {
            if typed || !keywords.is_empty() || !(2..=3).contains(&node.args.len()) {
                return Err(Diagnostic::new(format!(
                    "s.{name}(候補[, 位置]) と書いてください"
                )));
            }
            let text = self.expr(scope, &node.args[0], None, protected)?;
            let mut guarded = protected.clone();
            guarded.extend(text.origins.iter().cloned());
            let needle = self.expr(scope, &node.args[1], None, &guarded)?;
            return self.string_query(scope, node, name, text, needle, guarded);
        }
        if name == "count" {
            if typed || !keywords.is_empty() {
                return Err(unsupported("count type arguments"));
            }
            return self.count_values(scope, node, method, protected);
        }
        let alias = matches!(name, "find" | "rfind");
        if !alias && !matches!(name, "find_idx" | "rfind_idx" | "find_last_idx") {
            return Err(unsupported(name));
        }
        let args = &node.args;
        // The union-find overload considers a method receiver even if the
        // value-search call will later be rejected for its shape.
        if method
            && name == "find"
            && (typed || !keywords.is_empty() || !(2..=3).contains(&args.len()))
            && let Some(owner) = args.first()
        {
            self.expr(scope, owner, None, protected)?;
        }
        if alias && !keywords.is_empty() {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if !(2..=3).contains(&args.len())
            || typed
            || keywords.iter().any(|(k, _)| !matches!(*k, "start" | "end"))
        {
            return Err(Diagnostic::new(format!(
                "{name}(列, 値[, 射影]) と書いてください"
            )));
        }
        let empty = matches!(args[0].kind, E::Array) && args[0].args.is_empty();
        let (sequence, target) = if empty && !(method && name == "find") {
            let target = self.expr(scope, &args[1], None, protected)?;
            let hint = Type::new("vec", vec![target.ty.clone()]);
            (
                self.expr(scope, &args[0], Some(&hint), protected)?,
                Some(target),
            )
        } else {
            (self.receiver(scope, node, &args[0], protected)?, None)
        };
        let kind = sequence.ty.name.as_str();
        if !super::dictionary::source_type(&sequence.ty) || alias && kind == "window_row" {
            return Err(Diagnostic::new(format!(
                "{name} には対応する列を渡してください"
            )));
        }
        let mut item = element(&sequence.ty).map_err(|e| e.at(args[0].site))?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let mut key = match target {
            Some(key) => key,
            None => self.expr(scope, &args[1], None, &guarded)?,
        };
        if alias && kind == "string" {
            return self.string_query(scope, node, name, sequence, key, guarded);
        }
        if alias && let Some(position) = args.get(2) {
            return Err(
                Diagnostic::new(format!("{name} の検索開始位置は文字列に指定できます"))
                    .at(position.site),
            );
        }
        if alias && nested(&item) {
            if name != "find" {
                return Err(Diagnostic::new("rfind は一次元の列に使ってください").at(args[0].site));
            }
            while nested(&item) {
                item = element(&item).map_err(|e| e.at(args[0].site))?;
            }
            super::projections::check_key_work(&self.records, &item)?;
            if !comparable(&self.records, &item, false) {
                return Err(
                    Diagnostic::new("find の葉には等価比較できる要素を使ってください")
                        .at(args[0].site),
                );
            }
            let key = key
                .convert(&item, Context::Implicit)
                .map_err(|e| e.at(args[1].site))?;
            let leaf = cpp(&item)?;
            let ty = Type::new("vec", vec![Type::named("i32")]);
            return ordered_keys(scope, &[sequence, key], ty, true, |_, ns| {
                format!(
                    "::ac_detail::nested_find::checked_kuma_find<{leaf}>({}, {})",
                    ns[0], ns[1]
                )
            });
        }
        let source_item = item.clone();
        if key.ty.is_number() || matches!(key.ty.name.as_str(), "bool" | "char") {
            key.code = format!("static_cast<{}>({})", cpp(&key.ty)?, key.code);
            key.origins.clear();
        }
        let projection = if let Some(arg) = args.get(2) {
            let mut guarded = guarded.clone();
            guarded.extend(key.origins.iter().cloned());
            let (code, result) = if self.is_local_arrow(scope, arg) {
                self.expression_callback(scope, arg, &item, &guarded, true)?
            } else {
                if self.expr(scope, arg, None, &guarded)?.ty.name != "function" {
                    return Err(
                        Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site)
                    );
                }
                self.search_callback(scope, arg, &item)?
            };
            item = result;
            Some(code)
        } else {
            None
        };
        super::projections::check_key_work(&self.records, &item)?;
        if !comparable(&self.records, &item, false) {
            return Err(Diagnostic::new("比較できる値を返す射影を指定してください"));
        }
        let mut key = key.convert(&item, Context::Implicit)?;
        let value_type = cpp(&item)?;
        if !keywords.is_empty() {
            scope.effects.uses_sequence_reorder = true;
            key.code = format!("static_cast<{value_type}>({})", key.code);
        }
        // The syntax metadata map is keyed by spelling. Restore source order
        // before resolving either endpoint, including observable side effects.
        let mut bounds: Vec<_> = keywords.iter().collect();
        bounds.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
        let mut start = None;
        let mut end = None;
        let mut operands = vec![sequence, key];
        for (label, arg) in bounds {
            let mut bound = self.expr(scope, arg, None, &guarded)?;
            if !bound.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(arg.site),
                );
            }
            bound.code = format!("static_cast<{}>({})", cpp(&bound.ty)?, bound.code);
            if *label == "start" {
                start = Some(operands.len())
            } else {
                end = Some(operands.len())
            }
            operands.push(bound);
        }
        let kind = operands[0].ty.name.as_str();
        let view = matches!(
            kind,
            "range" | "enumerate_view" | "zip_view" | "product_view"
        );
        let hashed = matches!(
            kind,
            "unordered_map" | "unordered_multimap" | "unordered_set" | "unordered_multiset"
        );
        let reverse = name == "find_last_idx" && !(view || hashed);
        let convert = view
            || hashed && name == "find_last_idx"
            || matches!(
                kind,
                "dict" | "multimap" | "unordered_map" | "unordered_multimap"
            );
        let forward = if !keywords.is_empty() && view && kind != "range" {
            Some(cpp(&source_item)?)
        } else {
            None
        };
        ordered_keys(scope, &operands, Type::named("i32"), true, |scope, ns| {
            let (source, needle) = (&ns[0], &ns[1]);
            let mut actual = if kind == "SortedList" {
                format!("{source}.snapshot()")
            } else {
                format!("std::as_const({source})")
            };
            let mut prepare = String::new();
            let start = start.map_or("0", |i| ns[i].as_str());
            if !keywords.is_empty() {
                let end = end.map(|i| ns[i].as_str());
                if kind == "SortedList" {
                    actual = format!("{source}.values_view()");
                }
                if let Some(ty) = forward {
                    actual = format!("::kuma_rt::forward_values<{ty}>({actual})");
                }
                let interval = scope.fresh("search_interval");
                prepare = format!(
                    "([&]() {{ const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {}); ",
                    end.unwrap_or("std::nullopt")
                );
                actual = if reverse {
                    let length = end
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("std::ranges::size({actual})"));
                    format!(
                        "std::ranges::subrange({interval}.begin(), {interval}.end(), static_cast<std::size_t>({length}) - static_cast<std::size_t>({start}))"
                    )
                } else {
                    interval
                };
            }
            let first = matches!(name, "find" | "find_idx");
            let index_name = if first { "find_idx" } else { "rfind_idx" };
            let ordered = if projection.is_none() {
                // A rank in the complete SortedList is invalid for a subrange.
                let ranked = if keywords.is_empty() {
                    self.facts.sorted_query(
                        index_name,
                        &operands[0].ty,
                        &operands[1].ty,
                        source,
                        needle,
                    )
                } else {
                    None
                };
                ranked.or_else(|| {
                    self.ordered_search(scope, node, &operands[0], index_name, &actual, needle)
                })
            } else {
                None
            };
            let call = ordered.unwrap_or_else(|| {
                let extra = projection.map(|p| format!(", {p}")).unwrap_or_default();
                if convert || reverse {
                    let candidate = if convert {
                        format!("static_cast<{value_type}>(value)")
                    } else {
                        "value".into()
                    };
                    let routine = if reverse {
                        "::ac_detail::checked_find_last_index".into()
                    } else {
                        format!("::kuma_rt::checked_view_index<{}>", !first)
                    };
                    format!(
                        "{routine}({actual}, [&](const auto& value) {{ return {candidate} == {needle}; }}{extra})"
                    )
                } else {
                    format!("::{index_name}({actual}, {needle}{extra})")
                }
            });
            if keywords.is_empty() {
                call
            } else {
                format!(
                    "{prepare}return ::ac_detail::checked_range_index(static_cast<::i128>({start}) + {call}); }}())"
                )
            }
        })
    }

    // Discard a whole sort only after checking the operands, so diagnostics
    // and temporary numbering remain unchanged for size, count and extrema.
    pub(super) fn unordered_input(
        &self,
        scope: &Scope,
        source: &Expr<'_>,
        sequence: &Value,
    ) -> Option<Value> {
        if !self.facts.active()
            || !self.facts.refined()
            || scope.find("sorted").is_some()
            || self.functions.contains_key("sorted")
            || self.records.contains("sorted")
        {
            return None;
        }
        let E::Name(owner) = super::facts::sorted_source(source)?.kind else {
            return None;
        };
        let sym = scope.independent(owner)?;
        if sequence.ty != sym.ty
            || sym.ty.name != "vec"
            || !matches!(sym.ty.args.as_slice(), [item] if item.is_integer())
        {
            return None;
        }
        Value::name(scope, owner).ok()
    }

    fn count_values(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        method: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let arity = || {
            Diagnostic::new(
                "reduce(a,f,initial)、count(a,predicate_or_value)、any/all(a[,predicate]) と書いてください",
            )
        };
        if !method && args.len() != 2 {
            return Err(arity());
        }
        let seq = self.receiver(scope, node, args.first().ok_or_else(arity)?, protected)?;
        let kind = seq.ty.name.as_str();
        let output = Type::named("i64");
        if method && super::graph::component(kind) {
            return super::graph::count(seq, args.len());
        }
        if method && kind == "bitset" {
            return self.fixed_bitset_method(scope, node, "count", seq, protected);
        }
        if method && matches!(kind, "trie" | "subset_sum_counter" | "dynamic_bitset") {
            return Err(unsupported(&format!("{kind}.count")));
        }
        if method
            && matches!(
                kind,
                "multimap"
                    | "multiset"
                    | "unordered_map"
                    | "unordered_multimap"
                    | "unordered_set"
                    | "unordered_multiset"
            )
        {
            let [_, arg] = args.as_slice() else {
                return Err(Diagnostic::new(format!(
                    "{kind} の count の引数を確認してください"
                )));
            };
            let key = &seq.ty.args[0].clone();
            let mut guarded = protected.clone();
            guarded.extend(seq.origins.iter().cloned());
            let value = self
                .expr(scope, arg, Some(key), &guarded)?
                .convert(key, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            let snapshot = super::utility::snapshot(value)?;
            super::projections::check_key_work(&self.records, key)?;
            let direct = kind.starts_with("unordered_")
                || super::projections::accepts_key(
                    &self.records,
                    key,
                    super::projections::KeyOrder::Plain,
                );
            return ordered_keys(scope, &[seq, snapshot], output, true, |scope, ns| {
                let check = if direct {
                    format!("::ac_detail::validate_ordered_finite({}); ", ns[1])
                } else {
                    key_check(&self.records, scope, key, &ns[1])
                };
                format!(
                    "([&]() {{ {check}return static_cast<long long>({}.count({})); }}())",
                    ns[0], ns[1]
                )
            });
        }
        let [_, arg] = args.as_slice() else {
            return Err(arity());
        };
        let item = element(&seq.ty)?;
        let mut guarded = protected.clone();
        guarded.extend(seq.origins.iter().cloned());
        let lambda = self.is_local_arrow(scope, arg);
        // The callback path records local arrow uses while lowering the body.
        let key = if lambda {
            None
        } else {
            Some(self.expr(scope, arg, None, &guarded)?)
        };
        enum Matcher {
            Predicate(String),
            Needle(Value),
        }
        let matcher = if let Some(key) = key.filter(|key| key.ty.name != "function") {
            key.ty.owned(false)?;
            if method && kind == "dict" && key.ty != item {
                let key_ty = &seq.ty.args[0];
                let key = key.convert(key_ty, Context::Implicit)?;
                check_key_work(&self.records, key_ty)?;
                let recv = scope.fresh("dict");
                let tail = ordered_keys(scope, &[key], output.clone(), false, |scope, ns| {
                    let check = key_check(&self.records, scope, key_ty, &ns[0]);
                    let call = format!("static_cast<long long>({recv}.count({}))", ns[0]);
                    if check.is_empty() {
                        call
                    } else {
                        format!("([&]() {{ {check}return {call}; }}())")
                    }
                })?;
                return Ok(Value::new(
                    format!(
                        "([&]() {{ auto&& {recv} = {}; return {}; }}())",
                        seq.code, tail.code
                    ),
                    output,
                ));
            }
            Matcher::Needle(key.convert(&item, Context::Implicit)?)
        } else {
            let (code, result) = if lambda {
                self.expression_callback(scope, arg, &item, &guarded, false)?
            } else {
                self.search_callback(scope, arg, &item)?
            };
            infer::condition(&result)?;
            Matcher::Predicate(code)
        };
        // ordered_search looks up order on the call's first argument.
        let (owner_call, seq) = if matches!(matcher, Matcher::Needle(_))
            && matches!(arg.kind, E::Literal { .. } | E::Name(_))
            && let Some(owner) = self.unordered_input(scope, &args[0], &seq)
        {
            self.facts.used_refinements = true;
            (&args[0], owner)
        } else {
            (node, seq)
        };
        // Do not move a side-effecting or throwing argument before an eager filter.
        // The original call has already been checked, including all preview visits.
        let mut seq = seq;
        let filtered = if (matches!(matcher, Matcher::Needle(_))
            && matches!(arg.kind, E::Name(_) | E::Literal { .. })
            || self.facts.predicate(scope, arg))
            && let Some(proof) = seq.filtered.take()
        {
            let (original, predicate) = *proof;
            seq = original;
            Some(predicate)
        } else {
            None
        };
        let source = scope.fresh("aggregate_source");
        let iterable = if seq.ty.name == "SortedList" {
            format!("{source}.values_view()")
        } else {
            source.clone()
        };
        let ty = cpp(&item)?;
        let mut code = format!("([&]() {{ auto&& {source} = {}; ", seq.code);
        let (predicate, key) = match matcher {
            Matcher::Predicate(predicate) => (predicate, None),
            Matcher::Needle(key) => {
                let needle = scope.fresh("needle");
                code.push_str(&format!("{ty} {needle} = {}; ", key.code));
                (
                    format!("[&]({ty} value) {{ return value == {needle}; }}"),
                    Some(needle),
                )
            }
        };
        let call = if let Some(first) = filtered {
            // A non-throwing predicate is constant across the equal range. Do
            // not call it when the range is empty (including an absent key).
            if let Some(needle) = key
                && self.facts.extended()
                && let Some(order) = self.facts.order(scope, &args[0].args[0], &seq)
            {
                let matches = scope.fresh("filtered_matches");
                code.push_str(&format!("const auto {matches} = std::ranges::equal_range({iterable}, {needle}, std::{order}<>{{}}); "));
                format!(
                    "(!{matches}.empty() && ({first})({matches}.front()) ? static_cast<long long>({matches}.size()) : 0LL)"
                )
            } else {
                let test = format!(
                    "[&]({ty} value) {{ return ({first})(value) && ({predicate})(value); }}"
                );
                format!("kuma_rt::count_matching<{ty}>({iterable}, {test})")
            }
        } else {
            let specialized = match key {
                Some(needle) => self
                    .facts
                    .sorted_query("count", &seq.ty, &item, &source, &needle)
                    .or_else(|| {
                        self.ordered_search(scope, owner_call, &seq, "count", &iterable, &needle)
                    }),
                None => self.threshold_reduce(scope, node, &seq, &iterable, &predicate),
            };
            specialized.unwrap_or_else(|| {
                format!("kuma_rt::count_matching<{ty}>({iterable}, {predicate})")
            })
        };
        Ok(Value::new(format!("{code}return {call}; }}())"), output))
    }
}
