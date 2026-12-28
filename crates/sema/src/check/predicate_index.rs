//! Predicate indices and counts. Resolve the predicate before the projection,
//! then specialize it for the projected element under the receiver borrow.
use super::{
    Checker, Result,
    dictionary::{ordered_keys, source_type},
    facts::{self, Facts},
    projections::check_key_work,
    search::comparable,
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    super::order_queries::handles(name)
        || matches!(
            name,
            "count_if"
                | "find_if_idx"
                | "find_if_not_idx"
                | "find_last_if_idx"
                | "find_last_if_not_idx"
                | "adjacent_find_idx"
                | "partition_point_idx"
        )
}

// Only the simple inequality form proves that the matches are contiguous.
// Normalize a comparison with the parameter on the right without rewriting
// the actual checked Kuma predicate, which may mix signed and unsigned types.
fn threshold<'n, 'a>(scope: &Scope, node: &'n Expr<'a>) -> Option<(bool, &'n Expr<'a>)> {
    let name = match node.kind {
        E::Call {
            name, ref types, ..
        } if types.is_empty() => name,
        E::KeywordCall { name, .. } => name,
        _ => return None,
    };
    if !name.starts_with("find_") || scope.find(name).is_some() {
        return None;
    }
    let [_, arrow] = node.args.as_slice() else {
        return None;
    };
    let (E::Lambda { params }, [body]) = (&arrow.kind, arrow.args.as_slice()) else {
        return None;
    };
    let ([param], E::Binary(op), [a, b]) = (params.as_slice(), &body.kind, body.args.as_slice())
    else {
        return None;
    };
    if !matches!(*op, "<" | "<=" | ">" | ">=") {
        return None;
    }
    let parameter = |x: &Expr<'_>| matches!(x.kind,E::Name(name) if name == *param);
    let (bound, flipped) = match (parameter(a), parameter(b)) {
        (true, false) => (b, false),
        (false, true) => (a, true),
        _ => return None,
    };
    matches!(bound.kind, E::Name(_) | E::Literal { ty: "i64", .. })
        .then_some((matches!(*op, "<" | "<=") != flipped, bound))
}

pub(super) fn observes(facts: &mut Facts, scope: &Scope, node: &Expr<'_>) -> bool {
    if matches!(
        node.kind,
        E::Call {
            name: "count_if",
            ..
        }
    ) {
        return super::threshold::observes(facts, scope, node);
    }
    if !facts.extended() {
        return false;
    }
    if let E::Call { name, .. } | E::KeywordCall { name, .. } = node.kind
        && super::order_queries::handles(name)
    {
        return !matches!(name, "is_heap" | "is_heap_until_idx")
            && node.args.len() == 1
            && scope.find(name).is_none()
            && facts::observes(facts, scope, &node.args[0], "")
            && match &node.kind {
                E::KeywordCall { keywords, .. } => keywords
                    .iter()
                    .all(|(_, arg)| facts::observes(facts, scope, arg, "")),
                _ => true,
            };
    }
    let Some((_, bound)) = threshold(scope, node) else {
        return false;
    };
    facts::observes(facts, scope, &node.args[0], "")
        && facts::observes(facts, scope, bound, "")
        && match &node.kind {
            E::KeywordCall { keywords, .. } => keywords
                .iter()
                .all(|(_, v)| facts::observes(facts, scope, v, "")),
            _ => true,
        }
}

fn true_prefix(
    facts: &mut Facts,
    scope: &Scope,
    node: &Expr<'_>,
    sequence: &Value,
) -> Option<bool> {
    if !facts.extended() {
        return None;
    }
    let (smaller, bound) = threshold(scope, node)?;
    let order = facts.order(scope, &node.args[0], sequence)?;
    let element = sequence.ty.args.first()?;
    if !element.is_integer() {
        return None;
    }
    let narrow = |ty: &Type| matches!(ty.name.as_str(), "i32" | "i64");
    let mut wide = !narrow(element);
    if let E::Name(name) = bound.kind {
        let ty = &facts.invariant(scope, name)?.ty;
        if !ty.is_integer() {
            return None;
        }
        wide |= !narrow(ty);
    }
    if wide {
        if !facts.refined() {
            return None;
        }
        facts.used_refinements = true;
    }
    Some(smaller == (order == "less"))
}

const THRESHOLD_INDEX: &str = r#"template<bool Prefix, bool Last>
int HELPER(const auto& a, auto test) {
    if (a.empty()) return 0;
    if constexpr (Prefix && !Last)
        return test(a.front()) ? 0 : ::ac_detail::checked_range_index(a.size());
    else if constexpr (!Prefix && Last)
        return ::ac_detail::checked_range_index(a.size() - (test(a.back()) ? 1 : 0));
    else if constexpr (Prefix) {
        auto cut = std::ranges::partition_point(a, test);
        return ::ac_detail::checked_range_index((cut == a.begin() ? a.end() : cut - 1) - a.begin());
    } else
        return ::ac_detail::checked_range_index(std::ranges::partition_point(a, std::not_fn(test)) - a.begin());
}"#;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PredicateUse {
    Index,
    Adjacent,
    Count,
    CountMember,
}

impl Checker<'_> {
    pub(super) fn predicate_callbacks(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        element: &Type,
        mode: PredicateUse,
        guarded: &BTreeSet<String>,
    ) -> Result<(String, Option<String>)> {
        let arg = &args[1];
        let value = self.expr(scope, arg, None, guarded)?;
        // A count rejects non-callable arguments immediately. Indices check
        // the projection first, even when the predicate has a non-function type.
        if value.ty.name != "function" {
            match mode {
                PredicateUse::CountMember => {
                    return Err(Diagnostic::new(
                        "count_if の条件には1引数の関数を指定してください",
                    ));
                }
                PredicateUse::Count => {
                    return Err(
                        Diagnostic::new("述語には1引数の関数を指定してください").at(arg.site)
                    );
                }
                _ => {}
            }
        }
        let (projection, key) = if let Some(arg) = args.get(2) {
            let (code, ty) = if self.is_local_arrow(scope, arg) {
                self.expression_callback(scope, arg, element, guarded, true)?
            } else {
                if self.expr(scope, arg, None, guarded)?.ty.name != "function" {
                    return Err(
                        Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site)
                    );
                }
                self.search_callback(scope, arg, element)?
            };
            ty.owned(false).map_err(|e| e.at(arg.site))?;
            (Some(code), ty)
        } else {
            (None, element.clone())
        };
        if value.ty.name != "function" {
            return Err(Diagnostic::new("述語には bool を返す関数を指定してください").at(arg.site));
        }
        let params = if mode == PredicateUse::Adjacent {
            vec![key.clone(), key]
        } else {
            vec![key]
        };
        let (code, returned) = if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, &value)?;
            self.apply_callback(
                scope,
                &closure,
                &params,
                guarded,
                (mode != PredicateUse::CountMember).then_some(0),
            )?
        } else {
            self.named_callback(scope, arg, &params)?
        };
        if returned.name != "bool" {
            if mode == PredicateUse::CountMember {
                return Err(Diagnostic::new("count_if の条件は bool を返してください"));
            }
            return Err(Diagnostic::new("述語は bool を返してください").at(arg.site));
        }
        Ok((code, projection))
    }

    fn count_if(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (method, typed, kwargs) = match &node.kind {
            E::Call { method, types, .. } => (*method, !types.is_empty(), false),
            E::KeywordCall { method, .. } => (*method, false, true),
            _ => return Err(unsupported("count_if")),
        };
        let args = &node.args;
        let arity = || Diagnostic::new("count_if(列, 述語[, 射影]) と書いてください");
        // The rectangle candidate always inspects the receiver. The two-
        // argument method also tries the direct vector/string implementation.
        let input = if method {
            let owner = args.first().ok_or_else(arity)?;
            let valid = !typed && !kwargs && matches!(args.len(), 2 | 3);
            let extra = if valid && args.len() == 2 {
                2
            } else {
                u64::from(valid)
            };
            let input = self.receiver_with_probes(scope, node, owner, protected, extra)?;
            if input.ty.name == "rectangles_view" {
                return Err(unsupported("rectangles_view.count_if"));
            }
            if args.len() != 3 {
                if typed || kwargs {
                    return Err(Diagnostic::new(
                        "count_if(条件) の引数は位置指定で渡してください",
                    ));
                }
                if args.len() != 2 {
                    return Err(Diagnostic::new("配列.count_if(条件) と書いてください"));
                }
            }
            Some(input)
        } else {
            None
        };
        if kwargs {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        if typed || !matches!(args.len(), 2 | 3) {
            return Err(arity());
        }
        let sequence = match input {
            Some(v) => v,
            None => {
                let hint =
                    empty_array(&args[0]).then(|| Type::new("vec", vec![Type::named("i64")]));
                self.expr(scope, &args[0], hint.as_ref(), protected)?
            }
        };
        let kind = sequence.ty.name.as_str();
        if kind == "window_row" || !source_type(&sequence.ty) {
            return Err(Diagnostic::new("count_if には対応する列を渡してください").at(args[0].site));
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        let direct = method && args.len() == 2 && matches!(kind, "vec" | "deque" | "string");
        let mode = if direct {
            PredicateUse::CountMember
        } else {
            PredicateUse::Count
        };
        let mut guard = protected.clone();
        guard.extend(sequence.origins.iter().cloned());
        let (predicate, projection) =
            self.predicate_callbacks(scope, args, &element, mode, &guard)?;
        if direct {
            let cpp = element
                .cpp()
                .ok_or_else(|| unsupported(&element.to_string()))?;
            let source = scope.fresh("aggregate_source");
            let call = self
                .threshold_reduce(scope, node, &sequence, &source, &predicate)
                .unwrap_or_else(|| {
                    format!("kuma_rt::count_matching<{cpp}>({source}, {predicate})")
                });
            return Ok(Value::new(
                format!(
                    "([&]() {{ auto&& {source} = {}; return {call}; }}())",
                    sequence.code
                ),
                Type::named("i64"),
            ));
        }
        ordered_keys(
            scope,
            std::slice::from_ref(&sequence),
            Type::named("i64"),
            true,
            |scope, ns| {
                let source = &ns[0];
                if let Some(call) =
                    self.threshold_reduce(scope, node, &sequence, source, &predicate)
                {
                    return call;
                }
                if !matches!(
                    kind,
                    "range" | "enumerate_view" | "zip_view" | "product_view"
                ) {
                    let rest = projection.map(|p| format!(", {p}")).unwrap_or_default();
                    let actual = if kind == "SortedList" {
                        format!("{source}.snapshot()")
                    } else {
                        format!("std::as_const({source})")
                    };
                    return format!("::count_if({actual}, {predicate}{rest})");
                }
                let (setup, item) = projection.map_or((String::new(), "item"), |p| {
                    (format!("auto projection = {p}; "), "projection(item)")
                });
                format!(
                    "([&]() {{ auto predicate = {predicate}; {setup}long long count = 0; for (const auto& item : {source}) {{ if (predicate({item})) {{ if (count == std::numeric_limits<long long>::max()) throw std::overflow_error(\"count_if: count does not fit in i64\"); ++count; }} }} return count; }}())"
                )
            },
        )
    }

    pub(super) fn predicate_index(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if name == "count_if" {
            return self.count_if(scope, node, protected);
        }
        let (typed, keywords) = match &node.kind {
            E::Call { types, .. } => (!types.is_empty(), &[][..]),
            E::KeywordCall { keywords, .. } => (false, keywords.as_slice()),
            _ => return Err(unsupported(name)),
        };
        let args = &node.args;
        let ordered = super::order_queries::handles(name);
        let heap = matches!(name, "is_heap" | "is_heap_until_idx");
        let adjacent = name == "adjacent_find_idx";
        let partition = name == "partition_point_idx";
        let reverse = matches!(name, "find_last_if_idx" | "find_last_if_not_idx");
        let negate = matches!(name, "find_if_not_idx" | "find_last_if_not_idx");
        if typed
            || !(matches!(args.len(), 2 | 3) || (ordered || adjacent) && args.len() == 1)
            || keywords.iter().any(|(k, _)| !matches!(*k, "start" | "end"))
        {
            return Err(Diagnostic::new(format!(
                "{name} の列、比較、射影の引数を確認してください"
            )));
        }
        let hint = empty_array(&args[0]).then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        if !source_type(&sequence.ty) {
            return Err(
                Diagnostic::new(format!("{name} には対応する列を渡してください")).at(args[0].site),
            );
        }
        let element = match (sequence.ty.name.as_str(), sequence.ty.args.as_slice()) {
            ("SortedList" | "deque", [t, ..]) => t.clone(),
            _ => sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?,
        };
        if heap
            && !(matches!(
                sequence.ty.name.as_str(),
                "vec" | "array" | "deque" | "string" | "matrix" | "SortedList"
            ) || name == "is_heap" && sequence.ty.name == "window_row")
        {
            return Err(
                Diagnostic::new(format!("{name} には添字で移動できる列を渡してください"))
                    .at(args[0].site),
            );
        }
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let mut operands = vec![sequence];
        let (mut start, mut end) = (None, None);
        let mut bounds: Vec<_> = keywords.iter().collect();
        bounds.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
        for (label, arg) in bounds {
            let mut bound = self.expr(scope, arg, None, &guarded)?;
            if !bound.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(arg.site),
                );
            }
            let cpp = bound
                .ty
                .cpp()
                .ok_or_else(|| unsupported(&bound.ty.to_string()))?;
            bound.code = format!("static_cast<{cpp}>({})", bound.code);
            if *label == "start" {
                start = Some(operands.len())
            } else {
                end = Some(operands.len())
            }
            operands.push(bound);
        }

        let (predicate, projection) = if args.len() >= 2 {
            let mode = if adjacent || ordered {
                PredicateUse::Adjacent
            } else {
                PredicateUse::Index
            };
            let (test, project) =
                self.predicate_callbacks(scope, args, &element, mode, &guarded)?;
            (Some(test), project)
        } else if ordered {
            (Some(self.default_order(scope, &element)?), None)
        } else {
            check_key_work(&self.records, &element)?;
            if !comparable(&self.records, &element, false) {
                return Err(Diagnostic::new(
                    "隣接要素の比較には2引数の述語を指定してください",
                ));
            }
            (None, None)
        };

        let input = &operands[0];
        scope.effects.uses_sequence_reorder |= !keywords.is_empty();
        if ordered {
            let default = args.len() == 1;
            let order = if default && !heap && self.facts.extended() {
                self.facts.order(scope, &args[0], input)
            } else {
                None
            };
            return super::order_queries::Query {
                name,
                start,
                end,
                order,
                default,
                compare: predicate.ok_or_else(|| unsupported(name))?,
                projection,
            }
            .emit(scope, &operands, &element);
        }
        let prefix = true_prefix(&mut self.facts, scope, node, input);
        let kind = input.ty.name.as_str();
        let view = matches!(
            kind,
            "range" | "enumerate_view" | "zip_view" | "product_view"
        );
        let hashed = matches!(
            kind,
            "unordered_set" | "unordered_multiset" | "unordered_map" | "unordered_multimap"
        );
        let forward = view || (reverse && hashed);
        let bounded = !keywords.is_empty();
        let adapt = bounded
            && (view && kind != "range"
                || partition
                    && matches!(
                        kind,
                        "dict" | "multimap" | "unordered_map" | "unordered_multimap"
                    ));
        let adapted = if adapt {
            Some(
                element
                    .cpp()
                    .ok_or_else(|| unsupported(&element.to_string()))?,
            )
        } else {
            None
        };
        let routine = match name {
            "adjacent_find_idx" if view => "::kuma_rt::checked_view_adjacent_index".to_string(),
            "partition_point_idx" if view => "::kuma_rt::checked_view_partition".to_string(),
            _ if forward => format!("::kuma_rt::checked_view_index<{reverse}>"),
            "find_last_if_idx" => "::ac_detail::checked_find_last_index".to_string(),
            "find_last_if_not_idx" => "::ac_detail::checked_find_last_index<false>".to_string(),
            _ => format!("::{name}"),
        };
        ordered_keys(scope, &operands, Type::named("i32"), true, |scope, ns| {
            let source = &ns[0];
            let start = start.map_or("0", |i| ns[i].as_str());
            let end = end.map(|i| ns[i].as_str());
            let mut prepare = String::new();
            // checked_search_interval returns iterators into the transform
            // view. Keep that view alive until the search has finished.
            let mut actual = source.clone();
            let mut binding = String::new();
            if bounded && kind == "SortedList" {
                actual = scope.fresh("search_values");
                binding = format!("const auto {actual} = {source}.values_view(); ");
            }
            if let Some(cpp) = adapted {
                actual = format!("::kuma_rt::forward_values<{cpp}>({actual})");
            }
            let input = if bounded {
                let interval = scope.fresh("search_interval");
                prepare = format!(
                    "([&]() {{ {binding}const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {}); ",
                    end.unwrap_or("std::nullopt")
                );
                interval
            } else {
                source.clone()
            };

            let call = if let (Some(prefix), Some(test)) = (prefix, predicate.as_ref()) {
                let test = if negate {
                    format!("std::not_fn({test})")
                } else {
                    test.clone()
                };
                let helper = self.helper(
                    scope,
                    node.site,
                    "threshold_index",
                    "threshold_index",
                    |name| THRESHOLD_INDEX.replace("HELPER", name),
                );
                format!("{helper}<{}, {reverse}>({input}, {test})", prefix != negate)
            } else {
                let mut target = routine;
                let range = if !bounded && kind == "SortedList" {
                    format!("{source}.snapshot()")
                } else if !bounded {
                    format!("std::as_const({source})")
                } else if partition && kind != "range" {
                    target = format!("::{name}");
                    format!("::kuma_rt::sequence_algorithm_range({input})")
                } else if reverse && !forward {
                    let length = match end {
                        Some(end) => end.to_owned(),
                        None if kind == "SortedList" => format!("{source}.size()"),
                        None => format!("std::ranges::size({actual})"),
                    };
                    format!(
                        "std::ranges::subrange({input}.begin(), {input}.end(), static_cast<std::size_t>({length}) - static_cast<std::size_t>({start}))"
                    )
                } else {
                    input
                };
                let mut arguments = vec![range];
                if let Some(test) = predicate {
                    arguments.push(if forward && negate {
                        format!("[_test = {test}](const auto& value) {{ return !_test(value); }}")
                    } else {
                        test
                    });
                }
                arguments.extend(projection);
                format!("{target}({})", arguments.join(", "))
            };
            if !bounded {
                return call;
            }
            let relative = scope.fresh("relative_index");
            format!(
                "{prepare}const auto {relative} = {call}; return ::ac_detail::checked_range_index(static_cast<::i128>({start}) + {relative}); }}())"
            )
        })
    }
}
