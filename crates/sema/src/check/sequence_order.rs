//! Ordered subsequences, strict prefix queries and interval reductions.
use super::{
    Checker, Result,
    dictionary::{key_supported, nested_check, ordered_keys, source_type},
    graph::{cpp, vector},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const SPAN: &str = r#"long long HELPER(const auto& values, int k) {
    using U = unsigned __int128;
    U best = static_cast<U>(values[k-1]) - static_cast<U>(values[0]);
    for (int right = k; right < static_cast<int>(values.size()); ++right) {
        const U width = static_cast<U>(values[right]) - static_cast<U>(values[right-k+1]);
        if (width < best) best = width;
    }
    if (best > static_cast<U>(std::numeric_limits<long long>::max()))
        throw std::overflow_error("min_k_span: result does not fit in long long");
    return static_cast<long long>(best);
}"#;

fn source(name: &str, v: &Value) -> String {
    if v.ty.name == "SortedList" {
        format!("{name}.snapshot()")
    } else {
        name.to_owned()
    }
}

impl Checker<'_> {
    pub(super) fn prefix_lis(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() != 3 || !matches!(&node.kind,E::Call{types,..} if types.is_empty()) {
            return Err(Diagnostic::new(
                "prefix_lis_query(values, rights, limits) と書いてください",
            ));
        }
        let mut values = Vec::with_capacity(3);
        let mut elements = Vec::<Type>::with_capacity(3);
        let mut guard = protected.clone();
        for (i, a) in node.args.iter().enumerate() {
            let hint = empty_array(a).then(|| {
                vector(if i == 2 {
                    elements[0].clone()
                } else {
                    Type::named("i64")
                })
            });
            let v = self.expr(scope, a, hint.as_ref(), &guard)?;
            let elem = source_type(&v.ty)
                .then(|| v.ty.loop_element().ok())
                .flatten();
            if i == 1 {
                if !elem.as_ref().is_some_and(Type::is_integer) {
                    return Err(Diagnostic::new(
                        "prefix_lis_query の接頭辞長には整数列を渡してください",
                    )
                    .at(a.site));
                }
            } else if !elem.as_ref().is_some_and(key_supported) {
                return Err(Diagnostic::new(
                    "prefix_lis_query の値と上限には順序比較できる値の列を渡してください",
                )
                .at(a.site));
            }
            elements.push(elem.unwrap());
            guard.extend(v.origins.iter().cloned());
            values.push(v);
        }
        if empty_array(&node.args[0]) && elements[0] != elements[2] {
            elements[0] = elements[2].clone();
            values[0] = self.expr(
                scope,
                &node.args[0],
                Some(&vector(elements[0].clone())),
                protected,
            )?;
        }
        let real = |ty: &Type| matches!(ty.name.as_str(), "f64" | "ld");
        let wide = |ty: &Type| matches!(ty.name.as_str(), "i128" | "u128");
        let t = &elements[0];
        let u = &elements[2];
        if t != u && !(t.is_integer() && u.is_integer() || real(t) && real(u)) {
            return Err(Diagnostic::new(
                "prefix_lis_query の値と上限には同じ型の列を使ってください",
            )
            .at(node.args[2].site));
        }
        scope.effects.uses_ordered_subsequences = true;
        let key_ty = cpp(t)?;
        let indexed = values.iter().any(|v| {
            matches!(
                v.ty.name.as_str(),
                "enumerate_view" | "zip_view" | "product_view"
            )
        });
        ordered_keys(
            scope,
            &values,
            vector(Type::named("i32")),
            true,
            |scope, names| {
                let inputs=names.iter().zip(&values).zip(&elements).map(|((n,v),ty)|{
 let data=source(n,v);
 if ty.name=="char"{format!("std::views::transform({data}, [](unsigned char byte) {{ return byte; }})")}else{data}
 }).collect::<Vec<_>>().join(", ");
                let key = if real(t) {
                    Some("[](auto value) { ::ac_detail::validate_ordered_finite(value); return static_cast<long double>(value); }".to_owned())
                } else if wide(t) || wide(u) {
                    Some("[]<class T>(T value) { bool nonnegative = true; if constexpr (std::signed_integral<T> || std::same_as<T, ::i128>) nonnegative = value >= 0; return std::pair{nonnegative, static_cast<::u128>(value)}; }".to_owned())
                } else if !t.is_integer() && !matches!(t.name.as_str(), "bool" | "char") {
                    let check = nested_check(scope, t, "value");
                    Some(format!("[]({key_ty} value) {{ {check}return value; }}"))
                } else if wide(&elements[1]) || indexed {
                    Some("[](auto value) { return static_cast<::i128>(value); }".to_owned())
                } else {
                    None
                };
                let Some(key) = key else {
                    return format!("::prefix_lis_query({inputs})");
                };
                if indexed {
                    let n = scope.fresh("prefix_lis_key");
                    let q = format!(
                        "::ac_detail::algorithm::PrefixLisQuery<std::invoke_result_t<decltype({n})&, const {key_ty}&>>"
                    );
                    let rows = names.join(", ");
                    return format!(
                        "([&]() {{ auto {n} = {key}; ::kuma_rt::check_prefix_lis_lengths<{q}>({rows}); return ::ac_detail::algorithm::prefix_lis_query_with_key({inputs}, {n}); }}())"
                    );
                }
                format!("::ac_detail::algorithm::prefix_lis_query_with_key({inputs}, {key})")
            },
        )
    }

    pub(super) fn span_or_intervals(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, closed) = match &node.kind {
            E::Call { name, .. } => (*name, None),
            E::KeywordCall {
                name: "merge_intervals",
                keywords,
                ..
            } => {
                let [("closed", flag)] = keywords.as_slice() else {
                    return Err(Diagnostic::new(
                        "merge_intervals(intervals[, closed=bool]) と書いてください",
                    ));
                };
                ("merge_intervals", Some(flag))
            }
            E::KeywordCall { .. } => return Err(super::math_call::keyword(scope, node)),
            _ => return Err(unsupported("sequence reduction")),
        };
        let merging = name == "merge_intervals";
        if merging && node.args.len() != 1 {
            return Err(Diagnostic::new(
                "merge_intervals(intervals[, closed=bool]) と書いてください",
            ));
        }
        if !merging && node.args.len() != 2 {
            return Err(Diagnostic::new(format!("{name}(a, k) と書いてください")));
        }
        let arg = &node.args[0];
        let hint = empty_array(arg).then(|| {
            vector(if merging {
                Type::new("pair", vec![Type::named("i64"); 2])
            } else {
                Type::named("i64")
            })
        });
        let seq = self.expr(scope, arg, hint.as_ref(), protected)?;
        let elem = source_type(&seq.ty)
            .then(|| seq.ty.loop_element().ok())
            .flatten();
        let mut guard = protected.clone();
        guard.extend(seq.origins.iter().cloned());
        if merging {
            let Some(item) = elem.filter(|item| {
                matches!(item.name.as_str(), "pair" | "tuple")
                    && item.args.len() == 2
                    && item.args[0] == item.args[1]
                    && item.args[0].is_numeric()
            }) else {
                return Err(Diagnostic::new(
                    "merge_intervals には同じ数値型の端点を2つずつ含む列を渡してください",
                )
                .at(arg.site));
            };
            let ty = cpp(&item.args[0])?;
            let mut args = vec![seq];
            if let Some(flag) = closed {
                let v = self.expr(scope, flag, None, &guard)?;
                if v.ty.name != "bool" {
                    return Err(Diagnostic::new(
                        "merge_intervals の closed は bool にしてください",
                    )
                    .at(flag.site));
                }
                args.push(v);
            }
            return ordered_with_borrow(
                scope,
                &args,
                vector(Type::new("pair", item.args)),
                true,
                |ns| {
                    let data = source(&ns[0], &args[0]);
                    let call = |mode: bool| {
                        format!(
                            "::ac_detail::algorithm::merge_interval_pairs<{mode}, true, {ty}>({data})"
                        )
                    };
                    if ns.len() == 1 {
                        call(false)
                    } else {
                        format!("({} ? {} : {})", ns[1], call(true), call(false))
                    }
                },
            );
        }
        if !elem.as_ref().is_some_and(Type::is_integer) {
            return Err(
                Diagnostic::new(format!("{name} には 整数 の列を渡してください")).at(arg.site),
            );
        }
        let k = self.expr(scope, &node.args[1], None, &guard)?;
        if !k.ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} の第2引数は整数にしてください"))
                    .at(node.args[1].site),
            );
        }
        let order = self.facts.order(scope, arg, &seq);
        if order.is_none() {
            scope.effects.uses_range = true;
        }
        let result = if name == "try_min_k_span" {
            Type::new("optional", vec![Type::named("i64")])
        } else {
            Type::new("pair", vec![Type::named("bool"), Type::named("i64")])
        };
        let args = [seq, snapshot(k)?];
        ordered_keys(scope, &args, result, true, |scope, ns| {
            let (src, k) = (&ns[0], &ns[1]);
            let range = args[0].ty.name == "range";
            let size = if range {
                format!("::kuma_rt::sequence_length({src})")
            } else {
                format!("{src}.size()")
            };
            let setup = format!(
                "([&]() -> std::optional<long long> {{ if ({k} <= 0 || static_cast<::u128>({k}) > static_cast<::u128>({size})) return std::nullopt; "
            );
            let call = if range {
                format!(
                    "{setup}::i128 stride = {src}.step; if (stride < 0) stride = -stride; return ::ac_detail::checked_ll(stride * (static_cast<::i128>({k}) - 1), \"min_k_span\"); }}())"
                )
            } else {
                let (span, data) = if let Some(order) = order {
                    let span = self.helper(scope, node.site, "sorted_span", "sorted_span", |n| {
                        SPAN.replace("HELPER", n)
                    });
                    (
                        span,
                        if order == "greater" {
                            format!("std::views::reverse({src})")
                        } else {
                            src.clone()
                        },
                    )
                } else {
                    (
                        "::ac_detail::algorithm::min_k_span".into(),
                        source(src, &args[0]),
                    )
                };
                format!(
                    "{setup}if ({size} > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error(\"min_k_span: input too large\"); return {span}({data}, static_cast<int>({k})); }}())"
                )
            };
            if name == "try_min_k_span" {
                call
            } else {
                format!(
                    "([&]() {{ const auto width = {call}; return std::pair{{width.has_value(), width.value_or(0LL)}}; }}())"
                )
            }
        })
    }
}
