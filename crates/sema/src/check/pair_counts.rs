//! Pair and contiguous-subarray counts, including the sorted-vector helpers
//! emitted by the v2 sequence optimizer.
use super::{
    Checker, Result,
    dictionary::{ordered_keys, source_type},
    dispatch_graph::guarded,
    graph::{cpp, vector},
    math_call::{keyword, ordinary},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "count_equal_pairs" | "count_pairs_with_sum" | "count_subarrays_with_sum"
    )
}

impl Checker<'_> {
    pub(super) fn pair_counts(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = match node.kind {
            E::Call {
                name,
                method: false,
                ..
            } => name,
            E::KeywordCall { .. } | E::TypedOptions { .. } => return Err(keyword(scope, node)),
            _ => return Err(unsupported("pair count")),
        };
        let equal = name == "count_equal_pairs";
        let subarrays = name == "count_subarrays_with_sum";
        let arity = if equal { 1 } else { 2 };
        if node.args.len() != arity {
            let params = if equal { "a" } else { "a, target" };
            return Err(Diagnostic::new(format!(
                "{name}({params}) と書いてください"
            )));
        }
        let arg = &node.args[0];
        let hint = empty_array(arg).then(|| vector(Type::named("i64")));
        let sequence = self.expr(scope, arg, hint.as_ref(), protected)?;
        let element = if source_type(&sequence.ty) {
            sequence.ty.loop_element()?
        } else {
            Type::named("void")
        };
        let extra = matches!(element.name.as_str(), "bool" | "char");
        if !(element.is_integer() || equal && extra) {
            let types = if equal {
                "整数・bool・char"
            } else {
                "整数"
            };
            return Err(
                Diagnostic::new(format!("{name} には {types} の列を渡してください")).at(arg.site),
            );
        }
        let mut operands = vec![sequence];
        if !equal {
            let target = &node.args[1];
            let value = self.expr(scope, target, None, &guarded(protected, &operands[0]))?;
            if !value.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の第2引数は整数にしてください"))
                        .at(target.site),
                );
            }
            operands.push(snapshot(value)?);
        }

        // The two-pointer helper compares exact signed i128 sums. Wider and
        // mixed-sign pairs use the wide routine regardless of known order.
        let wide = operands
            .get(1)
            .is_some_and(|v| !ordinary(&element) || !ordinary(&v.ty));
        let order = if !subarrays && !wide {
            self.facts.order(scope, arg, &operands[0])
        } else {
            None
        };
        if order.is_none() {
            scope.effects.uses_range = true;
        }
        let routine = if wide {
            scope.effects.add("WIDE_SUM_COUNTS");
            format!("::kuma_rt::count_wide_sums<{subarrays}>")
        } else if equal && !ordinary(&element) && !extra {
            let key = cpp(&element)?;
            format!(
                "::ac_detail::algorithm::count_equal_pairs_with_key<{key}, ::kuma_rt::Integer128Hash<{key}>>"
            )
        } else if subarrays {
            "::ac_detail::algorithm::count_subarrays_with_sum_wide".to_owned()
        } else {
            format!("::ac_detail::algorithm::{name}")
        };
        let kind = operands[0].ty.name.as_str();
        ordered_keys(scope, &operands, Type::named("i64"), true, |scope, ns| {
            let source = &ns[0];
            let size = if kind == "range" {
                format!("::kuma_rt::sequence_length({source})")
            } else {
                format!("{source}.size()")
            };
            let mut args = ns.to_vec();
            let operation = if let Some(order) = order {
                if order == "greater" {
                    args[0] = format!("std::views::reverse({source})");
                }
                let (key, code) = if equal {
                    ("sorted_equal_pairs", SORTED_EQUAL_PAIRS)
                } else {
                    ("sorted_target_pairs", SORTED_TARGET_PAIRS)
                };
                self.helper(scope, node.site, key, key, |n| code.replace("HELPER", n))
            } else {
                if kind == "SortedList" {
                    args[0] = format!("{source}.snapshot()");
                }
                routine
            };
            format!(
                "([&]() {{ if ({size} > static_cast<std::size_t>(std::numeric_limits<int>::max())) throw std::length_error(\"{name}: input too large\"); return {operation}({}); }}())",
                args.join(", ")
            )
        })
    }
}

const SORTED_EQUAL_PAIRS: &str = r#"long long HELPER(const auto& values) {
    long long total = 0, prior = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        prior = values[i] == values[i-1] ? prior + 1 : 0;
        total += prior;
    }
    return total;
}"#;

const SORTED_TARGET_PAIRS: &str = r#"long long HELPER(const auto& values, long long target) {
    long long total = 0;
    std::size_t left = 0, right = values.size();
    while (right - left > 1) {
        const auto low = values[left], high = values[right-1];
        const auto sum = static_cast<__int128>(low) + high;
        if (sum < target) ++left;
        else if (sum > target) --right;
        else if (low == high) {
            const long long n = right - left;
            return total + n * (n - 1) / 2;
        } else {
            const auto first = left, last = right;
            while (left < right && values[left] == low) ++left;
            while (left < right && values[right-1] == high) --right;
            total += static_cast<long long>(left - first) * static_cast<long long>(last - right);
        }
    }
    return total;
}"#;
