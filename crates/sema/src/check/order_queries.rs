//! Checked order statistics use offsets relative to the selected interval.
//! minmax_element_idx uses the last maximum, unlike max_element_idx.
use super::{
    Checker, Result,
    dictionary::ordered_keys,
    distinct::floating,
    projections::{check_key_work, projection_guard},
};
use crate::{
    Diagnostic, Type,
    scope::Scope,
    value::{Value, unsupported},
};

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "min_element_idx"
            | "max_element_idx"
            | "minmax_element_idx"
            | "is_sorted"
            | "is_sorted_until_idx"
            | "is_heap"
            | "is_heap_until_idx"
    )
}

fn from_order(name: &str, seq: &str, order: &str) -> String {
    let asc = order == "less";
    let first_end = format!(
        "std::ranges::upper_bound({seq}, {seq}.front(), std::greater<>{{}}) - {seq}.begin()"
    );
    let first_tail = format!(
        "std::ranges::lower_bound({seq}, {seq}.back(), std::{order}<>{{}}) - {seq}.begin()"
    );
    let pos =
        |offset: &str| format!("({seq}.empty() ? 0 : ::ac_detail::checked_range_index({offset}))");
    match name {
        "is_sorted" if asc => "true".into(),
        "is_sorted" => format!("({seq}.empty() || {seq}.front() == {seq}.back())"),
        "is_sorted_until_idx" if asc => pos(&format!("{seq}.size()")),
        "is_sorted_until_idx" => pos(&first_end),
        "max_element_idx" if asc => pos(&first_tail),
        "max_element_idx" => "0".into(),
        _ => {
            let min = if asc {
                "0".to_owned()
            } else {
                pos(&first_tail)
            };
            if name == "min_element_idx" {
                return min;
            }
            let max = if asc {
                pos(&format!("{seq}.size() - 1"))
            } else {
                pos(&format!("{first_end} - 1"))
            };
            format!("std::pair{{{min}, {max}}}")
        }
    }
}

pub(super) struct Query<'a> {
    pub name: &'a str,
    pub order: Option<&'static str>,
    pub start: Option<usize>,
    pub end: Option<usize>,
    pub compare: String,
    pub projection: Option<String>,
    pub default: bool,
}

impl Query<'_> {
    pub fn emit(self, scope: &mut Scope, operands: &[Value], element: &Type) -> Result<Value> {
        let name = self.name;
        let kind = operands[0].ty.name.as_str();
        let heap = matches!(name, "is_heap" | "is_heap_until_idx");
        let boolean = matches!(name, "is_sorted" | "is_heap");
        let pair = name == "minmax_element_idx";
        let result = if boolean {
            Type::named("bool")
        } else if pair {
            Type::new("pair", vec![Type::named("i32"); 2])
        } else {
            Type::named("i32")
        };
        let bounded = self.start.is_some() || self.end.is_some();
        let adapt = (!heap && matches!(kind, "enumerate_view" | "zip_view" | "product_view"))
            || (!bounded && kind == "range")
            || (bounded || boolean)
                && matches!(
                    kind,
                    "dict" | "multimap" | "unordered_map" | "unordered_multimap"
                );
        let cpp = adapt
            .then(|| {
                element
                    .cpp()
                    .ok_or_else(|| unsupported(&element.to_string()))
            })
            .transpose()?;
        let mut callbacks = self.compare;
        if let Some(project) = self.projection {
            callbacks.push_str(", ");
            callbacks.push_str(&project);
        }
        ordered_keys(scope, operands, result, true, |scope, ns| {
            let source = &ns[0];
            let start = self.start.map_or("0", |i| ns[i].as_str());
            let end = self.end.map(|i| ns[i].as_str());
            let initial = format!("static_cast<::i128>({start})");
            let range_test =
                |seq: &str| format!("({seq}.step > 0 || ::kuma_rt::sequence_length({seq}) <= 1)");
            if !bounded {
                if self.default && name == "is_sorted" && kind == "range" {
                    return range_test(source);
                }
                if let Some(order) = self.order {
                    return from_order(name, source, order);
                }
                let actual = if let Some(cpp) = cpp {
                    format!("::kuma_rt::forward_values<{cpp}>({source})")
                } else if kind == "SortedList" {
                    format!("{source}.snapshot()")
                } else {
                    format!("std::as_const({source})")
                };
                return format!("::{name}({actual}, {callbacks})");
            }
            if heap {
                let interval = scope.fresh("heap_interval");
                let end = end.map_or_else(|| format!("{source}.size()"), str::to_owned);
                let actual = if kind == "SortedList" {
                    format!("{source}.values_view()")
                } else {
                    format!("std::as_const({source})")
                };
                let prepare = format!(
                    "([&]() {{ const auto& input = {actual}; const auto {interval} = ::kuma_rt::checked_heap_interval(input, {start}, {end}); "
                );
                return if boolean {
                    format!("{prepare}return ::is_heap({interval}, {callbacks}); }}())")
                } else {
                    format!(
                        "{prepare}const auto first_invalid = std::ranges::is_heap_until({interval}, {callbacks}); return ::ac_detail::checked_range_index(first_invalid - std::begin(input)); }}())"
                    )
                };
            }
            let interval = scope.fresh("search_interval");
            let actual = if let Some(cpp) = cpp {
                format!("::kuma_rt::forward_values<{cpp}>({source})")
            } else if kind == "SortedList" {
                format!("{source}.values_view()")
            } else {
                source.clone()
            };
            let end = end.unwrap_or("std::nullopt");
            let prepare = format!(
                "([&]() {{ const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {end}); "
            );
            let offset =
                |index: &str| format!("::ac_detail::checked_range_index({initial} + {index})");
            if self.default
                && kind == "range"
                && matches!(name, "is_sorted" | "is_sorted_until_idx")
            {
                let mut test = range_test(&interval);
                if !boolean {
                    test = offset(&format!(
                        "({test} ? ::kuma_rt::sequence_length({interval}) : 1)"
                    ));
                }
                return format!("{prepare}return {test}; }}())");
            }
            let call = if let Some(order) = self.order {
                from_order(name, &interval, order)
            } else {
                format!("::{name}(::kuma_rt::sequence_algorithm_range({interval}), {callbacks})")
            };
            if boolean {
                return format!("{prepare}return {call}; }}())");
            }
            let relative = scope.fresh("relative_index");
            let absolute = if pair {
                format!(
                    "std::pair{{{}, {}}}",
                    offset(&format!("{relative}.first")),
                    offset(&format!("{relative}.second"))
                )
            } else {
                offset(&relative)
            };
            format!("{prepare}const auto {relative} = {call}; return {absolute}; }}())")
        })
    }
}

impl Checker<'_> {
    pub(super) fn default_order(&self, scope: &mut Scope, element: &Type) -> Result<String> {
        check_key_work(&self.records, element)?;
        if !self.can_order(element) {
            return Err(Diagnostic::new(
                "要素型に順序がない場合は2引数の比較関数を指定してください",
            ));
        }
        if !floating(&self.records, element) {
            return Ok("std::less<>{}".into());
        }
        let a = projection_guard(&self.records, scope, element, "a")?;
        let b = projection_guard(&self.records, scope, element, "b")?;
        Ok(format!(
            "[](const auto& a, const auto& b) {{ {a}{b}return a < b; }}"
        ))
    }
}
