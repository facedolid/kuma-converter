//! Checked v2 lowering decisions. Construct fresh state for each size attempt.
use crate::frame::Profile;

/// The first four fields match the arguments to Python's transpile. The
/// effective gates below also account for the projected C++ environment.
#[derive(Debug, PartialEq, Eq)]
pub struct Optimization {
    pub optimize: bool,
    pub sequence_facts: bool,
    pub base_sequences: bool,
    pub refine_sequences: bool,
    pub used_sequence_refinements: bool,
    has_cpp: bool,
}

/// Set has_cpp if the projection contains spans, includes (even standard
/// headers), globals, regions, fragments, bindings or using-functions.
pub fn for_profile(profile: Profile, has_cpp: bool) -> Optimization {
    Optimization {
        optimize: profile != Profile::Unoptimized,
        sequence_facts: profile != Profile::Original,
        base_sequences: profile == Profile::BaseSequences,
        refine_sequences: profile != Profile::PreviousSequences,
        used_sequence_refinements: false,
        has_cpp,
    }
}

/// Semantic facts for a resolved builtin call. Type names are canonical Kuma
/// names after coercion. A keyed SortedList always has a second type argument.
#[derive(Clone, Copy, Debug, Default)]
pub struct CheckedListQuery<'a> {
    pub receiver_type: &'a str,
    pub type_args: &'a [&'a str],
    pub key_type: &'a str,
    /// Whole range, value operand, no predicate, projection or comparator.
    pub whole_value_query: bool,
    /// The receiver remains live and protected against mutation while the
    /// key is evaluated. The caller has already checked origins and borrows.
    pub borrow_checked: bool,
}

fn integer(name: &str) -> bool {
    crate::bounds::integer_cpp(name).is_some()
}

fn temporary(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixPlan {
    CheckAll,
    /// Omit only the row-length and zero-border scans. Keep empty-table,
    /// endpoint, bounds and arithmetic checks in the rectangle expression.
    SkipRectangleShape,
    /// Choose box_sum after the usual endpoint conversions and checks.
    BoxSum,
}

impl Optimization {
    pub(crate) fn mark_mixed(&mut self) {
        self.has_cpp = true;
    }

    pub fn tracks_sequences(&self) -> bool {
        self.optimize && self.sequence_facts && !self.has_cpp
    }

    pub fn extended_sequences(&self) -> bool {
        self.tracks_sequences() && !self.base_sequences
    }

    pub fn allow_sequence_refinements(&self) -> bool {
        self.extended_sequences() && self.refine_sequences
    }

    fn ranked_list(&self, checked: &CheckedListQuery<'_>) -> bool {
        self.allow_sequence_refinements()
            && checked.receiver_type == "SortedList"
            && checked.type_args == [checked.key_type]
            && integer(checked.key_type)
    }

    /// Emit only the inner expression. Supply the names of temporaries
    /// materialized once, receiver before key, in the enclosing scope.
    /// None leaves the generic checked lowering in charge.
    pub fn list_query(
        &mut self,
        name: &str,
        source: &str,
        key: &str,
        checked: &CheckedListQuery<'_>,
    ) -> Option<String> {
        if !checked.whole_value_query
            || !checked.borrow_checked
            || !self.ranked_list(checked)
            || !temporary(source)
            || !temporary(key)
        {
            return None;
        }
        let lo = format!("{source}.bisect_left({key})");
        let hi = format!("{source}.bisect_right({key})");
        let check = "::ac_detail::checked_range_index";
        let expression = match name {
            "count" => format!("({hi} - {lo})"),
            "binary_search" => format!("({lo} != {hi})"),
            "lower_bound_idx" => format!("{check}({lo})"),
            "upper_bound_idx" => format!("{check}({hi})"),
            "equal_range_idx" => format!("std::pair{{{check}({lo}), {check}({hi})}}"),
            "find" | "find_idx" | "rfind" | "rfind_idx" | "find_last_idx" => {
                // The one-past rank may exceed INT_MAX even on a valid hit.
                let index = if matches!(name, "find" | "find_idx") {
                    "first"
                } else {
                    "last - 1"
                };
                format!("([&]() {{ const auto first = {lo}, last = {hi}; return {check}(first == last ? static_cast<long long>({source}.size()) : {index}); }}())")
            }
            _ => return None,
        };
        self.used_sequence_refinements = true;
        Some(expression)
    }

    /// Relative indices inside a checked interval. The owner, integer type
    /// and order must still be valid at this site. No explicit comparator,
    /// projection or heap query may use this specialization.
    pub fn ordered_query(
        &self,
        name: &str,
        source: &str,
        order: &str,
        element: &str,
    ) -> Option<String> {
        if !self.extended_sequences()
            || !integer(element)
            || !temporary(source)
            || !matches!(order, "less" | "greater")
        {
            return None;
        }
        let ascending = order == "less";
        if name == "is_sorted" {
            return Some(if ascending {
                "true".into()
            } else {
                format!("({source}.empty() || {source}.front() == {source}.back())")
            });
        }
        let first_end = format!("std::ranges::upper_bound({source}, {source}.front(), std::greater<>{{}}) - {source}.begin()");
        let first_tail = format!("std::ranges::lower_bound({source}, {source}.back(), std::{order}<>{{}}) - {source}.begin()");
        let position = |offset: &str| {
            if offset == "0" {
                "0".into()
            } else {
                format!("({source}.empty() ? 0 : ::ac_detail::checked_range_index({offset}))")
            }
        };
        let minimum = position(if ascending { "0" } else { &first_tail });
        Some(match name {
            "is_sorted_until_idx" => {
                if ascending {
                    position(&format!("{source}.size()"))
                } else {
                    position(&first_end)
                }
            }
            "min_element_idx" => minimum,
            "max_element_idx" => position(if ascending { &first_tail } else { "0" }),
            "minmax_element_idx" => {
                // Unlike max_element, the pair operation returns the last maximum.
                let last = if ascending {
                    format!("{source}.size() - 1")
                } else {
                    format!("{first_end} - 1")
                };
                format!("std::pair{{{minimum}, {}}}", position(&last))
            }
            _ => return None,
        })
    }

    /// The caller proves a pure, monotone predicate on an unchanged integer
    /// vector. Prefix is true for a true prefix, false for a true suffix.
    /// Preserve the checked Kuma predicate, including signed/unsigned coercion.
    pub fn threshold_reduce(
        &mut self,
        name: &str,
        source: &str,
        predicate: &str,
        prefix: bool,
        wide: bool,
    ) -> Option<String> {
        if !self.extended_sequences()
            || !temporary(source)
            || (wide && !self.allow_sequence_refinements())
        {
            return None;
        }
        let code = match name {
            "count" | "count_if" => {
                let test = if prefix {
                    predicate.to_owned()
                } else {
                    format!("std::not_fn({predicate})")
                };
                let cut = format!("std::ranges::partition_point({source}, {test})");
                let span = if prefix {
                    format!("{cut} - {source}.begin()")
                } else {
                    format!("{source}.end() - {cut}")
                };
                format!("static_cast<long long>({span})")
            }
            "any" | "all" | "any_of" | "all_of" | "none_of" => {
                let every = matches!(name, "all" | "all_of");
                let edge = if prefix != every { "front" } else { "back" };
                let test = format!("({predicate})({source}.{edge}())");
                if every {
                    format!("({source}.empty() || {test})")
                } else {
                    let negate = if name == "none_of" { "!" } else { "" };
                    format!("{negate}(!{source}.empty() && {test})")
                }
            }
            _ => return None,
        };
        self.used_sequence_refinements |= wide;
        Some(code)
    }

    /// Supply a fact only after resolving the same independent, unchanged
    /// binding, code and type at the query site. The builder name alone in
    /// the source text is insufficient. Pass None across an effect barrier.
    pub fn prefix_plan(
        &self,
        proven_fact: Option<&str>,
        element: &str,
        dimensions: usize,
    ) -> PrefixPlan {
        if !self.tracks_sequences() || !integer(element) {
            return PrefixPlan::CheckAll;
        }
        match (proven_fact, dimensions) {
            (Some("prefix_sum2d"), 2) => PrefixPlan::SkipRectangleShape,
            (Some("prefix_sum3d"), 3) if self.extended_sequences() => PrefixPlan::BoxSum,
            _ => PrefixPlan::CheckAll,
        }
    }
}
