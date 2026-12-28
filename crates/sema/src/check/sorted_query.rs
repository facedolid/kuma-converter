//! Rank queries on a naturally ordered SortedList. The receiver and the
//! coerced needle have already been evaluated, in order, into temporaries.
use super::facts::Facts;
use crate::Type;

impl Facts {
    /// Call only for whole-list value queries without a comparator, projection
    /// or predicate. A custom key occupies a second type slot even when it
    /// returns the element type. Its equivalence need not agree with equality.
    pub(super) fn sorted_query(
        &mut self,
        name: &str,
        receiver: &Type,
        key: &Type,
        source: &str,
        needle: &str,
    ) -> Option<String> {
        if !self.refined()
            || receiver.name != "SortedList"
            || receiver.args.as_slice() != std::slice::from_ref(key)
            || !key.is_integer()
        {
            return None;
        }
        let lo = format!("{source}.bisect_left({needle})");
        let hi = format!("{source}.bisect_right({needle})");
        let check = "::ac_detail::checked_range_index";
        let call = match name {
            "count" => format!("({hi} - {lo})"),
            "binary_search" => format!("({lo} != {hi})"),
            "lower_bound_idx" => format!("{check}({lo})"),
            "upper_bound_idx" => format!("{check}({hi})"),
            "equal_range_idx" => format!("std::pair{{{check}({lo}), {check}({hi})}}"),
            "find" | "find_idx" | "rfind" | "rfind_idx" | "find_last_idx" => {
                // A valid hit can fit i32 even if the end of its equal range
                // does not. Check only the selected index or the miss sentinel.
                let index = if matches!(name, "find" | "find_idx") {
                    "first"
                } else {
                    "last - 1"
                };
                format!(
                    "([&]() {{ const auto first = {lo}, last = {hi}; return {check}(first == last ? static_cast<long long>({source}.size()) : {index}); }}())"
                )
            }
            _ => return None,
        };
        self.used_refinements = true;
        Some(call)
    }
}
