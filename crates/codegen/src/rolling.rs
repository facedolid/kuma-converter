//! Rolling reductions over consecutive rows of one immutable WindowsView.
//! The caller proves direct traversal, nonzero width, purity and invariant
//! captures before choosing this path. Construct fresh caches per lowering.
use crate::bounds::integer_cpp;
use std::collections::BTreeMap;

// These C++ bodies mirror kuma-v2/tools/kuma/fusion.py. Keep their bytes
// stable for the framed size guard and for provider dependency selection.
const WINDOW_TOTAL: &str = r#"template<class T> T HELPER(const auto& rows, auto step) {
    T total{};
    for (const auto& row : rows) {
        const T next = step(row);
        if (__builtin_add_overflow(total, next, &total))
            throw std::overflow_error("sum_all: result does not fit the element type");
    }
    return total;
}"#;

const ROLLING_COUNT: &str = r#"auto HELPER(auto key) {
    return [key, ready=false, previous=false, matches=std::size_t{}](const auto& row) mutable -> long long {
        if (!ready) {
            for (auto x : row) matches += x == key;
            ready = true;
        } else {
            matches -= previous;
            matches += row[row.size()-1] == key;
        }
        previous = row[0] == key;
        if (matches > std::numeric_limits<long long>::max()) throw std::runtime_error("count overflows i64");
        return static_cast<long long>(matches);
    };
}"#;

const ROLLING_SUM: &str = r#"template<class T> auto HELPER(auto checked) {
    return [checked, ready=false, unsafe=false, previous=T{}, pos=T{}, neg=T{}](const auto& row) mutable -> T {
        if (unsafe) return checked(row);
        auto add = [&](T x) {
            T& part = x < 0 ? neg : pos;
            return __builtin_add_overflow(part, x, &part);
        };
        if (!ready) {
            for (auto x : row) if (add(x)) { unsafe = true; break; }
            ready = true;
        } else {
            (previous < 0 ? neg : pos) -= previous;
            unsafe = add(row[row.size()-1]);
        }
        if (unsafe) return checked(row);
        previous = row[0];
        return pos + neg;
    };
}"#;

/// Operands of the already checked, ordered reduction. Rows materializes
/// every row before a later consumer, unlike the nested sum.
#[derive(Debug, Clone, Copy)]
pub enum Reduction<'a> {
    SumAll,
    Rows,
    CountAll(&'a str),
}

/// The sum callbacks take the ordinary checked row lambda. It may only
/// depend on the row, so a factory can reuse it across multiple traversals.
#[derive(Debug, Clone, Copy)]
pub enum Callback<'a> {
    SumAll(&'a str),
    /// A row converted with to_vec() before sum().
    Sum(&'a str),
    /// A same-type invariant binding or an already safely coerced literal.
    /// Even a zero-row traversal must be safe to evaluate this expression.
    Count {
        needle: &'a str,
        key_type: &'a str,
    },
}

#[derive(Debug, Default)]
pub struct Rolling {
    /// Drain in emission order alongside other function definitions.
    pub definitions: Vec<String>,
    helpers: BTreeMap<&'static str, String>,
    factories: BTreeMap<(&'static str, &'static str, &'static str), String>,
}

impl Rolling {
    pub fn used(&self) -> bool {
        !self.helpers.is_empty()
    }

    fn helper(
        &mut self,
        suffix: &'static str,
        body: &str,
        fresh: &mut impl FnMut(&str) -> String,
    ) -> String {
        self.helpers
            .entry(suffix)
            .or_insert_with(|| {
                let name = fresh(suffix);
                self.definitions.push(body.replace("HELPER", &name));
                name
            })
            .clone()
    }

    /// Supply previously evaluated source and key temporaries. The element
    /// is a canonical Kuma integer name, or char for a string's windows.
    pub fn window_reduction(
        &mut self,
        source: &str,
        element: &str,
        reduction: Reduction<'_>,
        fresh: &mut impl FnMut(&str) -> String,
    ) -> Option<String> {
        if source.is_empty() {
            return None;
        }
        if let Reduction::CountAll(key) = reduction {
            if key.is_empty() || (element != "char" && integer_cpp(element).is_none()) {
                return None;
            }
            let count = self.helper("rolling_count", ROLLING_COUNT, fresh);
            let total = self.helper("window_total", WINDOW_TOTAL, fresh);
            // Avoid multiplying dimensions, which can overflow even when
            // the individual dimensions fit. Preserve count_all's own error.
            return Some(format!("({source}.size() && {source}.size() > std::numeric_limits<long long>::max() / {source}[0].size() ? ::count_all({source}, {key}) : {total}<long long>({source}, {count}({key})))"));
        }
        let cpp = integer_cpp(element)?;
        let sum = self.helper("rolling_sum", ROLLING_SUM, fresh);
        if matches!(reduction, Reduction::Rows) {
            let checked = "[](const auto& row) { return ::kuma_gen_axis_sum<0>(row); }";
            return Some(format!("{source}.map({sum}<{cpp}>({checked}))"));
        }
        let total = self.helper("window_total", WINDOW_TOTAL, fresh);
        let checked = format!("[](const auto& row) {{ return ::ac_detail::nested_sum::kuma_reduce<false, {cpp}>(row, std::identity{{}}, \"sum_all\"); }}");
        Some(format!("{total}<{cpp}>({source}, {sum}<{cpp}>({checked}))"))
    }

    /// Emit an invocation producing fresh state. Invoke once per traversal
    /// and consume every row exactly once in its original order.
    pub fn rolling_callback(
        &mut self,
        element: &str,
        result: &str,
        callback: Callback<'_>,
        fresh: &mut impl FnMut(&str) -> String,
    ) -> Option<String> {
        let cpp = integer_cpp(result)?;
        let (site, checked, expected) = match callback {
            Callback::Count { needle, key_type } => {
                if needle.is_empty()
                    || key_type != element
                    || result != "i64"
                    || (element != "char" && integer_cpp(element).is_none())
                {
                    return None;
                }
                let count = self.helper("rolling_count", ROLLING_COUNT, fresh);
                return Some(format!("{count}({needle})"));
            }
            Callback::SumAll(checked) => ("sum_all", checked, element),
            Callback::Sum(checked) => {
                let promoted = if matches!(element, "i32" | "u32") {
                    "i64"
                } else {
                    element
                };
                ("sum", checked, promoted)
            }
        };
        if result != expected || checked.is_empty() {
            return None;
        }
        // Only integer vectors can reach either sum. Their element type
        // uniquely identifies the complete window_row type.
        let signature = (site, integer_cpp(element)?, cpp);
        let sum = self.helper("rolling_sum", ROLLING_SUM, fresh);
        let factory = self.factories.entry(signature).or_insert_with(|| {
            let name = fresh("window_sum");
            self.definitions.push(format!(
                "auto {name}() {{ return {sum}<{cpp}>({checked}); }}"
            ));
            name
        });
        Some(format!("{factory}()"))
    }
}
