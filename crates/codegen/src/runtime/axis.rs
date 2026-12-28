//! Axis reductions reuse the first nested_sum block of the pinned ac.hpp.
//! The second block contains unrelated overloads and must not be merged.
use super::{declarations, Headers, Names};

const PREAMBLE: &str = "namespace axis {
using std::declval, std::vector, std::size_t, std::numeric_limits, std::overflow_error, std::invalid_argument;
template<class T> inline constexpr bool is_range_v =
    !std::same_as<std::remove_cvref_t<T>, std::string> && requires(const T& x) { std::begin(x); std::end(x); };
";

pub(super) fn providers(
    headers: &Headers,
    features: &Names,
    selected: &mut Names,
) -> Result<String, String> {
    let header = headers.get("ac.hpp").ok_or("未確認のヘッダです ac.hpp")?;
    let start = header
        .find("namespace ac_detail::nested_sum {")
        .ok_or("軸別集計の定義がありません")?;
    let (block, _) = header[start..]
        .split_once("}  // namespace ac_detail::nested_sum")
        .ok_or("軸別集計の定義が閉じていません")?;
    let mut names: Names = "bare_t element_t reduced_shape reduced_shape_t axis_result axis_result_t same_shape rectangular"
        .split_ascii_whitespace().map(str::to_owned).collect();
    if features.contains("AXIS_EXTREME") {
        names.extend(["copy_like", "extreme_assign", "axis_extreme_impl"].map(str::to_owned));
    }
    if features.contains("AXIS_SUM") {
        names.extend(["zero_like", "add_assign", "axis_sum_impl"].map(str::to_owned));
    }
    let mut out = String::from(PREAMBLE);
    for unit in declarations(block, false)? {
        if !names.is_disjoint(&unit.names) {
            out.push_str(&unit.text);
        }
    }
    selected.extend(names);
    out.push_str("}\n");
    Ok(out
        .replace("ac_detail::io::remove_cvref_t", "std::remove_cvref_t")
        .replace("ac_detail::io::is_range_v", "is_range_v"))
}
