//! Checked 3D prefix queries for resolved C++ operands.
use crate::optimization::PrefixPlan;
use std::fmt::Write;

// Preserve the checked corner order and exact PrefixTotal accumulator.
pub(crate) const BOX_SUM: &str = r#"template<class T>
T HELPER(const std::vector<std::vector<std::vector<T>>>& p, long long z1, long long y1, long long x1,
         long long z2, long long y2, long long x2) {
    if (z1 < 0 || y1 < 0 || x1 < 0 || z1 > z2 || y1 > y2 || x1 > x2
            || static_cast<unsigned long long>(z2) >= p.size()
            || static_cast<unsigned long long>(y2) >= p.front().size()
            || static_cast<unsigned long long>(x2) >= p.front().front().size())
        throw std::out_of_range("range_sum: invalid cuboid bounds");
    if (z1 == z2 || y1 == y2 || x1 == x2) return T{};
    auto sum = ::kuma_rt::PrefixTotal<T>(p[z2][y2][x2]);
    sum -= p[z1][y2][x2];
    sum -= p[z2][y1][x2];
    sum -= p[z2][y2][x1];
    sum += p[z1][y1][x2];
    sum += p[z1][y2][x1];
    sum += p[z2][y1][x1];
    sum -= p[z1][y1][x1];
    return ::kuma_rt::prefix_result<T>(sum, "range_sum: result does not fit the element type");
}"#;

/// The caller protects the receiver while checking bounds in z0,y0,x0,z1,y1,x1
/// order. Only a live fact for this integer prefix volume permits BoxSum.
/// For the "box_sum" suffix, the caller registers or reuses the shared helper.
pub fn range_sum(
    source: &str,
    element: &str,
    bounds: [(&str, &str); 6],
    plan: PrefixPlan,
    fresh: &mut impl FnMut(&str) -> String,
) -> Option<String> {
    let integer = crate::bounds::integer_cpp(element).is_some();
    if plan == PrefixPlan::SkipRectangleShape
        || (!integer
            && !matches!(
                element,
                "f64" | "ld" | "modint" | "mint998244353" | "mint1000000007" | "dynamic_modint"
            ))
    {
        return None;
    }
    let crate::bounds::Ordered {
        mut code,
        seq,
        checks,
        names,
    } = crate::bounds::ordered(source, bounds, "prefix3d", "const auto&", fresh)?;
    let routine = if integer && plan == PrefixPlan::BoxSum {
        fresh("box_sum")
    } else {
        "::kuma_rt::checked_range_sum3d".to_owned()
    };
    let call = format!("{routine}({seq}, {})", names.join(", "));
    if checks.is_empty() {
        write!(code, "return {call}; ").unwrap();
    } else {
        write!(code, "return ([&]() {{ {checks}return {call}; }}()); ").unwrap();
    }
    code.push_str("}()); }())");
    Some(code)
}
