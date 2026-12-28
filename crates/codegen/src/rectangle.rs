//! Checked two-dimensional range_sum expressions for resolved C++ operands.
use crate::optimization::PrefixPlan;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Table<'a> {
    Integer,
    Float,
    /// The canonical C++ element type supplies the zero constructor.
    Modint(&'a str),
    DynamicModint(&'a str),
    /// The separate prefix2d object owns its .sum implementation.
    Owned,
}

/// The caller protects the receiver's origins while checking the four
/// (Kuma type, C++ expression) bounds in y0,x0,y1,x1 order. Shape elision
/// requires a current prefix_sum2d fact for this exact integer table.
pub fn range_sum(
    source: &str,
    table: Table<'_>,
    bounds: [(&str, &str); 4],
    plan: PrefixPlan,
    fresh: &mut impl FnMut(&str) -> String,
) -> Option<String> {
    if plan == PrefixPlan::BoxSum {
        return None;
    }
    let crate::bounds::Ordered {
        mut code,
        seq,
        checks,
        names,
    } = crate::bounds::ordered(source, bounds, "prefix2d", "auto&&", fresh)?;
    let [y0, x0, y1, x1] = names;
    let args = format!("{y0}, {x0}, {y1}, {x1}");
    if table == Table::Owned && checks.is_empty() {
        return Some(format!("{code}return {seq}.sum({args}); }}()); }}())"));
    }
    write!(code, "return ([&]() {{ {checks}").unwrap();
    if table == Table::Owned {
        write!(code, "return {seq}.sum({args}); ").unwrap();
    } else {
        write!(
            code,
            "if ({seq}.empty() || {seq}.front().empty()) \
            throw std::invalid_argument(\"range_sum: empty prefix table\"); \
            const auto width = {seq}.front().size(); "
        )
        .unwrap();
        if table != Table::Integer || plan != PrefixPlan::SkipRectangleShape {
            let zero = match table {
                Table::Modint(cpp) | Table::DynamicModint(cpp) => format!("{cpp}{{}}"),
                _ => "0".to_owned(),
            };
            write!(
                code,
                "for (const auto& row : {seq}) if (row.size() != width) \
                throw std::invalid_argument(\"range_sum: rows must have equal length\"); \
                for (const auto& value : {seq}.front()) if (value != {zero}) \
                throw std::invalid_argument(\"range_sum: prefix border must be zero\"); \
                for (const auto& row : {seq}) if (row.front() != {zero}) \
                throw std::invalid_argument(\"range_sum: prefix border must be zero\"); "
            )
            .unwrap();
        }
        write!(
            code,
            "if ({y0} < 0 || {x0} < 0 || {y0} > {y1} || {x0} > {x1} || \
            static_cast<unsigned long long>({y1}) >= {seq}.size() || \
            static_cast<unsigned long long>({x1}) >= width) \
            throw std::out_of_range(\"range_sum: invalid rectangle bounds\"); "
        )
        .unwrap();
        if matches!(table, Table::DynamicModint(_)) {
            write!(
                code,
                "if ({y0} == {y1} || {x0} == {x1}) {{ \
                (void){seq}[{y0}][{x0}].val(); (void){seq}[{y1}][{x1}].val(); }} "
            )
            .unwrap();
        }
        write!(code, "return ::kuma_rt::prefix_rectangle({seq}, {args}); ").unwrap();
    }
    code.push_str("}()); }()); }())");
    Some(code)
}
