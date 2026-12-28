//! Checked helpers for point arithmetic. Populated in first-use order by Checker::helper.

pub(super) fn difference(helper: &str) -> String {
    format!(
        r##"template<bool Absolute = false, class Result = long double, class L, class R>
static auto {helper}(L left, R right, const char* overflow_message = nullptr) {{
    if constexpr (std::numeric_limits<L>::is_integer && std::numeric_limits<R>::is_integer) {{
        const bool left_negative = std::numeric_limits<L>::is_signed && left < 0;
        const bool right_negative = std::numeric_limits<R>::is_signed && right < 0;
        const auto left_bits = static_cast<::u128>(left), right_bits = static_cast<::u128>(right);
        const auto a = left_negative ? ::u128{{0}} - left_bits : left_bits;
        const auto b = right_negative ? ::u128{{0}} - right_bits : right_bits;
        // Subtract before rounding so adjacent large coordinates remain distinct.
        const bool opposite = left_negative != right_negative;
        ::ac_detail::algorithm::ExactInt128Sum<::u128> magnitude(opposite ? a : (a < b ? b - a : a - b));
        if (opposite) magnitude += b;
        const bool negative = opposite ? left_negative : (a != b && ((a < b) != left_negative));
        if constexpr (Absolute) return magnitude.value(overflow_message);
        else if constexpr (std::numeric_limits<Result>::is_integer) {{
            const auto value = magnitude.value(overflow_message);
            constexpr bool signed_result = std::numeric_limits<Result>::is_signed;
            constexpr ::u128 maximum = static_cast<::u128>(std::numeric_limits<Result>::max());
            if ((!signed_result && negative) || value > maximum + (signed_result && negative))
                throw std::overflow_error(overflow_message);
            return static_cast<Result>(negative ? ::u128{{0}} - value : value);
        }} else {{
            const auto value = magnitude.to_long_double();
            return static_cast<Result>(negative ? -value : value);
        }}
    }} else {{
        static_assert(!Absolute && !std::numeric_limits<Result>::is_integer);
        return static_cast<Result>(left) - static_cast<Result>(right);
    }}
}}"##
    )
}

pub(super) fn projection_frame(helper: &str) -> String {
    format!(
        r##"template<class AB, class AP, class Fail>
static std::pair<long double, long double> {helper}(size_t n, AB ab, AP ap, Fail fail) {{
    long double scale = 0, along = 0, denom = 0;
    for (size_t i = 0; i < n; ++i) {{
        const auto delta_ab = ab(i);
        if (!std::isfinite(delta_ab) || !std::isfinite(ap(i))) fail();
        scale = std::max(scale, std::abs(delta_ab));
    }}
    if (scale != 0) for (size_t i = 0; i < n; ++i) {{
        const auto u = ab(i) / scale;
        along = std::fma(ap(i), u, along);
        denom = std::fma(u, u, denom);
    }}
    const long double projection = scale == 0 ? 0 : along / denom;
    if (!std::isfinite(projection)) fail();
    return {{scale, projection}};
}}"##
    )
}

pub(super) fn projection(helper: &str, frame: &str) -> String {
    format!(
        r##"template<bool Segment, class AB, class AP, class BP>
static long double {helper}(size_t n, AB ab, AP ap, BP bp) {{
    const auto fail = [] {{
        throw std::overflow_error(Segment ? "point_segment_distance: non-finite coordinate difference or distance"
                                         : "point_line_distance: non-finite coordinate difference or distance");
    }};
    const auto [scale, projection] = {frame}(n, ab, ap, fail);
    long double distance = 0;
    for (size_t i = 0; i < n; ++i) {{
        long double delta;
        if constexpr (Segment) {{
            if (scale == 0 || projection <= 0) delta = ap(i);
            else if (projection >= scale) delta = bp(i);
            else delta = std::fma(-projection, ab(i) / scale, ap(i));
        }} else {{
            delta = scale == 0 ? ap(i) : std::fma(-projection, ab(i) / scale, ap(i));
        }}
        distance = std::hypot(distance, delta);
    }}
    if (!std::isfinite(distance)) fail();
    return distance;
}}"##
    )
}

pub(super) fn product_sum(helper: &str) -> String {
    format!(
        r##"struct {helper} {{
    using Coordinate = std::pair<bool, ::u128>;
    ::u128 low = 0, middle = 0;
    ::i128 high = 0;

    template<class T>
    static Coordinate coordinate(T value) {{
        // Negatives sort before nonnegatives. Within each group, the bits are ordered.
        return {{!(std::numeric_limits<T>::is_signed && value < 0), static_cast<::u128>(value)}};
    }}

    void add_product(Coordinate left, Coordinate right, bool subtract) {{
        const ::u128 x = left.first ? left.second : ::u128{{0}} - left.second;
        const ::u128 y = right.first ? right.second : ::u128{{0}} - right.second;
        const ::u128 x_low = static_cast<std::uint64_t>(x), x_high = x >> 64;
        const ::u128 y_low = static_cast<std::uint64_t>(y), y_high = y >> 64;
        const ::u128 lower = x_low * y_low, left_cross = x_high * y_low, right_cross = x_low * y_high;
        const ::u128 carry = (lower >> 64) + static_cast<std::uint64_t>(left_cross)
                            + static_cast<std::uint64_t>(right_cross);
        const ::u128 product_low = (carry << 64) | static_cast<std::uint64_t>(lower);
        const ::u128 product_high = x_high * y_high + (left_cross >> 64)
                                  + (right_cross >> 64) + (carry >> 64);
        const auto previous_low = low, previous_middle = middle;
        // The signed high limb counts carries and borrows even for a full size_t range.
        if ((left.first != right.first) != subtract) {{
            low -= product_low;
            middle -= product_high;
            high -= middle > previous_middle;
            if (low > previous_low && middle-- == 0) --high;
        }} else {{
            low += product_low;
            middle += product_high;
            high += middle < previous_middle;
            if (low < previous_low && ++middle == 0) ++high;
        }}
    }}

    int sign() const {{ return high < 0 ? -1 : (high != 0 || middle != 0 || low != 0); }}

    long long as_i64(const char* message) const {{
        using Limits = std::numeric_limits<long long>;
        if ((high == 0 && middle == 0 && low <= static_cast<::u128>(Limits::max()))
            || (high == -1 && middle == ~::u128{{0}} && low >= static_cast<::u128>(Limits::min())))
            return static_cast<long long>(low);
        throw std::overflow_error(message);
    }}
}};"##
    )
}
