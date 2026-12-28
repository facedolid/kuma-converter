//! Geometry order and hull kernels emitted into checked C++ expressions.

pub(super) const POLAR: &str = r##"const auto less = [&](const auto& a, const auto& b) {
    const auto [ax, ay] = key(a);
    const auto [bx, by] = key(b);
    const auto zero = Exact::coordinate(0);
    const bool az = ax == zero && ay == zero, bz = bx == zero && by == zero;
    if (az || bz) return az && !bz;
    const bool ah = ay < zero || (ay == zero && ax < zero);
    const bool bh = by < zero || (by == zero && bx < zero);
    if (ah != bh) return ah < bh;
    Exact cross;
    cross.add_product(ax, by, false);
    cross.add_product(ay, bx, true);
    if (int sign = cross.sign()) return sign > 0;
    const auto x = ax == zero ? ay : ax;
    const auto y = bx == zero ? by : bx;
    return x < zero ? y < x : x < y;
};
"##;

pub(super) const CLOSE_INTEGER: &str = r##"const auto gap = [](Exact::Coordinate a, Exact::Coordinate b) {
    return a < b ? b.second - a.second : a.second - b.second;
};
const auto measure = [](::u128 dx, ::u128 dy) {
    Exact d;
    d.add_product({true, dx}, {true, dx}, false);
    d.add_product({true, dy}, {true, dy}, false);
    return std::tuple{d.high, d.middle, d.low};
};"##;

pub(super) const CLOSE_SWEEP: &str = r##"
using Key = decltype(key(points.front()));
using X = std::tuple_element_t<0, Key>;
using Y = std::tuple_element_t<1, Key>;
using Item = std::tuple<Y, X, long long>;
using Result = std::optional<std::tuple<long double, long long, long long>>;
if (points.size() < 2) return Result{};
std::vector<std::tuple<X, Y, long long>> order;
order.reserve(points.size());
for (const auto& p : points) {
    const auto [x, y] = key(p);
    order.emplace_back(x, y, static_cast<long long>(order.size()));
}
std::sort(order.begin(), order.end());
std::set<Item> active;
std::size_t left = 0;
auto best = measure(0, 0);
long long first = -1, second = -1;
decltype(gap(X{}, X{})) best_dx = 0, best_dy = 0;
for (const auto& [x, y, i] : order) {
    while (first >= 0) {
        const auto& [ax, ay, j] = order[left];
        if (measure(gap(x, ax), 0) < best) break;
        active.erase({ay, ax, j});
        ++left;
    }
    const auto visit = [&](const Item& item) {
        const auto& [ay, ax, j] = item;
        const auto dy = gap(y, ay);
        if (first >= 0 && measure(0, dy) >= best) return false;
        const auto dx = gap(x, ax);
        const auto d = measure(dx, dy);
        if (first < 0 || d < best) {
            best = d;
            first = std::min(i, j);
            second = std::max(i, j);
            best_dx = dx;
            best_dy = dy;
        }
        return true;
    };
    const auto mid = active.lower_bound({y, X{}, 0});
    for (auto it = mid; it != active.end(); ++it) if (!visit(*it)) break;
    for (auto it = mid; it != active.begin();) if (!visit(*--it)) break;
    if (first >= 0 && best_dx == 0 && best_dy == 0) break;
    active.emplace(y, x, i);
}
const auto distance = std::hypot(static_cast<long double>(best_dx), static_cast<long double>(best_dy));
if (!std::isfinite(distance)) throw std::overflow_error("closest_pair: distance out of range");
return Result(std::in_place, distance, first, second);
}())"##;

pub(super) fn close_real(difference: &str) -> String {
    format!(
        r##"const auto gap = [&](auto a, auto b) {{ return std::abs({difference}(a, b)); }};
const auto measure = [](long double dx, long double dy) {{ return std::hypot(dx, dy); }};"##
    )
}

pub(super) fn turn_real(difference: &str) -> String {
    format!(
        r##"const auto dx = {difference}(bx, ax), dy = {difference}(by, ay);
    const auto ex = {difference}(cx, ax), ey = {difference}(cy, ay);
    const auto m = std::max({{1.0L, std::abs(dx), std::abs(dy), std::abs(ex), std::abs(ey)}});
    if (!std::isfinite(m)) throw std::overflow_error("convex_hull: difference out of range");
    const auto scale = 1/m + std::hypot(dx/m, dy/m) + std::hypot(ex/m, ey/m);
    const auto eps = ::EPS * scale * scale;
    const auto side = std::fma(dx/m, ey/m, -(dy/m) * (ex/m));
    return (side > eps) - (side < -eps);"##
    )
}

pub(super) fn hull(source: &str, flag: &str, storage: &str, terms: &str) -> String {
    format!(
        r##"auto& points = {source};
const bool keep = {flag};
std::sort(points.begin(), points.end(), [&](const auto& a, const auto& b) {{ return key(a) < key(b); }});
points.erase(std::unique(points.begin(), points.end(), [&](const auto& a, const auto& b) {{
    return key(a) == key(b);
}}), points.end());
if (points.size() <= 2) return std::move(points);
const auto turn = [&](const auto& a, const auto& b, const auto& c) {{
    const auto [ax, ay] = key(a);
    const auto [bx, by] = key(b);
    const auto [cx, cy] = key(c);
    {terms}
}};
if (keep && std::all_of(points.begin() + 1, points.end() - 1, [&](const auto& p) {{
    return turn(points.front(), points.back(), p) == 0;
}})) return std::move(points);
{storage} boundary;
boundary.reserve(points.size() + 1);
const auto append = [&](const auto& p, std::size_t base) {{
    while (boundary.size() >= base + 2) {{
        const int t = turn(boundary[boundary.size() - 2], boundary.back(), p);
        if (t > 0 || (keep && t == 0)) break;
        boundary.pop_back();
    }}
    boundary.push_back(p);
}};
for (const auto& p : points) append(p, 0);
const auto split = boundary.size() - 1;
for (auto i = points.size() - 1; i > 0; --i) append(points[i - 1], split);
boundary.pop_back();
return boundary;
}}())"##
    )
}
