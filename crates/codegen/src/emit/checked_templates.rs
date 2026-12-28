//! Local checked templates from tools/kuma/runtime.py (cbcc10def).
//! Preserve the original order across wide arithmetic and iterator groups.
use super::{wide, Names};

pub(super) fn declarations(features: &Names) -> Vec<String> {
    let mut result = Vec::new();
    if features.contains("CHECKED_ABS") {
        result.push(CHECKED_ABS.to_owned());
    }
    result.extend(wide::declarations(features));
    for (name, cpp) in [
        ("FIND_SUBGRID", FIND_SUBGRID),
        ("EXPAND_AT", EXPAND_AT),
        ("GRID_DISTANCE", GRID_BFS_DIST_IF),
        ("AXIS_SUM", AXIS_SUM),
        ("AXIS_EXTREME", AXIS_EXTREME),
        ("REVERSE_INDEX", REVERSE_INDEX),
    ] {
        if features.contains(name) {
            result.push(cpp.to_owned());
        }
    }
    result
}

const CHECKED_ABS: &str = r#"template<class T>
T kuma_gen_abs(T value) {
    if (value >= 0) return value;
    T result;
    if (__builtin_sub_overflow(0, value, &result))
        throw std::overflow_error("abs: result out of range");
    return result;
}
"#;

const FIND_SUBGRID: &str = r#"
namespace kuma_rt {
template<class Row>
std::pair<int, int> checked_find_subgrid(const std::vector<Row>& board, const std::vector<Row>& pattern) {
    const auto width = [](const auto& rows) {
        const auto w = rows.empty() ? std::size_t{0} : rows.front().size();
        for (const auto& row : rows)
            if (row.size() != w)
                throw std::invalid_argument("find_subgrid: rows must have equal length");
        return w;
    };
    const auto H = board.size(), W = width(board);
    const auto h = pattern.size(), w = width(pattern);
    if (!h || !w || h > H || w > W) return {-1, -1};
    const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (H > limit || W > limit)
        throw std::length_error("find_subgrid: coordinates must fit i32");
    for (std::size_t i = 0; i <= H - h; ++i) {
        for (std::size_t j = 0; j <= W - w; ++j) {
            std::size_t r = 0;
            while (r < h && std::equal(pattern[r].begin(), pattern[r].end(), board[i + r].begin() + j))
                ++r;
            if (r == h) return {static_cast<int>(i), static_cast<int>(j)};
        }
    }
    return {-1, -1};
}
}
"#;

const EXPAND_AT: &str = r#"
namespace kuma_rt {
template<class C, class I, class Pred>
long long checked_expand_at(const C& seq, I center, Pred&& pred) {
    // Also rejects negative indices and wide integers before narrowing to size_t.
    if (static_cast<unsigned __int128>(center) >= seq.size()) return 0;
    std::size_t left = static_cast<std::size_t>(center), right = left + 1;
    long long count = 0;
    while (left && right < seq.size()) {
        // Bind real values even when indexing vector<bool>.
        const typename C::value_type& a = seq[--left];
        const typename C::value_type& b = seq[right++];
        if (!std::invoke(pred, a, b)) break;
        ++count;
    }
    return count;
}
}
"#;

const GRID_BFS_DIST_IF: &str = r#"
namespace kuma_rt {
template<class Grid, class Starts, class CanMove, class Dirs>
auto checked_grid_bfs_dist_if(const Grid& board, const Starts& starts, CanMove can_move,
                              const Dirs& dirs) {
    const auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (board.empty() || board.size() > limit || board.front().empty()
        || board.front().size() > limit / board.size())
        throw std::out_of_range("grid: invalid shape or too many cells");
    const int height = static_cast<int>(board.size());
    const int width = static_cast<int>(board.front().size());
    for (const auto& row : board)
        if (row.size() != static_cast<std::size_t>(width))
            throw std::invalid_argument("grid: rows must have equal length");

    const auto checked_index = [](auto index, int extent) {
        if (index < 0 || static_cast<::u128>(index) >= static_cast<::u128>(extent))
            throw std::out_of_range("grid_bfs_if: invalid source");
        return static_cast<int>(index);
    };
    std::vector<int> ids;
    if constexpr (requires { starts.size(); }) ids.reserve(starts.size());
    for (const auto& start : starts) {
        if constexpr (std::numeric_limits<std::remove_cvref_t<decltype(start)>>::is_integer) {
            ids.push_back(checked_index(start, height * width));
        } else {
            const auto [r, c] = start;
            const int row = checked_index(r, height);
            const int col = checked_index(c, width);
            ids.push_back(row * width + col);
        }
    }

    const auto usable = [](auto offset, int extent) {
        if constexpr (std::numeric_limits<decltype(offset)>::is_signed)
            return -extent < offset && offset < extent;
        else
            return offset < static_cast<unsigned int>(extent);
    };
    std::vector<std::pair<long long, long long>> offsets;
    for (const auto& [dr, dc] : dirs)
        if (usable(dr, height) && usable(dc, width))
            offsets.emplace_back(dr, dc);

    std::vector<std::vector<long long>> dist(height, std::vector<long long>(width, -1));
    std::queue<int> pending;
    for (int id : ids) {
        auto& d = dist[id / width][id % width];
        if (d == 0) continue;
        d = 0;
        pending.push(id);
    }
    while (!pending.empty()) {
        const int id = pending.front();
        pending.pop();
        const int row = id / width, col = id % width;
        for (const auto& [dr, dc] : offsets) {
            const long long next_row = row + dr, next_col = col + dc;
            if (next_row < 0 || next_row >= height || next_col < 0 || next_col >= width)
                continue;
            auto& d = dist[next_row][next_col];
            if (d != -1 || !can_move(row, col, next_row, next_col)) continue;
            d = dist[row][col] + 1;
            pending.push(static_cast<int>(next_row * width + next_col));
        }
    }
    return dist;
}

template<class Grid, class Row, class Col, class CanMove, class Dirs>
auto checked_grid_bfs_dist_if(const Grid& board, Row row, Col col, CanMove can_move,
                              const Dirs& dirs) {
    return checked_grid_bfs_dist_if(board, std::array{std::pair{row, col}},
                                    std::move(can_move), dirs);
}
}
"#;

const REVERSE_INDEX: &str = r#"template<class Result, class Item, bool Flip, bool Materialize, class Range,
         class Validate = decltype([](const auto& key) { ::ac_detail::validate_ordered_finite(key); })>
Result kuma_gen_reverse_index(const Range& values, Validate validate = {}) {
    if constexpr (!Flip && requires { values.size(); }) {
        if (values.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("swap_key_value: input too large for i32 indices");
    }
    const auto read = [](const auto& element) -> decltype(auto) {
        if constexpr (Materialize) return Item(element);
        else return (element);
    };
    Result result;
    int index = 0;
    for (const auto& element : values) {
        decltype(auto) item = read(element);
        bool inserted;
        if constexpr (Flip) {
            const auto& key = std::get<1>(item);
            validate(key);
            inserted = result.try_emplace(key, std::get<0>(item)).second;
        } else {
            if (index == std::numeric_limits<int>::max())
                throw std::length_error("swap_key_value: input too large for i32 indices");
            validate(item);
            inserted = result.try_emplace(item, index++).second;
        }
        if (!inserted)
            throw std::invalid_argument("swap_key_value: duplicated values are not invertible");
    }
    return result;
}"#;

pub(super) const RECTANGLES: &str = r#"
namespace kuma_rt {
template<class G> struct KumaRectangle {
    std::shared_ptr<const G> grid;
    const std::size_t top, bottom, left, right;

    bool is_point_symmetric() const {
        for (auto i = top; i < bottom; ++i) {
            const auto y = bottom - 1 - (i - top);
            for (auto j = left; j < right; ++j) {
                const auto x = right - 1 - (j - left);
                if (i > y || (i == y && j >= x)) return true;
                if (!((*grid)[i][j] == (*grid)[y][x])) return false;
            }
        }
        return true;
    }

    template<class P> bool all(P&& p) const {
        using Cell = typename G::value_type::value_type;
        static_assert(std::same_as<decltype(p(std::declval<const Cell&>())), bool>,
                      "rectangle.all() requires a bool predicate");
        for (auto i = top; i < bottom; ++i)
            for (auto j = left; j < right; ++j)
                if (!p(static_cast<const Cell&>((*grid)[i][j]))) return false;
        return true;
    }
};

template<class G> struct KumaRectangles {
    std::shared_ptr<const G> grid;
    std::size_t height, width;
    using value_type = KumaRectangle<G>;

    struct Iterator {
        std::shared_ptr<const G> grid;
        std::size_t h, w, top, bottom, left, right;
        bool operator!=(std::default_sentinel_t) const { return top < h && w != 0; }
        value_type operator*() const { return {grid, top, bottom, left, right}; }
        Iterator& operator++() {
            if (right < w) { ++right; return *this; }
            if (++left < w) { right = left + 1; return *this; }
            left = 0;
            right = 1;
            if (bottom < h) { ++bottom; return *this; }
            ++top;
            bottom = top + 1;
            return *this;
        }
    };

    Iterator begin() const { return {grid, height, width, 0, 1, 0, 1}; }
    std::default_sentinel_t end() const { return {}; }
    template<class P> long long count_if(P&& p) const {
        long long n = 0;
        for (const auto& rect : *this) {
            static_assert(std::same_as<decltype(p(rect)), bool>,
                          "rectangles.count_if() requires a bool predicate");
            if (!p(rect)) continue;
            if (n == std::numeric_limits<long long>::max())
                throw std::overflow_error("rectangles.count_if: count does not fit in i64");
            ++n;
        }
        return n;
    }
};

template<class G>
auto kuma_gen_make_rectangles(G&& source) {
    using Grid = std::remove_cvref_t<G>;
    static_assert(requires { typename Grid::value_type::value_type; },
                  "rectangles() requires a grid");
    const std::size_t h = source.size(), w = h ? source[0].size() : 0;
    for (const auto& row : source)
        if (row.size() != w) throw std::invalid_argument("rectangles(): rows must have equal lengths");
    return KumaRectangles<Grid>{std::make_shared<const Grid>(std::forward<G>(source)), h, w};
}
}
"#;

const AXIS_SUM: &str = r#"template<std::size_t Axis, class Range>
auto kuma_gen_axis_sum(const Range& values) {
    if (!::ac_detail::nested_sum::rectangular(values))
        throw std::invalid_argument("axis_sum: expected a rectangular array");
    return ::ac_detail::nested_sum::axis_sum_impl<Axis, true>(values);
}"#;

const AXIS_EXTREME: &str = r#"template<std::size_t Axis, bool Maximum, class Range,
         class Validate = decltype([](const auto& value) { ::ac_detail::validate_ordered_finite(value); })>
auto kuma_gen_axis_extreme(const Range& values, Validate validate = {}) {
    if (!::ac_detail::nested_sum::rectangular(values))
        throw std::invalid_argument("axis_min/axis_max: expected a rectangular array");
    const auto validate_leaves = [&](const auto& visit, const auto& value) -> void {
        if constexpr (::ac_detail::io::is_range_v<std::remove_cvref_t<decltype(value)>>) {
            for (const auto& child : value) visit(visit, child);
        } else {
            validate(value);
        }
    };
    validate_leaves(validate_leaves, values);
    if constexpr (Maximum) return ::axis_max<Axis>(values);
    else return ::axis_min<Axis>(values);
}"#;
