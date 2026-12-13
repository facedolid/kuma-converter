"""Public C++23 runtime entry point for Kuma-generated programs.

Runtime definitions live in kuma_runtime.hpp. The kuma.hpp facade adds full I/O.
The submit bundler replaces this include with an independently verified, pinned
public copy; no private local header is used as a submission fallback.
Feature-specific snippets can use that runtime and its pinned ACL dependency.
"""

from enum import Enum, auto

from .power import CPP_POWER

CPP_RUNTIME: str = '#include "kuma.hpp"\n'
CPP_PURE_RUNTIME: str = '#include "kuma_runtime.hpp"\n'

# The optional string kernels keep the published behavior, but their generated
# ABI names must not redefine the old public helpers in a pinned mixed header.
# Keep each kernel on demand; no public C++ or Kuma method is renamed.
CPP_SPLIT_STRING_SEPARATOR: str = r"""
namespace kuma_rt {
inline std::vector<std::string> compat_split_string_separator_v1(std::string_view source,
                                                               std::string_view separator, bool trim_empty) {
    if (separator.empty()) throw std::invalid_argument("split: separator string must not be empty");
    std::vector<std::string> fields;
    std::size_t last_nonempty = 0;
    std::size_t start = 0;
    while (true) {
        const auto end = source.find(separator, start);
        const auto field = source.substr(start, end == std::string_view::npos ? end : end - start);
        if (!trim_empty || !fields.empty() || !field.empty()) fields.emplace_back(field);
        if (!field.empty()) last_nonempty = fields.size();
        if (end == std::string_view::npos) break;
        start = end + separator.size();
    }
    if (trim_empty) fields.resize(last_nonempty);
    return fields;
}
}
"""

CPP_JOIN_STRINGS: str = r"""
namespace kuma_rt {
inline std::string compat_join_strings_v1(const std::vector<std::string>& parts, std::string_view separator) {
    std::string result;
    std::size_t size = 0;
    auto add = [&](std::size_t bytes) {
        if (bytes > result.max_size() - size) throw std::length_error("join: result too large");
        size += bytes;
    };
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i != 0) add(separator.size());
        add(parts[i].size());
    }
    result.reserve(size);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (i != 0) result.append(separator);
        result.append(parts[i]);
    }
    return result;
}

inline std::string compat_join_strings_v1(const std::vector<std::string>& parts, char separator) {
    return compat_join_strings_v1(parts, std::string_view(&separator, 1));
}
}
"""

CPP_REPLACE_ALL: str = r"""
namespace kuma_rt {
inline std::string (compat_replace_all_v1)(std::string_view source, std::string_view needle,
                                         std::string_view replacement) {
    if (needle.empty()) throw std::invalid_argument("replace_all: empty needle");
    std::string result;
    result.reserve(source.size());
    std::size_t cursor = 0;
    for (auto hit = source.find(needle); hit != std::string_view::npos;
         hit = source.find(needle, cursor)) {
        result.append(source.substr(cursor, hit - cursor));
        result.append(replacement);
        cursor = hit + needle.size();
    }
    result.append(source.substr(cursor));
    return result;
}
}
"""

CPP_COUNT_SUBSTR: str = r"""
namespace kuma_rt {
inline long long (compat_count_substr_v1)(std::string_view source, std::string_view needle) {
    if (needle.empty()) throw std::invalid_argument("count_substr: empty needle");
    std::size_t count = 0;
    for (auto hit = source.find(needle); hit != std::string_view::npos;
         hit = source.find(needle, hit + needle.size())) ++count;
    if (!std::in_range<long long>(count))
        throw std::length_error("count_substr: result exceeds i64");
    return static_cast<long long>(count);
}
}
"""

CPP_PARTITION_TEXT: str = r"""
namespace kuma_rt {
inline std::tuple<std::string, std::string, std::string>
(compat_partition_text_v1)(std::string_view source, std::string_view separator) {
    if (separator.empty()) throw std::invalid_argument("partition_text: empty separator");
    const auto hit = source.find(separator);
    if (hit == std::string_view::npos) return {std::string(source), {}, {}};
    return {std::string(source.substr(0, hit)), std::string(separator),
            std::string(source.substr(hit + separator.size()))};
}
}
"""

# Distinct from the same-semantic templates in older pinned public headers.
CPP_EXPAND_AT: str = r"""
namespace kuma_rt {
template<class C, class I, class F>
long long (compat_expand_at_v1)(const C& seq, I center, F&& pred) {
    static_assert(std::is_integral_v<I> && !std::same_as<I, bool>,
                  "Kuma expand_at: center must be an integer");
    if constexpr (std::is_integral_v<I> && !std::same_as<I, bool>) {
        using Item = typename C::value_type;
        static_assert(std::same_as<std::invoke_result_t<F&, const Item&, const Item&>, bool>,
                      "Kuma expand_at: predicate must take two elements and return bool");
        if constexpr (std::is_signed_v<I>) if (center < 0) return 0;
        const auto i = static_cast<std::make_unsigned_t<I>>(center);
        const auto n = seq.size();
        if (i >= n) return 0;
        // These are actual indices, not distances added to the center.
        // In particular, i + 1 fits even when n is the largest size_t.
        std::size_t left = static_cast<std::size_t>(i), right = left + 1;
        long long matched = 0;
        while (left != 0 && right < n) {
            // Materialize only vector<bool> proxy results, not normal values.
            const Item& a = seq[--left];
            const Item& b = seq[right++];
            if (!std::invoke(pred, a, b)) break;
            ++matched;
        }
        return matched;
    } else {
        return 0;
    }
}
}
"""

CPP_MIXED_EXPAND_AT: str = r"""
namespace kuma_rt {
template<class R, class I, class F>
decltype(auto) (compat_member_expand_at_v1)(R&& seq, I&& center, F&& pred) {
    using C = std::remove_cvref_t<R>;
    if constexpr (requires { std::forward<R>(seq).expand_at(std::forward<I>(center), std::forward<F>(pred)); }) {
        return std::forward<R>(seq).expand_at(std::forward<I>(center), std::forward<F>(pred));
    } else if constexpr (is_plain_vector<C> || is_fixed_array<C>::value || std::same_as<C, std::string>) {
        return (::kuma_rt::compat_expand_at_v1)(seq, std::forward<I>(center), std::forward<F>(pred));
    } else {
        return std::forward<R>(seq).expand_at(std::forward<I>(center), std::forward<F>(pred));
    }
}
}
"""

CPP_GRID_BFS_DIST_IF: str = r"""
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
"""

CPP_FLOOR_SUM: str = r"""
#ifndef AC_HAS_ACL
#error "Kuma floor_sum requires AtCoder Library (ACL)"
#else
namespace kuma_rt {
inline long long checked_floor_sum(long long n, long long m, long long a, long long b) {
    constexpr long long limit = 1LL << 32;
    if (n < 0 || n >= limit)
        throw std::out_of_range("floor_sum: n must be in [0, 2^32)");
    if (m < 1 || m >= limit)
        throw std::out_of_range("floor_sum: m must be in [1, 2^32)");
    const auto normalize = [m](long long x) {
        long long q = x / m, r = x % m;
        if (r < 0) { --q; r += m; }
        return std::pair{q, r};
    };
    const auto [qa, ra] = normalize(a);
    const auto [qb, rb] = normalize(b);
    // With both residues in [0,m), each normalized term is at most i.
    // The normalized sum fits in i64; the quotient terms may not.
    // n < 2^32 and |q| <= 2^63 keep both products and their sum in i128.
    const __int128 triangle = static_cast<__int128>(n) * (n - 1) / 2;
    const __int128 total = triangle * qa + static_cast<__int128>(n) * qb
                          + atcoder::floor_sum(n, m, ra, rb);
    if (total < std::numeric_limits<long long>::min() || total > std::numeric_limits<long long>::max())
        throw std::overflow_error("floor_sum: result does not fit in i64");
    return static_cast<long long>(total);
}
}
#endif
"""

CPP_OUTPUT_ALIAS_SPREAD: str = r"""
namespace kuma_rt {
enum class OutputAlias { concatenate, lines, fixed };

template<OutputAlias Mode, class Visit>
bool print_alias_spread(Visit visit) {
    std::size_t count = 0;
    std::optional<int> precision;
    bool string_separator_allowed = false;
    std::optional<char> character_separator;
    std::optional<std::string_view> string_separator;
    std::optional<bool> newline;
    std::function<bool()> single_range;
    std::function<bool(char, bool, bool)> char_range;
    std::function<bool(std::string_view, bool, bool)> string_range;

    visit([&](const auto& value, bool converts_string_separator) {
        using T = std::remove_cvref_t<decltype(value)>;
        if constexpr (Mode == OutputAlias::fixed) {
            if (!precision) {
                if constexpr ((std::integral<T> && !std::same_as<T, bool>) ||
                              std::same_as<T, i128> || std::same_as<T, u128>) {
                    precision = static_cast<int>(checked_vector_index(
                        value, std::numeric_limits<int>::max(), true, "print_fixed: invalid precision"));
                } else throw std::invalid_argument("print_fixed: precision must be an integer");
                return;
            }
        }
        const auto index = count++;
        if (index == 0) {
            if constexpr (::ac_detail::io::is_range_v<T>) {
                const auto* range = std::addressof(value);
                if constexpr (Mode == OutputAlias::lines) single_range = [range] { return (::println)(*range); };
                if constexpr (Mode == OutputAlias::fixed) single_range = [range] { return (::print)(*range); };
                auto separated = [range](auto separator, bool nl, bool explicit_nl) {
                    if constexpr (Mode == OutputAlias::concatenate) return (::pr)(*range, separator);
                    else if constexpr (Mode == OutputAlias::lines) return (::println)(*range, separator, nl);
                    else {
                        if (explicit_nl) return (::print)(*range, separator, nl);
                        return (::print)(*range, separator);
                    }
                };
                char_range = separated;
                string_range = separated;
                string_separator_allowed = converts_string_separator && Mode != OutputAlias::fixed;
            }
        } else if (index == 1) {
            if constexpr (std::same_as<T, char>) character_separator = value;
            if constexpr (std::same_as<T, std::string>) {
                if (string_separator_allowed) string_separator = value;
            }
        } else if (index == 2) {
            if constexpr (std::same_as<T, bool>) newline = value;
        }
    });

    if constexpr (Mode == OutputAlias::fixed) {
        if (!precision) throw std::invalid_argument("print_fixed: precision is required");
        std::cout << std::fixed << std::setprecision(*precision);
    }
    const bool separated = count == 2 || (count == 3 && newline.has_value());
    const bool has_string_separator = string_separator.has_value() &&
                                      (Mode != OutputAlias::concatenate || count == 2);
    if constexpr (Mode == OutputAlias::concatenate) {
        if (separated && count == 3 && char_range && character_separator)
            throw std::invalid_argument("pr: range separator does not take a newline argument");
    }
    if (count == 1 && single_range) {
        single_range();
    } else if (separated && char_range && (character_separator || has_string_separator)) {
        if (character_separator) char_range(*character_separator, newline.value_or(true), newline.has_value());
        else string_range(*string_separator, newline.value_or(true), newline.has_value());
    } else {
        bool skip_precision = Mode == OutputAlias::fixed;
        bool first = true;
        visit([&](const auto& value, bool) {
            if (skip_precision) {
                skip_precision = false;
                return;
            }
            if constexpr (Mode == OutputAlias::concatenate) {
                ::ac_detail::output::write_pr_item(std::cout, value);
            } else {
                if (!first) std::cout << (Mode == OutputAlias::lines ? '\n' : ' ');
                first = false;
                ::ac_detail::output::write_item(std::cout, value);
            }
        });
        if constexpr (Mode != OutputAlias::concatenate) {
            std::cout << '\n';
            ::ac_detail::output::finish();
        }
    }
    if constexpr (Mode == OutputAlias::fixed) std::cout << std::defaultfloat;
    return true;
}
}
"""

# Emitted only in sources that use the rectangle view.
CPP_RECTANGLES: str = r"""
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
"""

CPP_MIXED_INDEX_INSERT_RANGE = """template<class Source> inline constexpr bool kuma_gen_insert_iota = false;
template<std::signed_integral T>
inline constexpr bool kuma_gen_insert_iota<std::ranges::iota_view<T, T>> = true;

template<class... Args>
consteval auto kuma_gen_stepped_irange_type() {
    if constexpr ((std::integral<std::remove_cvref_t<Args>> && ...)
                  && ((sizeof(std::remove_cvref_t<Args>) <= sizeof(long long)) && ...)
                  && requires { ::irange<std::remove_cvref_t<Args>...>(std::declval<Args>()...); })
        return std::type_identity<decltype(::irange<std::remove_cvref_t<Args>...>(std::declval<Args>()...))>{};
    else
        return std::type_identity<void>{};
}
template<class... Args>
using kuma_gen_stepped_irange_t = typename decltype(kuma_gen_stepped_irange_type<Args...>())::type;

template<class Target, class Index, class Source, bool Stepped = false>
requires (::kuma_rt::is_index_edit_sequence<Source> || ::kuma_rt::is_fixed_array<Source>::value
          || std::same_as<Source, ::kuma_rt::Range> || ::kuma_rt::is_owned_iteration_view<Source>
          || kuma_gen_insert_iota<Source> || Stepped
          || (requires { typename Source::kuma_window_source; }
              && std::same_as<Source, typename ::kuma_rt::WindowsView<typename Source::kuma_window_source>::Row>))
void kuma_gen_index_insert_range(Target& target, Index index, const Source& source, std::bool_constant<Stepped> = {}) {
    using Item = typename Target::value_type;
    using Input = typename decltype([] {
        if constexpr (std::same_as<Source, ::kuma_rt::Range>)
            return std::type_identity<long long>{};
        else if constexpr (kuma_gen_insert_iota<Source> || Stepped)
            return std::type_identity<std::ranges::range_value_t<Source>>{};
        else
            return std::type_identity<typename Source::value_type>{};
    }())::type;
    auto position = ::kuma_rt::sequence_index_iterator(target, index, true);
    const auto capacity = target.max_size() - target.size();
    if constexpr (std::same_as<Source, ::kuma_rt::Range> || ::kuma_rt::is_owned_iteration_view<Source>) {
        if (::kuma_rt::bounded_sequence_length(source, static_cast<__int128>(capacity) + 1) > capacity)
            throw std::length_error("insert_range: result too large");
    } else if constexpr (std::ranges::sized_range<Source>) {
        if (std::ranges::size(source) > capacity)
            throw std::length_error("insert_range: result too large");
    }
    Target pending(target.get_allocator());
    for (const auto& item : source) {
        if (pending.size() == capacity)
            throw std::length_error("insert_range: result too large");
        if constexpr (std::same_as<Item, Input>) {
            pending.push_back(item);
        } else if constexpr (std::numeric_limits<Item>::is_integer && std::numeric_limits<Input>::is_integer
                             && !std::same_as<Item, char> && !std::same_as<Item, bool>
                             && !std::same_as<Input, char> && !std::same_as<Input, bool>) {
            Item narrowed;
            if (__builtin_add_overflow(item, 0, &narrowed))
                throw std::overflow_error("insert_range: element is outside the integer range");
            pending.push_back(narrowed);
        } else if constexpr (std::same_as<Item, double>
                             && (std::same_as<Input, int> || std::same_as<Input, long long>)) {
            pending.push_back(static_cast<double>(item));
        } else {
            static_assert(std::same_as<Item, Input>, "insert_range requires compatible element types");
        }
    }
    if constexpr (requires { target.splice(position, pending); }) {
        target.splice(position, pending);
    } else {
        target.insert(position, std::make_move_iterator(pending.begin()),
                      std::make_move_iterator(pending.end()));
    }
}"""

CPP_REVERSE_INDEX = """template<class Result, class Item, bool Flip, bool Materialize, class Range,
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
}"""

CPP_AXIS_SUM = """template<std::size_t Axis, class Range>
auto kuma_gen_axis_sum(const Range& values) {
    if (!::ac_detail::nested_sum::rectangular(values))
        throw std::invalid_argument("axis_sum: expected a rectangular array");
    return ::ac_detail::nested_sum::axis_sum_impl<Axis, true>(values);
}"""

CPP_AXIS_EXTREME = """template<std::size_t Axis, bool Maximum, class Range,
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
}"""

CPP_CHECKED_ITERATOR = """template<class Container, bool ReadOnly = false, bool Reverse = false>
class kuma_gen_checked_iterator {
    template<class, bool, bool> friend class kuma_gen_checked_iterator;
    using Owner = std::conditional_t<ReadOnly, const Container, Container>;
    using Forward = std::conditional_t<ReadOnly, typename Container::const_iterator, typename Container::iterator>;
    using Position = std::conditional_t<Reverse, std::reverse_iterator<Forward>, Forward>;
    Owner* owner;
    Position position;
    kuma_gen_checked_iterator(Owner* source, Position current) : owner(source), position(current) {}
    static Position endpoint(Owner& source, bool at_end) {
        if constexpr (Reverse) return Position(at_end ? source.begin() : source.end());
        else return at_end ? source.end() : source.begin();
    }
    void require_element() const {
        if (position == endpoint(*owner, true)) throw std::out_of_range("iterator: at end");
    }
public:
    kuma_gen_checked_iterator(Owner& source, bool at_end)
        : owner(&source), position(endpoint(source, at_end)) {}
    void advance() {
        require_element();
        ++position;
    }
    void retreat();
    template<bool Other>
    void assign_position(const kuma_gen_checked_iterator<Container, Other, Reverse>& other)
        requires (ReadOnly || !Other);
    kuma_gen_checked_iterator<Container, ReadOnly, false> base() const requires Reverse;
    template<bool Subtract, class Index> kuma_gen_checked_iterator shifted(Index offset) const;
    template<bool Other>
    long long distance_from(const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const;
    template<bool Other>
    std::strong_ordering operator<=>(const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const;
    template<class T> T read() const {
        require_element();
        return T(*position);
    }
    decltype(auto) element() const;
    template<class Index> static kuma_gen_checked_iterator from_index(Owner& source, Index index);
    int index_in(const Container& source) const;
    template<bool Other>
    bool operator==(const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const {
        if (owner != other.owner) throw std::invalid_argument("iterator: different owners");
        return position == other.position;
    }
};"""

CPP_ITERATOR_RETREAT = """template<class Container, bool ReadOnly, bool Reverse>
void kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::retreat() {
    if (position == endpoint(*owner, false)) throw std::out_of_range("iterator: at begin");
    --position;
}"""

CPP_ITERATOR_REFERENCE = """template<class Container, bool ReadOnly, bool Reverse>
decltype(auto) kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::element() const {
    require_element();
    return *position;
}"""

CPP_ITERATOR_BASE = """template<class Container, bool ReadOnly, bool Reverse>
kuma_gen_checked_iterator<Container, ReadOnly, false>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::base() const requires Reverse {
    return {owner, position.base()};
}"""

CPP_ITERATOR_ASSIGN = """template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
void kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::assign_position(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) requires (ReadOnly || !Other) {
    if (owner != other.owner) throw std::invalid_argument("iterator assignment: different owners");
    position = other.position;
}"""

CPP_ITERATOR_SHIFT = """template<class Container, bool ReadOnly, bool Reverse>
template<bool Subtract, class Index>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::shifted(Index offset) const {
    if (offset == 0) return *this;
    bool negative = false;
    if constexpr (std::numeric_limits<Index>::is_signed) negative = offset < 0;
    const auto bits = static_cast<unsigned __int128>(offset);
    const auto magnitude = negative ? 0 - bits : bits;
    const bool backward = Subtract != negative;
    const auto boundary = endpoint(*owner, !backward);
    const auto available = position == boundary ? 0 :
        backward ? position - boundary : boundary - position;
    if (magnitude > static_cast<unsigned __int128>(available))
        throw std::out_of_range("iterator: offset out of range");
    const auto step = static_cast<typename std::iterator_traits<Position>::difference_type>(magnitude);
    return {owner, backward ? position - step : position + step};
}"""

CPP_ITERATOR_DISTANCE = """template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
long long kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::distance_from(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const {
    if (owner != other.owner) throw std::invalid_argument("iterator distance: different owners");
    if (position == other.position) return 0;
    return ::ac_detail::checked_ll(position - other.position, "iterator distance");
}"""

CPP_ITERATOR_ORDER = """template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
std::strong_ordering kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::operator<=>(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const {
    return distance_from(other) <=> 0LL;
}"""

CPP_ITERATOR_FROM_INDEX = """template<class Container, bool ReadOnly, bool Reverse>
template<class Index>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::from_index(Owner& source, Index index) {
    const auto offset = ::kuma_rt::checked_vector_index(index, source.size(), true,
                                                       "idx_iter: position out of range");
    const int checked = ::ac_detail::checked_range_index(offset);
    kuma_gen_checked_iterator result(source, false);
    if (checked != 0) result.position += checked;
    return result;
}"""

CPP_ITERATOR_TO_INDEX = """template<class Container, bool ReadOnly, bool Reverse>
int kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::index_in(const Container& source) const {
    if (owner != std::addressof(source)) throw std::invalid_argument("iter_idx: different owners");
    if (position == source.cbegin()) return 0;
    return ::ac_detail::checked_range_index(position - source.cbegin());
}"""

CPP_MIXED_ORDERED_SUBSEQUENCE = """
namespace kuma_rt {
template<class T>
constexpr bool ordered_item = KumaOrderedValue<T>::value && std::totally_ordered<T>;

template<class Source>
constexpr bool mixed_ordered_source() {
    using R = std::remove_reference_t<decltype(mixed_iteration_range(std::declval<Source&>()))>;
    using Bare = std::remove_cv_t<R>;
    if constexpr (is_owned_iteration_view<Bare>) {
        return ordered_item<cpp_view_value_t<typename Bare::value_type>>;
    } else if constexpr (std::ranges::sized_range<const R> && std::ranges::forward_range<const R>
                         && std::ranges::common_range<const R>) {
        if constexpr (requires { typename Bare::key_type; typename Bare::mapped_type; }) {
            return is_associative<Bare>::value
                && ordered_item<std::pair<typename Bare::key_type, typename Bare::mapped_type>>;
        } else {
            return !requires { typename Bare::mapped_type; } && ordered_item<std::ranges::range_value_t<const R>>;
        }
    } else {
        return false;
    }
}

template<class Source, class Apply>
decltype(auto) mixed_ordered_subsequence(Source& source, Apply apply, int limit, const char* operation) {
    const auto& rows = mixed_iteration_range(source);
    using R = std::remove_cvref_t<decltype(rows)>;
    const auto count = [&]() -> ::i128 {
        if constexpr (is_owned_iteration_view<R>)
            return bounded_sequence_length(rows, ::i128{limit} + 1);
        else return std::ranges::size(rows);
    }();
    if (count > limit) throw std::length_error(std::string(operation) + ": input too large");
    const auto checked = [&](const auto& values) -> decltype(auto) {
        for (const auto& item : values) ::ac_detail::validate_ordered_finite(item);
        return apply(values);
    };
    if constexpr (is_owned_iteration_view<R>) {
        using Item = cpp_view_value_t<typename R::value_type>;
        return checked(sequence_as_vector<Item>(rows, count));
    } else if constexpr (requires { typename R::mapped_type; }) {
        using Item = std::pair<typename R::key_type, typename R::mapped_type>;
        return checked(std::views::transform(rows, [](const auto& row) { return Item(row.first, row.second); }));
    } else {
        return checked(rows);
    }
}
}
"""

_STOCK_INIT = """inline void init() {
    ::fast_io();
    std::cin >> std::noboolalpha;
}
"""

# Same checked conversion as kuma.hpp, without the Range iterator.
_STOCK_RANGE_BOUND = """template<class T> long long range_bound(T value) {
    static_assert((std::is_integral_v<T> || std::is_same_v<T, __int128>
                   || std::is_same_v<T, unsigned __int128>) && !std::is_same_v<T, bool>,
                  "Kuma range arguments must be integers (not bool)");
    constexpr auto lo = std::numeric_limits<long long>::min();
    constexpr auto hi = std::numeric_limits<long long>::max();
    if constexpr (std::is_signed_v<T> || std::is_same_v<T, __int128>) {
        if (static_cast<__int128>(value) >= lo && static_cast<__int128>(value) <= hi)
            return static_cast<long long>(value);
    } else if (static_cast<unsigned __int128>(value) <= static_cast<unsigned __int128>(hi)) {
        return static_cast<long long>(value);
    }
    throw std::runtime_error("range argument exceeds signed 64-bit range");
}
"""

# Stock vectors use the same result type and addition as the mixed cpp_sum.
_STOCK_MIXED_SUM = """template<class T> auto cpp_sum(const std::vector<T>& values) {
    using Out = std::conditional_t<std::is_integral_v<T>, std::common_type_t<long long, T>, T>;
    Out result{};
    for (const auto& item : values) result += item;
    return result;
}
"""

_STOCK_MIXED_MEMBER_SUM = """template<class T> auto cpp_member_sum(const std::vector<T>& values) {
    return cpp_sum(values);
}
"""

# Mirrors kuma.hpp input for the stock scalar types and their tuples.
# Optional providers extend this reader for pairs, Point and fixed-modulus modint.
_STOCK_READ = """template<class T> T read();
template<class T> struct kuma_gen_input {
    static T run() {
        T value = ::rd<T>();
        if (std::cin.fail() || std::cin.bad())
            throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
        return value;
    }
};
template<class... Ts> struct kuma_gen_input<std::tuple<Ts...>> {
    static std::tuple<Ts...> run() { return {read<Ts>()...}; }
};
template<class T> T read() { return kuma_gen_input<T>::run(); }
"""

_STOCK_CHECK_INPUT = """inline void check_input() {
    if (std::cin.fail() || std::cin.bad())
        throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
}
"""

_STOCK_PAIR_READ = """template<class A, class B> struct kuma_gen_input<std::pair<A, B>> {
    static std::pair<A, B> run() { return {read<A>(), read<B>()}; }
};
"""

_STOCK_ARRAY_READ = """template<class T, std::size_t N> struct kuma_gen_input<std::array<T, N>> {
    static std::array<T, N> run() {
        std::array<T, N> value{};
        for (auto& element : value) element = read<T>();
        return value;
    }
};
"""

_STOCK_OPTIONAL_READ = """template<class T> struct kuma_gen_input<std::optional<T>> {
    static std::optional<T> run() { return std::optional<T>(std::in_place, read<T>()); }
};
"""

_STOCK_READ_ALL = """template<class T> std::vector<T> read_all() {
    std::vector<T> result;
    while (true) {
        std::cin >> std::ws;
        if (std::cin.bad()) throw std::runtime_error("input failed");
        if (std::cin.eof()) break;
        check_input();
        result.push_back(read<T>());
    }
    return result;
}
"""

_STOCK_UNSIGNED_READ = """template<class T>
    requires (std::same_as<T, unsigned int> || std::same_as<T, unsigned long long> || std::same_as<T, ::u128>)
struct kuma_gen_input<T> {
    static T run() { return read_checked_unsigned<T>(); }
};
"""

_STOCK_LD_READ = """template<> struct kuma_gen_input<long double> {
    static long double run() { return read_checked_ld(); }
};
"""

# Point exposes its coordinates in input order through ADL.
_STOCK_POINT_READ = """template<class T> requires requires(T& value) { kuma_fields(value); }
struct kuma_gen_input<T> {
    static T run() {
        T value{};
        std::apply([](auto&... fields) {
            ((fields = read<std::remove_cvref_t<decltype(fields)>>()), ...);
        }, kuma_fields(value));
        return value;
    }
};
"""

_STOCK_FIXED_MODINT_READ = """#ifdef AC_HAS_ACL
template<int Modulus> struct kuma_gen_input<::atcoder::static_modint<Modulus>> {
    static ::atcoder::static_modint<Modulus> run() {
        const long long value = read<long long>();
        // Formatted extraction accepts a prefix; fixed modint requires the whole token.
        const auto next = std::cin.rdbuf()->sgetc();
        using Traits = std::char_traits<char>;
        if (!Traits::eq_int_type(next, Traits::eof()) &&
            !std::use_facet<std::ctype<char>>(std::cin.getloc()).is(
                std::ctype_base::space, Traits::to_char_type(next))) {
            std::cin.setstate(std::ios::failbit);
            throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
        }
        return ::atcoder::static_modint<Modulus>(value);
    }
};
#endif
"""

_STOCK_INPUT_DIMENSION = """template<class I> int checked_input_dimension(const I& n) {
    if constexpr ((!std::integral<I> && !std::same_as<I, __int128>
                   && !std::same_as<I, unsigned __int128>) || std::same_as<I, bool>) {
        throw std::runtime_error("input dimension must have an integer type other than bool");
    } else {
        if constexpr (std::numeric_limits<I>::is_signed)
            if (n < 0) throw std::runtime_error("input dimension must be between 0 and INT_MAX");
        if constexpr (std::numeric_limits<I>::digits > std::numeric_limits<int>::digits)
            if (n > static_cast<I>(std::numeric_limits<int>::max()))
                throw std::runtime_error("input dimension must be between 0 and INT_MAX");
        return static_cast<int>(n);
    }
}
"""

_STOCK_VECTOR = """template<class T> std::vector<T> read_vec(int size) {
    if (static_cast<std::size_t>(size) > std::vector<T>{}.max_size())
        throw std::runtime_error("input vector exceeds max_size");
    if (size == 0) return {};
    std::vector<T> values;
    values.reserve(size);
    for (int i = 0; i < size; ++i) values.push_back(read<T>());
    return values;
}
"""

_STOCK_MATRIX = """template<class H, class W>
std::pair<int, int> checked_input_shape(const std::pair<H, W>& shape) {
    return {checked_input_dimension(shape.first), checked_input_dimension(shape.second)};
}
template<class T>
std::vector<std::vector<T>> read_mat(int height, int width) {
    const auto rows = static_cast<std::size_t>(height);
    const auto cols = static_cast<std::size_t>(width);
    const auto element_limit = std::vector<T>{}.max_size();
    if (rows > std::vector<std::vector<T>>{}.max_size() || cols > element_limit)
        throw std::runtime_error("input matrix dimension exceeds max_size");
    if (cols != 0 && rows > std::numeric_limits<std::size_t>::max() / cols)
        throw std::runtime_error("input matrix size overflows size_t");
    if (rows * cols > element_limit)
        throw std::runtime_error("input matrix exceeds max_size");
    if (height == 0 || width == 0) return std::vector<std::vector<T>>(rows);
    std::vector<std::vector<T>> values;
    values.reserve(rows);
    for (int i = 0; i < height; ++i) values.push_back(read_vec<T>(width));
    return values;
}
"""


_STOCK_INDEX = """template<class C>
decltype(auto) checked_index(C&& container, __int128 index) {
    const __int128 length = static_cast<__int128>(container.size());
    if (index < 0) index += length;
    if (index < 0 || index >= length) throw std::runtime_error("index out of range");
    return std::forward<C>(container)[static_cast<std::size_t>(index)];
}
template<class C, class I> requires std::same_as<I, ::u128>
decltype(auto) checked_index(C&& container, I index) {
    if (index >= container.size()) throw std::out_of_range("index out of range");
    return std::forward<C>(container)[static_cast<std::size_t>(index)];
}
"""

_STOCK_VECTOR_INDEX = """template<class I>
std::size_t checked_vector_index(I index, std::size_t size, bool allow_end,
                                 const char* bounds_error = "vector index out of range") {
    if constexpr ((!std::integral<I> && !std::same_as<I, __int128>
                   && !std::same_as<I, unsigned __int128>) || std::same_as<I, bool>) {
        throw std::invalid_argument("vector index must have an integer type other than bool");
    } else {
        if constexpr (std::numeric_limits<I>::is_signed) {
            if (index < 0) throw std::out_of_range(bounds_error);
        }
        if constexpr (std::numeric_limits<I>::digits > std::numeric_limits<std::size_t>::digits) {
            if (index > static_cast<I>(std::numeric_limits<std::size_t>::max()))
                throw std::out_of_range(bounds_error);
        }
        const auto offset = static_cast<std::size_t>(index);
        if (offset > size || (!allow_end && offset == size))
            throw std::out_of_range(bounds_error);
        return offset;
    }
}
"""

_STOCK_UNSIGNED_CAST = """template<class T, class V>
T checked_unsigned_cast(V value) {
    if constexpr (std::same_as<V, ::i128>) {
        if (value < 0) throw std::overflow_error("unsigned integer: result out of range");
    }
    if (static_cast<::u128>(value) > std::numeric_limits<T>::max())
        throw std::overflow_error("unsigned integer: result out of range");
    return static_cast<T>(value);
}
"""


# Exact print behavior for the profile's scalar types and vectors.
_STOCK_OUTPUT = r"""struct PrintOptions {
    std::string sep = " ";
    std::string row_sep = "\n";
    std::string end = "\n";
    bool flush = false;
};
template<class T>
void kuma_gen_write(const T& value, const PrintOptions&) {
    if constexpr (std::is_same_v<T, bool>) {
        std::cout << (value ? "true" : "false");
    } else if constexpr (std::is_floating_point_v<T>) {
        const auto previous_precision = std::cout.precision();
        try {
            std::cout << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
        } catch (...) {
            std::cout.precision(previous_precision);
            throw;
        }
        std::cout.precision(previous_precision);
    } else {
        std::cout << value;
    }
}
"""

_STOCK_TUPLE_PRINT = """template<class T>
    requires (::ac_detail::io::is_pair_v<T> || ::ac_detail::io::is_tuple_v<T>)
void kuma_gen_write(const T& value, const PrintOptions& options) {
    bool first = true;
    std::apply([&](const auto&... fields) {
        auto emit = [&](const auto& field) {
            if (!first) std::cout << options.sep;
            first = false;
            kuma_gen_write(field, options);
        };
        (emit(fields), ...);
    }, value);
}
"""

_STOCK_VECTOR_PRINT = """template<class T>
void kuma_gen_write(const std::vector<T>& values, const PrintOptions& options) {
    const auto& separator = (::ac_detail::io::is_pair_v<T> || ::ac_detail::io::is_tuple_v<T>)
        ? options.row_sep : options.sep;
    bool first = true;
    for (const auto& value : values) {
        if (!first && !std::is_same_v<T, char>) std::cout << separator;
        first = false;
        if constexpr (std::is_same_v<T, bool>) kuma_gen_write(static_cast<bool>(value), options);
        else kuma_gen_write(value, options);
    }
}
"""

_STOCK_MATRIX_PRINT = """template<class T>
void kuma_gen_write(const std::vector<std::vector<T>>& rows, const PrintOptions& options) {
    bool first = true;
    for (const auto& row : rows) {
        if (!first) std::cout << options.row_sep;
        first = false;
        kuma_gen_write(row, options);
    }
}
"""

_STOCK_MAP_PRINT = """template<class Key, class Value, class Compare, class Allocator>
void kuma_gen_write(const std::map<Key, Value, Compare, Allocator>& entries, const PrintOptions& options) {
    bool first = true;
    for (const auto& entry : entries) {
        if (!first) std::cout << options.row_sep;
        first = false;
        kuma_gen_write(entry, options);
    }
}
"""

_STOCK_BOOL_PROXY_PRINT = """inline void kuma_gen_write(std::vector<bool>::reference value,
                           const PrintOptions& options) {
    kuma_gen_write(static_cast<bool>(value), options);
}
"""

_STOCK_PRINT = """template<class... Ts>
void print(const PrintOptions& options, const Ts&... values) {
    bool first = true;
    auto emit = [&](const auto& value) {
        if (!first) std::cout << options.sep;
        first = false;
        kuma_gen_write(value, options);
    };
    (emit(values), ...);
    std::cout << options.end;
    if (options.flush) std::cout.flush();
}
"""


CPP_WIDE_INTEGER_SUM = """
namespace kuma_rt {
class WideIntegerSum {
    friend struct WideIntegerSumHash;
    u128 low_ = 0;
    std::int64_t high_ = 0;
    WideIntegerSum(u128 low, std::int64_t high) : low_(low), high_(high) {}
public:
    WideIntegerSum() = default;
    template<class T>
    explicit WideIntegerSum(T value) : low_(static_cast<u128>(value)) {
        if constexpr (std::signed_integral<T> || std::same_as<T, i128>)
            if (value < 0) high_ = -1;
    }
    static WideIntegerSum update_limit() { return {~u128{}, (std::int64_t{1} << 31) - 1}; }
    WideIntegerSum& operator+=(WideIntegerSum other) {
        const u128 old = low_;
        low_ += other.low_;
        high_ += other.high_ + (low_ < old);
        return *this;
    }
    WideIntegerSum& operator-=(WideIntegerSum other) {
        const u128 old = low_;
        low_ -= other.low_;
        high_ -= other.high_ + (low_ > old);
        return *this;
    }
    friend WideIntegerSum operator+(WideIntegerSum a, WideIntegerSum b) { return a += b; }
    friend WideIntegerSum operator-(WideIntegerSum a, WideIntegerSum b) { return a -= b; }
    WideIntegerSum operator-() const { return WideIntegerSum{} - *this; }
    bool is_zero() const { return low_ == 0 && high_ == 0; }
    bool is_negative() const { return high_ < 0; }
    friend bool operator==(const WideIntegerSum&, const WideIntegerSum&) = default;
    friend auto operator<=>(WideIntegerSum a, WideIntegerSum b) {
        return a.high_ == b.high_ ? a.low_ <=> b.low_ : a.high_ <=> b.high_;
    }
    WideIntegerSum scaled(int n) const {
        const u128 low_product = static_cast<u128>(static_cast<std::uint64_t>(low_)) * n;
        const u128 high_product = (low_ >> 64) * n + (low_product >> 64);
        return {(high_product << 64) | static_cast<std::uint64_t>(low_product),
                high_ * n + static_cast<std::int64_t>(high_product >> 64)};
    }
    template<class T>
    T value(const char* error) const {
        const auto result = static_cast<T>(low_);
        std::int64_t sign = 0;
        if constexpr (std::same_as<T, i128>) if (result < 0) sign = -1;
        if (high_ != sign) throw std::overflow_error(error);
        return result;
    }
};

}
"""
CPP_WIDE_SUM_COUNTS = """
namespace kuma_rt {
struct WideIntegerSumHash {
    std::size_t operator()(const WideIntegerSum& sum) const {
        return ::ac_detail::memo_tuple_hash<>{}(std::tuple{
            static_cast<std::uint64_t>(sum.low_),
            static_cast<std::uint64_t>(sum.low_ >> 64), sum.high_});
    }
};

template<bool Subarrays, class Range, class Target>
long long count_wide_sums(const Range& values, Target target) {
    std::unordered_map<WideIntegerSum, long long, WideIntegerSumHash> frequencies;
    WideIntegerSum prefix;
    if constexpr (Subarrays) frequencies.emplace(prefix, 1);
    const WideIntegerSum goal(target);
    long long count = 0;
    for (const auto value : values) {
        WideIntegerSum key(value);
        if constexpr (Subarrays) {
            prefix += key;
            key = prefix;
        }
        const auto match = Subarrays ? key - goal : goal - key;
        const auto found = frequencies.find(match);
        if (found != frequencies.end()) count += found->second;
        ++frequencies[key];
    }
    return count;
}
}
"""
CPP_WIDE_DIJKSTRA = """
namespace kuma_rt {
template<class Distance, class Cost, class Sources>
auto wide_dijkstra(const ::ac_graph_detail::CheckedGraphAs<Cost>& graph, const Sources& sources,
                   std::optional<Distance> bound = std::nullopt) {
    if (bound && *bound <= 0) throw std::invalid_argument("shortest_path: inf must be positive");
    for (const auto& edge : graph.native().edges)
        if (edge.cost < 0) throw std::invalid_argument("dijkstra: expected non-negative weights");
    const auto starts = ::ac_graph_detail::checked_path_sources(sources, graph.size());
    // A shortest path can be chosen simple; even one extra edge fits below 2^159 - 1.
    const auto inf = WideIntegerSum::update_limit();
    auto paths = ::ac_graph_detail::dijkstra_with_distance(graph.native(), starts, inf);
    if (bound)
        for (const auto& distance : paths.dist)
            if (distance != inf && distance >= WideIntegerSum(*bound))
                throw std::overflow_error("shortest_path: a reachable distance is not below inf");
    return ::ac_graph_detail::CheckedShortestPathAs<Distance, WideIntegerSum>(std::move(paths));
}

template<class Distance, bool WithPath, class Target = int>
auto wide_dijkstra_alias(const auto& graph, auto source, Target target = 0) {
    using ::ac_graph_detail::checked_distance_vertex;
    const int start = checked_distance_vertex(source, graph.size(),
        WithPath ? "dijkstra_path: invalid source" : "dijkstra_dist: invalid source");
    if constexpr (WithPath) target = checked_distance_vertex(target, graph.size(), "dijkstra_path: invalid target");
    const auto paths = wide_dijkstra<Distance>(graph, start);
    if constexpr (WithPath) return paths.path_to(static_cast<int>(target));
    else if constexpr (std::same_as<Distance, u128>) return paths.distances();
    else {
        std::vector<Distance> out;
        out.reserve(paths.size());
        for (int v = 0; v < paths.size(); ++v) {
            const auto [found, distance] = paths.distance(v);
            out.push_back(found ? distance : -1);
        }
        return out;
    }
}
}
"""
CPP_WIDE_RANGE_ADD = """#ifdef AC_HAS_ACL
namespace kuma_rt {
template<class T, int Mode>
class WideRangeAdd {
    using Wide = WideIntegerSum;
    // At most 2^32 - 1 updates of up to 128 bits and 2^29 elements keep all
    // sums, scaled deltas, and stored values within signed 192 bits.
    static constexpr int max_size = 1 << 29;
    mutable ::ac_detail::algorithm::range_add_tree<Wide, Mode> tree_;
    std::uint32_t updates_ = 0;
    static int length(long long n) {
        if (n < 0 || n > max_size) throw std::length_error("range_add: invalid size");
        return static_cast<int>(n);
    }
    template<class Input>
    static std::vector<Wide> widen(const std::vector<Input>& input) {
        if (input.size() > static_cast<std::size_t>(max_size))
            throw std::length_error("range_add: invalid size");
        return std::vector<Wide>(input.begin(), input.end());
    }
    int index(long long i) const {
        if (i < 0 || i >= size()) throw std::out_of_range("range_add: invalid index");
        return static_cast<int>(i);
    }
    static T narrow(Wide value) {
        if constexpr (std::same_as<T, i128>) return value.value<i128>("range_add: result does not fit i128");
        else {
            constexpr auto error = std::same_as<T, u128> ? "range_add: result does not fit u128" :
                std::same_as<T, unsigned int> ? "range_add: result does not fit u32" : "range_add: result does not fit u64";
            const auto result = value.value<u128>(error);
            if (result > std::numeric_limits<T>::max()) throw std::overflow_error(error);
            return static_cast<T>(result);
        }
    }
    void interval(long long l, long long r) const {
        if (l < 0 || r < l || r > size()) throw std::out_of_range("range_add: invalid interval");
    }
    T query(long long l, long long r) const {
        interval(l, r);
        if constexpr (Mode != 0)
            if (l == r) throw std::out_of_range("range_add: empty interval");
        return narrow(tree_.prod(static_cast<int>(l), static_cast<int>(r)));
    }
public:
    explicit WideRangeAdd(long long n) : tree_(std::vector<Wide>(length(n))) {}
    template<class Input>
    explicit WideRangeAdd(const std::vector<Input>& input) : tree_(widen(input)) {}
    int size() const { return tree_.size(); }
    T get(long long i) const { return narrow(tree_.get(index(i))); }
    void set(long long i, T value) { tree_.set(index(i), Wide(value)); }
    template<class Delta>
    void add(long long l, long long r, Delta delta) {
        interval(l, r);
        if (l == r || delta == 0) return;
        if (updates_ == std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("range_add: too many updates");
        ++updates_;
        tree_.apply(static_cast<int>(l), static_cast<int>(r), Wide(delta));
    }
    T sum(long long l, long long r) const requires (Mode == 0) { return query(l, r); }
    T min(long long l, long long r) const requires (Mode == 1) { return query(l, r); }
    T max(long long l, long long r) const requires (Mode == 2) { return query(l, r); }
    T all_prod() const {
        if constexpr (Mode != 0)
            if (size() == 0) throw std::out_of_range("range_add: empty interval");
        return narrow(tree_.all_prod());
    }
};
}
#endif
"""
CPP_WIDE_FENWICK = """namespace ac_detail::algorithm {
template<>
struct FenwickIndexProduct<::kuma_rt::WideIntegerSum> {
    static auto multiply(const ::kuma_rt::WideIntegerSum& value, int width) {
        return value.scaled(width);
    }
};
}
namespace kuma_rt {
template<class T, bool Ranged>
class WideFenwick {
    using Wide = WideIntegerSum;
    std::conditional_t<Ranged, ::RangeFenwick<Wide>, ::Fenwick<Wide>> tree_;
    Wide used_{};
    static int length(std::size_t size) {
        if (size >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::length_error("fenwick: size too large");
        return static_cast<int>(size);
    }
    static T narrow(Wide result) {
        return result.value<T>(std::same_as<T, i128> ? "fenwick: result does not fit in i128" :
                                                     "fenwick: result does not fit in u128");
    }
    void update(int left, int right, Wide delta) {
        if (left == right || delta.is_zero()) return;
        const auto magnitude = delta.is_negative() ? -delta : delta;
        // Fenwick cells hold sums of distinct events. A range update contributes
        // at most |delta| * size to any intercept sum, even with both endpoints.
        if (Wide::update_limit() - used_ < magnitude)
            throw std::overflow_error("fenwick: internal update magnitude exceeded");
        if constexpr (Ranged) tree_.add(left, right, delta);
        else tree_.add(left, delta);
        used_ += magnitude;
    }
public:
    WideFenwick() = default;
    explicit WideFenwick(int size) : tree_(size) {}
    explicit WideFenwick(const std::vector<T>& values) : tree_(length(values.size())) {
        for (int i = 0; i < size(); ++i) update(i, i + 1, Wide(values[i]));
    }
    int size() const { return tree_.size(); }
    T get(int index) const { return narrow(tree_.get(index)); }
    T sum(int right) const { return narrow(tree_.sum(right)); }
    T sum(int left, int right) const { return narrow(tree_.sum(left, right)); }
    T total() const { return narrow(tree_.total()); }
    void add(int index, T delta) requires (!Ranged) { update(index, index + 1, Wide(delta)); }
    void add(int left, int right, T delta) requires (Ranged) { update(left, right, Wide(delta)); }
    void set(int index, T value) { update(index, index + 1, Wide(value) - tree_.get(index)); }
    int lower_bound_prefix(T target) const requires (!Ranged) { return tree_.lower_bound_prefix(Wide(target)); }
};
}
"""


CPP_CHECKED_ABS = """template<class T>
T kuma_gen_abs(T value) {
    if (value >= 0) return value;
    T result;
    if (__builtin_sub_overflow(0, value, &result))
        throw std::overflow_error("abs: result out of range");
    return result;
}
"""


class RuntimeFeature(Enum):
    SPLIT_STRING_SEPARATOR = auto()
    JOIN_STRINGS = auto()
    REPLACE_ALL = auto()
    COUNT_SUBSTR = auto()
    PARTITION_TEXT = auto()
    EXPAND_AT = auto()
    MIXED_EXPAND_AT = auto()
    CHECKED_ABS = auto()
    POWER = auto()
    RECTANGLES = auto()
    WIDE_INTEGER_SUM = auto()
    WIDE_SUM_COUNTS = auto()
    WIDE_DIJKSTRA = auto()
    WIDE_RANGE_ADD = auto()
    WIDE_FENWICK = auto()
    GRID_DISTANCE = auto()
    AXIS_SUM = auto()
    AXIS_EXTREME = auto()
    REVERSE_INDEX = auto()
    MIXED_INDEX_INSERT_RANGE = auto()
    CHECKED_ITERATOR = auto()
    ITERATOR_RETREAT = auto()
    ITERATOR_REFERENCE = auto()
    ITERATOR_BASE = auto()
    ITERATOR_ASSIGN = auto()
    ITERATOR_SHIFT = auto()
    ITERATOR_DISTANCE = auto()
    ITERATOR_ORDER = auto()
    ITERATOR_FROM_INDEX = auto()
    ITERATOR_TO_INDEX = auto()
    MIXED_ORDERED_SUBSEQUENCE = auto()
    OUTPUT_SPREAD = auto()
    STOCK_INIT = auto()
    STOCK_READ = auto()
    STOCK_CHECK_INPUT = auto()
    STOCK_PAIR_READ = auto()
    STOCK_ARRAY_READ = auto()
    STOCK_OPTIONAL_READ = auto()
    STOCK_READ_ALL = auto()
    STOCK_LINEAR_CONTAINER_READ = auto()
    STOCK_ASSOCIATIVE_READ = auto()
    STOCK_UNSIGNED_READ = auto()
    STOCK_LD_READ = auto()
    STOCK_POINT_READ = auto()
    STOCK_FIXED_MODINT_READ = auto()
    STOCK_VECTOR = auto()
    STOCK_INPUT_DIMENSION = auto()
    STOCK_MATRIX = auto()
    STOCK_RANGE_BOUND = auto()
    STOCK_MIXED_SUM = auto()
    STOCK_MIXED_MEMBER_SUM = auto()
    STOCK_INDEX = auto()
    STOCK_VECTOR_INDEX = auto()
    STOCK_UNSIGNED_CAST = auto()
    STOCK_OUTPUT = auto()
    STOCK_TUPLE_PRINT = auto()
    STOCK_VECTOR_PRINT = auto()
    STOCK_MATRIX_PRINT = auto()
    STOCK_MAP_PRINT = auto()
    STOCK_BOOL_PROXY_PRINT = auto()
    STOCK_PRINT = auto()
    HEAP_ORDER = auto()
    HEAP_BATCH = auto()
    SETPQ = auto()
    INTEGRAL_CAST = auto()
    INTEGER_RANGE = auto()
    ENUMERATE_VIEW = auto()
    ZIP_VIEW = auto()
    PRODUCT_VIEW = auto()
    WINDOWS_VIEW = auto()
    VIEW_LENGTH = auto()
    ENUMERATE_START = auto()
    EAGER_ENUMERATE = auto()
    EAGER_ZIP = auto()
    ZIP_LONGEST = auto()
    SLICE_BOUNDS = auto()
    SLICE_COPY = auto()
    SLICE_ASSIGNMENT = auto()
    RANGE_SLICE = auto()
    VIEW_SLICE = auto()
    MIXED_SLICE_COPY = auto()
    SORTED_LIST = auto()
    SORTED_LIST_SLICE = auto()


STOCK_HELPER_FEATURES = {
    "read": RuntimeFeature.STOCK_READ,
    "check_input": RuntimeFeature.STOCK_CHECK_INPUT,
    "read_vec": RuntimeFeature.STOCK_VECTOR,
    "checked_input_dimension": RuntimeFeature.STOCK_INPUT_DIMENSION,
    "read_mat": RuntimeFeature.STOCK_MATRIX,
    "read_all": RuntimeFeature.STOCK_READ_ALL,
    "checked_input_shape": RuntimeFeature.STOCK_MATRIX,
    "print": RuntimeFeature.STOCK_PRINT,
    "PrintOptions": RuntimeFeature.STOCK_PRINT,
    "range_bound": RuntimeFeature.STOCK_RANGE_BOUND,
    "cpp_sum": RuntimeFeature.STOCK_MIXED_SUM,
    "cpp_member_sum": RuntimeFeature.STOCK_MIXED_MEMBER_SUM,
    "checked_vector_index": RuntimeFeature.STOCK_VECTOR_INDEX,
    "checked_unsigned_cast": RuntimeFeature.STOCK_UNSIGNED_CAST,
    "enumerate": RuntimeFeature.EAGER_ENUMERATE,
    "zip": RuntimeFeature.EAGER_ZIP,
    "cpp_sequence_slice": RuntimeFeature.MIXED_SLICE_COPY,
    "CppSliceRequest": RuntimeFeature.MIXED_SLICE_COPY,
    "cpp_slice_bound": RuntimeFeature.MIXED_SLICE_COPY,
    "SortedList": RuntimeFeature.SORTED_LIST,
    "sorted_key_capture": RuntimeFeature.SORTED_LIST,
}

SEQUENCE_VIEW_GUARDS = {
    RuntimeFeature.ENUMERATE_VIEW: "kuma_gen_without_enumerate_view",
    RuntimeFeature.ZIP_VIEW: "kuma_gen_without_zip_view",
    RuntimeFeature.PRODUCT_VIEW: "kuma_gen_without_product_view",
    RuntimeFeature.ENUMERATE_START: "kuma_gen_without_enumerate_start",
    RuntimeFeature.EAGER_ENUMERATE: "kuma_gen_without_eager_enumerate",
    RuntimeFeature.EAGER_ZIP: "kuma_gen_without_eager_zip",
    RuntimeFeature.ZIP_LONGEST: "kuma_gen_without_zip_longest",
}
SEQUENCE_VIEW_FEATURES = SEQUENCE_VIEW_GUARDS.keys() | {RuntimeFeature.VIEW_LENGTH}


def sequence_view_include(features: set[RuntimeFeature]) -> str:
    if RuntimeFeature.VIEW_SLICE in features:
        features = features | {RuntimeFeature.VIEW_LENGTH}
    if not features & SEQUENCE_VIEW_FEATURES:
        return ""
    omitted = [guard for feature, guard in SEQUENCE_VIEW_GUARDS.items() if feature not in features]
    return ("".join(f"#define {guard}\n" for guard in omitted)
            + '#include "kuma_sequence_views.hpp"\n'
            + "".join(f"#undef {guard}\n" for guard in reversed(omitted)))


SLICE_GUARDS = {
    RuntimeFeature.SLICE_COPY: "kuma_gen_without_slice_copy",
    RuntimeFeature.SLICE_ASSIGNMENT: "kuma_gen_without_slice_assignment",
    RuntimeFeature.RANGE_SLICE: "kuma_gen_without_range_slice",
    RuntimeFeature.VIEW_SLICE: "kuma_gen_without_view_slice",
    RuntimeFeature.MIXED_SLICE_COPY: "kuma_gen_without_mixed_slice",
    RuntimeFeature.SORTED_LIST_SLICE: "kuma_gen_without_sorted_list_slice",
}
SLICE_FEATURES = SLICE_GUARDS.keys() | {RuntimeFeature.SLICE_BOUNDS}


def slice_include(features: set[RuntimeFeature]) -> str:
    if not features & SLICE_FEATURES:
        return ""
    if features & {RuntimeFeature.MIXED_SLICE_COPY, RuntimeFeature.SORTED_LIST_SLICE}:
        features = features | {RuntimeFeature.SLICE_COPY}
    omitted = [guard for feature, guard in SLICE_GUARDS.items() if feature not in features]
    return ("".join(f"#define {guard}\n" for guard in omitted)
            + '#include "kuma_slice.hpp"\n'
            + "".join(f"#undef {guard}\n" for guard in reversed(omitted)))


# Provider order is also the output order of independent features.
_FEATURES = {
    RuntimeFeature.SPLIT_STRING_SEPARATOR: (CPP_SPLIT_STRING_SEPARATOR, ()),
    RuntimeFeature.JOIN_STRINGS: (CPP_JOIN_STRINGS, ()),
    RuntimeFeature.REPLACE_ALL: (CPP_REPLACE_ALL, ()),
    RuntimeFeature.COUNT_SUBSTR: (CPP_COUNT_SUBSTR, ()),
    RuntimeFeature.PARTITION_TEXT: (CPP_PARTITION_TEXT, ()),
    RuntimeFeature.EXPAND_AT: (CPP_EXPAND_AT, ()),
    RuntimeFeature.MIXED_EXPAND_AT: (CPP_MIXED_EXPAND_AT, (RuntimeFeature.EXPAND_AT,)),
    RuntimeFeature.CHECKED_ABS: (CPP_CHECKED_ABS, ()),
    RuntimeFeature.POWER: (CPP_POWER, ()),
    RuntimeFeature.RECTANGLES: (CPP_RECTANGLES, ()),
    RuntimeFeature.WIDE_INTEGER_SUM: (CPP_WIDE_INTEGER_SUM, ()),
    RuntimeFeature.WIDE_SUM_COUNTS: (CPP_WIDE_SUM_COUNTS, (RuntimeFeature.WIDE_INTEGER_SUM,)),
    RuntimeFeature.WIDE_DIJKSTRA: (CPP_WIDE_DIJKSTRA, (RuntimeFeature.WIDE_INTEGER_SUM,)),
    RuntimeFeature.WIDE_RANGE_ADD: (CPP_WIDE_RANGE_ADD, (RuntimeFeature.WIDE_INTEGER_SUM,)),
    RuntimeFeature.WIDE_FENWICK: (CPP_WIDE_FENWICK, (RuntimeFeature.WIDE_INTEGER_SUM,)),
    RuntimeFeature.GRID_DISTANCE: (CPP_GRID_BFS_DIST_IF, ()),
    RuntimeFeature.AXIS_SUM: (CPP_AXIS_SUM, ()),
    RuntimeFeature.AXIS_EXTREME: (CPP_AXIS_EXTREME, ()),
    RuntimeFeature.REVERSE_INDEX: (CPP_REVERSE_INDEX, ()),
    RuntimeFeature.MIXED_INDEX_INSERT_RANGE: (CPP_MIXED_INDEX_INSERT_RANGE, ()),
    RuntimeFeature.CHECKED_ITERATOR: (CPP_CHECKED_ITERATOR, ()),
    RuntimeFeature.ITERATOR_RETREAT: (CPP_ITERATOR_RETREAT, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_REFERENCE: (CPP_ITERATOR_REFERENCE, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_BASE: (CPP_ITERATOR_BASE, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_ASSIGN: (CPP_ITERATOR_ASSIGN, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_SHIFT: (CPP_ITERATOR_SHIFT, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_DISTANCE: (CPP_ITERATOR_DISTANCE, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_ORDER: (CPP_ITERATOR_ORDER, (RuntimeFeature.ITERATOR_DISTANCE,)),
    RuntimeFeature.ITERATOR_FROM_INDEX: (CPP_ITERATOR_FROM_INDEX, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.ITERATOR_TO_INDEX: (CPP_ITERATOR_TO_INDEX, (RuntimeFeature.CHECKED_ITERATOR,)),
    RuntimeFeature.MIXED_ORDERED_SUBSEQUENCE: (CPP_MIXED_ORDERED_SUBSEQUENCE, ()),
    RuntimeFeature.OUTPUT_SPREAD: (CPP_OUTPUT_ALIAS_SPREAD, ()),
    RuntimeFeature.STOCK_INIT: (_STOCK_INIT, ()),
    RuntimeFeature.STOCK_READ: (_STOCK_READ, ()),
    RuntimeFeature.STOCK_CHECK_INPUT: (_STOCK_CHECK_INPUT, ()),
    RuntimeFeature.STOCK_PAIR_READ: (_STOCK_PAIR_READ, (RuntimeFeature.STOCK_READ,)),
    RuntimeFeature.STOCK_ARRAY_READ: (_STOCK_ARRAY_READ, (RuntimeFeature.STOCK_READ,)),
    RuntimeFeature.STOCK_OPTIONAL_READ: (_STOCK_OPTIONAL_READ, (RuntimeFeature.STOCK_READ,)),
    RuntimeFeature.STOCK_READ_ALL: (_STOCK_READ_ALL, (RuntimeFeature.STOCK_READ, RuntimeFeature.STOCK_CHECK_INPUT)),
    RuntimeFeature.STOCK_UNSIGNED_READ: (_STOCK_UNSIGNED_READ, (RuntimeFeature.STOCK_READ, RuntimeFeature.STOCK_CHECK_INPUT)),
    RuntimeFeature.STOCK_LD_READ: (_STOCK_LD_READ, (RuntimeFeature.STOCK_READ, RuntimeFeature.STOCK_CHECK_INPUT)),
    RuntimeFeature.STOCK_POINT_READ: (_STOCK_POINT_READ, (RuntimeFeature.STOCK_READ,)),
    RuntimeFeature.STOCK_FIXED_MODINT_READ: (_STOCK_FIXED_MODINT_READ, (RuntimeFeature.STOCK_READ,)),
    RuntimeFeature.STOCK_INPUT_DIMENSION: (_STOCK_INPUT_DIMENSION, ()),
    RuntimeFeature.STOCK_VECTOR: (_STOCK_VECTOR, (RuntimeFeature.STOCK_READ, RuntimeFeature.STOCK_INPUT_DIMENSION)),
    RuntimeFeature.STOCK_MATRIX: (_STOCK_MATRIX, (RuntimeFeature.STOCK_VECTOR,)),
    RuntimeFeature.STOCK_RANGE_BOUND: (_STOCK_RANGE_BOUND, ()),
    RuntimeFeature.STOCK_MIXED_SUM: (_STOCK_MIXED_SUM, ()),
    RuntimeFeature.STOCK_MIXED_MEMBER_SUM: (_STOCK_MIXED_MEMBER_SUM, (RuntimeFeature.STOCK_MIXED_SUM,)),
    RuntimeFeature.STOCK_INDEX: (_STOCK_INDEX, ()),
    RuntimeFeature.STOCK_VECTOR_INDEX: (_STOCK_VECTOR_INDEX, ()),
    RuntimeFeature.STOCK_UNSIGNED_CAST: (_STOCK_UNSIGNED_CAST, ()),
    RuntimeFeature.STOCK_OUTPUT: (_STOCK_OUTPUT, ()),
    RuntimeFeature.STOCK_TUPLE_PRINT: (_STOCK_TUPLE_PRINT, (RuntimeFeature.STOCK_OUTPUT,)),
    RuntimeFeature.STOCK_VECTOR_PRINT: (_STOCK_VECTOR_PRINT, (RuntimeFeature.STOCK_OUTPUT,)),
    RuntimeFeature.STOCK_MATRIX_PRINT: (_STOCK_MATRIX_PRINT, (RuntimeFeature.STOCK_VECTOR_PRINT,)),
    RuntimeFeature.STOCK_MAP_PRINT: (_STOCK_MAP_PRINT, (RuntimeFeature.STOCK_TUPLE_PRINT,)),
    RuntimeFeature.STOCK_BOOL_PROXY_PRINT: (_STOCK_BOOL_PROXY_PRINT, (RuntimeFeature.STOCK_OUTPUT,)),
    RuntimeFeature.STOCK_PRINT: (_STOCK_PRINT, (RuntimeFeature.STOCK_VECTOR_PRINT,)),
}


def runtime_parts(requested: set[RuntimeFeature]) -> list[str]:
    """Emit existing providers once, putting each dependency before its user."""
    parts = []
    emitted = set()

    def emit(feature: RuntimeFeature) -> None:
        if feature in emitted:
            return
        source, dependencies = _FEATURES[feature]
        for dependency in dependencies:
            emit(dependency)
        parts.append(source)
        emitted.add(feature)

    for feature in _FEATURES:
        if feature in requested:
            emit(feature)
    return parts
