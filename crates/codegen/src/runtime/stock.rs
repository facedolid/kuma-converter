//! C++23 fragments from the Kuma v2 converter at 5b2b54bf3.
//! tools/kuma/runtime.py _STOCK_* with the standalone substitutions from
//! scripts/kuma_v2_runtime.py, followed by individual PROVIDERS entries.
//! Stored verbatim so no compiler frontend is needed at build or run time.

// Point reader from the v2 oracle cbcc10def, using ADL for field order.
pub(super) const POINT_READ: &str = r#"template<class T> requires requires(T& value) { kuma_fields(value); }
struct kuma_gen_input<T> {
    static T run() {
        T value{};
        std::apply([](auto&... fields) {
            ((fields = read<std::remove_cvref_t<decltype(fields)>>()), ...);
        }, kuma_fields(value));
        return value;
    }
};
"#;

// scripts/kuma_v2_runtime.py at cbcc10def.
pub(super) const SPLIT_WORDS: &str = r#"inline std::vector<std::string> split_words(std::string_view text) {
    std::istringstream input{std::string(text)};
    std::vector<std::string> words;
    for (std::string word; input >> word;) words.push_back(std::move(word));
    return words;
}
enum class split_edges { keep, trim_empty };
inline std::vector<std::string> split_words(std::string_view text, char separator,
                                            split_edges edges = split_edges::keep) {
    if (edges == split_edges::trim_empty) {
        while (!text.empty() && text.front() == separator) text.remove_prefix(1);
        while (!text.empty() && text.back() == separator) text.remove_suffix(1);
        if (text.empty()) return {};
    }
    std::vector<std::string> words;
    std::size_t first = 0;
    while (true) {
        const auto last = text.find(separator, first);
        words.emplace_back(text.substr(first, last - first));
        if (last == std::string_view::npos) return words;
        first = last + 1;
    }
}
"#;

pub(super) const INIT: &str = r#"inline void init() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cin >> std::noboolalpha;
}
"#;

pub(super) const READ: &str = r#"template<class T> T read();
template<class T> struct kuma_gen_input {
    static T run() {
        T value{};
        std::cin >> value;
        if (std::cin.fail() || std::cin.bad())
            throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
        return value;
    }
};
template<class... Ts> struct kuma_gen_input<std::tuple<Ts...>> {
    static std::tuple<Ts...> run() { return {read<Ts>()...}; }
};
template<class T> T read() { return kuma_gen_input<T>::run(); }
"#;

pub(super) const CHECK_INPUT: &str = r#"inline void check_input() {
    if (std::cin.fail() || std::cin.bad())
        throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
}
"#;

pub(super) const PAIR_READ: &str = r#"template<class A, class B> struct kuma_gen_input<std::pair<A, B>> {
    static std::pair<A, B> run() { return {read<A>(), read<B>()}; }
};
"#;

pub(super) const ARRAY_READ: &str = r#"template<class T, std::size_t N> struct kuma_gen_input<std::array<T, N>> {
    static std::array<T, N> run() {
        std::array<T, N> value{};
        for (auto& element : value) element = read<T>();
        return value;
    }
};
"#;

pub(super) const OPTIONAL_READ: &str = r#"template<class T> struct kuma_gen_input<std::optional<T>> {
    static std::optional<T> run() { return std::optional<T>(std::in_place, read<T>()); }
};
"#;

pub(super) const READ_ALL: &str = r#"template<class T> std::vector<T> read_all() {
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
"#;

pub(super) const INPUT_DIMENSION: &str = r#"template<class I> int checked_input_dimension(const I& n) {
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
"#;

pub(super) const RANGE_BOUND: &str = r#"template<class T> long long range_bound(T value) {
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
"#;

pub(super) const HAS_INDEX: &str = r#"
// Unlike checked_index, this guard never wraps a negative index.
template<class I>
concept guard_integer = !std::same_as<I, bool> &&
    (std::integral<I> || std::same_as<I, __int128> || std::same_as<I, unsigned __int128>);

template<class C>
concept guard_sequence = std::ranges::random_access_range<const C> &&
    requires(const C& c) { c.size(); c[std::size_t{}]; };

template<guard_sequence C, guard_integer I>
constexpr bool has_index(const C& sequence, I index) {
    if constexpr (std::is_signed_v<I> || std::same_as<I, __int128>) {
        if (index < 0) return false;
    }
    return static_cast<unsigned __int128>(index) <
           static_cast<unsigned __int128>(sequence.size());
}

template<guard_sequence C, guard_integer R, guard_integer I>
    requires guard_sequence<std::remove_cvref_t<decltype(std::declval<const C&>()[std::size_t{}])>>
constexpr bool has_index(const C& grid, R row, I column) {
    return ::kuma_rt::has_index(grid, row) &&
           ::kuma_rt::has_index(grid[static_cast<std::size_t>(row)], column);
}

"#;

pub(super) const INDEX: &str = r#"template<class C>
decltype(auto) checked_index(C&& container, __int128 index) {
    const __int128 length = static_cast<__int128>(container.size());
    if (index < 0) index += length;
    if (index < 0 || index >= length) throw std::runtime_error("index out of range");
    return std::forward<C>(container)[static_cast<std::size_t>(index)];
}
template<class C, class I> requires std::same_as<I, __uint128_t>
decltype(auto) checked_index(C&& container, I index) {
    if (index >= container.size()) throw std::out_of_range("index out of range");
    return std::forward<C>(container)[static_cast<std::size_t>(index)];
}
"#;

pub(super) const VECTOR_INDEX: &str = r#"template<class I>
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
"#;

pub(super) const UNSIGNED_CAST: &str = r#"template<class T, class V>
T checked_unsigned_cast(V value) {
    if constexpr (std::same_as<V, __int128>) {
        if (value < 0) throw std::overflow_error("unsigned integer: result out of range");
    }
    if (static_cast<__uint128_t>(value) > std::numeric_limits<T>::max())
        throw std::overflow_error("unsigned integer: result out of range");
    return static_cast<T>(value);
}
"#;

/// Specialize only compiler-owned stock templates, before adding providers.
/// The destination travels with the print options, including recursive writes.
pub(super) fn debug_writer(templates: &str) -> String {
    let mut out = templates
        .replace(
            "    bool flush = false;",
            "    bool flush = false;\n    std::ostream* output = &std::cout;",
        )
        .replace("const PrintOptions&)", "const PrintOptions& options)")
        .replace("std::cout <<", "(*options.output) <<")
        .replace("std::cout.", "options.output->")
        .replace("write_wide(std::cout,", "write_wide(*options.output,");
    out.push_str(
        r#"template<class... Ts>
void debug_print(PrintOptions options, const Ts&... values) {
    options.output = &std::cerr;
    ::kuma_rt::print(options, values...);
}
"#,
    );
    out
}

pub(super) const OUTPUT: &str = r#"struct PrintOptions {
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
"#;

pub(super) const TUPLE_PRINT: &str = r#"template<class T>
    requires (requires { typename std::tuple_size<T>::type; } && !requires { typename T::value_type; })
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
"#;

pub(super) const VECTOR_PRINT: &str = r#"template<class C> requires (std::ranges::range<const C> && !std::same_as<C, std::string>)
void kuma_gen_write(const C& values, const PrintOptions& options) {
    using T = typename C::value_type;
    const auto& separator = (requires { typename std::tuple_size<T>::type; } && !requires { typename T::value_type; })
        ? options.row_sep : options.sep;
    bool first = true;
    for (const auto& value : values) {
        if (!first && !std::is_same_v<T, char>) std::cout << separator;
        first = false;
        if constexpr (std::is_same_v<T, bool>) kuma_gen_write(static_cast<bool>(value), options);
        else kuma_gen_write(value, options);
    }
}
"#;

pub(super) const MATRIX_PRINT: &str = r#"template<class T>
void kuma_gen_write(const std::vector<std::vector<T>>& rows, const PrintOptions& options) {
    bool first = true;
    for (const auto& row : rows) {
        if (!first) std::cout << options.row_sep;
        first = false;
        kuma_gen_write(row, options);
    }
}
"#;

pub(super) const MAP_PRINT: &str = r#"template<class Key, class Value, class Compare, class Allocator>
void kuma_gen_write(const std::map<Key, Value, Compare, Allocator>& entries, const PrintOptions& options) {
    bool first = true;
    for (const auto& entry : entries) {
        if (!first) std::cout << options.row_sep;
        first = false;
        kuma_gen_write(entry, options);
    }
}
"#;

pub(super) const BOOL_PROXY_PRINT: &str = r#"inline void kuma_gen_write(std::vector<bool>::reference value,
                           const PrintOptions& options) {
    kuma_gen_write(static_cast<bool>(value), options);
}
"#;

pub(super) const PRINT: &str = r#"template<class... Ts>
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
"#;

pub(super) const MAP: &str = r#"template<class C, class F> auto map(const C& values, F callback) {
    using T = std::decay_t<decltype(callback(*std::begin(values)))>;
    std::vector<T> result;
    for (const auto& value : values) result.emplace_back(callback(value));
    return result;
}
"#;

pub(super) const FILTER: &str = r#"template<class C, class F> auto filter(const C& values, F callback) {
    using T = std::remove_cvref_t<decltype(*std::begin(values))>;
    std::vector<T> result;
    for (const auto& value : values) if (callback(value)) result.emplace_back(value);
    return result;
}
"#;

pub(super) const KUMA_REDUCE: &str = r#"template<bool Product, class T, class C, class Projection>
T kuma_reduce(const C& values, Projection&& project, const char* operation) {
    if constexpr (requires { std::begin(values); std::end(values); } && !std::same_as<C, std::string>) {
        T acc{};
        if constexpr (Product) acc = T(1);
        for (const auto& value : values) {
            const T next = kuma_reduce<Product, T>(value, project, operation);
            if constexpr (std::integral<T>) {
                const bool overflow = Product ? __builtin_mul_overflow(acc, next, &acc)
                                              : __builtin_add_overflow(acc, next, &acc);
                if (overflow) throw std::overflow_error(std::string(operation) +
                                                       ": result does not fit the element type");
            } else if constexpr (Product) acc *= next;
            else acc += next;
        }
        return acc;
    } else return std::invoke(project, values);
}
"#;

pub(super) const KUMA_SUM_CAST: &str = r#"template<class T, class Leaf> T kuma_sum_cast(const Leaf& value) {
    if constexpr (std::integral<T> && std::floating_point<Leaf>) {
        const auto integral = std::trunc(value);
        const auto upper = std::ldexp(Leaf{1}, std::numeric_limits<T>::digits);
        const auto lower = std::numeric_limits<T>::is_signed ? -upper : Leaf{0};
        if (!std::isfinite(integral) || integral < lower || integral >= upper)
            throw std::overflow_error("sum_as: leaf does not fit the requested type");
    } else if constexpr (std::integral<T> && std::integral<Leaf>) {
        T converted;
        if (__builtin_add_overflow(value, 0, &converted))
            throw std::overflow_error("sum_as: leaf does not fit the requested type");
        return converted;
    }
    return static_cast<T>(value);
}
"#;

pub(super) const FAST_IO: &str = r#"inline bool fast_io() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    return true;
}
"#;

pub(super) const ANSWER: &str = r#"template<bool Yes, bool Upper> bool answer(bool newline = true) {
    std::cout << (Upper ? (Yes ? "YES" : "NO") : (Yes ? "Yes" : "No"))
              << (newline ? '\n' : ' ');
    return true;
}
"#;

pub(super) const YN: &str = r#"inline bool YN(bool value, bool newline = true) {
    return value ? answer<true, false>(newline) : answer<false, false>(newline);
}
template<class C> requires std::ranges::range<const C>
bool YN(const C& values, bool newline = true) {
    for (const auto& value : values) YN(static_cast<bool>(value), newline);
    return true;
}
template<class... Ts> requires (sizeof...(Ts) >= 3)
bool YN(Ts... values) {
    (YN(static_cast<bool>(values)), ...);
    return true;
}
"#;

pub(super) const WINDOW_ROW_PRINT: &str = r#"template<class T>
void kuma_gen_write(std::span<const T> values, const PrintOptions& options) {
    bool first = true;
    for (const auto& value : values) {
        if (!first) std::cout << options.sep;
        first = false;
        kuma_gen_write(value, options);
    }
}
"#;

pub(super) const LD_READ: &str = r#"template<> struct kuma_gen_input<long double> {
    static long double run() { return read_checked_ld(); }
};
"#;

pub(super) const RUNS: &str = r#"template<class C> auto run_length_encode(const C& values) {
    using T = std::remove_cvref_t<decltype(*std::begin(values))>;
    std::vector<std::pair<T, int>> result;
    for (const auto& value : values) {
        if (result.empty() || result.back().first != value) result.emplace_back(value, 1);
        else ++result.back().second;
    }
    return result;
}
"#;

pub(super) const CHARS: &str = r#"template<class Pred> bool is_chars(std::string_view s, Pred pred) {
    if (s.empty()) return false;
    for (unsigned char c : s) if (!pred(c)) return false;
    return true;
}
"#;

pub(super) const RANGE_INDEX: &str = r#"template<class Index> int checked_range_index(Index index) {
    if (index > std::numeric_limits<int>::max())
        throw std::overflow_error("range index exceeds int maximum");
    return static_cast<int>(index);
}
"#;

pub(super) const DECIMAL_INPUT: &str = r#"inline bool parse_decimal(const std::string& s, std::size_t start,
                          unsigned __int128 limit, unsigned __int128& result) {
    if (start >= s.size()) return false;
    const auto cutoff = limit / 10;
    const auto last = static_cast<unsigned>(limit % 10);
    unsigned __int128 value = 0;
    for (std::size_t i = start; i < s.size(); ++i) {
        const auto digit = static_cast<unsigned>(s[i] - '0');
        if (digit > 9 || value > cutoff || (value == cutoff && digit > last)) return false;
        value = value * 10 + digit;
    }
    result = value;
    return true;
}
"#;

pub(super) const INTEGER_INPUT: &str = r#"template<class T>
    requires (std::unsigned_integral<T> && !std::same_as<T, bool> && !std::same_as<T, char>
              || std::same_as<T, __int128>)
struct kuma_gen_input<T> {
    static T run() {
        std::string s;
        std::cin >> s;
        check_input();
        const bool negative = std::same_as<T, __int128> && s.front() == '-';
        const std::size_t start = negative || s.front() == '+' ? 1 : 0;
        unsigned __int128 limit = std::numeric_limits<T>::max();
        if (negative) ++limit;
        unsigned __int128 value;
        if (!parse_decimal(s, start, limit, value)) {
            std::cin.setstate(std::ios::failbit);
            check_input();
        }
        if (negative && value) return -static_cast<__int128>(value - 1) - 1;
        return static_cast<T>(value);
    }
};
"#;

pub(super) const INTEGER_OUTPUT: &str = r#"inline void kuma_gen_write(unsigned __int128 n, const PrintOptions&) {
    write_wide(std::cout, n);
}
inline void kuma_gen_write(__int128 n, const PrintOptions&) {
    write_wide(std::cout, n);
}
"#;
