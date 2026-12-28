//! Wide checked C++ providers from tools/kuma/runtime.py at cbcc10def.
//! Materialize the shared accumulator exactly once, before any consumer.
use super::Names;

const CONSUMERS: &[(&str, &str)] = &[
    ("WIDE_SUM_COUNTS", WIDE_SUM_COUNTS),
    ("WIDE_DIJKSTRA", WIDE_DIJKSTRA),
    ("WIDE_RANGE_ADD", WIDE_RANGE_ADD),
    ("WIDE_FENWICK", WIDE_FENWICK),
];

pub(super) fn declarations(features: &Names) -> Vec<String> {
    let mut parts = vec![];
    for &(name, cpp) in CONSUMERS {
        if features.contains(name) {
            if parts.is_empty() {
                parts.push(WIDE_INTEGER_SUM.to_owned());
            }
            parts.push(cpp.to_owned());
        }
    }
    parts
}

const WIDE_INTEGER_SUM: &str = r#"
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
"#;

const WIDE_SUM_COUNTS: &str = r#"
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
"#;

const WIDE_DIJKSTRA: &str = r#"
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
"#;

const WIDE_RANGE_ADD: &str = r#"#ifdef AC_HAS_ACL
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
"#;

const WIDE_FENWICK: &str = r#"namespace ac_detail::algorithm {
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
"#;
