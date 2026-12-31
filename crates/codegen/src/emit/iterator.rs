//! Checked C++ iterator templates in the order of tools/kuma/runtime.py
//! (cbcc10def). The definition precedes methods, and order needs distance.
use super::Names;

const BLOCKS: &[(&str, &str)] = &[
    (
        "CHECKED_ITERATOR",
        r#"template<class Container, bool ReadOnly = false, bool Reverse = false>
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
    }"#,
    ),
    // Check reachability before calling a constructor or a modifier.
    (
        "ITERATOR_RANGE",
        r#"    void require_range(const kuma_gen_checked_iterator& last) const {
        if (owner != last.owner)
            throw std::invalid_argument("iterator range: different owners");
        if (position == last.position) return;
        if constexpr (std::random_access_iterator<Position>) {
            if (last.position < position)
                throw std::out_of_range("iterator range: reversed endpoints");
        } else {
            auto probe = *this;
            while (probe != last) probe.advance();
        }
    }"#,
    ),
    (
        "ITERATOR_COLLECT",
        r#"    template<class Sequence>
    Sequence copy_until(const kuma_gen_checked_iterator& last) const {
        require_range(last);
        if (position == last.position) return Sequence{};
        return Sequence(position, last.position);
    }"#,
    ),
    // Distinct subobjects (e.g. rows[i] and rows[j]) can share a
    // static borrow origin. Check identity before using the position.
    (
        "ITERATOR_INSERT",
        r#"    template<class... Args>
    kuma_gen_checked_iterator<Container, false, false> insert_into(Container& target, Args&&... args) const requires (!Reverse) {
        if (owner != &target) throw std::invalid_argument("insert: different owners");
        return {&target, target.insert(position, std::forward<Args>(args)...)};
    }"#,
    ),
    (
        "ITERATOR_INSERT_LIST",
        r#"    auto insert_list(Container& target, typename Container::value_type value) const requires (!Reverse) {
        return insert_into(target, std::move(value));
    }
    auto insert_list(Container& target, std::initializer_list<typename Container::value_type> items) const requires (!Reverse) {
        return insert_into(target, items);
    }"#,
    ),
    (
        "ITERATOR_INSERT_RANGE",
        r#"    template<class Source, bool Const, bool Back>
    auto insert_from(Container& target, const kuma_gen_checked_iterator<Source, Const, Back>& first,
                      const kuma_gen_checked_iterator<Source, Const, Back>& last) const requires (!Reverse) {
        first.require_range(last);
        if constexpr (std::is_same_v<Source, Container>) {
            if (first.owner == &target) throw std::invalid_argument("insert: source is destination");
        }
        return insert_into(target, first.position, last.position);
    }"#,
    ),
    ("CHECKED_ITERATOR", "};"),
    (
        "ITERATOR_RETREAT",
        r#"template<class Container, bool ReadOnly, bool Reverse>
void kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::retreat() {
    if (position == endpoint(*owner, false)) throw std::out_of_range("iterator: at begin");
    --position;
}"#,
    ),
    (
        "ITERATOR_REFERENCE",
        r#"template<class Container, bool ReadOnly, bool Reverse>
decltype(auto) kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::element() const {
    require_element();
    return *position;
}"#,
    ),
    (
        "ITERATOR_BASE",
        r#"template<class Container, bool ReadOnly, bool Reverse>
kuma_gen_checked_iterator<Container, ReadOnly, false>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::base() const requires Reverse {
    return {owner, position.base()};
}"#,
    ),
    (
        "ITERATOR_ASSIGN",
        r#"template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
void kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::assign_position(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) requires (ReadOnly || !Other) {
    if (owner != other.owner) throw std::invalid_argument("iterator assignment: different owners");
    position = other.position;
}"#,
    ),
    (
        "ITERATOR_SHIFT",
        r#"template<class Container, bool ReadOnly, bool Reverse>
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
}"#,
    ),
    (
        "ITERATOR_DISTANCE",
        r#"template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
long long kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::distance_from(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const {
    if (owner != other.owner) throw std::invalid_argument("iterator distance: different owners");
    if (position == other.position) return 0;
    return ::ac_detail::checked_ll(position - other.position, "iterator distance");
}"#,
    ),
    (
        "ITERATOR_ORDER",
        r#"template<class Container, bool ReadOnly, bool Reverse>
template<bool Other>
std::strong_ordering kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::operator<=>(
    const kuma_gen_checked_iterator<Container, Other, Reverse>& other) const {
    return distance_from(other) <=> 0LL;
}"#,
    ),
    (
        "ITERATOR_FROM_INDEX",
        r#"template<class Container, bool ReadOnly, bool Reverse>
template<class Index>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>
kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::from_index(Owner& source, Index index) {
    const auto offset = ::kuma_rt::checked_vector_index(index, source.size(), true,
                                                       "idx_iter: position out of range");
    const int checked = ::ac_detail::checked_range_index(offset);
    kuma_gen_checked_iterator result(source, false);
    if (checked != 0) result.position += checked;
    return result;
}"#,
    ),
    (
        "ITERATOR_TO_INDEX",
        r#"template<class Container, bool ReadOnly, bool Reverse>
int kuma_gen_checked_iterator<Container, ReadOnly, Reverse>::index_in(const Container& source) const {
    if (owner != std::addressof(source)) throw std::invalid_argument("iter_idx: different owners");
    if (position == source.cbegin()) return 0;
    return ::ac_detail::checked_range_index(position - source.cbegin());
}"#,
    ),
];

pub(crate) fn supports(name: &str) -> bool {
    BLOCKS.iter().any(|(key, _)| *key == name)
}

pub(super) fn methods(features: &Names) -> String {
    if !features.iter().any(|name| supports(name)) {
        return String::new();
    }
    BLOCKS
        .iter()
        .filter_map(|&(name, cpp)| {
            (name == "CHECKED_ITERATOR"
                || features.contains(name)
                || (name == "ITERATOR_RANGE"
                    && (features.contains("ITERATOR_COLLECT")
                        || features.contains("ITERATOR_INSERT_RANGE")))
                || (name == "ITERATOR_DISTANCE" && features.contains("ITERATOR_ORDER")))
            .then_some(cpp)
        })
        .collect::<Vec<_>>()
        .join("\n")
}
