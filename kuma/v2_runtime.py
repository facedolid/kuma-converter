"""Small v2 runtime for checked expressions, independent of the ac*.hpp library.

Use the compiler's typed feature set and its own lowered helper references.
An unsupported dependency stays with the pinned declaration selection. This
decision precedes compilation and never examines or edits user C++ fragments.
"""
from functools import cache, lru_cache
import re

from .lexer import code_mask
from .runtime import (RuntimeFeature as F, STOCK_HELPER_FEATURES, runtime_parts,
                                SEQUENCE_VIEW_FEATURES, SEQUENCE_VIEW_GUARDS, SLICE_FEATURES, SLICE_GUARDS)


# Only standalone headers can join the small runtime. These already own
# range, indexing conversion and window behaviour in the checked library.
HEADERS = {
    F.INTEGER_RANGE: 'kuma_integer_range.hpp',
    F.WINDOWS_VIEW: 'kuma_windows.hpp',
    F.INTEGRAL_CAST: 'kuma_integral_cast.hpp',
    F.STOCK_LD_READ: 'kuma_ld_input.hpp',
    F.STOCK_LINEAR_CONTAINER_READ: 'kuma_linear_container_input.hpp',
    F.HEAP_ORDER: 'kuma_heap_order.hpp',
    F.HEAP_BATCH: 'kuma_heap_batch.hpp',
}
STOCK = {
    F.STOCK_INIT, F.STOCK_READ, F.STOCK_CHECK_INPUT, F.STOCK_PAIR_READ,
    F.STOCK_ARRAY_READ, F.STOCK_OPTIONAL_READ, F.STOCK_READ_ALL, F.STOCK_POINT_READ,
    F.STOCK_VECTOR, F.STOCK_INPUT_DIMENSION, F.STOCK_MATRIX,
    F.STOCK_INDEX, F.STOCK_VECTOR_INDEX, F.STOCK_HAS_INDEX, F.STOCK_RANGE_BOUND,
    F.STOCK_UNSIGNED_CAST, F.STOCK_LD_READ, F.STOCK_TUPLE_PRINT,
    F.STOCK_WINDOW_ROW_PRINT, F.STOCK_MATRIX_PRINT, F.STOCK_MAP_PRINT,
    F.STOCK_BOOL_PROXY_PRINT, F.STOCK_PRINT, F.STOCK_FIXED_MODINT_READ, F.STOCK_UNSIGNED_READ,
}
HELPERS = STOCK_HELPER_FEATURES | {
    'init': F.STOCK_INIT, 'debug_print': F.STOCK_PRINT,
    'checked_index': F.STOCK_INDEX, 'has_index': F.STOCK_HAS_INDEX,
    'read_linear_container': F.STOCK_LINEAR_CONTAINER_READ,
    'read_counted_associative': F.STOCK_ASSOCIATIVE_READ,
    'SetPriorityOrder': F.HEAP_ORDER, 'append_checked_heap': F.HEAP_BATCH,
    'slice': F.SLICE_COPY, 'slice_argument': F.SLICE_BOUNDS, 'slice_bounds': F.SLICE_BOUNDS,
    'assign_slice': F.SLICE_ASSIGNMENT,
    'range_slice': F.RANGE_SLICE, 'slice_view': F.VIEW_SLICE,
    'EnumerateView': F.ENUMERATE_VIEW, 'ZipView': F.ZIP_VIEW, 'ProductView': F.PRODUCT_VIEW,
    'checked_enumerate_start': F.ENUMERATE_START, 'zip_longest': F.ZIP_LONGEST,
    'checked_integral_cast': F.INTEGRAL_CAST, 'Range': F.INTEGER_RANGE,
    'range': F.INTEGER_RANGE, 'range_args': F.INTEGER_RANGE, 'WindowsView': F.WINDOWS_VIEW,
    'check_window_binding': F.WINDOWS_VIEW, 'checked_window_binding_width': F.WINDOWS_VIEW,
}
# Pull these individual functions from the verified Kuma header, without
# its umbrella includes or unrelated native overloads. Dependencies between
# them are resolved from the same declaration index as the larger selection.
CHECKED = frozenset("""
DynamicModint checked_mint_raw checked_u128_to_signed checked_u128_arithmetic WindowModulus ModulusBound
validate_current_modints is_tuple is_optional checked_prefix_scan_range prefix_scan_sequence
RangeExtrema range_extrema checked_range_span checked_view_extrema checked_range_axis_sum checked_range_axis_extreme
error count dimension checked_input_padding read_vec read_mat read_mat3 checked_input_shape
read_line read_line_after_whitespace read_line_as
read_all_lines read_all_lines_as discard_line numeric_cast compare_u128_integers
checked_integer_extreme_update checked_prefix_value checked_prefix_tuple_difference
checked_prefix_sum_values checked_prefix_sum checked_run_length_decode count_matching sort kth_rank kth_offset
wide_prefix_integer PrefixTotal prefix_result checked_prefix_sum2d prefix_rectangle checked_prefix_endpoint Prefix2D
checked_prefix_sum3d checked_range_sum3d dict_from_rows dict_get
fold sequence_fold sequence_fold_order SequenceSetOperation sequence_set_operation
sequence_is_sorted sequence_merge sequence_includes sequence_replace_copy sequence_remove_copy
checked_ordered_rows checked_view_index checked_view_adjacent_index BoundKind checked_view_binary_search
checked_view_bound checked_view_contains checked_view_partition
algorithm_bounds is_index_edit_sequence sequence_sort sort_range reverse_range
ExtremaNumber ExtremaProjection CheckedExtremaProjection projected_extreme_position
projected_extreme_index projected_extreme_range_value projected_extreme_value kth_owned_key kth_by kth_view
CollectionInteger CombinationIndicesView CombinationsView CheckedRangeStorage CheckedSccGraph CheckedTwoSat
any_matching all_matching sequence_algorithm_range forward_values ForwardValues
BorrowedPairwiseView associative_from_rows checked_search_interval sequence_partial_sort_copy
sequence_copy sequence_copy_if sequence_copy_to sequence_copy_within validate_copy_row_widths
sequence_move_to sequence_move_within sequence_move_interval take_sequence_element
sequence_partition sequence_partition_copy checked_reorder_interval sequence_search_n_idx
sequence_rotate sequence_rotate_copy sequence_reverse_copy sequence_reorder_interval_copy sequence_transform
suffix_array_ints z_algorithm_ints lcp_array_ints checked_suffix_upper checked_lcp_offsets
acl_sequence_length sequence_as_vector
suffix_array_bytes z_algorithm_bytes lcp_array_bytes checked_crt checked_crt_size checked_range_mex
reverse reversed pop_back check_convolution_modulus convolution_mod_ntt_limit convolution_length_fits
convolution_mod_crt checked_convolution_mod_runtime checked_convolution_mod checked_convolution_mod_mint
checked_convolution_ll checked_convolution998_mint
kuma_mask_integral mask_reject_negative mask_has_bit mask_bit_count
SetBitsView SubmasksView mask_set_bits mask_submasks
""".split())
# These are direct emitter references only. A local variable or member
# called sum in another checked provider must not pull in the Range overload.
_DIRECT_CHECKED = {'string_repeat', 'vector_repeat', 'sum'}


@cache
def _checked_units(body, declarations):
    units = []
    for names, uses, text in declarations(body):
        if names & _DIRECT_CHECKED:
            if 'sum' in names and 'sum(const Range&' not in text:
                continue
            # A local repetition count is not the checked rep loop bound.
            uses = uses - {'count'}
        elif 'DynamicModint' in names:
            # Granting friendship does not call the raw-residue factory.
            uses = uses - {'checked_mint_raw'}
        elif not names & CHECKED:
            continue
        units.append((names, uses, text))
    return units


def _checked_helpers(body, declarations, needed):
    units = _checked_units(body, declarations)
    while True:
        found = set().union(*(uses for names, uses, _ in units if names & needed))
        new = (found & CHECKED) - needed
        if not new:
            break
        needed.update(new)
    provided = set().union(*(names for names, _, _ in units))
    if (needed & (CHECKED | _DIRECT_CHECKED)) - provided:
        return None
    return ''.join(text for names, _, text in units if names & needed)


# No unqualified helper or "using namespace std" is added to the user's C++
# lookup environment. The caller checks the RLE input length against INT_MAX.
_FAST_IO = """inline bool fast_io() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    return true;
}
"""
_ANSWER = r"""template<bool Yes, bool Upper> bool answer(bool newline = true) {
    std::cout << (Upper ? (Yes ? "YES" : "NO") : (Yes ? "Yes" : "No"))
              << (newline ? '\n' : ' ');
    return true;
}
"""
_YN = """inline bool YN(bool value, bool newline = true) {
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
"""
_SPLIT_WORDS = """inline std::vector<std::string> split_words(std::string_view text) {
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
"""
_CHARS = """template<class Pred> bool is_chars(std::string_view s, Pred pred) {
    if (s.empty()) return false;
    for (unsigned char c : s) if (!pred(c)) return false;
    return true;
}
"""
_RANGE_INDEX = """template<class Index> int checked_range_index(Index index) {
    if (index > std::numeric_limits<int>::max())
        throw std::overflow_error("range index exceeds int maximum");
    return static_cast<int>(index);
}
"""


_DECIMAL_INPUT = """inline bool parse_decimal(const std::string& s, std::size_t start,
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
"""
_INTEGER_INPUT = """template<class T>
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
"""
_WIDE_OUTPUT = """inline void write_wide(std::ostream& os, unsigned __int128 n) {
    char buffer[40];
    int i = 0;
    do {
        buffer[i++] = static_cast<char>('0' + n % 10);
        n /= 10;
    } while (n);
    while (i) os << buffer[--i];
}
inline void write_wide(std::ostream& os, __int128 n) {
    if (n < 0) os << '-';
    const auto bits = static_cast<unsigned __int128>(n);
    write_wide(os, n < 0 ? -bits : bits);
}
"""
_INTEGER_OUTPUT = """inline void kuma_gen_write(unsigned __int128 n, const PrintOptions&) {
    write_wide(std::cout, n);
}
inline void kuma_gen_write(__int128 n, const PrintOptions&) {
    write_wide(std::cout, n);
}
"""


_RUNS = """template<class C> auto run_length_encode(const C& values) {
    using T = std::remove_cvref_t<decltype(*std::begin(values))>;
    std::vector<std::pair<T, int>> result;
    for (const auto& value : values) {
        if (result.empty() || result.back().first != value) result.emplace_back(value, 1);
        else ++result.back().second;
    }
    return result;
}
"""
_MAP = """template<class C, class F> auto map(const C& values, F callback) {
    using T = std::decay_t<decltype(callback(*std::begin(values)))>;
    std::vector<T> result;
    for (const auto& value : values) result.emplace_back(callback(value));
    return result;
}
"""
_FILTER = """template<class C, class F> auto filter(const C& values, F callback) {
    using T = std::remove_cvref_t<decltype(*std::begin(values))>;
    std::vector<T> result;
    for (const auto& value : values) if (callback(value)) result.emplace_back(value);
    return result;
}
"""
_REDUCE = """template<bool Product, class T, class C, class Projection>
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
"""
_SUM_CAST = """template<class T, class Leaf> T kuma_sum_cast(const Leaf& value) {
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
"""


_INDEX = frozenset("""
lower_bound_idx upper_bound_idx find_idx rfind_idx find_if_idx find_if_not_idx
adjacent_find_idx partition_point_idx min_element_idx max_element_idx minmax_element_idx
is_sorted_until_idx checked_find_last_index search_n_idx argsort
""".split())
_PRIVATE = {'checked_find_last_index', 'kuma_rounded_division', 'kuma_wrap', 'checked_ll',
            'checked_add_i128', 'checked_mul_i128', 'checked_integer_power',
            'kuma_record_fields_own_values', 'validate_ordered_finite', 'positions_impl', 'frequencies_impl',
            'prefix_scan_values', 'prefix_scan_range'}
_BY_KEY = {'sorted_by', 'count_by', 'group_by'}
_EXTREMA = {'range_min', 'range_max', 'range_minmax'}
_ALGORITHMS = _INDEX | _PRIVATE | _BY_KEY | _EXTREMA | {
    'sort_unique', 'sorted_copy', 'compress', 'transpose', 'ceil_div', 'floor_div', 'mex', 'positions', 'frequencies',
    'between', 'ExactInt128Sum', 'merge_interval_pairs', 'INF', 'EPS', 'PI', 'eq', 'sgn'}
# The pinned wrapper forwards directly to the corresponding ranges CPO.
_RANGE_CALLS = {'binary_search', 'is_sorted', 'is_partitioned', 'equal', 'is_permutation', 'lexicographical_compare'}


def _axes(header, declarations, features):
    """Isolate just the shape and reduction templates used by the axis emitters."""
    selected = {'bare_t', 'element_t', 'reduced_shape', 'reduced_shape_t', 'axis_result', 'axis_result_t',
                'same_shape', 'rectangular'}
    if F.AXIS_EXTREME in features:
        selected.update(('copy_like', 'extreme_assign', 'axis_extreme_impl'))
    if F.AXIS_SUM in features:
        selected.update(('zero_like', 'add_assign', 'axis_sum_impl'))
    start = header.index(b'namespace ac_detail::nested_sum {')
    stop = header.index(b'}  // namespace ac_detail::nested_sum', start)
    body = ''.join(t for names, _, t in declarations(header[start:stop]) if names & selected)
    body = body.replace('ac_detail::io::remove_cvref_t', 'std::remove_cvref_t')
    body = body.replace('ac_detail::io::is_range_v', 'is_range_v')
    return """namespace axis {
using std::declval, std::vector, std::size_t, std::numeric_limits, std::overflow_error, std::invalid_argument;
template<class T> inline constexpr bool is_range_v =
    !std::same_as<std::remove_cvref_t<T>, std::string> && requires(const T& x) { std::begin(x); std::end(x); };
""" + body + '}\n', selected


def _algorithms(data, declarations, selected):
    """Select the verified checked overloads. Keep dependencies local to kuma_rt."""
    if not selected:
        return ''
    body = ''.join(text for names, _, text in declarations(data, True) if names & selected)
    # These two macros in compress are applied only to the local vector vals.
    body = body.replace('ALL(vals)', 'vals.begin(), vals.end()')
    if 'merge_interval_pairs' in selected:
        # Only the pinned helper's local vector and numeric endpoints are involved.
        body = body.replace('sort(ALL(sorted));', 'sort(sorted.begin(), sorted.end());')
        body = body.replace('chmax(result.back().second, r);',
                            'result.back().second = std::max(result.back().second, r);')
    if 'prefix_sum2d' in selected:
        # The checked wrapper rejects unequal row sizes in both build modes.
        body = body.replace('#ifdef LOCAL\n    assert(ac_detail::grid::rectangular(a));\n#endif\n', '')
    if 'rectangular3d' in selected:
        body = body.replace('ac_detail::grid::rectangular3d(', '::kuma_rt::rectangular3d(')
    body = body.replace('ac_detail::checked_range_index(', 'checked_range_index(')
    body = body.replace('ac_detail::algorithm::range_value_t<R>',
                        'std::decay_t<decltype(*std::begin(std::declval<const R&>()))>')
    body = body.replace('io::is_tuple_v<V> || io::is_pair_v<V>',
                        'requires { typename std::tuple_size<V>::type; } && !requires { typename V::value_type; }')
    body = body.replace('::ac_detail::validate_ordered_finite', '::kuma_rt::validate_ordered_finite')
    body = body.replace('ac_detail::kuma_record_fields_own_values', 'kuma_record_fields_own_values')
    if selected & _EXTREMA:
        # Kuma checks dimensionality before lowering. As in ac.hpp, strings
        # can be elements despite also satisfying the C++ range requirements.
        body = body.replace('ac_detail::io::is_range_v<T>',
                            '(!std::same_as<T, std::string> && requires(const T& a) { std::begin(a); std::end(a); })')
        body = body.replace('= begin(values);', '= std::begin(values);').replace('= end(values);', '= std::end(values);')
    for name in ('frequencies_impl', 'positions_impl'):
        body = body.replace(f'ac_detail::{name}(', f'::kuma_rt::{name}(')
    # The original definitions are under "using namespace std" in ac.hpp.
    names = re.compile(r'(?<![.:\w])(?:vector|string|map|pair|ranges|less|identity|sort|unique|lower_bound|all_of|'
                       r'upper_bound|size_t|numeric_limits|invalid_argument|overflow_error|is_same_v|remove_cv_t|'
                       r'optional|in_place|nullopt|remove_reference_t|indirect_strict_weak_order|projected|'
                       r'decay_t|is_floating_point_v|ll|ld|vll)\b')
    aliases = {'ll': 'long long', 'ld': 'long double', 'vll': 'std::vector<long long>'}
    return _sub_code(names, lambda m: aliases.get(m[0], 'std::' + m[0]), body)

# Map only references owned by the checked emitter. Comments, quoted bytes
# and the opaque slots for native C++ are excluded by construction.
RENAME = {
    **{('::ac_detail::' if n in _PRIVATE else '::') + n: '::kuma_rt::' + n for n in _ALGORITHMS},
    **{'::' + n: '::std::ranges::' + n for n in _RANGE_CALLS},
    '::ac_detail::algorithm::ExactInt128Sum': '::kuma_rt::ExactInt128Sum',
    '::ac_detail::algorithm::merge_interval_pairs': '::kuma_rt::merge_interval_pairs',
    '::ac_detail::nested_sum::rectangular': '::kuma_rt::axis::rectangular',
    '::ac_detail::nested_sum::axis_sum_impl': '::kuma_rt::axis::axis_sum_impl',
    '::ac_detail::io::is_range_v<std::remove_cvref_t<decltype(value)>>':
        '::kuma_rt::axis::is_range_v<std::remove_cvref_t<decltype(value)>>',
    '::axis_min<Axis>(values)': '::kuma_rt::axis::axis_extreme_impl<Axis>(values, std::less<>{})',
    '::axis_max<Axis>(values)': '::kuma_rt::axis::axis_extreme_impl<Axis>(values, std::greater<>{})',
    '::ac_detail::nested_sum::kuma_reduce': '::kuma_rt::kuma_reduce',
    '::ac_detail::checked_range_index': '::kuma_rt::checked_range_index',
    '::ac_detail::int128_io::parse_u128': '::kuma_rt::parse_decimal',
    '::split_into<std::vector<std::string>>': '::kuma_rt::split_words',
    '::split_edges': '::kuma_rt::split_edges',
    '::inv_mod': '::atcoder::inv_mod', '::pow_mod': '::atcoder::pow_mod',
    '::ac_detail::prime_detail::pow_mod_u64': '::kuma_rt::pow_mod_u64',
    '::convolution998': '::kuma_rt::convolution998',
    '::fast_io': '::kuma_rt::fast_io', '::is_chars': '::kuma_rt::is_chars',
    '::Yes': '::kuma_rt::answer<true, false>', '::No': '::kuma_rt::answer<false, false>',
    '::YES': '::kuma_rt::answer<true, true>', '::NO': '::kuma_rt::answer<false, true>',
    '::YN': '::kuma_rt::YN',
    '::ac_detail::nested_sum::kuma_sum_cast': '::kuma_rt::kuma_sum_cast',
    '::run_length_encode': '::kuma_rt::run_length_encode',
    'std::optional<::i128>': 'std::optional<__int128>',
    '::i128': '::kuma_rt::i128', '::u128': '::kuma_rt::u128',
    '::kuma_rt::cpp_map': '::kuma_rt::map',
    '::kuma_rt::cpp_filter': '::kuma_rt::filter',
    'kuma_rt::cpp_map': 'kuma_rt::map',
    'kuma_rt::cpp_filter': 'kuma_rt::filter',
}
# A program already importing ac.hpp (directly or via another library)
# must keep its original global overloads and its existing I/O selection.
_PURE_RENAME = RENAME | {
    '::base_convert': '::kuma_rt::radix::base_convert',
    '::ac_detail::radix::checked_digit_map_convert': '::kuma_rt::radix::checked_digit_map_convert',
}
PROVIDERS = {
    'map': _MAP, 'filter': _FILTER, 'kuma_reduce': _REDUCE, 'kuma_sum_cast': _SUM_CAST,
    'run_length_encode': _RUNS, 'is_chars': _CHARS, 'checked_range_index': _RANGE_INDEX,
    'fast_io': _FAST_IO, 'answer': _ANSWER, 'YN': _YN, 'split_words': _SPLIT_WORDS,
}
_REFS = re.compile(r'(?<![\w:>])(?:' + '|'.join(map(re.escape, _PURE_RENAME)) + r')(?!\w)')


def _sub_code(pattern, replace, source):
    """Rewrite matching code spans without touching strings, comments or native slots."""
    parts = []
    offset = 0
    for match in pattern.finditer(code_mask(source)):
        parts.extend((source[offset:match.start()], replace(match)))
        offset = match.end()
    return ''.join(parts) + source[offset:] if offset else source


def stream_provider(header, declarations, kinds, *, shared_wide):
    """The stream forms have distinct bool, delimiter and precision contracts.

    Copy just the checked overloads for the requested operations, including their
    forward declarations. They live in a private namespace, so neither C++ ADL
    nor a same-named user function can change which Kuma operation is called.
    """
    operations = kinds & {'pr', 'println', 'print_fixed'}
    if operations & {'println', 'print_fixed'}:
        operations.add('::print')
    items = {'write_item'}
    if operations:
        items.add('write_range')
    if 'pr' in operations:
        items.add('write_pr_item')
    if '::print' in operations:
        items.update(('write_items', 'write', 'writeln'))
    includes = {'string_view'}
    if 'print_fixed' in operations:
        includes.update(('iomanip', 'vector'))
    includes.update(kinds & {'optional', 'bitset'})
    wide = bool(kinds & {'i128', 'u128'})
    providers = []
    functions = []
    for names, _, body in declarations(header, True):
        if body.startswith('#'):
            continue
        if names & items:
            if 'write_item' in names:
                if any(t + '<' in body and t not in kinds
                       for t in ('pair', 'tuple', 'optional', 'bitset', 'stack', 'queue', 'setpq')):
                    continue
                if wide:
                    branch = 'if constexpr (ac_detail::io::is_modint_v<T>)'
                    body = body.replace(branch, """if constexpr (same_as<T, __int128> || same_as<T, unsigned __int128>) {
        write_wide(os, x);
    } else """ + branch)
            providers.append(body)
        if names & operations:
            if 'vector<vector<T>>' in body and 'print_fixed' not in operations:
                continue
            # Keep lookup inside this namespace even with C++23 std::print
            # or a user-defined macro and overloads of the same spelling.
            body = body.replace('::print(', '::kuma_gen_stream::print(')
            functions.append(re.sub(r'\b(print|pr|println|print_fixed)\(', r'emit_\1(', body))
    includes = ''.join(f'#include <{h}>\n' for h in sorted(includes))
    parts = ['namespace kuma_gen_stream {\n']
    if wide:
        parts.append('using ::kuma_rt::write_wide;\n' if shared_wide else _WIDE_OUTPUT)
    # The frontend has limited this set to checked scalar and container types.
    parts.append(r"""namespace ac_detail::io {
template<class T> inline constexpr bool is_range_v =
    requires(const T& t) { std::begin(t); std::end(t); } && !same_as<T,string> && !same_as<T,string_view>;
template<class T> inline constexpr bool is_modint_v = requires(const T& t) { t.val(); };
template<class Os> void write_char_as_display(Os& os, char c) {
    if (c == 0 || c == 1) os << (c ? "true" : "false");
    else os << c;
}
""")
    if operations:
        parts.append("""template<class R, class S, class... Ts> inline constexpr bool prefer_range_sep_print_v =
    is_range_v<R> && (same_as<S,char> || same_as<S,string_view>) &&
    (sizeof...(Ts) == 0 || (sizeof...(Ts) == 1 && (same_as<Ts,bool> && ...)));
""")
    parts.append(r"""} namespace ac_detail::output {
namespace detail {
using std::remove_cvref_t;
using io::is_range_v;
template<class T> inline constexpr char natural_range_sep_v =
    (is_range_v<T> || requires { typename tuple_size<T>::type; } || requires(const T& t) { t.to_ullong(); }) ? '\n' : ' ';
}
""")
    if '::print' in operations:
        parts.append('inline bool finish() { return true; }\n')
    code = ''.join(parts + providers + ['}\n'] + functions + ['}\n'])
    # Limit lookup to the documented standard types and streams, even when
    # the program declares its own cout, pair, apply or fixed.
    standard = re.compile(r'(?<![.:\w])(?:apply|bitset|cout|defaultfloat|enable_if_t|fixed|is_same_v|optional|'
                          r'pair|same_as|setprecision|size_t|string|string_view|tuple|tuple_size|vector)\b')
    code = _sub_code(standard, lambda m: 'std::' + m[0], code)
    return includes + code, {name.lstrip(':') for name in operations | items}


def named_trace(header, *, structures, wide):
    """Keep the pinned LOCAL formatter, without C++ spelling, macros or indexed traces."""
    text = header.decode()
    begin = text.index('inline std::vector<std::string> trace_split_names(')
    rest = text.index('template <typename T>\nconcept StringLike', begin)
    end = text.index('\n}\n', text.index('void trace_impl_named(')) + 3
    text = text[:begin] + text[rest:end] + '}\n'
    text = text.replace('namespace debug {', 'namespace kuma_gen_trace {')
    if not structures:
        text = re.sub(r'^#ifdef kuma_gen_struct_format\n.*?^#endif\n', '', text, flags=re.M | re.S)
    if wide:
        # The stock profile deliberately does not install ac.hpp's global
        # stream operators. Use the same exact decimal conversion as print.
        branch = 'if constexpr (std::is_same_v<U, std::nullptr_t>) {'
        text = text.replace(branch, """if constexpr (std::same_as<U, __int128> || std::same_as<U, unsigned __int128>) {
        ::kuma_rt::write_wide(os, value);
    } else """ + branch)
    return ''.join(line for line in text.splitlines(keepends=True)
                   if line.strip() and not line.lstrip().startswith('//')).encode()


def private_trace_calls(generated):
    return _sub_code(re.compile(r'::debug::trace_impl_named(?=\()'),
                     lambda _: '::kuma_gen_trace::trace_impl_named', generated)


def _guarded_header(data, guards, features):
    """Resolve the simple feature guards of the two pinned sequence headers."""
    skip = {guard for feature, guard in guards.items() if feature not in features}
    parts = []
    enabled = [True]
    for line in data.decode().splitlines(keepends=True):
        if line.startswith('#ifndef kuma_gen_without_'):
            enabled.append(enabled[-1] and line.split()[1] not in skip)
        elif line.startswith('#endif'):
            enabled.pop()
        elif enabled[-1]:
            parts.append(line)
    return ''.join(parts)


def _headers(features, headers):
    selected = {h: headers[h].decode() for f, h in HEADERS.items() if f in features}
    if features & SEQUENCE_VIEW_FEATURES or F.VIEW_SLICE in features:
        name = 'kuma_sequence_views.hpp'
        selected[name] = _guarded_header(headers[name], SEQUENCE_VIEW_GUARDS, features)
    if features & SLICE_FEATURES:
        name = 'kuma_slice.hpp'
        selected[name] = _guarded_header(headers[name], SLICE_GUARDS, features)
    return selected


def _window_header(header, declarations, needed):
    # The checked emitter binds either a loop width or an individual row.
    # The type trait (including its specialization) and range adapter are
    # for C++ structured bindings. Keep WindowsView and its modulus checks.
    omit = {'window_binding_values', 'window_binding_element', 'validate_window_binding_range',
            'is_stock_windows_view'}
    if 'check_window_binding' not in needed:
        omit.update(('check_window_binding', 'StockWindowRow'))
    if 'checked_window_binding_width' not in needed:
        omit.add('checked_window_binding_width')
    return ''.join(text for names, uses, text in declarations(header) if not (names or uses) & omit)


# Only the immutable provider text is rewritten here. Key on its complete
# contents after selection, never a filename or a subset of feature flags.
@lru_cache(maxsize=32)
def _standalone(providers):
    # The stock templates use exactly these three ac.hpp services. Keep
    # the checked failures and the order of tuple reads/prints unchanged.
    providers = providers.replace('::fast_io();',
                                  'std::ios::sync_with_stdio(false);\n    std::cin.tie(nullptr);')
    providers = providers.replace('T value = ::rd<T>();', 'T value{};\n        std::cin >> value;')
    providers = providers.replace('::ac_detail::io::is_pair_v<T> || ::ac_detail::io::is_tuple_v<T>',
                                  'requires { typename std::tuple_size<T>::type; } '
                                  '&& !requires { typename T::value_type; }')
    # A scalar collection uses the same separators and element formatter for
    # vectors, arrays, deques and sets. Keep tuple and matrix overloads more specific.
    providers = providers.replace(
        'template<class T>\nvoid kuma_gen_write(const std::vector<T>& values, const PrintOptions& options) {',
        'template<class C> requires (std::ranges::range<const C> && !std::same_as<C, std::string>)\n'
        'void kuma_gen_write(const C& values, const PrintOptions& options) {\n'
        '    using T = typename C::value_type;')
    providers = providers.replace('::ac_detail::prefix_sum::tuple_like_v<T>',
                                  'requires { typename std::tuple_size<T>::type; }')
    if '128' in providers:
        providers = _sub_code(re.compile(r'(?:::)?\b([iu])128\b'),
                              lambda m: '__int128' if m[1] == 'i' else '__uint128_t', providers)
    return providers


_STD_CONTAINERS = {
    'new': {'bad_alloc', 'bad_array_new_length'}, 'typeinfo': {'bad_cast', 'bad_typeid'},
    'exception': {'bad_exception'}, 'compare': {'strong_ordering'},
    'array': {'array'}, 'bitset': {'bitset'}, 'deque': {'deque'}, 'list': {'list'},
    'map': {'map', 'multimap'}, 'optional': {'optional', 'nullopt'}, 'queue': {'queue', 'priority_queue'},
    'ranges': {'ranges', 'views'}, 'set': {'set', 'multiset'}, 'span': {'span'},
    'stack': {'stack'}, 'string_view': {'string_view'}, 'unordered_set': {'unordered_set', 'unordered_multiset'},
    'unordered_map': {'unordered_map', 'unordered_multimap'}, 'variant': {'variant', 'monostate'},
    'vector': {'vector'}, 'memory': {'make_shared', 'make_unique', 'shared_ptr', 'unique_ptr', 'addressof'},
    'random': {'mt19937_64', 'mt19937', 'uniform_int_distribution', 'random_device'},
    'iomanip': {'setprecision', 'setw', 'setfill'}, 'locale': {'use_facet', 'ctype'},
    'sstream': {'ostringstream', 'istringstream'}, 'numbers': {'numbers'},
}


def _standard_includes(code):
    names = set(re.findall(r'\bstd::(\w+)', code))
    headers = {'algorithm', 'bit', 'cmath', 'concepts', 'cstdint', 'functional', 'iostream',
               'iterator', 'limits', 'numeric', 'stdexcept', 'string', 'tuple', 'type_traits', 'utility'}
    headers.update(h for h, symbols in _STD_CONTAINERS.items() if names & symbols)
    if 'assert(' in code:
        headers.add('cassert')
    return ''.join(f'#include <{name}>\n' for name in sorted(headers))


_NUMBER_ONLY = '#define kuma_gen_number_only\n#include "ac_math.hpp"\n#undef kuma_gen_number_only\n'
_ACL_MATH = {'floor_sum', 'pow_mod', 'inv_mod'}


_DYNAMIC_READ = """template<int Id> struct kuma_gen_input<DynamicModint<Id>> {
    static DynamicModint<Id> run() { return DynamicModint<Id>(read<long long>()); }
};
"""


def _prefix_helpers(checked, needed, algorithms):
    """Reuse checked tables, including the exact wide accumulators."""
    if 'PrefixTotal' in needed:
        algorithms.add('ExactInt128Sum')
        checked = checked.replace('::ac_detail::algorithm::ExactInt128Sum', 'ExactInt128Sum')
    if 'checked_prefix_sum2d' in needed:
        algorithms.add('prefix_sum2d')
        checked = checked.replace('::prefix_sum2d(grid)', '::kuma_rt::prefix_sum2d(grid)')
    if needed & {'checked_prefix_sum3d', 'checked_range_sum3d'}:
        algorithms.add('rectangular3d')
        checked = checked.replace('ac_detail::grid::rectangular3d(', '::kuma_rt::rectangular3d(')
    if 'checked_prefix_sum3d' in needed:
        algorithms.add('prefix_sum3d')
        checked = checked.replace('::prefix_sum3d(volume)', '::kuma_rt::prefix_sum3d(volume)')
    # The checked wrapper has already validated every half-open endpoint
    # and the zero border. Preserve the pinned non-integer corner order.
    checked = checked.replace('return ::range_sum(prefix, front, top, left, back, bottom, right);',
                              'return prefix[back][bottom][right] - prefix[front][bottom][right]\n'
                              '             - prefix[back][top][right] - prefix[back][bottom][left]\n'
                              '             + prefix[front][top][right] + prefix[front][bottom][left]\n'
                              '             + prefix[back][top][left] - prefix[front][top][left];')
    # The generated caller and Prefix2D both check the half-open bounds.
    checked = checked.replace('return ::range_sum(table, r1, c1, r2, c2);',
                              'if (r1 == r2 || c1 == c2) return T{};\n'
                              '        return table[r2][c2] - table[r1][c2] - table[r2][c1] + table[r1][c1];')
    checked = checked.replace('::ac_detail::nested_sum::kuma_integer<T>', 'std::integral<T>')
    if 'Prefix2D' in needed:
        checked = checked.replace('ac_detail::io::is_modint_v<T>', 'requires (T x) { x.val(); T::mod(); }')
    return _sub_code(re.compile(r'\bll\b'), lambda m: 'long long', checked)


# These pinned wrappers do nothing except forward their arguments to the
# same std::ranges operation. Keep the checked Kuma interval and move logic.
_SEQUENCE_CALL = re.compile(
    r'(?<![\w:>])::(copy(?:_backward|_if)?|partition(?:_copy)?|stable_partition|reverse_copy|rotate(?:_copy)?|'
    r'transform|set_union|set_symmetric_difference|includes|merge|remove_copy_if|replace_copy_if)\(')


def _sequence_helpers(checked, algorithms, needed, features):
    if 'checked_vector_index(' in checked:
        features.add(F.STOCK_VECTOR_INDEX)
    if 'sequence_length(' in checked:
        features.add(F.VIEW_LENGTH)
    if 'sequence_algorithm_range' in needed or re.search(r'\bRange\b', checked):
        features.add(F.INTEGER_RANGE)
    for name in ('checked_ll', 'validate_ordered_finite'):
        if f'::ac_detail::{name}(' in checked:
            algorithms.add(name)
            checked = checked.replace(f'::ac_detail::{name}(', f'::kuma_rt::{name}(')
    if 'checked_prefix_scan_range' in needed:
        algorithms.add('prefix_scan_range')
        checked = checked.replace('::ac_detail::prefix_scan_range<', '::kuma_rt::prefix_scan_range<')
    if 'checked_range_span' in needed:
        algorithms.add('range_minmax')
        checked = checked.replace('::range_minmax(values)', '::kuma_rt::range_minmax(values)')
    if 'sequence_search_n_idx' in needed:
        algorithms.add('search_n_idx')
        checked = checked.replace('::search_n_idx(', '::kuma_rt::search_n_idx(')
    if '::ac_detail::checked_range_index(' in checked:
        needed.add('checked_range_index')
        checked = checked.replace('::ac_detail::checked_range_index(', '::kuma_rt::checked_range_index(')
    if 'kth_owned_key' in needed:
        checked = checked.replace('::ac_detail::io::is_tuple_v<K> || ::ac_detail::io::is_pair_v<K>',
                                  'is_tuple<K>::value')
    return _sub_code(_SEQUENCE_CALL, lambda m: 'std::ranges::' + m[1] + '(', checked)


def _wide_power(header, declarations):
    # The checked emitter uses ACL for int moduli. The wider branch in the
    # verified library uses only these two declarations and unsigned integers.
    text = ''.join(body for names, _, body in declarations(header)
                   if names & {'mul_mod_u64', 'pow_mod_u64'})
    return _sub_code(re.compile(r'\bull\b'), lambda m: 'unsigned long long', text)


def _radix(header, declarations, calls):
    # The shared conversion loop accepts an optional digit map even for
    # integer bases. Only the dictionary overload validates a set of digits.
    helpers = {'digit_value', 'digit_char', 'convert'}
    imports = ('using str = std::string;\nusing std::string_view, std::map, std::vector, std::size_t, '
               'std::numeric_limits, std::invalid_argument;\n')
    if 'checked_digit_map_convert' in calls:
        helpers.update(('mapped_base', 'checked_digit_map_convert'))
        imports += 'using std::set;\n'
    parts = []
    for names, uses, text in declarations(header, True):
        if 'base_convert' in names:
            caller = 'checked_digit_map_convert' if 'mapped_base' in uses else 'base_convert'
            if caller not in calls:
                continue
        elif not names & helpers:
            continue
        parts.append(text.replace('ac_detail::radix::', '').replace('::base_convert(', 'base_convert('))
    return 'namespace radix {\n' + imports + ''.join(parts) + '}\n'


def standalone(generated, features, headers, entry, declarations, *, libraries=frozenset(), print_kinds=None,
               checked_only=False):
    """Return the linked v2 providers or None if additional library code is required."""
    # The emitter already generated the iterator class and the requested methods.
    # Only their checked index and distance helpers need providers here.
    if (features is None or features - STOCK - HEADERS.keys() - SEQUENCE_VIEW_FEATURES - SLICE_FEATURES
            - {F.CHECKED_ABS, F.RECTANGLES, F.POWER, F.GRID_DISTANCE, F.STOCK_ASSOCIATIVE_READ,
               F.FIND_SUBGRID, F.EXPAND_AT,
               F.CHECKED_ITERATOR, F.ITERATOR_RETREAT, F.ITERATOR_REFERENCE, F.ITERATOR_BASE,
               F.ITERATOR_ASSIGN, F.ITERATOR_SHIFT, F.ITERATOR_DISTANCE, F.ITERATOR_ORDER,
               F.ITERATOR_FROM_INDEX, F.ITERATOR_TO_INDEX,
               F.AXIS_SUM, F.AXIS_EXTREME, F.WIDE_RANGE_ADD, F.WIDE_FENWICK}
            or features & {F.SORTED_LIST_SLICE, F.MIXED_SLICE_COPY}):
        return None
    if F.RANGE_SLICE in features and F.INTEGER_RANGE not in features:
        return None
    pure = checked_only and not libraries
    renames = _PURE_RENAME if pure else RENAME
    generated = _sub_code(_REFS, lambda m: renames.get(m[0], m[0]), generated)
    masked = code_mask(generated)
    acl = set(re.findall(r'\batcoder::(\w+)', masked))
    if acl - _ACL_MATH - {'static_modint', 'modint998244353', 'modint1000000007'}:
        return None
    external = set(re.findall(r'(?<![\w:>])::(\w+)', masked)) - {
        'std', 'kuma_rt', 'debug', 'atcoder', 'kuma_gen_abs', 'KumaRectangles', 'kuma_gen_make_rectangles',
        'kuma_gen_axis_sum', 'kuma_gen_axis_extreme', 'kuma_gen_checked_iterator'}
    if not libraries and external:
        return None
    if 'inv_mod' in acl:
        # Remove ac.hpp's short type alias only in the checked inv_mod emitter.
        cast_or_local = re.compile(r'(?<=static_cast<)ll(?=>)|\bll(?= r = )')
        generated = _sub_code(cast_or_local, lambda m: 'long long', generated)
    needed = set(re.findall(r'\bkuma_rt::(\w+)', masked))
    integer_ntt = 'convolution998' in needed
    needed.discard('convolution998')
    if not external and (integer_ntt or acl & {'pow_mod', 'inv_mod'}):
        generated = generated.replace(_NUMBER_ONLY, '')
    if features & {F.AXIS_SUM, F.AXIS_EXTREME}:
        needed.discard('axis')
    dynamic = 'DynamicModint' in needed
    if dynamic and F.WINDOWS_VIEW in features:
        # Even an empty view must reject a later change of modulus.
        needed.add('WindowModulus')
    if 'CheckedFloydWarshall' in external:
        needed.add('checked_integer_extreme_update')
    if 'floor_sum' in acl:
        # The emitter supplies the exact signed range checks after the runtime.
        needed.discard('checked_floor_sum')
    wide_power = 'pow_mod_u64' in needed
    needed.discard('pow_mod_u64')
    if 'split_edges' in needed:
        # Non-string split overloads use the original enum from ac_io.hpp.
        if 'split_words' not in needed or re.search(r'::split(?:_into)?\b', masked):
            return None
        needed.remove('split_edges')
    if 'YN' in needed:
        needed.add('answer')
    if F.POWER in features:
        needed.discard('power_m8')
    if F.FIND_SUBGRID in features:
        needed.discard('checked_find_subgrid')
    if F.EXPAND_AT in features:
        needed.discard('checked_expand_at')
    if F.GRID_DISTANCE in features:
        needed.discard('checked_grid_bfs_dist_if')
    if F.RECTANGLES in features:
        # The emitter itself supplies these after the runtime.
        needed.difference_update({'KumaRectangles', 'kuma_gen_make_rectangles'})
    wide = needed & {'i128', 'u128'}
    if features & {F.WIDE_RANGE_ADD, F.WIDE_FENWICK}:
        # These wrappers and the 192-bit accumulator follow the checked header.
        wide = {'i128', 'u128'}
        needed.difference_update({'WideRangeAdd', 'WideFenwick', 'WideIntegerSum'})
    algorithms = needed & _ALGORITHMS
    if algorithms & {'eq', 'sgn'}:
        algorithms.update(('sgn', 'EPS'))
    if 'CheckedSparseTable' in external:
        algorithms.add('validate_ordered_finite')
    if algorithms & _INDEX:
        needed.add('checked_range_index')
    if not pure and needed & (_DIRECT_CHECKED | {'radix'}):
        return None
    radix = set()
    if 'radix' in needed:
        needed.remove('radix')
        radix = set(re.findall(r'\bkuma_rt::radix::(\w+)', masked))
    if 'sum' in needed and F.INTEGER_RANGE not in features:
        return None
    if needed - HELPERS.keys() - CHECKED - _DIRECT_CHECKED - PROVIDERS.keys() - wide - algorithms - {
            'sequence_length', 'bounded_sequence_length', 'parse_decimal'}:
        return None
    features = set(features) | {F.STOCK_INIT}
    # Constructors such as union_find(n) emit the same checked size/index
    # conversion without recording it as an input or vector operation.
    for name in needed & {'checked_input_dimension', 'checked_vector_index'}:
        features.add(HELPERS[name])
    if 'parse_decimal' in needed:
        # read_graph's endpoint helper consumes a token internally even if
        # the program contains no standalone input expression.
        features.add(F.STOCK_READ)
    for name in needed & HELPERS.keys():
        if HELPERS[name] not in features:
            return None
    if 'prefix_scan_values' in algorithms:
        algorithms.add('prefix_scan_range')
    for name in algorithms & {'frequencies', 'positions'}:
        algorithms.add(f'{name}_impl')
    if 'frequencies_impl' in algorithms:
        algorithms.add('kuma_record_fields_own_values')
    if 'frequencies' in algorithms:
        algorithms.add('validate_ordered_finite')
    if algorithms & _BY_KEY:
        algorithms.update(('kuma_record_fields_own_values', 'validate_ordered_finite'))
    if needed & {'kth_by', 'kth_view'}:
        needed.add('is_tuple')
    checked = _checked_helpers(headers[entry], declarations, needed)
    if checked is None:
        return None
    if F.STOCK_ASSOCIATIVE_READ in features:
        checked += ''.join(text for names, _, text in declarations(headers['kuma_associative_input.hpp'])
                           if 'read_counted_associative' in names)
    checked = _sequence_helpers(checked, algorithms, needed, features)
    if needed & {'PrefixTotal', 'checked_prefix_endpoint'}:
        checked = _prefix_helpers(checked, needed, algorithms)
    if 'take_sequence_element' in needed:
        checked = checked.replace('::ac_detail::io::is_modint_v<T>', 'requires (T x) { x.val(); T::mod(); }')
    if 'validate_current_modints' in needed:
        checked = checked.replace('ac_detail::io::is_range_v<T>',
                                  '!std::same_as<T, std::string> && requires { std::begin(value); std::end(value); }')
    if needed & {'Prefix2D', 'checked_mint_raw', 'take_sequence_element', 'validate_current_modints'}:
        # Preserve the checked generation trait and its forward declaration.
        header = headers[entry]
        start = header.index(b'template<class T> struct is_checked_dynamic_modint')
        end = header.index(b'template<class T>\nclass Prefix2D', start)
        checked = header[start:end].decode() + checked
    # The checked readers also implement a leading zero-filled border.
    # Stock read_vec/read_mat only take the dimensions.
    features.difference_update({F.STOCK_VECTOR, F.STOCK_MATRIX})
    if F.STOCK_READ_ALL in features or needed & {'read_vec', 'read_mat', 'read_mat3', 'read_linear_container'}:
        features.add(F.STOCK_READ)
    if needed & {'read_line', 'read_all_lines', 'discard_line'}:
        features.add(F.STOCK_CHECK_INPUT)
    if needed & {'numeric_cast', 'checked_u128_to_signed'}:
        features.add(F.INTEGRAL_CAST)
    if needed & {'checked_input_padding', 'checked_input_shape'}:
        features.add(F.STOCK_INPUT_DIMENSION)
    if needed & {'sequence_length', 'bounded_sequence_length', 'checked_prefix_sum_values', 'checked_crt',
                 'checked_range_mex'}:
        features.add(F.VIEW_LENGTH)
    selected = _headers(features, headers)
    if pure and F.WINDOWS_VIEW in features:
        selected['kuma_windows.hpp'] = _window_header(headers['kuma_windows.hpp'], declarations, needed)
    # The qualified names below are internal to generated expressions only.
    # Do not add a global C++ alias, operator>> or operator<<.
    integer_read = F.STOCK_UNSIGNED_READ in features or ('i128' in wide and F.STOCK_READ in features)
    if integer_read:
        features.discard(F.STOCK_UNSIGNED_READ)
        features.update({F.STOCK_CHECK_INPUT, F.STOCK_READ})
    parts = runtime_parts(features & STOCK)
    if integer_read or 'parse_decimal' in needed:
        parts.append(_DECIMAL_INPUT)
    if integer_read:
        parts.append(_INTEGER_INPUT)
    if wide and F.STOCK_PRINT in features:
        # Place overloads before generic tuple and collection writers.
        parts.insert(parts.index(runtime_parts({F.STOCK_OUTPUT})[0]) + 1, _WIDE_OUTPUT + _INTEGER_OUTPUT)
    elif wide and '::debug::trace_impl_named' in masked:
        parts.append(_WIDE_OUTPUT)
    if (print_kinds is not None and F.STOCK_PRINT in features
            and not print_kinds & {'vec', 'array', 'set', 'multiset', 'deque', 'list', 'unordered_set'}):
        parts.remove(runtime_parts({F.STOCK_VECTOR_PRINT})[-1])
    if 'debug_print' in needed:
        # Stock debug values have the same formatter, separators and flush
        # contract as print. Select the stream explicitly, without redirecting cout.
        writer = ''.join(parts).replace('    bool flush = false;',
                                       '    bool flush = false;\n    std::ostream* output = &std::cout;')
        writer = writer.replace('const PrintOptions&)', 'const PrintOptions& options)')
        writer = writer.replace('std::cout <<', '(*options.output) <<')
        writer = writer.replace('std::cout.', 'options.output->')
        writer = writer.replace('write_wide(std::cout,', 'write_wide(*options.output,')
        parts = [writer, """template<class... Ts>
void debug_print(PrintOptions options, const Ts&... values) {
    options.output = &std::cerr;
    ::kuma_rt::print(options, values...);
}
"""]
    parts.extend(body for name, body in PROVIDERS.items() if name in needed)
    parts.append(_algorithms(headers['ac.hpp'], declarations, algorithms))
    if radix:
        parts.append(_radix(headers['ac.hpp'], declarations, radix))
        algorithms.update(radix)
    if features & {F.AXIS_SUM, F.AXIS_EXTREME}:
        axis, selected_axes = _axes(headers['ac.hpp'], declarations, features)
        parts.append(axis)
        algorithms.update(selected_axes)
    if integer_ntt:
        # Keep the original 2^23 output limit and the i32 -> i64 promotions.
        parts.extend(text for names, _, text in declarations(headers['ac_math.hpp'])
                     if 'convolution998' in names)
        algorithms.add('convolution998')
    if wide_power:
        parts.append(_wide_power(headers['ac_math.hpp'], declarations))
        algorithms.update(('mul_mod_u64', 'pow_mod_u64'))
    parts.append(checked)
    if dynamic and F.STOCK_READ in features:
        parts.append(_DYNAMIC_READ)
    providers = _standalone(''.join(parts))
    if 'ac_detail::' in providers:
        return None
    if wide:
        providers = 'using i128 = __int128; using u128 = unsigned __int128;\n' + providers
    includes = _standard_includes(masked + providers)
    acl_headers = {'modint'} if dynamic or acl - _ACL_MATH else set()
    if acl & _ACL_MATH or 'checked_crt' in needed:
        acl_headers.add('math')
    if needed & {'suffix_array_bytes', 'z_algorithm_bytes', 'lcp_array_bytes',
                 'suffix_array_ints', 'z_algorithm_ints', 'lcp_array_ints'}:
        acl_headers.add('string')
    if integer_ntt or needed & {'convolution_mod_crt', 'checked_convolution_ll', 'checked_convolution998_mint'}:
        acl_headers.add('convolution')
        acl_headers.discard('modint')
    if 'CheckedSccGraph' in needed:
        acl_headers.add('scc')
    if 'CheckedTwoSat' in needed:
        acl_headers.add('twosat')
    if acl_headers:
        includes += ''.join(f'#include <atcoder/{name}>\n' for name in sorted(acl_headers))
        includes += '#ifndef AC_HAS_ACL\n#define AC_HAS_ACL 1\n#endif\n'
    includes += ''.join(f'#include "{name}"\n' for name in selected)
    selected[entry] = includes + 'namespace kuma_rt {\n' + providers + '}\n'
    return generated, selected, algorithms
