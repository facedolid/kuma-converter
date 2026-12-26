"""Bind selected checked algorithms without importing ac.hpp into user C++.

Only the compiler can request these groups. Explicit fixed libraries always
take the regular path, including their global names, overloads and macros.
"""
from functools import cache
import re

from .lexer import code_mask


# These are declaration owners in the verified split headers. In particular
# the source umbrella ac_range also includes Fenwick trees and subsequences.
DIRECT = {
    'ac_math.hpp': {
        'nCr', 'nPr', 'nHr', 'ac_detail::kuma_nCr', 'ac_detail::kuma_nPr', 'ac_detail::kuma_nHr',
        'ac_detail::KumaCombCount', 'ac_detail::kuma_wide_count', 'ac_detail::CheckedComb',
        'ac_detail::integer_nth_root', 'ac_detail::exact_integer_nth_root', 'extended_gcd',
        'ac_detail::kuma_extended_gcd', 'gcd_range', 'lcm_bounded', 'lcm_bounded_range',
        'arith_sum', 'geom_sum', 'sum_sq', 'sum_cu', 'ac_detail::kuma_arith_sum_integer',
        'ac_detail::kuma_geom_sum_integer', 'ac_detail::kuma_arith_sum', 'ac_detail::kuma_geom_sum',
        'ac_detail::kuma_modular_power_sum', 'ac_detail::kuma_integer_power_sum',
        'is_prime', 'prime_factorize', 'primes_up_to', 'smallest_prime_factor_sieve', 'mobius_sieve',
        'totient_sieve', 'ac_detail::checked_kuma_sieve_bound', 'ac_detail::checked_kuma_sieve_factors',
        'ac_detail::checked_kuma_prime_input', 'ac_detail::kuma_divisors', 'ac_detail::kuma_divisor_sum',
        'ac_detail::kuma_divisor_count', 'ac_detail::kuma_euler_phi',
    },
    'ac_point.hpp': {'Point', 'make_point', 'kuma_fields'},
    'ac_dp.hpp': {'ac_detail::dp', 'DpOptions', 'DpMethod'},
    'ac_set.hpp': {'ac_detail::set_algebra'},
    'ac_text.hpp': {'ac_detail::text', 'CheckedAhoCorasick', 'CheckedTrie'},
    'ac_matrix.hpp': {'Matrix', 'ac_detail::matrix'},
    'ac_matrix_elimination.hpp': {'Matrix', 'ac_detail::matrix', 'EPS', 'LinearSystemResult'},
    'ac_matrix_value.hpp': {'Matrix', 'ac_detail::matrix'},
    'ac_graph_path.hpp': {'ac_graph_detail', 'CheckedBellmanFord', 'CheckedFloydWarshall'},
    'ac_graph_grid.hpp': {'ac_graph_detail', 'kGrid4', 'kGrid8', 'grid_id', 'grid_rc'},
    'ac_graph_algorithms.hpp': {'DfsResult', 'HeavyLightDecomposition', 'TreeInfo',
                                'CheckedLowestCommonAncestor', 'TreeDiameterResult'},
    'ac_rerooting.hpp': {'ac_graph_detail'},
    'ac_union_find.hpp': {'UnionFind', 'CheckedWeightedUnionFind',
                          'ac_detail::algorithm::CheckedWeightedUnionFindAs'},
    'ac_segment_tree.hpp': {'SegmentTree', 'ac_detail::algorithm::checked_segment_gcd',
                            'ac_detail::algorithm::checked_segment_sum'},
    'ac_fenwick.hpp': {'Fenwick', 'RangeFenwick', 'ac_detail::algorithm::checked_fenwick_set',
                       'ac_detail::algorithm::CheckedFenwickInteger', 'ac_detail::algorithm::CheckedFenwick32'},
    'ac_flow.hpp': {'CheckedMaxFlow', 'CheckedMaxFlowAs', 'CheckedMinCostFlow', 'CheckedMinCostFlowAs'},
}
SPLIT = {
    'ac_range.hpp': {
        'ac_imos.hpp': {
            'CheckedImos', 'CheckedImos2D', 'ac_detail::algorithm::CheckedIntegralImos',
            'ac_detail::algorithm::CheckedIntegralImos2D', 'ac_detail::algorithm::ModularImos',
            'ac_detail::algorithm::ModularImos2D',
        },
        'ac_coordinate_compressor.hpp': {'CoordinateCompressor'},
        'ac_ordered_subsequences.hpp': {'inversion_count', 'lis_length', 'lis_indices', 'lis_member_indices'},
        'ac_range.hpp': {
            'ac_detail::algorithm::min_k_span', 'ac_detail::algorithm::count_pairs_with_sum',
            'ac_detail::algorithm::count_equal_pairs', 'sliding_window_min', 'sliding_window_max',
            'next_greater_indices', 'next_smaller_indices',
            'ac_detail::RangeAddRangeExtremum', 'RangeAssignRangeMin', 'RangeAssignRangeMinAs',
            'RangeAssignRangeSum', 'RangeAssignRangeSumAs', 'ac_detail::algorithm::checked_lazy_segment_tree',
            'WaveletMatrix', 'WeightedWaveletMatrix', 'RangeMinStatic', 'CheckedSparseTable',
        },
        'ac_range_add_sum.hpp': {'ac_detail::RangeAddRangeSum', 'ac_detail::algorithm::range_add_tree'},
    },
    'ac_advanced.hpp': {
        'ac_swag.hpp': {'CheckedSlidingWindowAggregation'},
        'ac_advanced.hpp': {'DisjointSparseTable', 'CheckedIntervalSet', 'CheckedIntervalSetAs',
                            'ac_detail::algorithm::checked_interval_endpoint'},
    },
}
# The checked emitter qualifies its global C++ names. Never use the
# contents of comments, literals or native slots as links to providers.
_GLOBAL = re.compile(r'(?<![\w:>])::((?:ac_detail::(?:algorithm::)?)?\w+)')
_BUILTIN = {'std', 'atcoder', 'kuma_rt', 'debug', 'kuma_gen_abs', 'KumaRectangles',
            'kuma_gen_make_rectangles', 'kuma_gen_axis_sum', 'kuma_gen_axis_extreme'}
_INCLUDES = re.compile(r'^#include <[^>]+>\n', re.M)


def _qualify(text, names):
    masked = code_mask(text)
    at = [m.start() for m in _GLOBAL.finditer(masked) if m[1] in names]
    for pos in reversed(at):
        text = text[:pos] + '::kuma_gen_library' + text[pos:]
    return text


def _narrow(generated, libraries):
    if not libraries or libraries - DIRECT.keys() - SPLIT.keys():
        return None
    masked = code_mask(generated)
    # Custom lazy trees also refer to the generated addresses of Kuma fn definitions.
    names = {name for name in _GLOBAL.findall(masked) if not name.startswith('kuma_gen_fn_')} - _BUILTIN
    owners = set()
    for lib in sorted(libraries):
        if (lib == 'ac_segment_tree.hpp' and 'ac_detail::RangeAddRangeSum' in names
                and not names & DIRECT[lib]):
            generated = generated.replace('#include "ac_segment_tree.hpp"\n', '')
        elif lib in DIRECT:
            owners.update(DIRECT[lib])
        else:
            providers = []
            for name, exports in SPLIT[lib].items():
                if exports & names:
                    providers.append(f'#include "{name}"\n')
                    owners.update(exports)
            if not providers:
                return None
            generated = generated.replace(f'#include "{lib}"\n', ''.join(providers))
    if not names or names - owners:
        return None
    if ('ac_graph_path.hpp' in libraries and 'kuma_gen_without_negative_paths' not in masked
            and not names & {'CheckedBellmanFord', 'CheckedFloydWarshall'}):
        return None
    if 'ac_fenwick.hpp' in libraries and 'struct FenwickIndexProduct<' in masked:
        # The wide accumulator's specialization must be in the owner's namespace.
        generated = generated.replace('namespace ac_detail::algorithm {\ntemplate<>\nstruct FenwickIndexProduct<',
                                      'namespace kuma_gen_library::ac_detail::algorithm {\ntemplate<>\nstruct FenwickIndexProduct<')
    return _qualify(generated, names)


_NUMERIC = {
    'checked_ll': 'ac_detail', 'checked_add_i128': 'ac_detail', 'checked_mul_i128': 'ac_detail',
    'mul_mod': '', 'MOD1000000007': '', 'EPS': '', 'in_grid': '', 'out_grid': '',
    'ExactInt128Sum': 'ac_detail::algorithm', 'range_value_t': 'ac_detail::algorithm',
    'KumaKSmallestReal': 'ac_detail::algorithm', 'ExactBinaryFloatSum': 'ac_detail::algorithm',
}


@cache
def _numeric_helpers(body, declarations):
    return [(next(iter(names & _NUMERIC.keys())), uses, text)
            for names, uses, text in declarations(body, True) if names & _NUMERIC.keys()
            and ('mul_mod' not in names or text.startswith('inline ll mul_mod('))]


def _number_section(headers, modint, dynamic):
    # Only the checked arithmetic and counting families reach this section.
    # Matrix and enumeration dependencies are separate, as is the recurrence.
    data = headers['ac_math.hpp']
    start = data.index(b'#include "ac_arith_sum_signed.hpp"')
    stop = data.rindex(b'namespace ac_detail {', start, data.index(b'T linear_recurrence_term('))
    # The fixed ACL is available. Do not bring in its legacy fallback overloads.
    section = re.sub(rb'^#ifndef AC_HAS_ACL\n.*?^#endif\n', b'', data[start:stop], flags=re.M | re.S)
    # The checked frontend accepts integers and sequences of pairs here.
    section = section.replace(b'requires io::is_range_v<Range>', b'requires std::ranges::range<Range>')
    if not modint and not dynamic:
        return re.sub(rb'^#ifdef AC_HAS_ACL\n.*?^#endif\n', b'', section, flags=re.M | re.S)
    traits = headers['ac.hpp']
    a = traits.index(b'template <class T>\nstruct is_modint :')
    b = traits.index(b'\n', traits.index(b'inline constexpr bool is_modint_v =', a))
    native = traits[a:b]
    if dynamic:
        native += (b'\ntemplate<int Id> struct is_modint<::kuma_rt::DynamicModint<Id>>'
                   b' : std::true_type {};')
    return b'namespace ac_detail::io {\n' + native + b'\n}\n' + section


def _point_writer(runtime):
    # A point is a single Kuma value. Its coordinates use the stream's
    # precision and spaces even when the outer collection has a custom sep.
    if 'struct PrintOptions' not in runtime:
        return ''
    output = '*options.output' if 'std::ostream* output' in runtime else 'std::cout'
    wide = ''
    if 'void write_wide(' in runtime:
        wide = """if constexpr (std::same_as<T, __int128> || std::same_as<T, unsigned __int128>)
            ::kuma_rt::write_wide(out, point[i]);
        else """
    return f"""template<class T, std::size_t N>
void kuma_gen_write(const Point<T, N>& point, const ::kuma_rt::PrintOptions& options) {{
    auto& out = {output};
    for (std::size_t i = 0; i < N; ++i) {{
        if (i) out << ' ';
        {wide}out << point[i];
    }}
}}
"""


_STD_NAMES = frozenset("""
min max gcd sort lower_bound upper_bound unique find count size begin end swap reverse move forward
vector pair tuple array deque queue priority_queue map set multiset string optional numeric_limits
invalid_argument out_of_range overflow_error logic_error length_error runtime_error
""".split())


def _point_fenwick(code, data, declarations):
    # The checked integer tree names both alternatives in conditional_t.
    # A forward declaration suffices for the uninstantiated range tree. Leave
    # unknown template arguments, wide specializations and overloads intact.
    rest, count = re.subn(
        r'\b(?:CheckedFenwick32<false>|CheckedFenwickInteger<(?:long long|unsigned int|unsigned long long), false>)',
        '', code_mask(code))
    if not count or re.search(r'\b(?:CheckedFenwickInteger|CheckedFenwick32|RangeFenwick|'
                              r'FenwickIndexProduct|checked_fenwick_set)\b', rest):
        return data
    return ''.join('template <class T>\nclass RangeFenwick;\n' if names == {'RangeFenwick'} else text
                   for names, _, text in declarations(data)).encode()


def bind(generated, libraries, supplied, headers, entry, declarations, select, quote, *, native=(), shared=(),
         checked_only=False):
    """Link private algorithm definitions and their exact arithmetic dependencies."""
    narrowed = _narrow(generated, libraries)
    if narrowed is None:
        return None
    if checked_only and libraries == {'ac_fenwick.hpp'}:
        data = _point_fenwick(narrowed, headers['ac_fenwick.hpp'], declarations)
        headers = {**headers, 'ac_fenwick.hpp': data}
    if 'ac_range.hpp' in quote.findall(narrowed):
        # Select declarations from the two sections owned by this header.
        # Keep independent trees, imos and subsequences in their split files.
        data = headers['ac_range.hpp']
        trees = data.index(b'namespace ac_detail {')
        end = data.index(b'#endif // kuma_gen_ordered_subsequences_only', trees)
        start = data.index(b'namespace ac_detail::algorithm {\ntemplate <class R, class Compare>')
        stop = data.index(b'#endif // kuma_gen_ordered_subsequences_only', start)
        section = data[trees:end].replace(b'#endif\n// @ac-acl-end', b'') + data[start:stop]
        if 'ac_detail::RangeAddRangeExtremum' in _GLOBAL.findall(code_mask(generated)):
            section = b'#include "ac_range_add_sum.hpp"\n' + section
        headers = {**headers, 'ac_range.hpp': section}
    if 'ac_advanced.hpp' in quote.findall(narrowed):
        # SWAG is a separate provider even when used with interval_set.
        data = headers['ac_advanced.hpp'].replace(b'#include "ac_swag.hpp"\n', b'')
        headers = {**headers, 'ac_advanced.hpp': data}
    if 'ac_math.hpp' in libraries:
        if '#define kuma_gen_number_only\n' not in generated:
            return None
        code = code_mask(generated)
        modint = bool(re.search(r'\batcoder::(?:static_modint|modint)', code))
        headers = {**headers, 'ac_math.hpp': _number_section(headers, modint, 'kuma_rt::DynamicModint<' in code)}
    if 'ac_graph_algorithms.hpp' in libraries:
        name = 'ac_graph_algorithms.hpp'
        data = headers[name]
        if '#define kuma_gen_dfs_only\n' in generated:
            # DFS is self-contained. Ignore the inactive tree includes.
            start = data.index(b'#ifndef kuma_gen_tree_only\n')
            end = data.index(b'#endif // kuma_gen_tree_only', start)
            data = data[start:end] + b'#endif\n'
        elif '#define kuma_gen_tree_only\n' in generated:
            # These verified flat guards exclude non-tree algorithms. The
            # native stream overloads depend on ac.hpp's vector insertion
            # operator. Checked Kuma uses its own structured formatter.
            data = re.sub(rb'^#ifndef kuma_gen_tree_only\n.*?^#endif // kuma_gen_tree_only\n', b'',
                          data, flags=re.M | re.S)
            data = ''.join(text for _, _, text in declarations(data) if 'operator<<' not in text).encode()
        else:
            return None
        headers = {**headers, name: data}
    omitted = {'ac.hpp', 'ac_visual.hpp'}
    selected = select(narrowed, headers, supplied=supplied.keys() | omitted)
    standard = set()
    linked = {}
    specializations = {}
    for name, source in selected.items():
        if not name.startswith('ac_'):
            continue
        for dependency in omitted:
            source = source.replace(f'#include "{dependency}"\n', '')
        # Includes must remain outside any namespace. The pinned algorithms
        # keep all standard includes at the top of their own files.
        # Only these local vector expressions occur in the verified providers.
        # Preserve sz's int conversion. Never expand a user's C++ macro here.
        if name in {'ac_union_find.hpp', 'ac_fenwick.hpp', 'ac_range.hpp',
                    'ac_ordered_subsequences.hpp', 'ac_coordinate_compressor.hpp'}:
            for value in ('parent_or_size_', 'values', 'tails', 'a', 'increasing_tails', 'table_[0]'):
                source = source.replace(f'sz({value})', f'static_cast<int>({value}.size())')
            for value in ('result', 'values_'):
                source = source.replace(f'ALL({value})', f'{value}.begin(), {value}.end()')
        standard.update(_INCLUDES.findall(source))
        source = _INCLUDES.sub('', source)
        if name == 'ac_range.hpp':
            source = source.replace('::ac_detail::validate_ordered_finite', '::kuma_rt::validate_ordered_finite')
        if name == 'ac_text.hpp':
            for value in ('s', 'text', 'pattern', 'nodes_'):
                source = source.replace(f'sz({value})', f'static_cast<int>({value}.size())')
        if name == 'ac_graph_path.hpp':
            # Both updates in CheckedFloydWarshall use i128 operands. Share
            # the checked Kuma operation, even with a native chmin in scope.
            source = source.replace('chmin(dist_[from]',
                                    '::kuma_rt::checked_integer_extreme_update<false>(dist_[from]')
            if 'chmin(' in code_mask(source):
                return None
        source = _qualify(source, set(_GLOBAL.findall(code_mask(source))) - _BUILTIN)
        if name == 'ac_point.hpp':
            # Only the type belongs in our namespace. Its tuple/hash
            # specializations must remain in the actual namespace std.
            source, marker, rest = source.partition('namespace std {')
            specializations[name] = marker + rest
            source += _point_writer(supplied[entry])
        linked[name] = source
    if not linked:
        return None
    # A split provider with no selected declaration can still re-export
    # prerequisites. Keep those includes at their call site, not empty guards.
    for name, source in list(linked.items()):
        if name in quote.findall(narrowed):
            continue
        contents = quote.sub('', source).replace('#pragma once', '')
        if re.sub(r'namespace\s+[\w:]+\s*{\s*}', '', code_mask(contents)).strip():
            continue
        includes = ''.join(f'#include "{child}"\n' for child in quote.findall(source))
        del linked[name]
        del selected[name]
        for parent in linked:
            linked[parent] = linked[parent].replace(f'#include "{name}"\n', includes)
    provider_code = code_mask(''.join(linked.values()))
    symbols = set(re.findall(r'\b\w+\b', provider_code))
    if checked_only and 'set' in symbols:
        # Only discount the known tree member declarations and calls. A
        # deduced std::set(first, last) still requires the container header.
        rest = re.sub(r'(?:\bvoid\s+|\.)set\(|(?<![\w:])set\(index, value\);', '', provider_code)
        if not re.search(r'\bset\b', rest):
            symbols.remove('set')
    aliases = {'ll': 'long long', 'ull': 'unsigned long long', 'i128': '__int128',
               'u128': 'unsigned __int128', 'vi': 'vector<int>', 'vb': 'vector<bool>',
               'vll': 'vector<long long>', 'ld': 'long double', 'pii': 'pair<int, int>',
               'vs': 'vector<string>', 'vvi': 'vector<vector<int>>', 'vvll': 'vector<vector<long long>>'}
    parts = ['namespace kuma_gen_library {\nusing namespace std;\n']
    helpers = _numeric_helpers(headers['ac.hpp'], declarations)
    # The numeric providers in the pinned header follow their prerequisites.
    # Visit them in reverse to include e.g. the argument type of overloads on
    # ExactBinaryFloatSum even for integer weighted-union-find instantiations.
    used = []
    for name, uses, source in reversed(helpers):
        if name in symbols:
            used.append(name)
            if name in shared:
                source = f'using ::kuma_rt::{name};\n'
            else:
                symbols.update(uses)
            if scope := _NUMERIC[name]:
                source = 'namespace ' + scope + ' {\n' + source + '}\n'
            parts.insert(1, source)
    if (symbols & _NUMERIC.keys()) - set(used):
        return None
    parts.insert(1, ''.join(f'using {name} = {value};\n' for name, value in aliases.items() if name in symbols))
    # A using-directive alone merges standard functions with global overloads.
    # Bind colliding standard names before the provider types and arithmetic.
    if native:
        words = set(re.findall(r'\b\w+\b', code_mask('\n'.join(native))))
        collisions = sorted(symbols & words & _STD_NAMES)
        parts.insert(1, ''.join(f'using std::{name};\n' for name in collisions))
    parts.append('}\n')
    # Restrict std imports to the provider namespace, keeping global native
    # overload resolution independent of the chosen Kuma operations.
    for header, uses in {
        'array': {'array'}, 'cassert': {'assert'}, 'queue': {'queue', 'priority_queue'},
        'deque': {'deque'}, 'ranges': {'ranges', 'views'}, 'set': {'set', 'multiset'},
        'map': {'map', 'multimap'}, 'span': {'span'}, 'unordered_map': {'unordered_map'},
        'unordered_set': {'unordered_set'}, 'variant': {'variant'}, 'vector': {'vector', 'vi', 'vll', 'vb', 'vs', 'vvi', 'vvll'},
        'optional': {'optional'}, 'string_view': {'string_view'}, 'bit': {'bit_width'},
    }.items():
        if symbols & uses:
            standard.add(f'#include <{header}>\n')
    if 'lazy_segtree' in symbols or 'ac_flow.hpp' in linked:
        standard.add('#ifndef AC_HAS_ACL\n#define AC_HAS_ACL 1\n#endif\n')
        if 'lazy_segtree' in symbols:
            standard.add('#include <atcoder/lazysegtree>\n')
        if 'CheckedMaxFlowAs' in symbols:
            standard.add('#include <atcoder/maxflow>\n')
        if 'CheckedMinCostFlowAs' in symbols:
            standard.add('#include <atcoder/mincostflow>\n')
    if 'struct Comb {' in linked.get('ac_math.hpp', ''):
        # The integral table uses exactly the checked integer mul_mod and ACL
        # pow_mod from ac.hpp. Keep both bindings inside the provider scope.
        standard.add('#include <atcoder/math>\n')
        parts.insert(-1, 'using ::atcoder::pow_mod;\n')
    supplied[entry] += ''.join(sorted(standard)) + ''.join(parts)
    for name in quote.findall(narrowed):
        if name in linked:
            line = f'#include "{name}"\n'
            block = 'namespace kuma_gen_library {\n' + line + '}\n'
            narrowed = narrowed.replace(line, block + specializations.get(name, ''))
    selected.update(linked)
    selected.update(supplied)
    return narrowed, selected, sorted(used)
