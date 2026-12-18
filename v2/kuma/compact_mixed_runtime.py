"""Closed, demand-selected runtime for stock compact mixed submissions.

Opaque C++ never enters this lane. Keep the fallback whole until each new
lowering can attest its runtime dependencies.
"""

import re

COMPACT_RUNTIME_MARKER = "// Kuma mixed runtime: verified stock I/O"
KEEP_FULL_RUNTIME_WITHOUT_ADAPTERS = object()
WITHOUT_NUMBER_ALGORITHMS = "kuma_gen_without_number_algorithms"

from .lexer import lex
from .model import KumaError, arrow_patterns, sorted_key_captures
from .pipelines import mixed_lazy_chain
from .runtime import SLICE_FEATURES, STOCK_HELPER_FEATURES, RuntimeFeature, runtime_parts, sequence_view_include, slice_include


_STOCK_HEADER = re.compile(r'#[ \t]*include[ \t]+(?:<bits/stdc\+\+\.h>|"ac(?:_io|_graph|_math)?\.hpp")[ \t]*')
_STOCK_GRAPH_SERIES_HEADER = re.compile(r'#[ \t]*include[ \t]+(?:<numeric>|"ac_graph_path\.hpp")[ \t]*')
_STOCK_GEOMETRY_HEADER = re.compile(r'#[ \t]*include[ \t]+"ac_geometry\.hpp"[ \t]*')
_STOCK_POINT_HEADER = re.compile(r'#[ \t]*include[ \t]+"ac_point\.hpp"[ \t]*')
_STOCK_ACL_MODINT_HEADER = re.compile(r'#[ \t]*include[ \t]+<atcoder/modint>[ \t]*')
_SCALAR_INPUT_TYPES = {'i32', 'i64', 'll', 'f64', 'int', 'long long', 'double', 'bool', 'char',
                       'str', 'string', 'std::string'}
_LITERAL_TYPES = {'i32', 'i64', 'f64', 'bool', 'char', 'string', 'str'}


# The stock graph functions remain ordinary C++ calls. These are result
# shapes, not dependencies of the graph headers themselves.
_GRAPH_FIELDS = {
    'paths': {'dist', 'parent', 'parent_edge'},
    'dfs': {'preorder', 'postorder', 'parent', 'parent_edge', 'depth',
            'root', 'component', 'entry_time', 'exit_time', 'roots'},
    'components': {'id'},
    'bellman': {'dist', 'parent', 'parent_edge'},
    'tree': {'parent', 'parent_edge', 'depth', 'order', 'subtree_size'},
    'low_link': {'order', 'low', 'bridges', 'articulation_points'},
    'spanning': {'edge_ids'},
    'diameter': {'path'},
}
_GRAPH_SCALARS = {
    'paths': {'inf'}, 'bellman': {'inf'}, 'spanning': {'cost', 'components'},
    'diameter': {'from', 'to', 'distance'},
}
_GRAPH_CALLS = {
    'bfs': (2, 'paths'), 'dijkstra': (2, 'paths'),
    'zero_one_bfs': (2, 'paths'), 'dfs': (2, 'dfs'),
    'dfs_forest': (1, 'dfs'), 'connected_components': (1, 'components'),
    'strongly_connected_components': (1, 'components'),
    'bellman_ford': (2, 'bellman'), 'tree_info': (1, 'tree'),
    'low_link': (1, 'low_link'), 'kruskal': (1, 'spanning'),
    'tree_diameter': (1, 'diameter'),
}
_GRAPH_FILTERED_CALLS = {
    'bfs_if': (1, 'paths'), 'dfs_if': (1, 'dfs'), 'dfs_forest_if': (0, 'dfs'),
    'zero_one_bfs_if': (1, 'paths'), 'dijkstra_if': (1, 'paths'), 'bellman_ford_if': (1, 'bellman'),
    'floyd_warshall_if': (0, 'all_pairs'),
}
_GRAPH_RESULTS = frozenset({
    'native_graph', 'graph', 'edge_filter', 'all_pairs', 'graph_distance_rows',
    'max_flow', 'min_cost_flow', 'flow_pair', 'directions', 'point_ll2',
    'matrix_int', 'matrix_dynamic', 'dynamic', *_GRAPH_FIELDS,
})


def _graph_value_kind(node, value_kind, names, *, filtered):
    """Recognize only graph operations with stock, known result types."""
    kind, name, children = node.kind, node.value, node.children
    if node.extra.get('pointer') or node.extra.get('kwargs') or node.extra.get('types'):
        return None
    if kind == 'binary' and name in {'+', '-', '*'} and len(children) == 2:
        if all(value_kind(c) == 'int' for c in children):
            return 'int'
    if kind == 'index' and len(children) == 2:
        owner = value_kind(children[0])
        if owner in {'int_vector', 'graph_distance_rows'} and value_kind(children[1]) == 'int':
            return 'int' if owner == 'int_vector' else 'int_vector'
    if kind == 'call' and name not in names:
        args = tuple(map(value_kind, children))
        if name in {'CheckedMaxFlow', 'CheckedMinCostFlow'} and args == ('int',):
            return 'max_flow' if name == 'CheckedMaxFlow' else 'min_cost_flow'
        if name == 'grid_bfs' and args == ('string_vector', 'int', 'int'):
            return 'paths'
        if name == 'grid_bfs' and args == ('string_vector', 'int', 'int', 'char', 'directions'):
            return 'paths'
        if name == 'grid_id' and args == ('int', 'int', 'int'):
            return 'int'
        if name in {'read_unweighted_graph', 'read_weighted_graph'}:
            if args in {('int', 'int'), ('int', 'int', 'bool'), ('int', 'int', 'bool', 'int')}:
                return 'graph'
        if name in {'read_unweighted_tree', 'read_weighted_tree'} and args in {('int',), ('int', 'int')}:
            return 'graph'
        if name == 'tree_info' and args == ('graph', 'int'):
            return 'tree'
        if name in _GRAPH_CALLS:
            arity, result = _GRAPH_CALLS[name]
            if args == ('graph',) + ('int',) * (arity - 1):
                return result
        if filtered and name in _GRAPH_FILTERED_CALLS:
            starts, result = _GRAPH_FILTERED_CALLS[name]
            if args and args[0] in {'graph', 'native_graph'} and args[1:] == ('int',) * starts + ('edge_filter',):
                return result
    if kind in {'member', 'method'} and children:
        receiver = value_kind(children[0])
        args = tuple(map(value_kind, children[1:]))
        if kind == 'member' and not args and name in _GRAPH_FIELDS.get(receiver, ()):
            return 'int_vector'
        if kind == 'member' and not args and receiver == 'all_pairs' and name == 'dist':
            return 'graph_distance_rows'
        if kind == 'member' and not args and name in _GRAPH_SCALARS.get(receiver, ()):
            return 'int'
        if kind == 'member' and receiver == 'flow_pair' and name in {'first', 'second'}:
            return 'int'
        if kind == 'method':
            if receiver in {'max_flow', 'min_cost_flow'}:
                if name == 'add_edge' and args == ('int',) * (3 if receiver == 'max_flow' else 4):
                    return 'int'
                if (name == 'flow' and (args == ('int', 'int', 'int')
                                        or receiver == 'max_flow' and args == ('int', 'int'))):
                    return 'int' if receiver == 'max_flow' else 'flow_pair'
            if receiver == 'int_vector' and name == 'at' and args == ('int',):
                return 'int'
            if receiver in {'paths', 'dfs', 'bellman'} and args == ('int',):
                if name == 'reachable':
                    return 'bool'
                if name == 'well_defined' and receiver == 'bellman':
                    return 'bool'
                if name == 'path_to' or (name == 'edge_path_to' and receiver != 'bellman'):
                    return 'int_vector'
            if receiver == 'spanning' and name == 'is_spanning_tree' and not args:
                return 'bool'
            if receiver == 'components':
                if name == 'count' and not args:
                    return 'int'
                if name == 'same' and args == ('int', 'int'):
                    return 'bool'
    return None


_CPP_NAME = r'[A-Za-z_][A-Za-z_0-9]*'
_CPP_INT = r'-?[0-9]+'
_CPP_GRAPH = re.compile(rf'\s*Graph[ \t]*<[ \t]*>[ \t]+({_CPP_NAME})[ \t]*\(([^()]*)\);[ \t]*')
_CPP_EDGE = re.compile(rf'\s*({_CPP_NAME})\.add_edge\(([^()]*)\);[ \t]*')
_CPP_EDGE_FILTER = re.compile(
    rf'\[\]\s*\(\s*int\s*,\s*int\s*,\s*(?:ll|long[ \t]+long)\s*,\s*int\s+'
    rf'({_CPP_NAME})\s*\)\s*\{{\s*return\s+\1\s*(?:==|!=|<=|>=|<|>)\s*{_CPP_INT}\s*;\s*\}}'
)
_CPP_DIJKSTRA = re.compile(
    rf'\s*auto[ \t]+({_CPP_NAME})[ \t]*=[ \t]*dijkstra\(([^()]*)\);[ \t]*'
)
_GRAPH_START_DEFINE = re.compile(r'#[ \t]*define[ \t]+(START_VERTEX)[ \t]+-?(?:0|[1-9][0-9]*)[ \t]*')
_CPP_INNER_PRODUCT = re.compile(
    rf'\s*auto[ \t]+({_CPP_NAME})[ \t]*=[ \t]*std::inner_product\('
    rf'[ \t]*({_CPP_NAME})\.begin\(\)[ \t]*,[ \t]*\2\.end\(\)[ \t]*,'
    rf'[ \t]*({_CPP_NAME})\.begin\(\)[ \t]*,[ \t]*0LL[ \t]*\);[ \t]*'
)
_CPP_SCALAR_TRACE = re.compile(rf'\s*trace\(([ \t]*{_CPP_NAME}(?:[ \t]*,[ \t]*{_CPP_NAME})*[ \t]*)\);[ \t]*')
_CPP_POINT_ARGS = rf'[ \t]*({_CPP_INT}(?:LL)?|{_CPP_NAME})[ \t]*,[ \t]*({_CPP_INT}(?:LL)?|{_CPP_NAME})[ \t]*'
_CPP_LL = r'(?:ll|long[ \t]+long)'
_CPP_POINT_DECLARATOR = rf'({_CPP_NAME})[ \t]*\({_CPP_POINT_ARGS}\)'
_CPP_POINT_DECLARATION = re.compile(
    rf'\s*(?:const[ \t]+)?Point[ \t]*<[ \t]*{_CPP_LL}[ \t]*,[ \t]*2[ \t]*>[ \t]+'
    rf'({_CPP_POINT_DECLARATOR}(?:[ \t]*,[ \t]*{_CPP_POINT_DECLARATOR})*)[ \t]*;[ \t]*'
)
_CPP_POINT_DELTA = re.compile(
    rf'\s*(?:const[ \t]+)?auto[ \t]+({_CPP_NAME})[ \t]*=[ \t]*({_CPP_NAME})[ \t]*[-+][ \t]*({_CPP_NAME})[ \t]*;[ \t]*'
)
_CPP_POINT_COORDINATES = re.compile(
    rf'\s*(?:const[ \t]+)?{_CPP_LL}[ \t]+({_CPP_NAME})[ \t]*=[ \t]*'
    rf'({_CPP_NAME})\.[xy]\(\)(?:[ \t]*[-+][ \t]*({_CPP_NAME})\.[xy]\(\))?[ \t]*;[ \t]*'
)
_CPP_POINT_DOT = re.compile(
    rf'\s*auto[ \t]+({_CPP_NAME})[ \t]*=[ \t]*dot_product\('
    rf'[ \t]*make_point\({_CPP_POINT_ARGS}\)[ \t]*,[ \t]*make_point\({_CPP_POINT_ARGS}\)[ \t]*\);[ \t]*'
)

_ACL_FIXED_TYPES = ('modint998244353', 'modint1000000007')
_CPP_ACL_FIXED_TYPE = '(' + '|'.join(_ACL_FIXED_TYPES) + ')'
_CPP_ACL_BIND = re.compile(
    rf'\s*atcoder::{_CPP_ACL_FIXED_TYPE}[ \t]+({_CPP_NAME})[ \t]*\(([^()]*)\);[ \t]*'
)
_CPP_ACL_ADD = re.compile(
    rf'\s*({_CPP_NAME})[ \t]*\+=[ \t]*atcoder::{_CPP_ACL_FIXED_TYPE}\(([^()]*)\);[ \t]*'
)


def _is_native_integer(text, names):
    return bool(re.fullmatch(rf'{_CPP_INT}(?:LL)?', text) or names.get(text) == 'int')


def _observe_native_point(statement, names, valid_name):
    def fresh(name):
        return valid_name(name) and name not in names and name not in {'Point', 'll'}

    if {'Point', 'll'} & names.keys():
        return False
    if match := _CPP_POINT_DECLARATION.fullmatch(statement):
        entries = re.findall(_CPP_POINT_DECLARATOR, match[1])
        targets = [name for name, _, _ in entries]
        if (len(set(targets)) == len(targets) and all(map(fresh, targets))
                and all(_is_native_integer(x, names) and _is_native_integer(y, names) for _, x, y in entries)):
            names.update(dict.fromkeys(targets, 'point_ll2'))
            return True
    if match := _CPP_POINT_DELTA.fullmatch(statement):
        target, lhs, rhs = match.groups()
        if fresh(target) and names.get(lhs) == names.get(rhs) == 'point_ll2':
            names[target] = 'point_ll2'
            return True
    if match := _CPP_POINT_COORDINATES.fullmatch(statement):
        target, lhs, rhs = match.groups()
        if fresh(target) and names.get(lhs) == 'point_ll2' and (rhs is None or names.get(rhs) == 'point_ll2'):
            names[target] = 'int'
            return True
    return False


def _observe_native_geometry_acl(statement, names, valid_name, *, geometry, point, acl):
    """Prove the operand types of stock expressions kept as native C++."""
    if point and _observe_native_point(statement, names, valid_name):
        return True
    if geometry and not {'dot_product', 'make_point'} & names.keys():
        if (match := _CPP_POINT_DOT.fullmatch(statement)):
            target, *coords = match.groups()
            if valid_name(target) and target not in names and all(_is_native_integer(arg, names) for arg in coords):
                names[target] = 'int'
                return True
    if acl and 'atcoder' not in names:
        if (match := _CPP_ACL_BIND.fullmatch(statement)):
            type_, target, operand = match.groups()
            if valid_name(target) and target not in names and _is_native_integer(operand.strip(), names):
                names[target] = type_
                return True
        if (match := _CPP_ACL_ADD.fullmatch(statement)):
            target, type_, operand = match.groups()
            return names.get(target) == type_ and _is_native_integer(operand.strip(), names)
    return False


def _observe_native_graph(statement, names, valid_name, pending_starts):
    """Admit only stock native statements whose operands have known types."""
    def integer(text):
        return re.fullmatch(_CPP_INT, text) or names.get(text) == 'int'

    def fresh(name):
        return valid_name(name) and name not in names and name not in {'Graph', 'dijkstra', 'print'}

    if (match := _CPP_GRAPH.fullmatch(statement)) and 'Graph' not in names:
        name, raw_args = match.groups()
        args = [arg.strip() for arg in raw_args.split(',')]
        if fresh(name) and integer(args[0]) and (len(args) == 1 or len(args) == 2 and args[1] in {'true', 'false'}):
            names[name] = 'native_graph'
            return True
    if (match := _CPP_EDGE.fullmatch(statement)) and names.get(match[1]) == 'native_graph':
        args = [arg.strip() for arg in match[2].split(',')]
        return len(args) in {2, 3, 4} and all(map(integer, args))
    if (match := _CPP_DIJKSTRA.fullmatch(statement)) and 'dijkstra' not in names:
        name, raw_args = match.groups()
        args = [arg.strip() for arg in raw_args.split(',')]
        if (fresh(name) and len(args) == 2 and names.get(args[0]) == 'native_graph'
                and (integer(args[1]) or args[1] in pending_starts)):
            names[name] = 'paths'
            pending_starts.discard(args[1])
            return True
    return False


def render(parser, body, emitted_body, filename, compile_commands, editor_flags, *,
           prepare=False, prepare_axes=False, lowered_features=frozenset()):
    """Return a replacement header preamble, or None if not proven closed."""
    from .compile_config import stock_cpp_flags
    from .compiler import ALIASES, AXIS_REDUCTIONS, AXIS_SUM_ALIASES, Type, range_loop_arguments
    from .cpp_interop import stock_collection_preprocessing, stock_cpp_identifier, tuple_get_literal

    directives = [t.text for t in parser.tokens if t.kind == 'CPP_DIRECTIVE']
    ac_header = any(re.fullmatch(r'#[ \t]*include[ \t]+"ac\.hpp"[ \t]*', line) for line in directives)
    filtered_graph_header = any(re.fullmatch(r'#[ \t]*include[ \t]+"ac_graph\.hpp"[ \t]*', line)
                                for line in directives)
    graph_header = filtered_graph_header or any(re.fullmatch(r'#[ \t]*include[ \t]+"ac_graph_path\.hpp"[ \t]*', line)
                                                for line in directives)
    math_header = any(re.fullmatch(r'#[ \t]*include[ \t]+"ac_math\.hpp"[ \t]*', line)
                      for line in directives)
    numeric_header = any(re.fullmatch(r'#[ \t]*include[ \t]+<numeric>[ \t]*', line)
                         for line in directives)
    geometry_header = any(_STOCK_GEOMETRY_HEADER.fullmatch(line) for line in directives)
    point_header = any(_STOCK_POINT_HEADER.fullmatch(line) for line in directives)
    acl_modint_header = any(_STOCK_ACL_MODINT_HEADER.fullmatch(line) for line in directives)
    stock_header_context = graph_header or ac_header and (numeric_header or geometry_header or acl_modint_header)
    pending_starts = set()
    if graph_header and directives and (start := _GRAPH_START_DEFINE.fullmatch(directives[-1])):
        # Only the native Dijkstra argument may depend on this macro. Keep
        # the definition and the call in C++; the runtime helpers never use it.
        if sum(token.kind == 'IDENT' and token.text == start[1] for token in parser.tokens) != 1:
            return None
        pending_starts.add(start[1])
        directives = directives[:-1]
    if ((parser.stock_ac_header_line is None and not stock_header_context)
            or not stock_cpp_flags(editor_flags)
            or re.search(r'(?m)^[ \t]*%:|\?\?/|\\[ \t]*\n', parser.source)
            or any(not (_STOCK_HEADER.fullmatch(line) or _STOCK_GRAPH_SERIES_HEADER.fullmatch(line)
                        or _STOCK_GEOMETRY_HEADER.fullmatch(line) or _STOCK_POINT_HEADER.fullmatch(line)
                        or _STOCK_ACL_MODINT_HEADER.fullmatch(line))
                   for line in directives)):
        return None

    names = {}
    native_indices = []
    range_loops = []
    vector_sums = []
    eager_adapters = []
    sequence_slices = []
    sorted_lists = []
    tuple_gets = []
    axis_calls = []
    axis_values = {}
    axis_expressions = {}
    axis_mentions = []
    reverse_contains = []
    lazy_sources = []
    output_features = {feature: [] for feature in (RuntimeFeature.STOCK_MATRIX_PRINT,
                                                  RuntimeFeature.STOCK_MAP_PRINT,
                                                  RuntimeFeature.STOCK_BOOL_PROXY_PRINT,
                                                  RuntimeFeature.STOCK_TUPLE_PRINT)}
    dynamic_used = False
    fixed_input_used = False

    def pure_integer(node):
        if node.kind == 'name':
            return names.get(node.value) == 'int'
        if node.kind == 'literal':
            return node.extra.get('type') in {'i32', 'i64'}
        if node.kind == 'unary' and node.value in {'+', '-'}:
            return len(node.children) == 1 and pure_integer(node.children[0])
        if node.kind == 'binary' and node.value in {'+', '-', '*'}:
            if len(node.children) == 2 and all(pure_integer(c) for c in node.children):
                native_indices.append(node)
                return True
        return False

    def lazy_kind(node):
        terminal = node.value
        arity = {'fold': 3, 'min_by': 2, 'max_by': 2, 'sum': 1, 'count': 1,
                 'collect': 1, 'any': 1, 'all': 1}.get(terminal)
        if ('lazy' in names or node.kind != 'method' or len(node.children) != arity
                or not mixed_lazy_chain(node)):
            return None
        stages = []
        current = node
        while current.kind == 'method' and current.value != 'lazy':
            if any(current.extra.get(key) for key in ('pointer', 'kwargs', 'types')):
                return None
            stages.append(current)
            current = current.children[0]
        if (current.value != 'lazy' or len(current.children) != 1
                or any(current.extra.get(key) for key in ('pointer', 'kwargs', 'types'))):
            return None
        operand = current.children[0]
        bounds = range_loop_arguments(operand) if current.kind == 'call' else None
        if bounds is not None and all(pure_integer(bound) for bound in bounds):
            source = 'range'
        elif value_kind(operand) in {'input_int_vector', 'int_vector', ('input_row', 'int')}:
            source = 'vector'
        else:
            return None

        def scalar(expr, inputs):
            if expr.kind == 'name':
                kind = inputs.get(expr.value, names.get(expr.value))
                return kind if kind in ('int', 'bool') else None
            if expr.kind == 'literal':
                type_ = expr.extra.get('type')
                return 'int' if type_ in ('i32', 'i64') else 'bool' if type_ == 'bool' else None
            if expr.kind == 'unary':
                kind = scalar(expr.children[0], inputs)
                if expr.value == '!':
                    return 'bool' if kind else None
                return 'int' if kind == 'int' and expr.value in ('+', '-') else None
            if expr.kind == 'ternary':
                condition, yes, no = (scalar(child, inputs) for child in expr.children)
                if condition and yes and no:
                    return yes if yes == no else 'int'
                return None
            if expr.kind != 'binary' or not all(scalar(child, inputs) for child in expr.children):
                return None
            if expr.value in ('+', '-', '*', '/', '%'):
                native_indices.append(expr)
                return 'int'
            if expr.value in ('==', '!=', '<', '<=', '>', '>=', '&&', '||'):
                return 'bool'
            return None

        def arrow_result(arrow, *types):
            params = arrow.extra.get('params', ())
            param_names = [name for name, _ in params]
            if (arrow.kind != 'lambda' or not arrow.extra.get('expression') or arrow_patterns(arrow)
                    or len(params) != len(types) or len(set(param_names)) != len(params)
                    or any(annotation is not None or not stock_cpp_identifier(name) for name, annotation in params)):
                return None
            return scalar(arrow.children[0], dict(zip(param_names, types)))

        element = 'int'
        for stage in reversed(stages[1:]):
            if stage.value not in {'map', 'filter'} or len(stage.children) != 2:
                return None
            result = arrow_result(stage.children[1], element)
            if result is None:
                return None
            if stage.value == 'map':
                element = result
        if terminal == 'sum' and element != 'int':
            return None
        if terminal == 'fold':
            seed = value_kind(node.children[1])
            if seed not in ('int', 'bool') or arrow_result(node.children[2], seed, element) != seed:
                return None
            result = seed
        elif terminal in {'min_by', 'max_by'}:
            if arrow_result(node.children[1], element) != 'int':
                return None
            result = element
        elif terminal == 'collect':
            result = 'int_vector' if element == 'int' else 'vector'
        else:
            result = 'bool' if terminal in {'any', 'all'} else 'int'
        if source == 'range':
            allowed_helpers.add('range_bound')
        lazy_sources.append((node, source))
        return result

    def axis_type(node):
        if node.kind == 'name':
            return axis_values.get(node.value, (None, False))[0]
        if node.kind == 'index':
            owner = axis_type(node.children[0])
            if owner is not None and owner.name == 'vec':
                return owner.args[0]
        return axis_expressions.get(id(node))

    def record_axis(node, axis, rank):
        axis_calls.append((node, axis, rank))
        owner = axis_type(node.children[0])
        if owner is not None and owner.name == 'vec':
            result = owner.args[0]
            axis_expressions[id(node)] = result
            axis_mentions.append((node, result))

    def value_kind(node):
        if node.kind == 'name':
            type_, derived = axis_values.get(node.value, (None, False))
            if derived:
                axis_mentions.append((node, type_))
            return names.get(node.value)
        if (node.kind == 'call' and node.value == 'SortedList' and 'SortedList' not in names
                and not node.extra.get('types') and len(node.children) <= 1):
            if node.children:
                source, = node.children
                if source.kind == 'array':
                    if not source.children or not all(pure_integer(item) for item in source.children):
                        return None
                elif value_kind(source) not in {'input_int_vector', 'int_vector', ('input_row', 'int')}:
                    return None
            options = node.extra.get('kwargs', {})
            if options:
                if set(options) != {'key'}:
                    return None
                captures = sorted_key_captures(options['key'])
                if captures is None or any(names.get(name) != 'int' for name in captures):
                    return None
                if captures:
                    allowed_helpers.add('sorted_key_capture')
            allowed_helpers.add('SortedList')
            sorted_lists.append(node)
            return 'sorted_int_list'
        if node.kind == 'slice':
            owner, *bounds = node.children
            kind = value_kind(owner)
            vector = isinstance(kind, tuple) and kind[0] in {'input_row', 'input_vector'} and kind[1] in _SCALAR_INPUT_TYPES
            sorted_list = kind == 'sorted_int_list'
            if ((sorted_list or kind in {'input_int_vector', 'int_vector', 'string', 'str', 'std::string'} or vector)
                    and all(pure_integer(bound) for bound in bounds)):
                allowed_helpers.update(('cpp_sequence_slice', 'CppSliceRequest', 'cpp_slice_bound'))
                sequence_slices.append((node, sorted_list))
                return 'int_vector' if sorted_list else kind
            return None
        if kind := lazy_kind(node):
            return kind
        if (node.kind in {'call', 'method'} and node.value in {'enumerate', 'zip'}
                and (node.kind == 'method' or node.value not in names)
                and not any(node.extra.get(key) for key in ('pointer', 'types'))
                and node.children):
            kwargs = node.extra.get('kwargs', {})
            operands = node.children
            if node.value == 'enumerate':
                operands = operands[:1]
                start = kwargs.get('start')
                if node.kind == 'method' and len(node.children) == 2 and not kwargs:
                    start = node.children[1]
                    valid = pure_integer(start)
                else:
                    valid = (len(node.children) == 1 and set(kwargs) <= {'start'}
                             and (start is None or pure_integer(start)))
                arity = 2
            else:
                arity = len(operands)
                valid = (arity >= 2 and set(kwargs) <= {'strict'}
                         and ('strict' not in kwargs or kwargs['strict'].kind in {'literal', 'name'}
                              and value_kind(kwargs['strict']) == 'bool'))
            if valid and all(arg.kind == 'name' and names.get(arg.value) == 'input_int_vector'
                             for arg in operands):
                allowed_helpers.add(node.value)
                eager_adapters.append(node)
                return ('eager_rows', arity)
        if (node.kind == 'call' and names.get(node.value) == 'matrix_int' and len(node.children) == 2
                and not any(node.extra.get(key) for key in ('pointer', 'kwargs', 'types'))
                and all(value_kind(index) == 'int' for index in node.children)):
            return 'int'
        if (node.kind in {'call', 'method'} and node.value == 'sum' and len(node.children) == 1
                and (node.kind == 'method' or 'sum' not in names)
                and not any(node.extra.get(key) for key in ('pointer', 'kwargs', 'types'))):
            if value_kind(node.children[0]) in {'input_int_vector', 'int_vector', ('input_row', 'int')}:
                allowed_helpers.add('cpp_member_sum' if node.kind == 'method' else 'cpp_sum')
                vector_sums.append(node)
                return 'int'
        if (parser.stock_ac_header_line is not None and node.kind == 'call'
                and node.token.line > parser.stock_ac_header_line and node.value in AXIS_REDUCTIONS - AXIS_SUM_ALIASES.keys()
                and node.value not in names and not any(node.extra.get(key) for key in ('pointer', 'types'))
                and node.children):
            args, kwargs = node.children, node.extra.get('kwargs', {})
            axis = (args[1] if len(args) == 2 and not kwargs else
                    kwargs.get('axis') if len(args) == 1 and set(kwargs) == {'axis'} else None)
            if axis is not None and pure_integer(axis):
                operand = value_kind(args[0])
                if operand in {'input_int_vector', 'string_vector'}:
                    element = 'int' if operand == 'input_int_vector' else 'string'
                    record_axis(node, axis, 1)
                    return element
                if isinstance(operand, tuple) and operand[1] in _SCALAR_INPUT_TYPES:
                    shape, element = operand
                    if shape == 'input_matrix':
                        record_axis(node, axis, 2)
                        return 'int_vector' if element == 'int' else ('input_row', element)
                    if shape in {'input_row', 'input_vector'}:
                        record_axis(node, axis, 1)
                        return element
        if (parser.stock_ac_header_line is not None and node.kind == 'call'
                and node.token.line > parser.stock_ac_header_line and len(node.children) == 1
                and not any(node.extra.get(key) for key in ('pointer', 'kwargs', 'types'))):
            axis = re.fullmatch(r'(axis_(?:sum|min|max))\s*<\s*([01])\s*>', node.value)
            name = axis[1] if axis else node.value
            if name not in names and (axis or name in {'row_sums', 'col_sums'}):
                # ac.hpp owns these calls. Only classify proved input shapes;
                # the emitter keeps C++ name lookup and the original overload.
                operand = value_kind(node.children[0])
                dimension = axis[2] if axis else '1' if name == 'row_sums' else '0'
                if isinstance(operand, tuple):
                    shape, element = operand
                    if element in _SCALAR_INPUT_TYPES and shape == 'input_matrix':
                        # The native column sum cannot bind vector<bool>'s proxy
                        # to the mutable accumulator reference.
                        if element == 'bool' and dimension == '0' and name in {'axis_sum', 'col_sums'}:
                            return None
                        return 'int_vector' if element == 'int' else ('input_row', element)
                    if (element in _SCALAR_INPUT_TYPES and axis and dimension == '0'
                            and shape in {'input_row', 'input_vector'}):
                        return element
                if axis and dimension == '0':
                    if operand == 'input_int_vector':
                        return 'int'
                    if operand == 'string_vector':
                        return 'string'
            if name == 'swap_key_value' and name not in names:
                # The native scalar-range overload yields map<element, int>.
                operand = value_kind(node.children[0])
                if operand in {'input_int_vector', 'int_vector', 'string_vector'}:
                    return ('reverse_index', ('string' if operand == 'string_vector' else 'int', 'int'))
                if isinstance(operand, tuple):
                    shape, element = operand
                    if shape in {'input_row', 'input_vector'} and element in _SCALAR_INPUT_TYPES:
                        return ('reverse_index', (element, 'int'))
                    if shape == 'pair_vector':
                        first, second = element
                        return ('reverse_index', (second, first))
        matrix = node.extra.get('kuma_stock_matrix')
        if matrix is not None and matrix.type.name == 'matrix':
            if matrix.type.args[0].name in {'i32', 'i64'}:
                return 'matrix_int'
            if matrix.type.args[0].name == 'dynamic_modint' and parser.allow_stock_dynamic_modint_matrix:
                return 'matrix_dynamic'
        if node.kind == 'method' and node.children:
            receiver = value_kind(node.children[0])
            args = tuple(map(value_kind, node.children[1:]))
            if not any(node.extra.get(key) for key in ('pointer', 'kwargs', 'types')):
                if receiver == 'sorted_int_list':
                    if not args:
                        return {'snapshot': 'int_vector', 'size': 'int',
                                'empty': 'bool', 'pop': 'int'}.get(node.value)
                    if len(args) == 1 and pure_integer(node.children[1]):
                        return {'try_kth': 'sorted_int_optional', 'discard': 'bool', 'pop': 'int',
                                'bisect_left': 'int', 'bisect_right': 'int',
                                'add': 'sorted_int_mutation', 'remove': 'sorted_int_mutation'}.get(node.value)
                if receiver == 'sorted_int_optional':
                    if not args:
                        return {'value': 'int', 'has_value': 'bool'}.get(node.value)
                    if node.value == 'value_or' and len(args) == 1 and pure_integer(node.children[1]):
                        return 'int'
            if (isinstance(receiver, tuple)
                    and not any(node.extra.get(key) for key in ('pointer', 'kwargs', 'types'))):
                if receiver[0] == 'eager_rows' and node.value == 'size' and not args:
                    return 'int'
                if receiver[0] == 'eager_tuple' and node.value == 'get' and len(args) == 1:
                    slot = tuple_get_literal(node.children[1])
                    if 0 <= slot < receiver[1]:
                        tuple_gets.append((node, slot))
                        return 'int'
                if receiver[0] == 'reverse_index':
                    if node.value in ('size', 'empty') and not args:
                        return 'int' if node.value == 'size' else 'bool'
                    key, mapped = receiver[1]
                    compatible = {'str', 'string', 'std::string'} if key in {'str', 'string', 'std::string'} else {key}
                    if node.value in ('at', 'contains') and len(args) == 1 and args[0] in compatible:
                        if node.value == 'contains':
                            reverse_contains.append(node)
                        return mapped if node.value == 'at' else 'bool'
            if not node.extra.get('pointer') and not node.extra.get('kwargs'):
                if receiver in {'matrix_int', 'matrix_dynamic'}:
                    if node.value in {'row_count', 'column_count'} and not args:
                        return 'int'
                    if node.value == 'at' and args == ('int', 'int'):
                        return 'int' if receiver == 'matrix_int' else 'dynamic'
                if receiver == 'dynamic' and node.value == 'val' and not args:
                    return 'int'
                if receiver == 'fixed_modint' and node.value == 'val' and not args and not node.extra.get('types'):
                    return 'int'
                if (acl_modint_header and receiver in _ACL_FIXED_TYPES and node.value == 'val' and not args
                        and not node.extra.get('types')):
                    return 'int'
        if node.kind == 'literal':
            literal = node.extra.get('type')
            if literal in _LITERAL_TYPES:
                return 'int' if literal in {'i32', 'i64'} else literal
        if (parser.stock_ac_header_line is not None and node.kind == 'array' and node.children
                and node.token.line > parser.stock_ac_header_line and 'pair' not in names):
            def literal_pair(row):
                if (row.kind == 'call' and row.value == 'pair' and len(row.children) == 2
                        and not any(row.extra.get(key) for key in ('types', 'kwargs', 'pointer'))
                        and all(entry.kind == 'literal' for entry in row.children)):
                    return tuple(value_kind(entry) for entry in row.children)
                return None

            pair = literal_pair(node.children[0])
            if pair and None not in pair and all(literal_pair(row) == pair for row in node.children[1:]):
                return ('pair_vector', pair)
        if (math_header and node.kind == 'call' and node.value == 'arith_sum' and 'arith_sum' not in names
                and not any(node.extra.get(key) for key in ('kwargs', 'types', 'pointer'))
                and len(node.children) == 3 and all(value_kind(arg) == 'int' for arg in node.children)):
            return 'int'
        if graph_header and node.kind == 'array' and node.children:
            if all(value_kind(child) in {'string', 'str'} for child in node.children):
                return 'string_vector'
            if all(child.kind == 'tuple' and len(child.children) == 2
                   and all(part.kind == 'literal' and value_kind(part) == 'int'
                           for part in child.children) for child in node.children):
                return 'directions'
        if node.kind == 'index' and len(node.children) == 2:
            owner, index = node.children
            kind = value_kind(owner)
            if isinstance(kind, tuple) and pure_integer(index):
                shape, element = kind
                if shape == 'input_matrix':
                    return ('input_row', element)
                if shape == 'input_row':
                    return 'bool_proxy' if element == 'bool' else element
                if shape == 'eager_rows' and owner.kind == 'name':
                    return ('eager_tuple', element)
        if (prepare and node.kind == 'index' and len(node.children) == 2
                and value_kind(node.children[0]) == 'int_vector'):
            pure_integer(node.children[1])
        if graph_header:
            return _graph_value_kind(node, value_kind, names, filtered=filtered_graph_header)
        return None

    def tuple_output(kind):
        return isinstance(kind, tuple) and kind[0] in {'eager_rows', 'eager_tuple'}

    def simple_kind(kind):
        if kind in {'sorted_int_list', 'sorted_int_optional', 'sorted_int_mutation'}:
            return False
        if tuple_output(kind) or isinstance(kind, tuple) and (
                kind[0] in {'reverse_index', 'pair_vector'} or kind[1] == 'fixed_modint'):
            return False
        return kind is not None and kind not in _GRAPH_RESULTS and kind not in (*_ACL_FIXED_TYPES, 'fixed_modint')

    def simple_value(node):
        return simple_kind(value_kind(node))

    def stock_trace_operand(node):
        if node.kind == 'index' and len(node.children) == 2:
            owner, index = node.children
            # A stock integer vector and a side-effect-free integer subscript.
            if not stock_trace_operand(owner) or not pure_integer(index):
                return False
            return value_kind(owner) == 'int_vector' and value_kind(node) == 'int'
        return ((node.kind in ('name', 'literal')
                 or node.kind == 'member' and len(node.children) == 1 and node.children[0].kind == 'name')
                and value_kind(node) in ('int', 'int_vector', 'bool', 'char', 'f64', 'string', 'str'))

    allowed_helpers = set()
    vector_loops = []

    def verify_block(statements):
        nonlocal dynamic_used, fixed_input_used
        for statement in statements:
            if statement.kind == 'write' and all(simple_value(value) for value in statement.children):
                continue
            if (statement.kind == 'read' and not statement.extra.get('index1') and statement.children
                    and all(target.kind in {'name', 'index'}
                            and value_kind(target) in {'fixed_modint', 'int', 'f64', 'double', 'bool',
                                                       'char', 'string', 'str', 'std::string'}
                            for target in statement.children)):
                allowed_helpers.add('check_input')
                continue
            if statement.kind == 'for' and len(statement.children) == 1:
                source, = statement.children
                pattern = statement.extra.get('pattern')
                loop_body = statement.extra.get('body', ())
                bind_name = (pattern is not None and pattern.kind == 'bind_name'
                             and not pattern.extra.get('reference') and stock_cpp_identifier(pattern.value))
                bounds = range_loop_arguments(source)
                if (bind_name and pattern.value not in names and bounds is not None
                        and len(bounds) == 2 and len(loop_body) == 2
                        and bounds[0].kind == 'literal' and bounds[0].value == '0'
                        and bounds[0].extra.get('type') in ('i32', 'i64')
                        and bounds[1].kind == 'name' and names.get(bounds[1].value) == 'int'):
                    binding, edge = loop_body
                    value = binding.children[0] if binding.kind == 'declare' and len(binding.children) == 1 else None
                    match = (re.fullmatch(r'\s*([A-Za-z_][A-Za-z_0-9]*)\.add_edge\(([^()]*)\);\s*', edge.value)
                             if edge.kind == 'cpp_stmt' else None)
                    if (value is not None and value.kind == 'call' and value.value == 'input'
                            and not value.children and not value.extra.get('types') and not value.extra.get('kwargs')
                            and not binding.extra.get('type') and match
                            and names.get(match[1]) in ({'max_flow', 'min_cost_flow', 'native_graph'}
                                                         if graph_header else {'max_flow', 'min_cost_flow'})
                            and len(binding.value) == (4 if names[match[1]] == 'min_cost_flow' else 3)
                            and len(set(binding.value)) == len(binding.value)
                            and all(stock_cpp_identifier(n) and n not in names and n != pattern.value for n in binding.value)
                            and [arg.strip() for arg in match[2].split(',')] == binding.value):
                        allowed_helpers.update(('read', 'range_bound'))
                        range_loops.append(statement)
                        continue
                if bind_name:
                    kind = value_kind(source)
                    # Direct scalar vectors gain axis typing without widening loop lowering.
                    if isinstance(kind, tuple) and kind[0] not in {'input_vector', 'reverse_index', 'pair_vector'}:
                        shape, element = kind
                        item = (('input_row', element) if shape == 'input_matrix'
                                else 'bool_proxy' if element == 'bool' else element)
                        loops = vector_loops
                    elif bounds is not None and all(pure_integer(bound) for bound in bounds):
                        item = 'int'
                        allowed_helpers.add('range_bound')
                        loops = range_loops
                    else:
                        return False
                    outer = names.copy()
                    outer_axis_values = axis_values.copy()
                    names[pattern.value] = item
                    axis_values.pop(pattern.value, None)
                    try:
                        if not verify_block(loop_body):
                            return False
                    finally:
                        names.clear()
                        names.update(outer)
                        axis_values.clear()
                        axis_values.update(outer_axis_values)
                    loops.append(statement)
                    continue
            if statement.kind == 'cpp_stmt':
                mutation = re.fullmatch(
                    r'\s*([A-Za-z_]\w*)\s*\.\s*(?:add|remove|discard)\s*\(\s*'
                    r'([+-]?[0-9]+|[A-Za-z_]\w*)\s*\)\s*;\s*', statement.value)
                if (mutation and names.get(mutation[1]) == 'sorted_int_list'
                        and (re.fullmatch(r'[+-]?[0-9]+', mutation[2]) or names.get(mutation[2]) == 'int')):
                    continue
                if graph_header and _observe_native_graph(statement.value, names, stock_cpp_identifier, pending_starts):
                    continue
                if _observe_native_geometry_acl(statement.value, names, stock_cpp_identifier,
                                                geometry=geometry_header, point=point_header, acl=acl_modint_header):
                    continue
                if graph_header and ac_header and 'trace' not in names:
                    if (trace_call := _CPP_SCALAR_TRACE.fullmatch(statement.value)) and all(
                            names.get(arg.strip()) in {'int', 'bool', 'char', 'f64', 'string', 'str'}
                            for arg in trace_call[1].split(',')):
                        continue  # Preserve the stock macro with its original operands.
                if numeric_header and (product := _CPP_INNER_PRODUCT.fullmatch(statement.value)):
                    target, left, right = product.groups()
                    if (stock_cpp_identifier(target) and target not in names
                            and names.get(left) == names.get(right) == 'input_int_vector'):
                        names[target] = 'int'
                        continue
                match = re.fullmatch(r'\s*([A-Za-z_][A-Za-z_0-9]*)\.add_edge\(([^()]*)\);\s*', statement.value)
                if match and names.get(match[1]) in {'max_flow', 'min_cost_flow'}:
                    args = [arg.strip() for arg in match[2].split(',')]
                    arity = 3 if names[match[1]] == 'max_flow' else 4
                    if (len(args) == arity and all(re.fullmatch(r'[0-9]+', arg)
                                                  or names.get(arg) == 'int' for arg in args)):
                        continue
            if statement.kind == 'exprstmt' and len(statement.children) == 1:
                call, = statement.children
                if (call.kind == 'method' and call.value in {'add', 'remove'}
                        and value_kind(call) == 'sorted_int_mutation'):
                    continue
                if (parser.allow_stock_dynamic_modint_matrix and call.kind == 'call'
                        and re.fullmatch(r'set_mod\s*<\s*-?[0-9]+\s*>', call.value)
                        and not call.extra.get('kwargs') and len(call.children) == 1
                        and value_kind(call.children[0]) == 'int'):
                    dynamic_used = True
                    allowed_helpers.add('DynamicModint')
                    continue
                if (call.kind == 'method' and call.value == 'add_edge'
                        and value_kind(call) == 'int'):
                    continue
                # Keep the stock macro invocation, so LOCAL still shows the
                # same trace and judge builds still do not evaluate its operands.
                if (graph_header and parser.stock_ac_header_line is not None
                        and call.kind == 'call' and call.value == 'trace' and 'trace' not in names
                        and not any(call.extra.get(k) for k in ('types', 'kwargs', 'pointer'))
                        and call.children
                        and all(stock_trace_operand(arg) for arg in call.children)):
                    continue
                if (call.kind == 'call' and call.value == 'print' and call.value not in names
                        and not call.extra.get('types')
                        and all((key in ('sep', 'row_sep', 'end') and value_kind(value) in ('str', 'string'))
                                or (key == 'flush' and value_kind(value) == 'bool')
                                for key, value in call.extra.get('kwargs', {}).items())):
                    kinds = [value_kind(arg) for arg in call.children]
                    maps = [kind for kind in kinds if isinstance(kind, tuple) and kind[0] == 'reverse_index']
                    if all(simple_kind(kind) or tuple_output(kind) or kind in maps for kind in kinds):
                        allowed_helpers.update(('PrintOptions', 'print'))
                        if any(isinstance(kind, tuple) and kind[0] == 'input_matrix' for kind in kinds):
                            output_features[RuntimeFeature.STOCK_MATRIX_PRINT].append(call)
                        if 'bool_proxy' in kinds:
                            output_features[RuntimeFeature.STOCK_BOOL_PROXY_PRINT].append(call)
                        if any(map(tuple_output, kinds)):
                            output_features[RuntimeFeature.STOCK_TUPLE_PRINT].append(call)
                        if maps:
                            output_features[RuntimeFeature.STOCK_MAP_PRINT].append(call)
                        continue
            if statement.kind == 'declare' and len(statement.children) == 1:
                value, = statement.children
                if (filtered_graph_header and statement.extra.get('type') == 'auto' and len(statement.value) == 1
                        and stock_cpp_identifier(statement.value[0]) and statement.value[0] not in names
                        and value.kind == 'cpp_expr' and value.extra.get('captureless_lambda')
                        and (predicate := _CPP_EDGE_FILTER.fullmatch(value.value))
                        and stock_cpp_identifier(predicate[1])):
                    names[statement.value[0]] = 'edge_filter'
                    continue
                if value.extra.get('kuma_stock_fixed_modint'):
                    if (len(statement.value) != 1 or not stock_cpp_identifier(statement.value[0])
                            or not all(pure_integer(arg) for arg in value.children)):
                        return False
                    names[statement.value[0]] = 'fixed_modint'
                    axis_values.pop(statement.value[0], None)
                    continue
                fixed = value.extra.get('kuma_stock_fixed_modint_input', ())
                if fixed:
                    rank = len(value.children)
                    split = len(statement.value) > 1
                    kinds = [
                        'fixed_modint' if re.fullmatch(r'::atcoder::static_modint<[0-9]+>', spelling)
                        else 'int' if spelling in {'int', 'long long', 'll', 'i32', 'i64'}
                        else spelling if spelling in _SCALAR_INPUT_TYPES else None
                        for spelling in fixed
                    ]
                    if (len(statement.value) != len(kinds) or not all(map(stock_cpp_identifier, statement.value))
                            or not all(kinds) or 'fixed_modint' not in kinds
                            or value.extra.get('kwargs') or rank > (1 if split else 2)
                            or not all(pure_integer(bound) for bound in value.children)):
                        return False
                    if split and rank == 1:
                        allowed_helpers.update(('read', 'checked_input_dimension'))
                    else:
                        allowed_helpers.update((('read',), ('read_vec', 'checked_input_dimension'),
                                                ('read_mat', 'checked_input_shape'))[rank])
                    fixed_input_used = True
                    if rank:
                        kinds = [('input_row' if rank == 1 else 'input_matrix', kind) for kind in kinds]
                    names.update(zip(statement.value, kinds, strict=True))
                    for name in statement.value:
                        axis_values.pop(name, None)
                    continue
            if statement.kind == 'declare' and (matrix_type := statement.extra.get('kuma_matrix_decl_type')):
                if (matrix_type.name != 'matrix' or matrix_type.args[0].name not in {'i32', 'i64'}
                        or len(statement.value) != 1 or not stock_cpp_identifier(statement.value[0])
                        or len(statement.children) != 1 or value_kind(statement.children[0]) != 'matrix_int'):
                    return False
                names[statement.value[0]] = 'matrix_int'
                axis_values.pop(statement.value[0], None)
                continue
            if (statement.kind != 'declare' or statement.extra.get('type')
                    or set(statement.extra) - {'type', 'name_tokens'} or len(statement.children) != 1
                    or not all(stock_cpp_identifier(name) for name in statement.value)):
                return False
            value, = statement.children
            known_type = None
            derived = False
            if value.kind == 'call' and value.value == 'input':
                types = value.extra.get('types', ())
                if (value.extra.get('kwargs') or len(types) > 1
                        or any(type_ not in _SCALAR_INPUT_TYPES for type_ in types)
                        or len(value.children) > 2 or not all(simple_value(arg) for arg in value.children)
                        or (len(statement.value) != 1 and (types or value.children))):
                    return False
                spelling = (types[0] if types else 'i64').removeprefix('std::').replace('long long', 'longlong')
                known_type = Type(ALIASES.get(spelling, spelling))
                for _ in value.children:
                    known_type = Type('vec', (known_type,))
                if len(value.children) == 2:
                    allowed_helpers.update(('read_mat', 'checked_input_shape'))
                    element = types[0] if types else 'i64'
                    if element in {'int', 'long long', 'll', 'i32', 'i64'}:
                        element = 'int'
                    result = ('input_matrix', element)
                elif value.children:
                    allowed_helpers.update(('read_vec', 'checked_input_dimension'))
                    element = types[0] if types else 'i64'
                    if element in {'int', 'long long', 'll', 'i32', 'i64'}:
                        result = 'input_int_vector'
                    else:
                        result = ('string_vector' if element in {'str', 'string', 'std::string'}
                                  else ('input_vector', element))
                else:
                    allowed_helpers.add('read')
                    type_ = types[0] if types else 'i64'
                    result = 'int' if type_ in {'int', 'long long', 'll', 'i32', 'i64'} else type_
            elif len(statement.value) == 1 and (result := value_kind(value)) is not None:
                known_type = axis_type(value)
                derived = id(value) in axis_expressions
                if result == 'matrix_dynamic':
                    dynamic_used = True
                    allowed_helpers.update(('DynamicModint', 'validate_current_modints'))
            else:
                return False
            names.update((name, result) for name in statement.value)
            for name in statement.value:
                axis_values.pop(name, None)
            if len(statement.value) == 1 and known_type is not None:
                axis_values[statement.value[0]] = known_type, derived
                if derived:
                    axis_mentions.append((statement, known_type))
        return True

    if not verify_block(body) or pending_starts:
        return None
    if not stock_collection_preprocessing(parser, filename, compile_commands):
        return None
    if prepare or prepare_axes:
        for node, axis, rank in axis_calls:
            node.extra['kuma_stock_axis'] = axis, rank
    if prepare_axes:
        for node, type_ in axis_mentions:
            node.extra['kuma_stock_axis_type'] = type_
        return True
    if prepare:
        for node in reverse_contains:
            node.extra['kuma_stock_reverse_contains'] = True
        for node in native_indices:
            node.extra['kuma_proven_integer_index'] = True
        for node in range_loops:
            node.extra['kuma_stock_range_loop'] = True
        for node in vector_loops:
            node.extra['kuma_stock_vector_loop'] = True
        for node in vector_sums:
            node.extra['kuma_stock_vector_sum'] = True
        for node in eager_adapters:
            node.extra['kuma_stock_eager_adapter'] = True
        for node, sorted_list in sequence_slices:
            node.extra['kuma_stock_sequence_slice'] = True
            if sorted_list:
                node.extra['kuma_stock_sorted_list_slice'] = True
        for node in sorted_lists:
            node.extra['kuma_stock_sorted_list'] = True
        for node, slot in tuple_gets:
            node.extra['kuma_stock_eager_tuple_slot'] = slot
        for node, source in lazy_sources:
            node.extra['kuma_stock_lazy_source'] = source
        for feature, calls in output_features.items():
            for call in calls:
                call.extra.setdefault('kuma_stock_output_features', set()).add(feature)
        return True

    # Cross-check the actual emitted surface, not source spellings. A change to
    # any of the whitelisted lowerings must not silently demand another helper.
    try:
        tokens = [t for t in lex(emitted_body, cpp=True) if t.kind not in {'NEWLINE', 'EOF'}]
    except KumaError:
        return None
    used_helpers = set()
    for i, token in enumerate(tokens):
        if token.kind == 'IDENT' and token.text == 'kuma_rt':
            if (i + 2 >= len(tokens) or tokens[i + 1].text != '::'
                    or tokens[i + 2].text not in allowed_helpers):
                return None
            used_helpers.add(tokens[i + 2].text)
    if dynamic_used:
        return KEEP_FULL_RUNTIME_WITHOUT_ADAPTERS
    selected = lowered_features & set(STOCK_HELPER_FEATURES.values())
    if selected != {STOCK_HELPER_FEATURES[helper] for helper in used_helpers}:
        return None
    sorted_slice_used = any(sorted_list for _, sorted_list in sequence_slices)
    if sorted_slice_used != (RuntimeFeature.SORTED_LIST_SLICE in lowered_features):
        return None
    if sorted_slice_used:
        selected.add(RuntimeFeature.SORTED_LIST_SLICE)
    for feature, calls in output_features.items():
        if bool(calls) != (feature in lowered_features):
            return None
        if calls:
            selected.add(feature)
    if fixed_input_used != (RuntimeFeature.STOCK_FIXED_MODINT_READ in lowered_features):
        return None
    if fixed_input_used:
        selected.add(RuntimeFeature.STOCK_FIXED_MODINT_READ)
    sorted_list = '#include "kuma_sorted_list.hpp"\n' if RuntimeFeature.SORTED_LIST in selected else ''
    parts = runtime_parts((selected - SLICE_FEATURES - {RuntimeFeature.SORTED_LIST}) | {RuntimeFeature.STOCK_INIT})
    return (COMPACT_RUNTIME_MARKER + '\nnamespace kuma_rt {\n' + ''.join(parts) + '}\n'
            + sorted_list + sequence_view_include(selected) + slice_include(selected))


def verified_fixed_functions(parser, functions, body, emitted, filename, compile_commands, editor_flags):
    """Prove a closed fixed-modint program, with or without functions."""
    from .compile_config import stock_cpp_flags
    from .cpp_interop import stock_collection_preprocessing, stock_cpp_identifier, stock_fixed_modint_signature_type

    if (parser.stock_ac_header_line is None or not stock_cpp_flags(editor_flags)
            or any(not _STOCK_HEADER.fullmatch(t.text) for t in parser.tokens if t.kind == 'CPP_DIRECTIVE')
            or re.search(r'(?m)^[ \t]*%:|\?\?/|\\[ \t]*\n', parser.source)
            or any(t.kind == 'IDENT' and t.text in {'kuma_rt', 'ac_detail', 'std'} for t in parser.tokens)
            or not stock_collection_preprocessing(parser, filename, compile_commands)):
        return False
    function_names = {f.value for f in functions}
    if len(function_names) != len(functions) or any(
            not stock_cpp_identifier(f.value) or not f.extra.get('kuma_stock_fixed_modint_signature')
            for f in functions):
        return False

    def expression(node, names):
        if node.kind == 'literal':
            return True
        if node.kind == 'name':
            return node.value in names
        if node.kind == 'call':
            if not (node.value in function_names | {'input', 'print', 'matrix'}
                    or re.fullmatch(r'modint\s*<\s*[0-9]+\s*>', node.value)):
                return False
            kwargs = node.extra.get('kwargs', {})
            if kwargs and (node.value != 'input' or set(kwargs) != {'until'}
                           or kwargs['until'].kind != 'name' or kwargs['until'].value != 'EOF'):
                return False
            if node.value == 'input' and any(
                    not re.fullmatch(r'(?:i32|i64|ll|modint\s*<\s*[0-9]+\s*>)', t)
                    for t in node.extra.get('types', ())):
                return False
        elif node.kind == 'method':
            if node.value not in {'val', 'at', 'size'} or node.extra.get('pointer') or node.extra.get('kwargs'):
                return False
        elif node.kind == 'binary':
            if node.value not in {'+', '-', '*'}:
                return False
        elif node.kind == 'unary':
            if node.value not in {'+', '-'}:
                return False
        elif node.kind == 'postfix':
            if node.value not in {'++', '--'}:
                return False
        elif node.kind not in {'index', 'array'}:
            return False
        return all(expression(child, names) for child in node.children)

    def block(statements, names):
        names = set(names)
        for stmt in statements:
            if stmt.kind == 'cpp_stmt':
                if lowered := stmt.extra.get('kuma_stock_fixed_modint_statement'):
                    if not block([lowered], names):
                        return False
                else:
                    match = re.fullmatch(r'\s*return\s+([A-Za-z_][A-Za-z_0-9]*)\s*;\s*', stmt.value)
                    if not match or match[1] not in names:
                        return False
                continue
            if stmt.kind == 'declare':
                if (len(stmt.children) != 1 or not all(stock_cpp_identifier(n) and n not in names
                                                       for n in stmt.value)
                        or not expression(stmt.children[0], names)):
                    return False
                if stmt.extra.get('type') and not (stmt.extra.get('kuma_stock_fixed_modint_input_decl_type')
                                                   or stmt.extra.get('kuma_matrix_decl_type')):
                    return False
                names.update(stmt.value)
            elif stmt.kind == 'assign':
                if (stmt.value != '=' or len(stmt.children) != 2 or stmt.children[0].kind != 'name'
                        or stmt.children[0].value not in names or not expression(stmt.children[1], names)):
                    return False
            elif stmt.kind == 'exprstmt':
                if len(stmt.children) != 1 or not expression(stmt.children[0], names):
                    return False
            elif stmt.kind == 'return':
                if len(stmt.children) != 1 or not expression(stmt.children[0], names):
                    return False
            else:
                return False
        return True

    for function in functions:
        params = [name for name, _ in function.extra['params']]
        if (len(set(params)) != len(params) or not all(stock_cpp_identifier(n) for n in params)
                or not all(stock_fixed_modint_signature_type(t) for _, t in function.extra['params'])
                or not stock_fixed_modint_signature_type(function.extra['result'])
                or not block(function.extra['body'], params)):
            return False
    if not block(body, set()):
        return False
    allowed = {'PrintOptions', 'checked_input_dimension', 'checked_input_shape', 'init',
               'kuma_arithmetic_scalar', 'kuma_numeric_vector', 'kuma_vector_add',
               'kuma_vector_mul', 'kuma_vector_rmul', 'kuma_vector_same_size', 'kuma_vector_sub',
               'print', 'read', 'read_all', 'read_mat', 'read_vec', 'string_repeat'}
    try:
        tokens = [t for t in lex(emitted, cpp=True) if t.kind not in {'NEWLINE', 'EOF'}]
    except KumaError:
        return False
    return all(i + 2 < len(tokens) and tokens[i + 1].text == '::' and tokens[i + 2].text in allowed
               for i, t in enumerate(tokens) if t.kind == 'IDENT' and t.text == 'kuma_rt')


def can_omit_number_algorithms(functions):
    """Check the fixed header for possible collisions with emitted Kuma functions."""
    from .compile_config import stock_package_root

    try:
        header = (stock_package_root() / 'include' / 'ac_math.hpp').read_text(encoding='utf-8')
        _, guard, body = header.partition(f'#ifndef {WITHOUT_NUMBER_ALGORITHMS}\n')
        if not guard:
            return False
        tokens = lex(body, cpp=True)
    except (OSError, ValueError, KumaError):
        return False
    if any(t.kind == 'CPP_DIRECTIVE' and not re.fullmatch(
            r'#[ \t]*(?:ifdef[ \t]+AC_HAS_ACL|ifndef[ \t]+AC_HAS_ACL|endif)[ \t]*', t.text)
           for t in tokens):
        return False
    names = {function.value for function in functions}
    return not any(t.kind == 'IDENT' and t.text in names for t in tokens)
