"""Conservative sequence specialization and read-only reduction fusion.

Sequence facts never reorder evaluation. Fusing map/filter only accepts
expression-bodied arrows in a non-throwing observer language. Internal
borrows never escape.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import replace
from .model import Node, arrow_patterns


class SequenceFacts:
    """A bounded set of checked owners in a straight-line region of pure v2.

    Keep facts at statement boundaries, never while probing expression types.
    Unknown statements, including callbacks and control flow, are barriers.
    """

    casts = frozenset(('i32', 'i64', 'i128', 'u32', 'u64', 'u128'))
    max_owners = 4
    reads = casts | {'len', 'size', 'sum', 'range_sum', 'contains', 'count', 'kth_smallest', 'kth_largest'}

    ordered_queries = frozenset(('min_element_idx', 'max_element_idx', 'minmax_element_idx',
                                 'is_sorted', 'is_sorted_until_idx'))
    threshold_queries = frozenset(('find_if_idx', 'find_if_not_idx', 'find_last_if_idx', 'find_last_if_not_idx',
                                   'count_if', 'count', 'any', 'all', 'every', 'some', 'any_of', 'all_of', 'none_of'))

    def __init__(self, compiler, *, base_only=False):
        from .compiler import BOUND_QUERY_CALLS, INTEGER_TYPES, RANGE_EXTREMA_CALLS, VALUE_INDEX_CALLS
        self.bounds = BOUND_QUERY_CALLS
        self.compiler = compiler
        self.integers = INTEGER_TYPES
        # When both new lowering and fully unoptimized output exceed the
        # byte limit, retain the earlier fusions without adding new helpers.
        self.extended = not base_only
        self.searches = VALUE_INDEX_CALLS if self.extended else {'find_idx', 'rfind_idx'}
        if self.extended:
            self.reads = self.reads | self.ordered_queries | RANGE_EXTREMA_CALLS | {
                'all_unique', 'is_unique', 'mex', 'is_permutation', 'unique_stable', 'has_common',
                'min_k_span', 'try_min_k_span', 'count_equal_pairs', 'count_pairs_with_sum', 'sliced', 'gcd_range'}
        self.facts = {}
        self.loop_value = None
        self.checking_loop_name = None
        self.index_helpers = {}
        self.rolling_helpers = {}
        self.helpers = {}

    def symbol(self, name):
        return next((scope[name] for scope in reversed(self.compiler.scopes) if name in scope), None)

    def builtin(self, node):
        if node.kind not in ('call', 'method') or node.extra.get('pointer'):
            return False
        types = node.extra.get('types')
        if types:
            typed_input = node.value == 'input' and self.casts.issuperset(types)
            typed_gcd = (self.extended and node.value == 'gcd_range' and len(types) == 1
                         and types[0] in ('u64', 'u128'))
            if not (typed_input or typed_gcd):
                return False
        return (self.symbol(node.value) is None and node.value not in self.compiler.named_functions
                and node.value not in self.compiler.records)

    @staticmethod
    def owned(symbol):
        return (symbol is not None and symbol.origins == frozenset({symbol.code})
                and not symbol.function and not symbol.iterator_owner)

    def independent(self, symbol):
        return self.owned(symbol) and not any(
            s is not symbol and symbol.code in s.origins
            for scope in self.compiler.scopes for s in scope.values())

    def vector(self, node, *, string=False):
        source = self.symbol(node.value) if node.kind == 'name' else None
        if not self.independent(source):
            return None
        t = source.type
        if (t.name == 'vec' and t.args[0] in self.integers) or (string and t.name == 'string'):
            return source
        return None

    @staticmethod
    def arrow(node):
        params = node.extra.get('params', ())
        if (node.kind == 'lambda' and node.extra.get('expression') and len(params) == 1
                and not params[0][1] and not arrow_patterns(node)):
            return params[0][0], node.children[0]
        return None

    def unit_slice(self, node):
        """An internal subrange, consumed immediately by a read-only scalar reduction."""
        if not self.extended or not node.children:
            return None
        if node.kind == 'slice':
            if node.extra['present'][2]:
                return None
        elif (node.value != 'sliced' or not self.builtin(node) or len(node.children) > 3
              or 'step' in node.extra.get('kwargs', {})):
            return None
        if not self.vector(node.children[0]) or not self.observes(node):
            return None
        # Lower all bound expressions with the normal type checks and in
        # source order. Only the final copy is replaced.
        if node.kind == 'slice':
            return self.compiler.expr(node, view_slice=True)
        return self.compiler.call(node, None, view_slice=True)

    def comparison(self, node, *, equality=False):
        """Recognize only a bare parameter compared to one invariant scalar."""
        arrow = self.arrow(node)
        if not arrow:
            return None
        param, body = arrow
        operators = ('==', '!=') if equality else ('<', '<=', '>', '>=')
        if body.kind != 'binary' or body.value not in operators:
            return None
        lhs, rhs = body.children
        left = body.value in ('<', '<=')
        if rhs.kind == 'name' and rhs.value == param:
            lhs, rhs, left = rhs, lhs, not left
        if lhs.kind != 'name' or lhs.value != param:
            return None
        if ((rhs.kind == 'name' and rhs.value != param)
                or (rhs.kind == 'literal' and rhs.extra.get('type') == 'i64')):
            return (body.value == '!=' if equality else left), rhs
        return None

    def threshold(self, node, sequence):
        """True for a true prefix, False for a true suffix, None without proof."""
        from .compiler import INTEGER
        if not self.extended or not self.builtin(node) or len(node.children) != 2:
            return None
        if node.value not in self.threshold_queries and node.value != 'filter':
            return None
        vector, callback = node.children
        order = self.compiler.sequence_order(vector, sequence)
        if not order or sequence.type.args[0] not in self.integers:
            return None
        test = self.comparison(callback)
        if test is None:
            return None
        left, bound = test
        wide = sequence.type.args[0] not in INTEGER
        if bound.kind == 'name':
            symbol = self.symbol(bound.value)
            if (not symbol or symbol.type not in self.integers
                    or (symbol is not self.loop_value and not self.independent(symbol))):
                return None
            wide |= symbol.type not in INTEGER
        if wide:
            if not self.compiler.allow_sequence_refinements:
                return None
            # Use the actual Kuma predicate throughout. It widens to i128 or
            # compares against u128 after checking the sign, never via C++'s
            # implicit conversion of a negative operand to unsigned.
            self.compiler.used_sequence_refinements = True
        return left == (order == 'less')

    def ordered_reduction(self, node, sequence, name, source, predicate):
        if (prefix := self.threshold(node, sequence)) is not None:
            return self.threshold_reduce(name, source, predicate, prefix)
        # Equality can hold in the middle, so it is NOT a monotone threshold.
        # Use a pair of bounds only for exact, same-type integer comparisons.
        if (not self.compiler.allow_sequence_refinements or not self.builtin(node)
                or node.value not in ('count', 'count_if', 'filter') or len(node.children) != 2
                or node.extra.get('kwargs')):
            return None
        owner, arrow = node.children
        order = self.compiler.sequence_order(owner, sequence)
        if not order or not (test := self.comparison(arrow, equality=True)):
            return None
        negate, bound = test
        if bound.kind == 'name':
            key = self.symbol(bound.value)
            if not key or (key is not self.loop_value and not self.independent(key)):
                return None
        else:
            key = self.compiler.literal(bound)
        if sequence.type.args[0] != key.type:
            return None
        self.compiler.used_sequence_refinements = True
        length = f'std::ranges::equal_range({source}, {key.code}, std::{order}<>{{}}).size()'
        if negate:
            length = f'{source}.size() - {length}'
        return f'static_cast<long long>({length})'

    def predicate(self, node):
        """Only non-throwing tests. Interleaving two predicates must be invisible."""
        arrow = self.arrow(node)
        if not arrow:
            return False
        param, body = arrow

        def safe(expr):
            if expr.kind == 'name':
                if expr.value == param or expr.value == self.checking_loop_name:
                    return True
                sym = self.symbol(expr.value)
                return bool(sym and sym.type in self.integers and (sym is self.loop_value or self.independent(sym)))
            if expr.kind == 'literal':
                return expr.extra.get('type') in ('i64', 'bool')
            if expr.kind != 'binary':
                return False
            left, right = expr.children
            if expr.value == '%':
                return (safe(left) and right.kind == 'literal' and right.extra.get('type') == 'i64'
                        and str(right.value).isdecimal() and str(right.value).strip('0') != '')
            return (expr.value in ('<', '>', '<=', '>=', '==', '!=', '&&', '||', '&', '|', '^')
                    and safe(left) and safe(right))

        return safe(body)

    def sorted_input(self, node):
        if self.builtin(node) and node.value == 'sorted' and node.children:
            source, order = self.vector(node.children[0]), self.sort_order(node)
            if source and order:
                return source, order
        return None

    def unordered_input(self, node, value):
        """After normal type checking, drop a whole sort for an order-insensitive read."""
        from .compiler import Value
        if self.compiler.allow_sequence_refinements and (ordered := self.sorted_input(node)):
            owner, _ = ordered
            if owner.type == value.type:
                self.compiler.used_sequence_refinements = True
                return node.children[0], Value(owner.code, owner.type, lvalue=True,
                                               origins=owner.origins, readonly=owner.readonly)
        return node, value

    def direct_windows(self, node):
        if (not self.builtin(node) or node.value != 'windows' or len(node.children) != 2
                or node.extra.get('kwargs') or node.extra.get('kuma_windows_binding')):
            return False
        source, width = node.children
        return (self.vector(source, string=True) is not None
                and width.kind in ('literal', 'name') and self.observes(width))

    def window_operation(self, row, site):
        """An exact row reduction, without a projection or a moving count key."""
        if not self.builtin(site) or site.extra.get('kwargs') or site.value == row:
            return None
        args = site.children
        if site.value == 'count' and len(args) == 2:
            key = args[1]
            if key.kind == 'name' and self.extended and key.value != row:
                if not self.independent(self.symbol(key.value)):
                    return None
            elif key.kind != 'literal' or key.extra.get('type') not in ('i64', 'char'):
                return None
            source = args[0]
        elif site.value == 'sum_all' and len(args) == 1:
            source = args[0]
        elif (site.value == 'sum' and len(args) == 1 and self.builtin(args[0])
              and args[0].value == 'to_vec' and len(args[0].children) == 1
              and not args[0].extra.get('kwargs')):
            source = args[0].children[0]
        else:
            return None
        return site if source.kind == 'name' and source.value == row else None

    def window_map(self, node):
        if (node.kind == 'method' and node.value == 'map' and self.builtin(node)
                and not node.extra.get('kwargs') and len(node.children) == 2
                and self.direct_windows(node.children[0]) and (arrow := self.arrow(node.children[1]))):
            return self.window_operation(*arrow)
        return None

    def observes(self, node, *, io=None):
        """Positive list: no user code, deferred views, references or writes."""
        if node.kind == 'member':
            if (self.extended and node.value in ('first', 'second') and not node.extra.get('pointer')
                    and node.children[0].value in ('range_min', 'range_max', 'range_minmax', 'range_span',
                                                   'minmax_element_idx', 'min_k_span', 'minmax', 'equal_range_idx')
                    and self.builtin(node.children[0])):
                return self.observes(node.children[0])
            return self.index_field(node) is not None
        if node.kind == 'name':
            symbol = self.symbol(node.value)
            if symbol is None:  # Includes loop variables before binding the pattern.
                return node.value not in self.compiler.named_functions and node.value not in self.compiler.records
            # A by-value loop variable has a separate emitted item name.
            # Scalar reads need no ownership; writes below always do.
            if symbol.type.name == 'vec' and not self.owned(symbol):
                return False
            t = symbol.type
            while t.name == 'vec':
                t = t.args[0]
            return t in self.integers or t.name == 'bool'
        if node.kind in ('call', 'method'):
            if not self.builtin(node):
                return False
            args = node.children
            if self.compiler.allow_sequence_refinements and node.value in self.bounds:
                self.compiler.used_sequence_refinements = True
                return (len(args) == 2 and self.vector(args[0]) is not None and self.observes(args[1])
                        and all(self.observes(v) for v in node.extra.get('kwargs', {}).values()))
            if self.compiler.allow_sequence_refinements and node.value in ('min', 'max', 'minmax'):
                self.compiler.used_sequence_refinements = True
                # scalar_extrema still snapshots both operands in source order.
                return (node.kind == 'call' and len(args) == 2 and not node.extra.get('kwargs')
                        and all(self.observes(arg) for arg in args))
            if self.compiler.allow_sequence_refinements and node.value == 'reversed':
                self.compiler.used_sequence_refinements = True
                return len(args) == 1 and not node.extra.get('kwargs') and self.vector(args[0]) is not None
            if node.value == 'windows':
                return self.direct_windows(node)
            if node.value in ('sum_all', 'row_sums', 'axis_sum', 'count_all'):
                return (self.extended and node.kind == 'call' and args and self.direct_windows(args[0])
                        and all(self.observes(arg) for arg in args[1:])
                        and all(self.observes(arg) for arg in node.extra.get('kwargs', {}).values()))
            if node.value == 'map':
                return self.window_map(node) is not None
            if node.value == 'sorted':
                return self.sorted_input(node) is not None
            if node.value in ('front', 'back'):
                return len(args) == 1 and not node.extra.get('kwargs') and self.sorted_input(args[0]) is not None
            if node.value == 'filter':
                return (len(args) == 2 and not node.extra.get('kwargs') and self.vector(args[0]) is not None
                        and self.predicate(args[1]))
            if (self.compiler.allow_sequence_refinements and node.value in ('count', 'count_if')
                    and len(args) == 2 and not node.extra.get('kwargs')
                    and (test := self.comparison(args[1], equality=True))):
                self.compiler.used_sequence_refinements = True
                return self.observes(args[0]) and self.observes(test[1])
            if (self.extended and node.value in self.threshold_queries and len(args) == 2
                    and (test := self.comparison(args[1]))):
                return (self.observes(args[0]) and self.observes(test[1])
                        and all(self.observes(arg) for arg in node.extra.get('kwargs', {}).values()))
            if node.value not in self.reads and node.value not in self.searches and node.value != io:
                return False
            if node.value in self.ordered_queries and len(args) != 1:
                return False
            if (node.value in self.searches or node.value in ('count', 'is_permutation')) and len(args) != 2:
                return False
            if (node.value == 'count' and args[0].kind in ('call', 'method') and args[0].value == 'filter'
                    and not node.extra.get('kwargs') and self.predicate(args[1])):
                return self.observes(args[0])
            if not all(self.observes(arg) for arg in node.extra.get('kwargs', {}).values()):
                return False
        elif node.kind not in ('literal', 'binary', 'unary', 'ternary', 'array', 'index', 'slice'):
            return False
        return all(self.observes(arg) for arg in node.children)

    def read_statement(self, node):
        if node.kind in ('exprstmt', 'declare') and len(node.children) == 1:
            return self.observes(node.children[0], io='input' if node.kind == 'declare' else 'print')
        if node.kind == 'assign' and node.children[0].kind == 'name':
            target = self.symbol(node.children[0].value)
            return (self.owned(target) and target.type in self.integers
                    and self.observes(node.children[1]))
        return False

    def inherit_order(self, node):
        """A checked value declaration makes an independent, ordered subsequence."""
        if (not self.compiler.allow_sequence_refinements or not self.facts or len(self.facts) == self.max_owners
                or node.kind != 'declare' or len(node.value) != 1 or 'rest_index' in node.extra
                or node.extra.get('type') not in (None, 'auto')):
            return
        expr = node.children[0]
        reverse = False
        if expr.kind == 'name':
            source = expr
        elif expr.kind == 'slice' and not expr.extra['present'][2]:
            source = expr.children[0]
        elif (self.builtin(expr) and expr.children
              and expr.value in ('filter', 'unique_stable', 'sliced', 'reversed')):
            # read_statement already rejected unknown callbacks and effects.
            if expr.value == 'sliced' and (len(expr.children) > 3 or 'step' in expr.extra.get('kwargs', {})):
                return
            reverse = expr.value == 'reversed'
            source = expr.children[0]
        else:
            return
        owner = self.vector(source)
        target = self.symbol(node.value[0])
        if not owner or not target or owner is target or target.type != owner.type:
            return
        order = self.known(source.value)
        if order in ('less', 'greater'):
            if reverse:
                order = 'greater' if order == 'less' else 'less'
            self.compiler.used_sequence_refinements = True
            self.establish(node.value[0], order)

    def producer(self, node):
        if node.kind not in ('exprstmt', 'declare') or len(node.children) != 1:
            return None
        call = node.children[0]
        if not self.builtin(call) or not call.children:
            return None
        kwargs = call.extra.get('kwargs', {})
        if node.kind == 'declare':
            if len(node.value) != 1 or node.extra.get('type') not in (None, 'auto'):
                return None
            if not self.extended and call.value not in ('sorted', 'prefix_sum2d'):
                return None
            name = node.value[0]
            if call.value == 'bfs' and len(call.children) == 2 and not kwargs:
                graph, sources = call.children
                symbol = self.symbol(graph.value) if graph.kind == 'name' else None
                if (self.independent(symbol) and symbol.type.name == 'graph'
                        and self.observes(sources, io='input')):
                    return name, 'bfs'
                return None
            if (call.value not in ('sorted', 'prefix_sum2d', 'prefix_sum3d')
                    or not self.observes(call.children[0], io='input')):
                return None
            if call.value in ('prefix_sum2d', 'prefix_sum3d'):
                if call.kind == 'call' and len(call.children) == 1 and not kwargs:
                    return name, call.value
                return None
        elif call.value in ('sort', 'stable_sort', 'sort_unique', 'reverse') and call.children[0].kind == 'name':
            name = call.children[0].value
            if call.value == 'reverse':
                if kwargs or len(call.children) != 1:
                    return None
                order = self.known(name)
                if order in ('less', 'greater'):
                    return name, 'greater' if order == 'less' else 'less'
                return None
        else:
            return None
        order = self.sort_order(call)
        return (name, order) if order else None

    @staticmethod
    def sort_order(call):
        kwargs = call.extra.get('kwargs', {})
        if kwargs.keys() - {'compare'} or len(call.children) + len(kwargs) > 2:
            return None
        compare = call.children[1] if len(call.children) == 2 else kwargs.get('compare')
        if compare is None:
            return 'less'
        params = compare.extra.get('params', ())
        if (compare.kind != 'lambda' or not compare.extra.get('expression') or len(params) != 2
                or arrow_patterns(compare)
                or any(annotation for _, annotation in params)):
            return None
        body = compare.children[0]
        if body.kind != 'binary' or body.value not in ('<', '>') or any(n.kind != 'name' for n in body.children):
            return None
        x, y = (p for p, _ in params)
        operands = tuple(n.value for n in body.children)
        if x == y or operands not in ((x, y), (y, x)):
            return None
        return 'less' if (operands == (x, y)) == (body.value == '<') else 'greater'

    def establish(self, name, fact):
        symbol = self.symbol(name)
        if not self.independent(symbol):
            return
        t = symbol.type
        if fact == 'bfs':
            if t.name != 'shortest_path_result' or t.args:
                return
        else:
            if fact == 'prefix_sum3d' and t.name == 'vec':
                t = t.args[0]
            if fact in ('prefix_sum2d', 'prefix_sum3d') and t.name == 'vec':
                t = t.args[0]
            if t.name != 'vec' or t.args[0] not in self.integers:
                return
        self.facts.pop(name, None)
        if len(self.facts) == self.max_owners:
            self.facts.pop(next(iter(self.facts)))
        self.facts[name] = symbol, fact

    def known(self, name):
        entry = self.facts.get(name)
        if entry and self.symbol(name) is entry[0] and self.independent(entry[0]):
            return entry[1]
        return None

    def emit(self, node):
        c = self.compiler
        loop = node.kind == 'rep' or (node.kind == 'for' and node.extra['pattern'].kind == 'bind_name'
                                     and not node.extra['pattern'].extra.get('reference'))
        if (loop and self.observes(node.children[0])) or node.kind == 'main_entry':
            # An effect at the end of iteration i also precedes the first read
            # of i+1. Never export a fact from a possibly empty loop.
            outer = self.loop_value
            try:
                if self.extended and node.kind == 'for':
                    # During the effect scan the pattern has not been bound.
                    # Actual lowering rechecks the bound symbol and its type.
                    self.checking_loop_name = node.extra['pattern'].value
                if not loop or not all(self.read_statement(s) for s in node.extra['body']):
                    self.facts.clear()
                self.checking_loop_name = None
                return c._stmt(node)
            finally:
                self.loop_value = outer
                self.checking_loop_name = None
                self.facts.clear()
        producer = self.producer(node)
        if not producer and self.read_statement(node):
            result = c._stmt(node)
            self.inherit_order(node)
            return result
        # A recognized whole-vector order change on an independent integer
        # owner cannot affect the other owners. All other barriers kill all.
        if not (self.extended and producer and producer[1] in ('less', 'greater')
                and self.vector(node.children[0].children[0])):
            self.facts.clear()
        c.sequence_facts = None
        try:
            result = c._stmt(node)
        finally:
            c.sequence_facts = self
        if producer:
            self.establish(*producer)
        return result

    def get(self, node, source):
        if node.kind == 'name' and (fact := self.known(node.value)):
            owner = self.facts[node.value][0]
            if source.code == owner.code and source.type == owner.type:
                return fact
        return None

    def index_field(self, node):
        """Only for direct value subscripts. Whole-field access still makes a copy."""
        if (not self.extended or node.kind != 'member' or node.extra.get('pointer')
                or node.children[0].kind != 'name'):
            return None
        name, field = node.children[0].value, node.value
        owner = self.symbol(name)
        if not self.independent(owner):
            return None
        from .compiler import GRAPH_RESULT_ACCESSORS, GRAPH_RESULT_FIELDS, I32, Type
        kind, source = owner.type.name, owner.code
        if kind == 'shortest_path_result':
            # A weighted result could throw when converting ANOTHER distance.
            if field == 'dist' and self.known(name) == 'bfs':
                return source, 'distance'
            if field in ('parent', 'parent_edge'):
                return source, field
        if ((kind == 'bellman_ford_result' and field in ('parent', 'parent_edge', 'negative'))
                or (kind == 'lowest_common_ancestor' and field == 'depth')):
            return source + ('.first' if owner.type.args else ''), field
        if kind == 'grid_bfs_result':
            if field == 'dist':
                return source + '.native()', 'grid_distance'
            if field in ('parent', 'parent_edge'):
                return f'{source}.native().{field}', None
        if kind == 'comb' and field in ('fac', 'ifac') and owner.type.args and owner.type.args[0] in self.integers:
            return f'{source}.{field}()', None
        # The frontend has already checked the field. These native vectors
        # contain signed indices or rows of indices with no element conversion.
        graph = GRAPH_RESULT_FIELDS.get(kind, {}).get(field)
        if (kind == 'dfs_result'
                or (kind in ('gauss_jordan_result', 'shaped_gauss_jordan_result') and field == 'pivot_columns')
                or (graph and graph.name == 'vec' and graph.args[0] in (I32, Type('vec', (I32,)))
                    and kind not in GRAPH_RESULT_ACCESSORS)):
            return f'{source}.{field}', None
        return None

    def helper(self, name):
        if name not in self.helpers:
            helper = self.helpers[name] = self.compiler.fresh(name)
            self.compiler.function_definitions.append(_HELPERS[name].replace('HELPER', helper))
        return self.helpers[name]

    def rolling_helper(self, count):
        kind = 'count' if count else 'sum'
        if kind not in self.rolling_helpers:
            helper = self.rolling_helpers[kind] = self.compiler.fresh('rolling_' + kind)
            self.compiler.function_definitions.append(
                (_ROLLING_COUNT if count else _ROLLING_SUM).replace('HELPER', helper))
        return self.rolling_helpers[kind]

    def window_reduction(self, names, result, *, rows=False, count=False):
        """Preserve the distinction between materialized rows and nested sums."""
        source, cpp = names[0], result.cpp()
        helper = self.rolling_helper(count)
        if rows:
            # row_sums/axis_sum finish all axis checks before any consumer.
            checked = '[](const auto& row) { return ::kuma_gen_axis_sum<0>(row); }'
            return f'{source}.map({helper}<{cpp}>({checked}))'
        total = self.helper('window_total')
        if count:
            # The native count is i64. Keep its own path outside the proven
            # bound, without multiplying two potentially large dimensions.
            return (f'({source}.size() && {source}.size() > std::numeric_limits<long long>::max() / '
                    f'{source}[0].size() ? ::count_all({source}, {names[1]}) : '
                    f'{total}<{cpp}>({source}, {helper}({names[1]})))')
        checked = (f'[](const auto& row) {{ return ::ac_detail::nested_sum::kuma_reduce<false, {cpp}>'
                   '(row, std::identity{}, "sum_all"); }')
        return f'{total}<{cpp}>({source}, {helper}<{cpp}>({checked}))'

    def rolling_callback(self, site, row_type, result, checked):
        """Consume consecutive rows of one immutable WindowsView snapshot."""
        from .compiler import windows_element
        element = windows_element(row_type)
        count = site.value == 'count'
        if result not in self.integers or (not count and element not in self.integers):
            return None
        if count:
            # A zero-row traversal must not evaluate a checked conversion.
            # The map body consists only of count. A loop target is checked below.
            key = site.children[1]
            if key.kind == 'name' and self.symbol(key.value).type != element:
                return None
            needle = self.compiler.coerce(self.compiler.expr(site.children[1]), element, site)
            return f'{self.rolling_helper(True)}({needle.code})'
        helper = self.rolling_helper(False)
        # The only free input to an accepted sum is the row. Reuse the
        # checked callback, but construct a fresh state for each traversal.
        signature = site.value, row_type, result
        if signature not in self.rolling_helpers:
            factory = self.rolling_helpers[signature] = self.compiler.fresh('window_sum')
            self.compiler.function_definitions.append(
                f'auto {factory}() {{ return {helper}<{result.cpp()}>({checked}); }}')
        return f'{self.rolling_helpers[signature]}()'

    def rolling_loop(self, loop, row_type, item):
        """One unconditional reduction per row. Keep the normal loop and body lowering."""
        from .compiler import Value
        pattern, body = loop.extra['pattern'], loop.extra['body']
        if (len(body) != 1 or pattern.kind != 'bind_name' or pattern.extra or loop.extra.get('type')
                or not self.direct_windows(loop.children[0])):
            return None
        stmt = body[0]
        if stmt.kind == 'assign' and len(stmt.children) == 2 and stmt.value in ('=', '+=', '-='):
            parent = stmt
        elif stmt.kind == 'exprstmt' and len(stmt.children) == 1:
            parent = stmt.children[0]
            if (not self.builtin(parent) or parent.extra.get('kwargs')
                    or (parent.value, len(parent.children)) not in (('chmin', 2), ('chmax', 2), ('print', 1))):
                return None
        else:
            return None
        if len(parent.children) == 2:
            target = parent.children[0]
            symbol = self.symbol(target.value) if target.kind == 'name' else None
            if not self.independent(symbol) or symbol.type not in self.integers or symbol.readonly:
                return None
        site = self.window_operation(pattern.value, parent.children[-1])
        if not site:
            return None
        if (len(parent.children) == 2 and site.value == 'count' and site.children[1].kind == 'name'
                and self.symbol(site.children[1].value) is symbol):
            return None
        value = self.compiler.expr(site)
        checked = f'[&](const auto& {item}) {{ return {value.code}; }}'
        callback = self.rolling_callback(site, row_type, value.type, checked)
        if callback is None:
            return None
        state, total = self.compiler.fresh('rolling'), self.compiler.fresh('total')
        reduced = Node('resolved_value', site.token, Value(total, value.type))
        updated = replace(parent, children=[*parent.children[:-1], reduced])
        if parent is not stmt:
            updated = replace(stmt, children=[updated])
        return f'auto {state} = {callback};\n', f'const auto {total} = {state}({item});\n', [updated]

    def sorted_element(self, sorted_input, *, index=None, literal=None, back=False, ranked=False):
        from .compiler import Value, RuntimeFeature
        source, order = sorted_input
        element = source.type.args[0]
        if self.compiler.allow_sequence_refinements:
            known = next((self.known(k) for k, (owner, _) in self.facts.items() if owner is source), None)
            if known in ('less', 'greater'):
                self.compiler.used_sequence_refinements = True
                reverse = known != order
                seq = source.code
                if ranked:
                    offset = f'::kuma_rt::kth_offset({seq}.size(), {index.code})'
                    if reverse:
                        offset = f'{seq}.size() - ({offset} + 1)'
                    body = f'return {seq}[{offset}];'
                elif index is None:
                    edge = 'back' if back != reverse else 'front'
                    body = f'if ({seq}.empty()) throw std::out_of_range("vec: empty"); return {seq}.{edge}();'
                else:
                    # Normalize first. In particular, never negate the most
                    # negative signed index or narrow a wide unsigned index.
                    self.compiler.runtime_features.add(RuntimeFeature.STOCK_INDEX)
                    slot = f'kuma_rt::checked_index({seq}, {index.code})'
                    body = (f'const auto& slot = {slot}; return {seq}[{seq}.size() - 1 - (&slot - {seq}.data())];'
                            if reverse else f'return {slot};')
                return Value(f'([&]() -> {element.cpp()} {{ {body} }}())', element)
        if ranked:
            offset = f'::kuma_rt::kth_offset({source.code}.size(), {index.code})'
            if literal == 1:
                operation = 'max_element' if order == 'greater' else 'min_element'
                body = f'(void){offset}; return *std::ranges::{operation}({source.code});'
            else:
                body = (f'const auto offset = {offset}; auto copy = {source.code}; '
                        f'std::ranges::nth_element(copy, copy.begin() + offset, std::{order}<>{{}}); '
                        'return copy[offset];')
        elif index is None or literal in (0, -1):
            maximum = (order == 'greater') != (back or literal == -1)
            operation = 'max_element' if maximum else 'min_element'
            error = ('std::runtime_error("index out of range")' if index is not None
                     else 'std::out_of_range("vec: empty")')
            body = (f'if ({source.code}.empty()) throw {error}; '
                    f'return *std::ranges::{operation}({source.code});')
        else:
            # Keep the checked subscript (including negatives) and an owning
            # copy. nth_element changes values, never the selected slot's address.
            self.compiler.runtime_features.add(RuntimeFeature.STOCK_INDEX)
            body = (f'auto copy = {source.code}; auto& slot = kuma_rt::checked_index(copy, {index.code}); '
                    f'std::ranges::nth_element(copy, copy.begin() + (&slot - copy.data()), std::{order}<>{{}}); '
                    'return slot;')
        return Value(f'([&]() -> {element.cpp()} {{ {body} }}())', element)

    @staticmethod
    def threshold_reduce(name, source, predicate, prefix):
        if name in ('count', 'count_if'):
            test = predicate if prefix else f'std::not_fn({predicate})'
            cut = f'std::ranges::partition_point({source}, {test})'
            length = f'{cut} - {source}.begin()' if prefix else f'{source}.end() - {cut}'
            return f'static_cast<long long>({length})'
        assert name in ('any', 'all', 'any_of', 'all_of', 'none_of')
        every = name in ('all', 'all_of')
        edge = 'front' if prefix != every else 'back'
        test = f'({predicate})({source}.{edge}())'
        if every:
            return f'({source}.empty() || {test})'
        negate = '!' if name == 'none_of' else ''
        return f'{negate}(!{source}.empty() && {test})'

    def threshold_index(self, name, source, predicate, prefix):
        if name in ('find_if_not_idx', 'find_last_if_not_idx'):
            prefix = not prefix
            predicate = f'std::not_fn({predicate})'
        last = name in ('find_last_if_idx', 'find_last_if_not_idx')
        return (f"{self.helper('threshold_index')}<{str(prefix).lower()}, {str(last).lower()}>"
                f"({source}, {predicate})")

    @staticmethod
    def ascending(source, order):
        return source if order == 'less' else f'std::views::reverse({source})'

    @staticmethod
    def ordered_query(name, source, order):
        """A checked integer interval, with the original relative index contract."""
        ascending = order == 'less'
        if name == 'is_sorted':
            return 'true' if ascending else f'({source}.empty() || {source}.front() == {source}.back())'
        # min_element and max_element return the first equal element.
        # minmax_element instead chooses the LAST maximum.
        first_end = (f'std::ranges::upper_bound({source}, {source}.front(), std::greater<>{{}})'
                     f' - {source}.begin()')
        first_tail = (f'std::ranges::lower_bound({source}, {source}.back(), std::{order}<>{{}})'
                      f' - {source}.begin()')
        def position(offset):
            if offset == '0':
                return '0'
            return f'({source}.empty() ? 0 : ::ac_detail::checked_range_index({offset}))'
        if name == 'is_sorted_until_idx':
            return position(f'{source}.size()' if ascending else first_end)
        minimum = position('0' if ascending else first_tail)
        if name == 'min_element_idx':
            return minimum
        if name == 'max_element_idx':
            return position(first_tail if ascending else '0')
        assert name == 'minmax_element_idx'
        maximum = position(f'{source}.size() - 1' if ascending else first_end + ' - 1')
        return f'std::pair{{{minimum}, {maximum}}}'

    def index(self, actual, key, last, order):
        if last not in self.index_helpers:
            helper = self.index_helpers[last] = self.compiler.fresh('sorted_index')
            bound = 'upper_bound' if last else 'lower_bound'
            # A one-past index can exceed int even when the final hit fits.
            match = 'it != a.begin() && *--it == x' if last else 'it != a.end() && *it == x'
            self.compiler.function_definitions.append(f"""int {helper}(const auto& a, const auto& x, auto cmp) {{
    auto it = std::ranges::{bound}(a, x, cmp);
    const bool found = {match};
    return ::ac_detail::checked_range_index((found ? it : a.end()) - a.begin());
}}""")
        return f"{self.index_helpers[last]}({actual}, {key}, std::{order}<>{{}})"


_HELPERS = {
    # All values have already been materialized and the public operation
    # checks only the final GCD. LCM has its own per-factor checks and limit.
    'vector_gcd': """unsigned long long HELPER(const auto& values) {
    unsigned long long result = 0;
    for (auto x : values) {
        auto magnitude = static_cast<unsigned long long>(x);
        if constexpr (std::is_signed_v<decltype(x)>)
            if (x < 0) magnitude = 0ULL - magnitude;
        result = std::gcd(result, magnitude);
        if (result == 1) break;
    }
    return result;
}""",
    'unit_slice': """auto HELPER(const auto& values, auto first, auto last) {
    const auto bounds = ::kuma_rt::slice_bounds(values.size(), first, last, std::nullopt);
    const auto begin = values.cbegin() + bounds.start;
    return std::ranges::subrange(begin, begin + bounds.count);
}""",
    # Check the index of the returned element, never the one-past boundary.
    'threshold_index': """template<bool Prefix, bool Last>
int HELPER(const auto& a, auto test) {
    if (a.empty()) return 0;
    if constexpr (Prefix && !Last)
        return test(a.front()) ? 0 : ::ac_detail::checked_range_index(a.size());
    else if constexpr (!Prefix && Last)
        return ::ac_detail::checked_range_index(a.size() - (test(a.back()) ? 1 : 0));
    else if constexpr (Prefix) {
        auto cut = std::ranges::partition_point(a, test);
        return ::ac_detail::checked_range_index((cut == a.begin() ? a.end() : cut - 1) - a.begin());
    } else
        return ::ac_detail::checked_range_index(std::ranges::partition_point(a, std::not_fn(test)) - a.begin());
}""",
    # These helpers run after the original INT_MAX size check. Both the
    # largest pair count and all intermediate products therefore fit i64.
    'sorted_equal_pairs': """long long HELPER(const auto& values) {
    long long total = 0, prior = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        prior = values[i] == values[i-1] ? prior + 1 : 0;
        total += prior;
    }
    return total;
}""",
    'sorted_target_pairs': """long long HELPER(const auto& values, long long target) {
    long long total = 0;
    std::size_t left = 0, right = values.size();
    while (right - left > 1) {
        const auto low = values[left], high = values[right-1];
        const auto sum = static_cast<__int128>(low) + high;
        if (sum < target) ++left;
        else if (sum > target) --right;
        else if (low == high) {
            const long long n = right - left;
            return total + n * (n - 1) / 2;
        } else {
            const auto first = left, last = right;
            while (left < right && values[left] == low) ++left;
            while (left < right && values[right-1] == high) --right;
            total += static_cast<long long>(left - first) * static_cast<long long>(last - right);
        }
    }
    return total;
}""",
    # min_k_span validates the width only after minimizing. Even if an
    # individual window spans the entire i128 domain, the result may fit.
    'sorted_span': """long long HELPER(const auto& values, int k) {
    using U = unsigned __int128;
    U best = static_cast<U>(values[k-1]) - static_cast<U>(values[0]);
    for (int right = k; right < static_cast<int>(values.size()); ++right) {
        const U width = static_cast<U>(values[right]) - static_cast<U>(values[right-k+1]);
        if (width < best) best = width;
    }
    if (best > static_cast<U>(std::numeric_limits<long long>::max()))
        throw std::overflow_error("min_k_span: result does not fit in long long");
    return static_cast<long long>(best);
}""",
    'sorted_unique': """auto HELPER(const auto& values) {
    // Keep exactly the same output growth and capacity as unique_by.
    std::remove_cvref_t<decltype(values)> out;
    for (auto value : values)
        if (out.empty() || out.back() != value) out.push_back(value);
    return out;
}""",
    'sorted_common': """bool HELPER(const auto& a, const auto& b) {
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i < *j) ++i;
        else if (*j < *i) ++j;
        else return true;
    }
    return false;
}""",
    # The nested reduction checks each row, then its running total, before
    # touching the next row. Never flatten the reduction or widen its type.
    'window_total': """template<class T> T HELPER(const auto& rows, auto step) {
    T total{};
    for (const auto& row : rows) {
        const T next = step(row);
        if (__builtin_add_overflow(total, next, &total))
            throw std::overflow_error("sum_all: result does not fit the element type");
    }
    return total;
}""",
    # The caller already checked size < INT_MAX. Negative inputs convert
    # to unsigned values above the limit, including the minimum i128.
    'vector_mex': """int HELPER(const auto& values) {
    const auto limit = values.size();
    std::vector<char> present(limit + 1);
    for (auto value : values)
        if (static_cast<unsigned __int128>(value) <= limit)
            present[static_cast<std::size_t>(value)] = 1;
    return static_cast<int>(std::ranges::find(present, 0) - present.begin());
}""",
    # Same bounds, corner order and exact accumulator as checked_range_sum3d.
    # Only the builder's nonempty zero-padded rectangular shape is assumed.
    'box_sum': """template<class T>
T HELPER(const std::vector<std::vector<std::vector<T>>>& p, long long z1, long long y1, long long x1,
         long long z2, long long y2, long long x2) {
    if (z1 < 0 || y1 < 0 || x1 < 0 || z1 > z2 || y1 > y2 || x1 > x2
            || static_cast<unsigned long long>(z2) >= p.size()
            || static_cast<unsigned long long>(y2) >= p.front().size()
            || static_cast<unsigned long long>(x2) >= p.front().front().size())
        throw std::out_of_range("range_sum: invalid cuboid bounds");
    if (z1 == z2 || y1 == y2 || x1 == x2) return T{};
    auto sum = ::kuma_rt::PrefixTotal<T>(p[z2][y2][x2]);
    sum -= p[z1][y2][x2];
    sum -= p[z2][y1][x2];
    sum -= p[z2][y2][x1];
    sum += p[z1][y1][x2];
    sum += p[z1][y2][x1];
    sum += p[z2][y1][x1];
    sum -= p[z1][y1][x1];
    return ::kuma_rt::prefix_result<T>(sum, "range_sum: result does not fit the element type");
}""",
}


_ROLLING_COUNT = """auto HELPER(auto key) {
    return [key, ready=false, previous=false, matches=std::size_t{}](const auto& row) mutable -> long long {
        if (!ready) {
            for (auto x : row) matches += x == key;
            ready = true;
        } else {
            matches -= previous;
            matches += row[row.size()-1] == key;
        }
        previous = row[0] == key;
        if (matches > std::numeric_limits<long long>::max()) throw std::runtime_error("count overflows i64");
        return static_cast<long long>(matches);
    };
}"""


# Every prefix lies between the negative and positive subtotals. Never negate
# MIN. Evict first, then test the incoming element. A failed proof is not a
# Kuma overflow: restart this row in the original order and stay on that path.
_ROLLING_SUM = """template<class T> auto HELPER(auto checked) {
    return [checked, ready=false, unsafe=false, previous=T{}, pos=T{}, neg=T{}](const auto& row) mutable -> T {
        if (unsafe) return checked(row);
        auto add = [&](T x) {
            T& part = x < 0 ? neg : pos;
            return __builtin_add_overflow(part, x, &part);
        };
        if (!ready) {
            for (auto x : row) if (add(x)) { unsafe = true; break; }
            ready = true;
        } else {
            (previous < 0 ? neg : pos) -= previous;
            unsafe = add(row[row.size()-1]);
        }
        if (unsafe) return checked(row);
        previous = row[0];
        return pos + neg;
    };
}"""


def environment(compiler):
    return {name: sym.type for scope in compiler.scopes for name, sym in scope.items()}


def read_type(compiler, node, names):
    from .compiler import Type, NUMBER, INTEGER, I64, F64, BOOL, STRING
    kind = node.kind
    if kind == 'name':
        return names.get(node.value)
    if kind == 'literal':
        return Type(node.extra['type'])
    if kind == 'index':
        owner = read_type(compiler, node.children[0], names)
        index = node.children[1]
        if owner and owner.name in ('tuple', 'pair') and index.kind == 'literal' and index.extra.get('type') == 'i64':
            try:
                value = compiler.integer_literal(index)
            except (ValueError, TypeError):
                return None
            if 0 <= value < len(owner.args):
                return owner.args[value]
        return None  # container indexing can insert or throw
    if kind == 'member':
        owner = read_type(compiler, node.children[0], names)
        if owner:
            return next((t for n, t, _ in compiler.records.get(owner.name.removeprefix('record:'), []) if n == node.value), None)
        return None
    if kind == 'unary':
        value = read_type(compiler, node.children[0], names)
        if node.value == '!' and value in (*NUMBER, BOOL):
            return BOOL
        if value in NUMBER and (node.value in ('+', '-') or node.value == '~' and value in INTEGER):
            return value
        return None
    if kind == 'binary':
        a, b = (read_type(compiler, c, names) for c in node.children)
        op = node.value
        if a is None or b is None:
            return None
        if op in ('&&', '||'):
            return BOOL if a in (*NUMBER, BOOL) and b in (*NUMBER, BOOL) else None
        comparison = op in ('==', '!=', '<', '<=', '>', '>=')
        if comparison and a == b and a in (STRING, BOOL, Type('char')):
            return BOOL
        if a not in NUMBER or b not in NUMBER:
            return None
        if op in ('/', '%'):
            rhs = node.children[1]
            if rhs.kind != 'literal' or rhs.extra.get('type') != 'i64' or compiler.integer_literal(rhs) <= 0:
                return None  # keep divide-by-zero/LL_MIN/-1 behavior in original order
        elif op not in ('+', '-', '*', '&', '|', '^', '==', '!=', '<', '<=', '>', '>='):
            return None
        if op in ('%', '&', '|', '^') and (a not in INTEGER or b not in INTEGER):
            return None
        return BOOL if comparison else F64 if F64 in (a, b) else I64 if I64 in (a, b) else a
    if kind == 'ternary':
        cond, yes, no = (read_type(compiler, c, names) for c in node.children)
        if cond not in (*NUMBER, BOOL) or yes is None or no is None:
            return None
        if yes == no:
            return yes
        if yes in NUMBER and no in NUMBER:
            return F64 if F64 in (yes, no) else I64
        return None
    if kind in ('call', 'method') and not node.extra.get('kwargs') and not node.extra.get('types'):
        if node.value in ('len', 'size', 'sum') and len(node.children) == 1:
            value = read_type(compiler, node.children[0], names)
            if value and node.value in ('len', 'size') and value.name in ('vec', 'string', 'set', 'dict'):
                return I64
            if value and node.value == 'sum' and value.name == 'vec' and value.args[0] in NUMBER:
                return F64 if value.args[0] == F64 else I64
    return None


def readonly_arrow(compiler, node, element):
    """Return (Function, result type), or None, without changing scopes."""
    from .compiler import Function
    if node.kind == 'lambda':
        fn = Function(node, {})
        names = environment(compiler)
    elif node.kind == 'name':
        sym = next((scope[node.value] for scope in reversed(compiler.scopes) if node.value in scope), None)
        if not sym or not sym.function:
            return None
        fn = sym.function
        names = {n: s.type for n, s in fn.captures.items()}
    else:
        return None
    if (fn.code is not None or not fn.node.extra.get('expression')
            or arrow_patterns(fn.node) or len(fn.node.extra['params']) != 1):
        return None
    name, annotation = fn.node.extra['params'][0]
    target, mode = compiler.parameter(annotation, element, fn.node)
    if mode == 'ref':
        return None
    names[name] = target
    result = read_type(compiler, fn.node.children[0], names)
    return (fn, result) if result is not None else None


def pattern_types(pattern, type_, names):
    if 'rest_index' in pattern.extra:
        return False
    if pattern.kind == 'bind_name':
        names[pattern.value] = type_
        return True
    if type_.name not in ('tuple', 'pair') or len(type_.args) != len(pattern.children):
        return False
    return all(pattern_types(child, t, names) for child, t in zip(pattern.children, type_.args))


@contextmanager
def observing(compiler):
    old = compiler.observing
    compiler.observing = True
    try:
        yield
    finally:
        compiler.observing = old


def iteration_source(compiler, node, *, short_circuit=False):
    """Borrow a direct adapter only while a proven read-only consumer runs.

    Nested/effectful arguments deliberately retain snapshot construction. Eager
    adapters before any/all must still be fully evaluated, even after a match.
    """
    from .compiler import Value, Type, I64, BOOL, INTEGER_TYPES
    from .pipelines import pure_expression
    if node.kind not in ('call', 'method') or node.value not in ('zip', 'enumerate', 'zip_view', 'enumerate_view'):
        return compiler.expr(node)
    if short_circuit and not node.value.endswith('_view'):
        return compiler.expr(node)
    args, kwargs = node.children, node.extra.get('kwargs', {})
    if node.extra.get('types') or not all(pure_expression(a) for a in [*args, *kwargs.values()]):
        return compiler.expr(node)
    enum = node.value.startswith('enumerate')
    if enum:
        if len(args) not in (1, 2) or set(kwargs) - {'start'} or len(args) == 2 and kwargs:
            return compiler.expr(node)
        values = [compiler.expr(args[0])]
        if values[0].type.name == 'deque':
            return compiler.expr(node)
        element = compiler.iter_element(values[0].type, node)
        start = compiler.expr(args[1] if len(args) == 2 else kwargs['start']) if len(args) == 2 or kwargs else Value('0LL', I64)
        if start.type not in INTEGER_TYPES:
            return compiler.expr(node)
        values.append(compiler.enumerate_start(start, node))
        item = Type('tuple', (I64, element))
        factory = lambda ns: f'kuma_rt::borrow_enumerate<{element.cpp()}>({ns[0]}, {ns[1]})'
    else:
        if len(args) < 2 or set(kwargs) - {'strict'}:
            return compiler.expr(node)
        values = [compiler.expr(a) for a in args]
        if any(v.type.name == 'deque' for v in values):
            return compiler.expr(node)
        item = Type('tuple', tuple(compiler.iter_element(v.type, node) for v in values))
        strict = compiler.expr(kwargs['strict']) if kwargs else Value('false', BOOL)
        if strict.type != BOOL:
            return compiler.expr(node)
        values.append(strict)
        factory = lambda ns: f'kuma_rt::borrow_zip<{item.cpp()}>({ns[-1]}, {", ".join(ns[:-1])})'
    # Eager adapters must diagnose iteration errors before the reducer starts.
    # Nested views have deliberately lazy failure timing: leave their owning
    # adapter intact rather than guessing how much of a nested range is visited.
    if not node.value.endswith('_view') and any(v.type.name.endswith('_view') for v in values[:-1]):
        return compiler.expr(node)
    # An escaping factory lambda would dangle on temporary input. Instead return
    # a source plan: declarations live in the enclosing reduction's scope.
    roots = frozenset().union(*(v.origins for v in values))
    names = [compiler.fresh('borrow_input') for _ in values]
    setup = ' '.join(f'const auto& {name} = {v.code};' for name, v in zip(names, values))
    if not node.value.endswith('_view'):
        if enum:
            setup += f' kuma_rt::check_eager_enumerate({names[0]}, {names[1]});'
        else:
            setup += f' kuma_rt::check_eager_zip({names[-1]}, {", ".join(names[:-1])});'
    logical = Type('vec', (item,)) if not node.value.endswith('_view') else Type('enumerate_view', (values[0].type, element)) if enum else Type('zip_view', (item, *(v.type for v in values[:-1])))
    return Value(factory(names), logical, origins=roots), setup


def unpack_source(plan):
    return plan if isinstance(plan, tuple) else (plan, '')


def lower_sum(compiler, node):
    """Optimize an immediately consumed pure slice/comprehension/map/filter to sum."""
    from .compiler import Value, Type, NUMBER, I64, F64
    if node.kind not in ('call', 'method') or node.value != 'sum' or len(node.children) != 1 or node.extra.get('kwargs') or node.extra.get('types'):
        return None
    root = node.children[0]
    facts = compiler.sequence_facts
    if (facts and root.kind == 'slice' and root.children[0].kind == 'name'
            and not root.extra['present'][2] and facts.builtin(node) and facts.observes(root)):
        owner = facts.symbol(root.children[0].value)
        if facts.independent(owner) and owner.type.name == 'vec' and owner.type.args[0] in facts.integers:
            return compiler.expr(root, sum_slice=True)
    comp = root.kind == 'comprehension'
    stages = []
    if comp:
        clauses = root.extra['clauses']
        if not clauses or clauses[0].kind != 'comp_for' or any(c.kind != 'comp_if' for c in clauses[1:]):
            return None
        source_node = clauses[0].children[0]
    else:
        source_node = root
        while source_node.kind in ('call', 'method') and source_node.value in ('map', 'filter') and len(source_node.children) == 2 and not source_node.extra.get('kwargs') and not source_node.extra.get('types'):
            stages.append(source_node)
            source_node = source_node.children[0]
        if not stages:
            return None
        stages.reverse()
    # Type-check the source normally for all fallback paths. No code is emitted
    # yet, and any allocated source temporary remains owned during consumption.
    source = compiler.expr(source_node)
    # Deque comprehensions retain eager snapshot semantics; the general
    # direct deque reduction adapter remains unsupported.
    if comp and source.type.name == 'deque':
        return None
    current_type = compiler.iter_element(source.type, node)
    if source.type.name.endswith('_view'):
        return None  # a later producer failure must precede any eager summation
    if comp:
        names = environment(compiler)
        if not pattern_types(clauses[0].extra['pattern'], current_type, names):
            return None
        if any(read_type(compiler, c.children[0], names) is None for c in clauses[1:]):
            return None
        result_type = read_type(compiler, root.children[0], names)
    else:
        if source.type.name != 'vec':
            return None  # eager map/filter do not accept arbitrary ranges
        for stage in stages:
            proof = readonly_arrow(compiler, stage.children[1], current_type)
            if proof is None:
                return None
            if stage.value == 'map':
                current_type = proof[1]
        result_type = current_type
    if result_type not in NUMBER:
        return None
    range_loop = compiler.compact_range_loop(source_node) if comp else None
    setup = ''
    if range_loop is None:
        source, setup = unpack_source(iteration_source(compiler, source_node))
    element = compiler.iter_element(source.type, node)
    item, output = (compiler.fresh(n) for n in ('fused_item', 'fused_sum'))
    statements = []
    with compiler.protect(source.origins), observing(compiler):
        if comp:
            with compiler.local_scope():
                compiler.bind_pattern(clauses[0].extra['pattern'], element, item, readonly=True, origins=source.origins)
                for clause in clauses[1:]:
                    cond = compiler.expr(clause.children[0])
                    compiler.condition(cond, clause)
                    statements.append(f'if (!({cond.code})) continue;')
                value = compiler.expr(root.children[0])
            current, current_type = value.code, value.type
        else:
            current, current_type = item, element
            for stage in stages:
                callback = compiler.expr(stage.children[1])
                code, result = compiler.lower_function(callback.function, [current_type], observe=True)
                if stage.value == 'filter':
                    compiler.condition(Value('', result), stage)
                    statements.append(f'if (!({code})({current})) continue;')
                else:
                    mapped = compiler.fresh('fused_map')
                    statements.append(f'{result.cpp()} {mapped} = ({code})({current});')
                    current, current_type = mapped, result
        result = F64 if current_type == F64 else I64
        if result == I64:
            statements.append(f'if (__builtin_add_overflow({output}, {current}, &{output})) '
                              'throw ::std::overflow_error("sum: result does not fit the element type");')
        else:
            statements.append(f'{output} += {current};')
    if range_loop is not None:
        setup, head, cursor = range_loop
        statements.insert(0, f'const long long {item} = {cursor};')
    else:
        seq = compiler.fresh('fused_source')
        setup += f' auto&& {seq} = {source.code};'
        head = f'for (const auto& {item} : {seq})'
    return Value(f'([&]() {{ {setup} {result.cpp()} {output}{{}};\n'
                 f'{head} {{\n' + '\n'.join(statements)
                 + f'\n}} return {output}; }}())', result)
