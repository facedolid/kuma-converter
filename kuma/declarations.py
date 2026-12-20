"""Typed named functions and owning records; no escaping references or closures."""
from __future__ import annotations
import re


class DeclarationSupport:
    def parse_type(self, text, token):
        from .compiler import parse_type
        return parse_type(text, token, records=self.records)

    def parameter(self, annotation, actual, node):
        from .compiler import VOID
        mode = 'value'
        if annotation and annotation.endswith('&'):
            mode = 'const' if annotation.startswith('const ') else 'ref'
            annotation = annotation.removeprefix('const ').removesuffix('&').strip()
        target = self.parse_type(annotation, node.token) if annotation else actual
        if target == VOID:
            self.fail('引数にvoidは使えません', node)
        return target, mode

    def prepare(self, nodes):
        """Register all signatures before checking bodies (mutual recursion is allowed)."""
        from .compiler import FUNCTION, Function, RESERVED, Type, VOID
        entries = [node for node in nodes if node.kind == 'main_entry']
        if len(entries) > 1:
            self.fail('main: は1つだけ書いてください', entries[1])
        if entries:
            for node in nodes:
                if node.kind == 'function' and node.value == 'main':
                    self.fail('main という関数と main: は併用できません', node)
                if node.kind not in ('function', 'record', 'main_entry'):
                    self.fail('main: があるとき、他のトップレベルの実行文は書けません', node)
        self.top_definitions = {id(node) for node in nodes if node.kind in ('function', 'record', 'main_entry')}
        for node in nodes:
            if node.kind != 'record':
                continue
            name = node.value
            if name in self.records or name in RESERVED or name.startswith('kuma_gen_'):
                self.fail('構造体名が重複しているか予約されています: ' + name, node)
            fields = []
            for declaration in node.extra['fields']:
                type_ = self.parse_type(declaration.extra['type'], declaration.token)
                if type_ == VOID:
                    self.fail('構造体のフィールドにvoidは使えません', declaration)
                for field in declaration.value:
                    if field in {n for n, _, _ in fields}:
                        self.fail('フィールド名が重複しています: ' + field, declaration)
                    fields.append((field, type_, declaration))
            if not fields:
                self.fail('構造体には1つ以上のフィールドが必要です', node)
            self.records[name] = fields
            cpp = Type('record:' + name).cpp()
            body = '\n'.join(f'{t.cpp()} kuma_field_{n}{{}};' for n, t, _ in fields)
            names = ', '.join('v.kuma_field_' + n for n, _, _ in fields)
            descriptions = ' '.join(f'field("{n}", v.kuma_field_{n});' for n, _, _ in fields)
            self.record_definitions.append(
                f'struct {cpp} {{\n{body}\n'
                f'using kuma_gen_owned_record = void;\n'
                f'using kuma_gen_value_types = std::tuple<' + ', '.join('decltype(kuma_field_' + n + ')' for n, _, _ in fields) + '>;\n'
                f'auto kuma_gen_value_fields() const {{ return std::tie(' + ', '.join('kuma_field_' + n for n, _, _ in fields) + '); }\n'
                f'friend auto kuma_fields({cpp}& v) {{ return std::tie({names}); }}\n'
                f'friend auto kuma_fields(const {cpp}& v) {{ return std::tie({names}); }}\n'
                '#ifdef kuma_gen_struct_format\n'
                f'template<class F> friend void kuma_describe(const {cpp}& v, F&& visit) {{\n'
                f'visit("{name}", [&](auto field) {{ {descriptions} }});\n'
                '}\n'
                '#endif\n'
                f'bool operator==(const {cpp}&) const = default;\n'
                f'auto operator<=>(const {cpp}&) const = default;\n'
                '};')
        for node in nodes:
            if node.kind != 'function':
                continue
            if node.value in self.records:
                self.fail('関数名と構造体名は分けてください', node)
            annotation = node.extra['result']
            result = self.parse_type(annotation, node.token) if annotation is not None else None
            params = node.extra['params']
            if len({name for name, _ in params}) != len(params):
                self.fail('関数の引数名が重複しています', node)
            for name, annotation in params:
                if name in RESERVED or name.startswith('kuma_gen_'):
                    self.fail('引数名が予約されています: ' + name, node)
                self.parameter(annotation, None, node)
            symbol = self.bind(node.value, FUNCTION, node)
            symbol.function = Function(node, {}, code=self.fresh('fn_' + node.value), result=result)
            self.named_functions[node.value] = symbol
        for symbol in self.named_functions.values():
            symbol.function.captures = dict(self.named_functions)
        for symbol in self.named_functions.values():
            self.resolve_named_return(symbol.function, symbol.function.node)
        for symbol in self.named_functions.values():
            function = symbol.function
            args = []
            for _, annotation in function.node.extra['params']:
                type_, mode = self.parameter(annotation, None, function.node)
                args.append(('const ' if mode == 'const' else '') + type_.cpp() + ('&' if mode != 'value' else ''))
            self.function_prototypes.append(function.result.cpp() + ' ' + function.code + '(' + ', '.join(args) + ');')
        for symbol in self.named_functions.values():
            function = symbol.function
            if function.node.extra['result'] is not None:
                self.function_definitions.append(self.lower_named(function))
        # Top-level execution is main-local. Named functions cannot capture it.
        self.scopes.append({})

    def resolve_named_return(self, function, use):
        if function.result is not None or function.code is None:
            return function.result
        identity = id(function)
        if identity in self.resolving_named_returns:
            self.fail('再帰する通常関数の戻り値型は -> 型 で明示してください', use)
        self.resolving_named_returns.add(identity)
        try:
            self.function_definitions.append(self.lower_named(function))
        except RecursionError:
            self.fail('通常関数の戻り値型を推論できません。途中の関数に -> 型 を明示してください', use)
        finally:
            self.resolving_named_returns.remove(identity)
        return function.result

    def lower_named(self, function):
        from .compiler import GRAPH_WEIGHTS, I32, STRING, U64, VOID, Value
        saved = self.scopes, self.return_types, self.return_expected, self.loop_depth, self.protected_roots
        old_graph_reader_return = self.graph_reader_return_type
        old_fn_return_input = self.fn_return_input
        self.fn_return_input = None
        if self.infer_fn_return_input and function.node.extra.get("syntax") == "fn":
            spelled = function.node.extra["result"]
            if ((spelled in ("i32", "int") and function.result == I32)
                    or (spelled == "u64" and function.result == U64)
                    or (spelled in ("str", "string") and function.result == STRING)):
                self.fn_return_input = function.result
        self.scopes = [dict(self.named_functions), {}]
        self.return_types, self.return_expected, self.loop_depth = [], function.result, 0
        self.graph_reader_return_type = function.result if function.result in GRAPH_WEIGHTS.values() else None
        self.protected_roots = frozenset()
        old_switch, self.switch_depth = self.switch_depth, 0
        old_borrows, self.inherited_iterator_borrows = self.inherited_iterator_borrows, ()
        old_observing, self.observing = self.observing, False
        old_graphical, self.lowering_graphical_arguments = self.lowering_graphical_arguments, False
        try:
            args = []
            for name, annotation in function.node.extra['params']:
                type_, mode = self.parameter(annotation, None, function.node)
                symbol = self.bind(name, type_, function.node)
                symbol.readonly = mode == 'const'
                args.append(('const ' if mode == 'const' else '') + type_.cpp() + ('&' if mode != 'value' else '') + ' ' + symbol.code)
            body = '\n'.join(self.stmt(node) for node in function.node.extra['body'])
            result = function.result
            if result is None:
                types = self.return_types
                inferred = types[0] if types else VOID
                if any(type_ != inferred for type_ in types):
                    self.fail('return の型が揃っていません。戻り値型を -> 型 で明示してください',
                              function.node)
                self.owned(Value('', inferred), function.node, allow_void=True)
                result = inferred
            if result != VOID and not self.definitely_returns(function.node.extra['body']):
                self.fail('値を返す通常関数は全ての分岐でreturnしてください', function.node)
            if self.pure_v2 and getattr(self, 'cpp_view', None) is not None:
                body = self.cpp_view.scope(body)
            code = result.cpp() + ' ' + function.code + '(' + ', '.join(args) + ') {\n' + body + '\n}'
            function.result = result
            return code
        finally:
            self.scopes, self.return_types, self.return_expected, self.loop_depth, self.protected_roots = saved
            self.graph_reader_return_type = old_graph_reader_return
            self.fn_return_input = old_fn_return_input
            self.switch_depth, self.inherited_iterator_borrows = old_switch, old_borrows
            self.observing, self.lowering_graphical_arguments = old_observing, old_graphical

    def construct_record(self, node, *, convert=None, direct=False):
        from .compiler import Type, Value
        fields = self.records[node.value]
        if direct and len(node.children) > len(fields):
            self.fail(f'{node.value}の初期値は宣言順に{len(fields)}個まで指定できます', node)
        if node.extra.get('kwargs') or (not direct and len(node.children) != len(fields)):
            self.fail(f'{node.value}には宣言順に{len(fields)}個の値が必要です', node)
        convert = convert or self.coerce
        target = Type('record:' + node.value)
        copy_type = target if direct and len(node.children) == 1 else None
        values = []
        for child, (_, t, _) in zip(node.children, fields):
            value = self.expr(child, t, copy_type=copy_type)
            if value.type == copy_type:
                self.owned(value, node)
                return value
            value = convert(value, t, child)
            self.owned(value, node)
            values.append(value)
        if direct:
            return Value(target.cpp() + '{' + ', '.join(value.code for value in values) + '}', target)
        return self.ordered(values, target, lambda ns: target.cpp() + '{' + ', '.join(ns) + '}')

    def member(self, node, owner=None):
        from .compiler import (Value, graph_value_fields, GRAPH_RESULT_ACCESSORS, MATRIX_RESULT_TYPES,
                               DP_OPTIONS, dp_options_fields, graph_result_fields, matrix_result_fields)
        if owner is None:
            owner = self.expr(node.children[0], allow_dictionary_entry=True)
        if owner.type.name.startswith("geo:"):
            from .v2_geometry import FIELDS
            field = FIELDS.get(owner.type, {}).get(node.value)
            if field is None or node.extra.get("pointer"):
                self.fail(f"{owner.type} のフィールドがありません: {node.value}", node)
            # Return copies so mutation cannot invalidate a radius or a line.
            return Value(f"static_cast<{field.cpp()}>(({owner.code}).{node.value})", field)
        # Point accessors are read-only; the shorthand shares the checks
        # and copy semantics of the explicit call.
        if owner.type.name == "Point" and node.value in ("x", "y", "z", "size"):
            from .model import Node
            receiver = Node("resolved_value", node.children[0].token, owner)
            return self.expr(Node("method", node.token, node.value, [receiver], node.extra))
        if owner.type.name == "rectangle":
            from .compiler import I64
            if node.value not in ("top", "bottom", "left", "right") or node.extra.get("pointer"):
                self.fail(f"rectangle の境界がありません: {node.value}", node)
            return Value(f"static_cast<long long>(({owner.code}).{node.value})", I64)
        if owner.type.name == DP_OPTIONS.name:
            field = dp_options_fields(owner.type).get(node.value)
            if field is None or node.extra.get("pointer"):
                self.fail(f"dp_options のフィールドがありません: {node.value}", node)
            access = f"({owner.code}).{node.value}"
            if node.value == "method":
                return Value(f"::ac_detail::dp::kuma_method_name({access})", field)
            return Value(f"static_cast<{field.cpp()}>({access})", field)
        if owner.type.name == "graph":
            field = graph_value_fields(owner.type).get(node.value)
            if field is not None and not node.extra.get("pointer"):
                method = "size" if node.value == "n" else node.value
                return Value(f"({owner.code}).{method}()", field)
        if owner.type.name in MATRIX_RESULT_TYPES or owner.type.name == "matrix":
            field = matrix_result_fields(owner.type).get(node.value)
            if field is None or node.extra.get("pointer"):
                self.fail(f"{owner.type} のフィールドがありません: {node.value}", node)
            return Value(f"static_cast<{field.cpp()}>(({owner.code}).{node.value})", field)
        if owner.type.name == "comb":
            from .compiler import Type, I32
            if node.value in ("max_n", "mod"):
                return Value(f"({owner.code}).{node.value}()", I32)
            if node.value in ("fac", "ifac"):
                field = Type("vec", owner.type.args)
                return Value(f"{field.cpp()}(({owner.code}).{node.value}())", field)
            self.fail(f"comb のフィールドがありません: {node.value}", node)
        result_fields = graph_result_fields(owner.type)
        if result_fields:
            field = result_fields.get(node.value)
            if field is None or node.extra.get("pointer"):
                self.fail(f"{owner.type} のフィールドがありません: {node.value}", node)
            method = GRAPH_RESULT_ACCESSORS.get(owner.type.name, {}).get(node.value)
            if owner.type.name == "grid_bfs_result" and node.value == "dist":
                return Value(f"([&]() {{ const auto& result = {owner.code}; const auto& path = result.native(); "
                             "std::vector<std::pair<bool,long long>> out; out.reserve(path.dist.size()); "
                             "for (auto d : path.dist) if (d == path.inf) out.emplace_back(false, 0); "
                             "else out.emplace_back(true, d); return out; }())", field)
            if owner.type.name == "floyd_warshall_result" and owner.type.args:
                distance_type = owner.type.args[0]
                return Value(f"([&]() {{ const auto& matrix = ({owner.code}).second; "
                             f"{field.cpp()} out; out.reserve(matrix.size()); "
                             "for (const auto& row : matrix) { auto& target = out.emplace_back(); target.reserve(row.size()); "
                             "for (const auto& cell : row) if (cell.first == 1) "
                             f'target.emplace_back(true, cell.second.value("floyd_warshall: distance does not fit in {distance_type}")); '
                             "else target.emplace_back(false, 0); } return out; }())", field)
            if owner.type.name == "bellman_ford_result" and owner.type.args:
                if node.value == "dist":
                    distance_type = owner.type.args[0]
                    return Value(f"([&]() {{ const auto& result = {owner.code}; "
                                 f"{field.cpp()} out; out.reserve(result.second.size()); "
                                 "for (int v = 0; v < result.first.size(); ++v) { "
                                 "if (!result.first.well_defined(v)) out.emplace_back(false, 0); "
                                 f'else out.emplace_back(true, result.second[v]->value("bellman_ford: distance does not fit in {distance_type}")); '
                                 "} return out; }())", field)
                return Value(f"({owner.code}).first.{method}()", field)
            if owner.type.name == "lowest_common_ancestor" and owner.type.args:
                if node.value == "root_distance":
                    distance_type = owner.type.args[0]
                    return Value(f"([&]() {{ const auto& table = ({owner.code}).second; "
                                 f"{field.cpp()} out; out.reserve(table.size()); "
                                 f'for (const auto& sum : table) out.push_back(sum.value("lowest_common_ancestor: distance does not fit in {distance_type}")); '
                                 "return out; }())", field)
                return Value(f"({owner.code}).first.{method}()", field)
            if method:
                return Value(f"({owner.code}).{method}()", field)
            return Value(f"static_cast<{field.cpp()}>(({owner.code}).{node.value})", field)
        if (owner.type.name in ('pair', 'tuple') and len(owner.type.args) == 2
                and node.value in ('first', 'second')):
            i = 0 if node.value == 'first' else 1
            field = owner.type.args[i]
            code = f'std::get<{i}>({owner.code})'
            if not owner.lvalue:
                code = f'static_cast<{field.cpp()}>({code})'
            return Value(code, field, lvalue=owner.lvalue,
                         origins=owner.origins if owner.lvalue else frozenset(),
                         readonly=owner.readonly or (owner.dictionary_entry and i == 0),
                         iterator_owner=owner.iterator_owner if owner.lvalue else None)
        if owner.type.name == 'dfs_result':
            if node.value not in {'preorder', 'postorder', 'parent', 'parent_edge', 'depth', 'root', 'component',
                                  'entry_time', 'exit_time', 'roots'}:
                self.fail('DFS結果のフィールドがありません: ' + node.value, node)
            from .compiler import Type, I32
            # Expose a copy: mutable fields must not invalidate result methods.
            return Value(f'std::vector<int>(({owner.code}).{node.value})', Type('vec', (I32,)))
        # Only typed Kuma collections have implicit zero-argument methods.
        # Record members (including callable fields) remain ordinary fields.
        zero_arg = {
            'vec': {'size', 'len', 'empty', 'clear', 'pop_back', 'sum',
                    'sort', 'sorted', 'reverse', 'reversed', 'capacity', 'shrink_to_fit'},
            'string': {'size', 'len', 'empty', 'clear', 'pop_back', 'capacity', 'shrink_to_fit'},
            'deque': {'shrink_to_fit'},
            'set': {'size', 'len', 'empty', 'clear'},
            'dict': {'size', 'len', 'empty', 'clear'},
        }
        if (node.value in zero_arg.get(owner.type.name, ())
                or owner.type.name == 'vec' and node.value == 'to_str'
                or owner.type.name == 'string' and node.value == 'length' and not node.extra.get('pointer')):
            from .model import Node
            return self.call(Node('method', node.token, node.value,
                                  [Node('resolved_value', node.children[0].token, owner)],
                                  {'kwargs': {}}), None)
        fields = self.records.get(owner.type.name.removeprefix('record:'), [])
        field = next((t for name, t, _ in fields if name == node.value), None)
        if field is None:
            self.fail('構造体のフィールドがありません: ' + node.value, node)
        code = '(' + owner.code + ').kuma_field_' + node.value
        if not owner.lvalue:
            # A reference into a temporary record must never escape this expression.
            code = f'([&]() -> {field.cpp()} {{ return {code}; }}())'
        return Value(code, field, lvalue=owner.lvalue, origins=owner.origins if owner.lvalue else frozenset(),
                     readonly=owner.readonly, iterator_owner=owner.iterator_owner if owner.lvalue else None)

    def borrow_argument(self, argument, value, mode, borrowed, mutable):
        if mode == 'ref':
            self.writable(value, argument)
            # Mutable references to subobjects require a finer lifetime model.
            if argument.kind != 'name' or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value.code):
                self.fail('変更可能な参照には変数全体を渡してください。要素・フィールド参照は未対応です', argument)
            if value.origins & borrowed:
                self.fail('同じ所有元を変更可能な参照引数と共有できません', argument)
            mutable |= value.origins
        elif value.origins & mutable:
            self.fail('const参照と変更可能な参照の所有元が重複しています', argument)
        return borrowed | value.origins, mutable

    def invoke(self, callee, arguments, node):
        from .compiler import FUNCTION, LAZY_SEGMENT_TREE, Value, VOID
        from .model import arrow_patterns
        if not callee.function:
            self.fail('呼び出し先は関数にしてください', node)
        params = callee.function.node.extra['params']
        patterns = arrow_patterns(callee.function.node)
        if len(params) != len(arguments):
            self.fail(f'引数は{len(params)}個必要です', node)
        values, modes = [], []
        borrowed, mutable = frozenset(), frozenset()
        for i, (argument, (_, annotation)) in enumerate(zip(arguments, params)):
            pattern = patterns.get(i)
            reference = pattern is not None and pattern.extra.get('reference')
            expected, mode = self.parameter(annotation, None, node) if annotation else (None, 'value')
            with self.protect(borrowed):
                value = self.reference_source(argument) if reference else self.expr(argument, expected)
            if reference:
                # Reuse reference-argument overlap checks. Mutable subobjects
                # are excluded by the same rule as typed mutable arguments.
                borrowed, mutable = self.borrow_argument(
                    argument, value, 'const' if value.readonly else 'ref', borrowed, mutable)
                values.append(value)
                modes.append('const' if value.readonly else 'ref')
                continue
            if value.type == FUNCTION:
                if annotation:
                    self.fail('型注釈付きの引数には関数値を渡せません', argument)
                if mode != 'value':
                    self.fail('関数引数は値渡しの位置引数だけに対応しています', argument)
                if not value.function or value.function.code is not None:
                    self.fail('渡せるのはローカルアローだけです', argument)
                if any(annotation for _, annotation in value.function.node.extra['params']):
                    self.fail('型注釈付きのアローは引数として渡せません', argument)
            else:
                self.owned(value, node, allow_lazy_tree=expected is not None and expected.name == LAZY_SEGMENT_TREE)
            if mode == 'value':
                value = self.coerce(value, expected, argument) if expected else value
            else:
                if value.type != expected:
                    self.fail('参照引数の型は完全に一致させてください', argument)
                borrowed, mutable = self.borrow_argument(argument, value, mode, borrowed, mutable)
            values.append(value)
            modes.append(mode)
        const_roots = frozenset().union(*(v.origins for v, m in zip(values, modes) if m == 'const'))
        with self.protect(const_roots):
            code, result = self.lower_function(callee.function, [v.type for v in values], argument_values=values,
                                               reference_arguments=True)
        names, statements = [], []
        for value, mode in zip(values, modes):
            if value.type == FUNCTION:
                continue
            name = self.fresh('arg')
            names.append(name if mode != 'value' else f'std::move({name})')
            type_code = ('const ' if mode == 'const' else '') + value.type.cpp() + ('&' if mode != 'value' else '')
            statements.append(f'{type_code} {name} = {value.code};')
        expression = '(' + code + ')(' + ', '.join(names) + ')'
        statements.append(('' if result == VOID else 'return ') + expression + ';')
        return Value('([&]() { ' + ' '.join(statements) + ' }())', result)
