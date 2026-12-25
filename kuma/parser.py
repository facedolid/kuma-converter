"""Kuma's layout-aware grammar, including M2 arrows and comprehensions."""

import ast
import re
from dataclasses import dataclass

from .lexer import lex
from .model import KumaError, Node, Token
from .native_cpp import source_mode


CPP_VALUE_PREFIX = r"cpp<[a-zA-Z_0-9,<>() \t]+>[ \t]*\{"
_SCALARS = {
    "i64", "i32", "i128", "u32", "u64", "u128", "ll", "int", "long", "double", "f64", "ld", "bool",
    "str", "string", "char", "void",
}
_CONSTRUCTORS = {"set", "dict", "map", "pair"}
_DIRECT_INIT_SCALARS = _SCALARS - {"void", "long"} | {"long long"}
_COUNTED_SEQUENCES = {"vec", "vector", "deque", "list"}
FIXED_MODULI = {"mint998244353": 998244353, "mint1000000007": 1000000007}
MESSAGE_EXCEPTIONS = frozenset({
    "std::logic_error", "std::invalid_argument", "std::domain_error", "std::length_error",
    "std::out_of_range", "std::runtime_error", "std::range_error", "std::overflow_error",
    "std::underflow_error",
})
STANDARD_EXCEPTIONS = MESSAGE_EXCEPTIONS | {
    "std::exception", "std::bad_alloc", "std::bad_array_new_length", "std::bad_exception",
    "std::bad_cast", "std::bad_typeid",
}
# Only explicit standard headers opt in to these qualified spellings. The
# unqualified Kuma type aliases and builtins do not depend on any include.
V2_STD_TYPES = {
    "vector": "vector", "string": "string", "array": "array", "deque": "deque",
    "pair": "utility", "tuple": "tuple", "set": "set", "multiset": "set", "map": "map",
}
V2_STD_CALLS = {
    **{name: "algorithm" for name in ("sort", "stable_sort", "reverse", "min", "max",
                                      "is_sorted", "next_permutation", "prev_permutation", "find")},
    "accumulate": "numeric",
}


def require_std_header(name: Token, header: str, headers) -> None:
    if header not in headers:
        raise KumaError(f"std::{name.text} には先頭に #include <{header}> が必要です",
                        name, code="KUMA_V2_CPP")


QUEUE_STACK = frozenset({"queue", "stack"})
_DIRECT_INIT_SEQUENCES = QUEUE_STACK | {"deque", "list", "min_heap", "max_heap", "setpq"}
_DIRECT_INIT_AGGREGATES = _DIRECT_INIT_SEQUENCES | {"vec", "vector", "pair", "tuple", "Point", "Point2", "Point3"}
_DIRECT_INIT_MODINTS = set(FIXED_MODULI) | {"modint", "dynamic_modint"}
_DIRECT_INIT_ASSOCIATIVE = {"set", "dict", "map", "multiset", "multimap", "unordered_set", "unordered_map",
                            "unordered_multiset", "unordered_multimap"}
_DIRECT_INIT_NESTED_BRACES = _DIRECT_INIT_ASSOCIATIVE | {
    "vec", "vector", "pair", "tuple", "matrix", "optional", "fenwick", "range_fenwick", "segment_tree",
    "sparse_table", "disjoint_sparse_table", "sliding_window_aggregation", "lazy_segment_tree",
}
_DIRECT_INIT_BRACES = _DIRECT_INIT_AGGREGATES | _DIRECT_INIT_MODINTS | _DIRECT_INIT_NESTED_BRACES | {
    "array", "auto", "comb", "graph", "union_find", "weighted_union_find",
    "scc_graph", "two_sat", "max_flow", "min_cost_flow",
}
_DIRECT_INIT_PARENS = _DIRECT_INIT_BRACES | _DIRECT_INIT_SCALARS
VECTOR_INDEX_ARITIES = {"insert_at": 3, "erase_at": 2, "erase_range": 3, "pop_at": 2, "emplace_at": None}


def vector_index_arity(method: str, count: int) -> bool:
    arity = VECTOR_INDEX_ARITIES[method]
    return count >= 2 if arity is None else count == arity


def vec_dimension(text: str, token: Token) -> int:
    digits = text.lstrip("0")
    if not digits or not re.fullmatch(r"[0-9]+", text):
        raise KumaError("vec の次元数には正の10進整数リテラルを使ってください", token)
    # A compact spelling must not expand into an unbounded recursive type.
    if len(digits) > 3 or int(digits) > 128:
        raise KumaError("vec の次元数が大きすぎます（上限は128）", token)
    return int(digits)


_TYPE_NAMES = _SCALARS | {"vec", "vector", "tuple", "auto", "prefix2d", *_CONSTRUCTORS}
_BARE_CALLS = {
    "input", "print", "debug", "sort", "reverse", "sum", "len", "size",
    "min", "max", "abs", "discard_line", "flush",
}
_LATER_CALLS: set[str] = set()
_ASSIGNMENTS = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "**="}
RELATIONAL_OPERATORS = frozenset(("<", "<=", ">", ">="))
_BINDING_POWER = {
    "..": 2,
    "||": 3,
    "&&": 4,
    "|": 5,
    "^": 6,
    "&": 7,
    "==": 8, "!=": 8,
    "<": 9, "<=": 9, ">": 9, ">=": 9,
    "<<": 10, ">>": 10,
    "+": 11, "-": 11,
    "*": 12, "/": 12, "%": 12,
    "**": 14,  # right associative; binds more tightly than unary +/-
}


class Parser:
    def __init__(self, source: str, *, cpp: bool = False, mode: str = "auto", pure_v2=False,
                 standard_headers=frozenset(),
                 checked_marker_range_reference: bool = False,
                 checked_marker_counted_iterator: bool = False):
        self.cpp = cpp
        self.source_lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.pure_mode = not cpp and source_mode(source, mode) == "auto"
        self.checked_marker_range_reference = (checked_marker_range_reference and not cpp
                                               and source_mode(source, mode) == "mixed"
                                               and source.startswith("// kuma: mixed\n"))
        self.checked_marker_counted_iterator = (
            checked_marker_counted_iterator and not cpp and source_mode(source, mode) == "mixed"
            and source.startswith("// kuma: mixed\n"))
        self.allow_array_spread = self.pure_mode
        self.allow_dict_spread = self.allow_array_spread
        self.allow_call_spread = self.allow_array_spread
        self.has_ellipsis = "..." in source
        self.queue_stack_types = QUEUE_STACK if not cpp else frozenset()
        self.tokens = lex(source, cpp=cpp)
        self.position = 0
        self.group_depth = 0
        self.lambda_depth = 0
        self.pure_v2 = pure_v2
        self.standard_headers = standard_headers
        self.catch_function = self.finally_function = None
        self.allow_unfinished_try = False
        self.chain_comparisons = not cpp
        self.record_depth = 0
        self.main_entry_depth = 0
        # Recognize type spellings before parsing; the resolver validates their definitions.
        self.record_types = {self.tokens[i + 1].text for i, t in enumerate(self.tokens[:-1])
                             if t.text == "struct" and self.tokens[i + 1].kind == "IDENT"}
        self.user_types = self.record_types.copy()
        if not cpp:
            self.user_types.update((*FIXED_MODULI, "modint", "dynamic_modint", "range_add_range_sum", "range_add_range_min", "range_add_range_max",
                                    "range_assign_range_min", "max_flow",
                                    "range_assign_range_sum", "two_sat", "scc_graph",
                                    "heavy_light", "min_cost_flow", "weighted_union_find", "range_min_static",
                                    "wavelet_matrix", "weighted_wavelet_matrix", "k_smallest_sum", "interval_set",
                                    "imos", "imos2d", "optional", "setpq", "array", "list", "matrix", "multiset", "multimap", "unordered_set", "unordered_multiset", "unordered_map", "unordered_multimap", "dp_options", "rolling_hash", "trie", "aho_corasick",
                                    "functional_graph_info", "functional_graph_orbit", "functional_graph_doubling",
                                    "minimum_spanning_forest", "shortest_path_result", "grid_bfs_result",
                                    "grid_bounds_result",
                                    "connected_components_result", "strongly_connected_components_result",
                                    "bellman_ford_result", "floyd_warshall_result", "graph",
                                    "tree_info", "lowest_common_ancestor", "tree_diameter_result", "euler_trail_result",
                                    "graph_cycle_result", "low_link_result", "comb", "gauss_jordan_result",
                                    "shaped_gauss_jordan_result", "linear_system_result"))
        self.bare_functions: set[str] = set()
        self.lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.indent_style: str | None = None
        self.indent_width: int | None = None
        self.space_indents: list[Token] = []
        self.type_splits: list[tuple[int, Token]] = []

    @property
    def current(self) -> Token:
        return self.tokens[self.position]

    def take(self) -> Token:
        token = self.current
        self.position += 1
        return token

    def accept(self, text: str) -> Token | None:
        if self.current.text == text:
            return self.take()
        return None

    def slice_colon(self) -> bool:
        # The lexer also recognizes C++'s ::. Split only in a subscript;
        # the saved raw token stream still lets the formatter verify spelling.
        if self.current.text == "::":
            token = self.current
            self.tokens[self.position] = Token(":", ":", token.line, token.column + 1, token.indent)
            return True
        return self.accept(":") is not None

    def expect(self, text: str, message: str | None = None) -> Token:
        if self.current.text != text:
            raise KumaError(message or f"{text!r} が必要です", self.current)
        return self.take()

    def identifier(self) -> Token:
        if self.current.kind != "IDENT":
            raise KumaError("変数名が必要です", self.current)
        return self.take()

    def newlines(self) -> None:
        while self.current.kind == "NEWLINE":
            self.take()

    def separators(self) -> None:
        while self.current.kind == "NEWLINE" or self.current.text == ";":
            self.take()

    def soft_newlines(self) -> None:
        if self.group_depth:
            self.newlines()

    def structural_indent(self, token: Token) -> None:
        prefix = self.lines[token.line - 1][:token.indent]
        if not prefix:
            return
        if " " in prefix and "\t" in prefix:
            raise KumaError("ブロックの字下げでタブとスペースが混在しています", token,
                            code="KUMA_LAYOUT", hint="この行の先頭を、スペースだけかタブだけで書き直してください。")
        style = "tabs" if "\t" in prefix else "spaces"
        if self.indent_style is not None and self.indent_style != style:
            established = "タブ" if self.indent_style == "tabs" else "スペース"
            raise KumaError("ファイル内の字下げ方式が一致しません", token,
                            code="KUMA_LAYOUT", hint=f"前のブロックに合わせて {established} へ統一してください。")
        self.indent_style = style
        if style == "spaces" and self.indent_width and token.indent % self.indent_width:
            raise KumaError(f"字下げは {self.indent_width} スペースの倍数にしてください", token,
                            code="KUMA_LAYOUT")
        if style == "spaces" and self.indent_width is None:
            self.space_indents.append(token)

    def parse_main_entry(self, start: Token) -> Node:
        if self.lambda_depth or start.column != 1:
            raise KumaError("main: はトップレベルにだけ置けます", start)
        self.take()
        self.take()
        first = self.position
        while self.tokens[first].kind == "NEWLINE":
            first += 1
        if first == self.position or self.tokens[first].text == "{":
            raise KumaError("main: の本体は改行と字下げで書いてください", self.tokens[first],
                            code="KUMA_LAYOUT")
        self.main_entry_depth += 1
        try:
            body = self.block(start)
        finally:
            self.main_entry_depth -= 1
        if not body:
            raise KumaError("main: の本体を空にできません", start)
        return Node("main_entry", start, extra={"body": body})

    def looks_like_kuma_named_function(self, position: int | None = None) -> bool:
        position = self.position if position is None else position
        if position >= len(self.tokens) or self.tokens[position].text not in {"fn", "def"}:
            return False
        if position + 2 >= len(self.tokens):
            return False
        if self.tokens[position + 1].kind != "IDENT" or self.tokens[position + 2].text != "(":
            return False
        depth = 0
        index = position + 2
        while index < len(self.tokens):
            text = self.tokens[index].text
            if text == "(":
                depth += 1
            elif text == ")":
                depth -= 1
                if depth == 0:
                    following = index + 1
                    while following < len(self.tokens) and self.tokens[following].kind == "NEWLINE":
                        following += 1
                    return following < len(self.tokens) and self.tokens[following].text == "->"
                return False
            index += 1
        return False

    def program(self) -> list[Node]:
        result: list[Node] = []
        self.separators()
        while self.current.kind != "EOF":
            if self.current.text == "}":
                raise KumaError("対応する { がない } です", self.current)
            if self.current.indent:
                raise KumaError("トップレベルに予期しない字下げがあります", self.current,
                                code="KUMA_LAYOUT", hint="ブロックの外の文は行頭から書いてください。")
            result.append(self.statement())
            self.separators()
        return result

    def end_statement(self, *, end_at: tuple[str, ...] = ()) -> None:
        if self.current.kind in {"NEWLINE", "EOF"} or self.current.text in (";", "}", *end_at):
            return
        if self.current.kind == "IDENT":
            raise KumaError("文の続きが解釈できません", self.current,
                            hint="入れ子の呼び出しは print max(a,b) のように () を残してください。同じ行の別の文は ; で区切ります。")
        raise KumaError("文末には改行または ; が必要です", self.current)

    def statement(self, *, check_indent: bool = True, end_at: tuple[str, ...] = ()) -> Node:
        start = self.current
        if check_indent:
            self.structural_indent(start)
        if self.pure_mode and start.text == "cpp" and self.tokens[self.position + 1].text == "{":
            statement = self.cpp_region(self.take(), expression=False)
            self.end_statement()
            return statement
        if self.record_depth:
            field_type = self.type_name()
            names = [self.identifier().text]
            while self.accept(","):
                names.append(self.identifier().text)
            self.end_statement()
            return Node("field", start, names, extra={"type": field_type})
        if start.text == "struct":
            self.take()
            name = self.identifier()
            self.record_depth += 1
            try:
                fields = self.block(start)
            finally:
                self.record_depth -= 1
            return Node("record", name, name.text, extra={"fields": fields})
        if start.text in {"fn", "def"}:
            self.take()
            name = self.identifier()
            params = self.parameters(typed=True)
            result = None
            if self.accept("->"):
                result = self.type_name()
            elif start.text != "fn" or not self.pure_mode:
                self.expect("->", "通常関数の戻り値型は -> i64 のように明示してください")
            return self.function_body(start, name, params, result)
        if (start.text == "main" and not self.cpp and not self.record_depth
                and self.position + 1 < len(self.tokens) and self.tokens[self.position + 1].text == ":"):
            return self.parse_main_entry(start)
        if start.text == "if":
            return self.if_statement()
        if self.pure_v2:
            if start.text == "try":
                return self.try_statement()
            if start.text == "throw":
                return self.throw_statement()
            if start.text == "catch" or (start.text == "finally" and
                    (self.tokens[self.position + 1].kind == "NEWLINE" or self.tokens[self.position + 1].text == "{")):
                raise KumaError(f"{start.text} に対応する try がありません", start)
        if not self.cpp and start.text == "switch" and self.switch_ahead():
            return self.switch_statement()
        if start.text == "while":
            self.take()
            initializer, condition = self.control_header("while")
            return Node("while", start, children=[condition],
                        extra={"body": self.block(start), "initializer": initializer})
        if start.text == "rep":
            return self.rep_statement()
        if start.text == "for":
            return self.for_statement()
        if start.text in {"break", "continue"}:
            self.take()
            jump = Node(start.text, start)
            if self.pure_v2 and not self.cpp and self.accept("if"):
                condition = self.control_condition()
                self.end_statement(end_at=end_at)
                return Node("if", start, children=[condition],
                            extra={"body": [jump], "else": [], "initializer": None})
            self.end_statement()
            return jump
        if start.text == "read":
            self.take()
            first = self.current
            targets = [self.rhs()]
            while self.accept(","):
                self.newlines()
                targets.append(self.rhs())
            if self.accept(":"):
                marker = self.expect("index1", "read の : の後に指定できるのは index1 だけです")
                if (len(targets) != 1 or targets[0].kind != "name"
                        or targets[0].token != first or targets[0].value != first.text):
                    raise KumaError("read : index1 の対象は宣言済みの変数名1つです", marker)
                self.end_statement()
                return Node("read", start, children=targets, extra={"index1": True})
            self.end_statement()
            return Node("read", start, children=targets)
        if start.text == "write":
            self.take()
            arguments = [self.write_operand()]
            while self.accept(","):
                self.newlines()
                arguments.append(self.write_operand())
            self.end_statement()
            return Node("write", start, children=arguments)
        if start.text == "return":
            if self.finally_function == self.lambda_depth:
                raise KumaError("finally から return で抜けることはできません", start)
            self.take()
            operand = self.current
            direct_input = (operand.text == "input" and self.position + 1 < len(self.tokens)
                            and self.tokens[self.position + 1].text == "(")
            values = [] if self.at_end() else [self.rhs()]
            self.end_statement()
            kind = "return" if self.cpp or self.lambda_depth else "entry_return"
            return Node(kind, start, children=values, extra={"direct_input": direct_input})
        if start.text == "else":
            raise KumaError("対応する if がありません。else の字下げを確認してください", start)
        if start.text in {"function", "struct", "class", "namespace", "using", "template"}:
            raise KumaError("通常関数・独自型・C++ 宣言は現時点では未対応です", start)

        if reference := self.reference_pattern({":="}):
            self.expect(":=")
            self.newlines()
            value = self.rhs()
            self.end_statement()
            return Node("ref_declare", start, children=[value], extra={"pattern": reference})

        if pattern := self.structured_pattern():
            value = self.binding_initializer("構造化束縛", "初期値")
            self.end_statement()
            return Node("structured_declare", start, children=[value], extra={"pattern": pattern})

        # A short declaration can bind several names, but is never an assignment.
        position = self.position
        if start.kind == "IDENT" or not self.cpp and start.text == "*":
            rests = [0] if not self.cpp and self.accept("*") else []
            first = self.identifier()
            names = [first.text]
            name_tokens = [first]
            complete_names = True
            while self.accept(","):
                self.newlines()
                if not self.cpp and self.accept("*"):
                    rests.append(len(names))
                if "," in end_at and self.current.kind != "IDENT":
                    complete_names = False
                    break
                token = self.identifier()
                names.append(token.text)
                name_tokens.append(token)
            if complete_names and self.accept(":="):
                if len(rests) > 1:
                    raise KumaError("残りの要素を受け取る * は宣言に1つだけ指定してください", start)
                self.newlines()
                value = self.rhs()
                self.end_statement()
                # A known scalar type in a zero-dimensional input applies to
                # each name. Compound and unknown C++ types retain their
                # existing structured-binding meaning.
                if (not rests and len(names) > 1 and value.kind == "call" and value.value == "input"
                        and not value.children and not value.extra.get("kwargs")):
                    types = value.extra.get("types", [])
                    if len(types) > 1 and len(types) != len(names):
                        raise KumaError("inputの型の数と分割宣言の名前の数を揃えてください", value.token)
                    if len(types) == 1 and types[0] in {"i32", "int", "i64", "ll", "long long", "i128", "u32", "u64", "u128", "f64", "ld", "double", "bool", "char", "string", "str", "std::string"}:
                        value.extra["types"] = types * len(names)
                extra = {"type": None}
                if rests:
                    extra["rest_index"] = rests[0]
                if len(names) > 1:
                    extra["name_tokens"] = name_tokens
                return Node("declare", start, names, [value], extra)
            self.position = position

        adaptor_type_head = (self.current.text in self.queue_stack_types
                             and self.queue_stack_type_head(self.current, self.tokens[self.position + 1]))
        lazy_type_head = (not self.cpp and self.current.text == "lazy_segment_tree"
                          and self.tokens[self.position + 1].text == "<"
                          and (self.tokens[self.position + 2].text in _TYPE_NAMES | self.user_types | {"("}
                               or self.standard_type_head(2)))
        point_type_head = self.point_type_head()
        point_container_type_head = (not self.cpp and self.current.text in {"deque", "min_heap", "max_heap"}
                                     and self.current.text not in self.user_types
                                     and self.tokens[self.position + 1].text == "<"
                                     and self.tokens[self.position + 2].text in {"Point", "Point2", "Point3"}
                                     and self.tokens[self.position + 3].text == "<")
        readonly = self.pure_mode and start.text == "const" and self.tokens[self.position + 1].kind == "IDENT"
        if (readonly or self.standard_type_head()
                or (self.current.text in _TYPE_NAMES | self.user_types and self.tokens[self.position + 1].text != "(")
                or (not self.cpp and self.current.text == "random_engine"
                    and self.tokens[self.position + 1].kind == "IDENT")
                or (self.current.text == "bitset" and self.current.text not in self.user_types
                    and self.tokens[self.position + 1].text == "<"
                    and self.tokens[self.position + 2].kind == "NUMBER")
                or (self.current.text in ({"min_heap", "max_heap", "deque"} if self.cpp else
                                          {"min_heap", "max_heap", "deque", "coordinate_compressor", "fenwick", "range_fenwick", "segment_tree",
                                           "disjoint_sparse_table", "sliding_window_aggregation", "sparse_table",
                                           "subset_sum_counter"})
                    and self.current.text not in self.user_types
                    and self.tokens[self.position + 1].text == "<"
                    and (self.tokens[self.position + 2].text in _TYPE_NAMES | self.user_types
                         or self.standard_type_head(2)
                         or self.tokens[self.position + 2].text == "("
                         or self.adaptor_compressor(self.current, self.position + 2)))
                or adaptor_type_head or lazy_type_head or point_type_head or point_container_type_head
                or (self.current.text in {"max_heap", "min_heap", "coordinate_compressor", "range_fenwick", "fenwick", "union_find", "dfs_result"} and self.tokens[self.position + 1].kind == "IDENT"
                    and (self.tokens[self.position + 2].text in {"=", "{"}
                         or self.pure_mode and self.current.text == "union_find"
                         and self.tokens[self.position + 2].text == "("))
                or self.current.text == "("):
            position = self.position
            depth = self.group_depth
            split_mark = len(self.type_splits)
            try:
                if readonly:
                    self.take()
                declared_type = self.type_name()
            except KumaError:
                # A tuple or contextual adaptor prefix may instead be an expression.
                if start.text != "(" and not (adaptor_type_head or lazy_type_head or point_type_head or point_container_type_head):
                    raise
                self.restore_type_trial(position, depth, split_mark)
            else:
                if self.pure_mode and not check_indent:
                    self.soft_newlines()
                if self.pure_mode and self.accept("&"):
                    name = self.identifier()
                    value = self.binding_initializer("参照の宣言", "参照元")
                    self.end_statement()
                    pattern = Node("bind_name", name, name.text,
                                   extra={"reference": True, "readonly": readonly})
                    return Node("ref_declare", start, children=[value],
                                extra={"pattern": pattern, "type": None if declared_type == "auto" else declared_type})
                # For these new contextual spellings a declaration needs a
                # named initializer; queue<T>value alone can be a comparison.
                spaced_adaptor_initializer = (self.pure_mode and adaptor_type_head
                                              and self.tokens[self.position + 1].text == "("
                                              and not self.joined(self.tokens[self.position - 1], self.current))
                if (self.current.kind == "IDENT" and (not adaptor_type_head
                        or spaced_adaptor_initializer
                        or self.tokens[self.position + 1].text in {"=", "{"})):
                    name = self.take()
                    family = declared_type.split("<", 1)[0]
                    if self.current.text == "(":
                        position = self.position
                        depth = self.group_depth
                        split_mark = len(self.type_splits)
                        try:
                            params = self.parameters(typed=True)
                        except KumaError:
                            if not self.pure_mode or (family not in _DIRECT_INIT_PARENS
                                                     and family not in self.record_types):
                                raise
                            self.restore_type_trial(position, depth, split_mark)
                        else:
                            if readonly:
                                raise KumaError("const は変数宣言に指定してください", start)
                            return self.function_body(start, name, params, declared_type)
                    return self.typed_declaration(start, name, declared_type, readonly=readonly)
                self.restore_type_trial(position, depth, split_mark)

        return self.assignment_or_expression(start, end_at=end_at)

    def binding_initializer(self, label: str, source: str) -> Node:
        opening = self.current
        if opening.text in ("(", "{"):
            arguments, keywords = self.arguments(opening=opening.text)
            if len(arguments) != 1 or keywords:
                raise KumaError(f"{label}には{source}を1つ指定してください", opening)
            return arguments[0]
        self.expect("=", f"{label}には{source}を指定してください")
        self.newlines()
        return self.rhs()

    def assignment_or_expression(self, start: Token, *, end_at: tuple[str, ...] = ()) -> Node:
        left = self.rhs()
        if self.current.text in _ASSIGNMENTS:
            operator = self.take()
            accessor = not self.cpp and left.kind == "method" and left.value in ("at", "front", "back", "top")
            dereference = self.pure_mode and left.kind == "unary" and left.value == "*"
            matrix_cell = self.pure_mode and left.kind in ("call", "invoke")
            if not (accessor or dereference or matrix_cell) and left.kind not in {"name", "index", "member", "slice"}:
                raise KumaError("代入先は変数または配列要素である必要があります", left.token)
            self.newlines()
            right = self.rhs()
            self.end_statement(end_at=end_at)
            return Node("assign", start, operator.text, [left, right], {"operator_token": operator})
        self.end_statement(end_at=end_at)
        return Node("exprstmt", start, children=[left])

    def typed_declaration(self, start: Token, name: Token, type_: str, *, readonly: bool) -> Node:
        declaration = {"type": None if type_ == "auto" else type_, "readonly": readonly}
        declarators = [Node("declare", start, [name.text], [self.typed_initial_value(type_)], declaration)]
        while self.pure_mode and self.accept(","):
            self.newlines()
            name = self.identifier()
            declarators.append(Node("declare", name, [name.text], [self.typed_initial_value(type_)], declaration.copy()))
        self.end_statement()
        if len(declarators) == 1:
            return declarators[0]
        return Node("declare_group", start, children=declarators)

    def typed_initial_value(self, type_: str) -> Node:
        copy_list = self.pure_mode and type_ != "auto" and bool(self.accept("="))
        if copy_list:
            self.newlines()
            if self.current.text != "{":
                return self.rhs(declarator=True)
        opening = self.current
        family = type_.split("<", 1)[0]
        parenthesized = opening.text == "(" and (family in _DIRECT_INIT_PARENS or family in self.record_types)
        listed = opening.text == "{" and (family in _DIRECT_INIT_BRACES or family in self.record_types)
        listed |= copy_list and family in _DIRECT_INIT_SCALARS
        if self.pure_mode and (parenthesized or listed):
            mark, depth, split = self.position, self.group_depth, len(self.type_splits)
            ranked = re.fullmatch(r"vec<(.+),([0-9]+)>", type_) if self.pure_v2 and parenthesized else None
            brace_elements = None
            if family == "array" or family in self.record_types or (listed and family in _DIRECT_INIT_NESTED_BRACES):
                brace_elements = "direct_init"
            elif listed and family in _DIRECT_INIT_SEQUENCES:
                brace_elements = "adaptor_init"
            try:
                arguments, keywords = self.arguments(opening=opening.text, brace_elements=brace_elements,
                                                      fill_braces=parenthesized and family in _COUNTED_SEQUENCES,
                                                      fill_index=int(ranked[2]) if ranked else 1)
            except KumaError:
                if not copy_list:
                    raise
                # Dictionary spreads and comprehensions are ordinary RHS expressions.
                self.restore_type_trial(mark, depth, split)
            else:
                if keywords:
                    raise KumaError("型付き変数の初期値には位置引数を指定してください", opening)
                if not arguments and opening.text == "(":
                    raise KumaError("変数の値初期化には空の {} を使ってください", opening)
                if not arguments and type_ == "auto":
                    raise KumaError("空の {} で初期化できる具体的な型が必要です", opening)
                if ranked:
                    return Node("direct_init", opening, "(", arguments, {"types": ranked.groups()})
                return (Node("direct_init", opening, opening.text, arguments) if arguments
                        else Node("default_init", opening, type_))
        if copy_list:
            return self.rhs(declarator=True)
        if self.accept("{"):
            self.newlines()
            if self.current.text != "}" and not self.cpp and type_ in _DIRECT_INIT_SCALARS:
                self.group_depth += 1
                try:
                    value = self.rhs()
                    self.newlines()
                    self.expect("}", "波括弧の初期値は1つだけ指定してください")
                finally:
                    self.group_depth -= 1
                return value
            self.expect("}", "この型の値初期化は空の {} を使ってください")
            if type_ in {"auto", "void"}:
                raise KumaError("空の {} で初期化できる具体的な型が必要です", opening)
            return Node("default_init", opening, type_)
        self.expect("=", "型付き宣言には初期値が必要です。例: i64 x = 0")
        self.newlines()
        return self.rhs(declarator=self.pure_mode)

    def block(self, header: Token) -> list[Node]:
        if self.current.kind == "NEWLINE":
            self.newlines()
        elif self.current.text != "{":
            raise KumaError("本体には { ... } または改行と字下げが必要です", self.current)

        if self.accept("{"):
            body: list[Node] = []
            self.separators()
            while self.current.text != "}":
                if self.current.kind == "EOF":
                    raise KumaError("ブロックを閉じる } がありません", header)
                body.append(self.statement())
                self.separators()
            closing = self.take()
            self.structural_indent(closing)
            return body

        first = self.current
        if first.kind == "EOF" or first.text == "}" or first.indent <= header.indent:
            raise KumaError("制御文の次の行を字下げしてください", first, code="KUMA_LAYOUT",
                            hint="ブロックは { ... } でも書けます。")
        self.structural_indent(header)
        self.structural_indent(first)
        delta = first.indent - header.indent
        width = 1 if self.indent_style == "tabs" else self.indent_width
        if width is None:
            self.indent_width = delta
            width = delta
            for token in self.space_indents:
                if token.indent % width:
                    raise KumaError(f"字下げは {width} スペースの倍数にしてください", token,
                                    code="KUMA_LAYOUT")
            self.space_indents.clear()
        if delta != width:
            raise KumaError(f"ブロックの字下げ幅は {width} 文字に統一してください", first, code="KUMA_LAYOUT")
        baseline = first.indent
        body = []
        while self.current.kind != "EOF" and self.current.text != "}":
            if self.current.indent < baseline:
                break
            if self.current.indent > baseline:
                raise KumaError("新しいブロックがない位置で字下げが増えています", self.current, code="KUMA_LAYOUT")
            body.append(self.statement())
            # Keep the final physical newline available to an enclosing
            # expression. A layout lambda must not swallow the next statement.
            while self.accept(";"):
                pass
            separator_position = self.position
            self.separators()
            if self.current.kind == "EOF" or self.current.text == "}" or self.current.indent < baseline:
                if self.tokens[separator_position].kind == "NEWLINE":
                    self.position = separator_position
                break
        return body

    def standard_exception(self) -> str:
        self.accept("::")
        self.expect("std")
        self.expect("::")
        name = self.identifier()
        qualified = "std::" + name.text
        if qualified not in STANDARD_EXCEPTIONS and qualified != "std::string":
            raise KumaError(f"例外の型に {qualified} は使えません", name, code="KUMA_TYPE")
        return qualified

    def throw_statement(self) -> Node:
        start = self.take()
        values = []
        if self.at_end():
            if self.catch_function != self.lambda_depth:
                raise KumaError("throw だけで再送出できるのは catch の本体内です", start)
        elif (self.current.text == "::" or self.current.text == "std"
              and self.tokens[self.position + 1].text == "::"
              and self.tokens[self.position + 2].text not in V2_STD_CALLS):
            token = self.current
            name = self.standard_exception()
            arguments, keywords = self.arguments()
            if keywords:
                raise KumaError("例外の生成には位置引数を使ってください", token)
            values = [Node("exception_value", token, name, arguments)]
        else:
            values = [self.rhs()]
        self.end_statement()
        return Node("throw", start, children=values)

    def catch_clause(self, header: Token) -> Node:
        parens = self.accept("(")
        name = spelling = None
        const = reference = False
        token = self.current
        if parens and token.text == ")":
            raise KumaError("catch に例外の型、または ... を指定してください", token)
        if not self.accept("...") and (parens or token.kind != "NEWLINE" and token.text != "{"):
            const = bool(self.accept("const"))
            token = self.current
            if (token.text in ("std", "::") and
                    (not self.standard_type_head() or self.tokens[self.position + 2].text == "string")):
                spelling = self.standard_exception()
            else:
                spelling = self.type_name()
            if not const:
                const = bool(self.accept("const"))
            reference = bool(self.accept("&"))
            if self.current.kind == "IDENT":
                name = self.take()
        if parens:
            self.expect(")", "catch の例外宣言を閉じる ) が必要です")
        old, self.catch_function = self.catch_function, self.lambda_depth
        try:
            body = self.block(header)
        finally:
            self.catch_function = old
        return Node("catch", header, spelling, extra={"name": name, "type_token": token,
                    "const": const, "reference": reference, "body": body})

    def try_statement(self) -> Node:
        start = self.take()
        body = self.block(start)
        handlers = []
        cleanup = None
        while True:
            after = self.position
            self.newlines()
            token = self.current
            if token.text not in ("catch", "finally") or token.indent < start.indent:
                self.position = after
                break
            if token.indent != start.indent:
                raise KumaError(f"{token.text} は try と同じ段に置いてください", token, code="KUMA_LAYOUT")
            self.structural_indent(token)
            self.take()
            if cleanup is not None:
                raise KumaError("finally は最後に一つだけ置いてください", token)
            if token.text == "catch":
                if handlers and handlers[-1].value is None:
                    raise KumaError("すべての例外を捕まえる catch は最後に置いてください", token)
                handlers.append(self.catch_clause(token))
            else:
                saved = self.catch_function, self.finally_function
                self.catch_function, self.finally_function = None, self.lambda_depth
                try:
                    cleanup = Node("finally", token, extra={"body": self.block(token)})
                finally:
                    self.catch_function, self.finally_function = saved
        if not handlers and cleanup is None and not (self.allow_unfinished_try and token.kind == "EOF"):
            raise KumaError("try には少なくとも一つの catch または finally が必要です", start)
        return Node("try", start, extra={"body": body, "handlers": handlers, "finally": cleanup})

    def control_condition(self) -> Node:
        return self.expression()

    def parenthesized_semicolon_ahead(self) -> bool:
        if self.current.text != "(" or self.cpp:
            return False
        depth = 0
        for index in range(self.position + 1, len(self.tokens)):
            token = self.tokens[index]
            if token.kind in {"(", "[", "{"}:
                depth += 1
            elif token.kind in {")", "]", "}"}:
                if depth == 0:
                    break
                depth -= 1
            elif token.kind == ";" and depth == 0:
                return True
        return False

    def if_statement(self) -> Node:
        start = self.expect("if")
        initializer, condition = self.control_header("if")
        body = self.block(start)
        after_body = self.position
        self.newlines()
        otherwise: list[Node] = []
        if self.current.text == "else" and self.current.indent >= start.indent:
            alternative = self.current
            if alternative.indent != start.indent:
                raise KumaError("else は対応する if と同じ段に置いてください", alternative, code="KUMA_LAYOUT")
            self.structural_indent(alternative)
            self.take()
            if self.current.text == "if":
                otherwise = [self.if_statement()]
            else:
                otherwise = self.block(alternative)
        else:
            self.position = after_body
        return Node("if", start, children=[condition],
                    extra={"body": body, "else": otherwise, "initializer": initializer})

    def control_header(self, keyword: str) -> tuple[Node | None, Node]:
        initialized = (keyword != "while" and (keyword == "if" or self.pure_mode)
                       and self.parenthesized_semicolon_ahead())
        if keyword != "switch" and not initialized and (not self.pure_mode or self.current.text != "("):
            return None, self.control_condition()
        mark, depth, split = self.position, self.group_depth, len(self.type_splits)
        self.expect("(")
        self.group_depth += 1
        try:
            initializer = self.control_initializer(keyword) if initialized else None
            declared = (self.condition_declaration(allow_short=keyword in {"if", "switch"})
                        if self.pure_mode else None)
            if declared is not None:
                condition_initializer, condition = declared
                initializer = (condition_initializer if initializer is None else
                               Node("control_initializers", initializer.token,
                                    children=[initializer, condition_initializer]))
            elif initialized or keyword == "switch":
                condition = self.control_condition()
            else:
                self.restore_type_trial(mark, depth, split)
                return None, self.control_condition()
            self.soft_newlines()
            self.expect(")")
            return initializer, condition
        finally:
            self.group_depth = depth

    def condition_declaration(self, *, allow_short: bool = False) -> tuple[Node, Node] | None:
        self.soft_newlines()
        start = self.current
        mark, depth, split = self.position, self.group_depth, len(self.type_splits)
        if allow_short and start.kind == "IDENT":
            name = self.identifier()
            self.soft_newlines()
            if self.accept(":="):
                self.soft_newlines()
                value = self.rhs()
                return (Node("declare", name, [name.text], [value], {"type": None, "readonly": False}),
                        Node("name", name, name.text))
            self.restore_type_trial(mark, depth, split)
        readonly = bool(self.accept("const"))
        try:
            type_ = self.type_name()
            self.soft_newlines()
            name = self.identifier()
            self.soft_newlines()
        except KumaError:
            self.restore_type_trial(mark, depth, split)
            return None
        if self.current.text not in ("=", "{"):
            self.restore_type_trial(mark, depth, split)
            return None
        value = self.typed_initial_value(type_)
        declaration = Node("declare", start, [name.text], [value],
                           {"type": None if type_ == "auto" else type_, "readonly": readonly})
        return declaration, Node("name", name, name.text)

    def control_initializer(self, keyword: str) -> Node | None:
        self.soft_newlines()
        if self.pure_mode:
            initializers = self.pure_control_initializers(keyword)
            if len(initializers) > 1:
                initializer = Node("control_initializers", initializers[0].token, children=initializers)
            else:
                initializer = initializers[0] if initializers else None
        else:
            initializer = self.statement(check_indent=False)
            if initializer.kind not in {"declare", "declare_group", "ref_declare", "structured_declare"}:
                raise KumaError(f"{keyword} の ; の前には初期値を持つ宣言を書いてください", initializer.token)
        self.soft_newlines()
        self.expect(";")
        self.soft_newlines()
        return initializer

    def switch_ahead(self) -> bool:
        if self.tokens[self.position + 1].text != "(":
            return False
        depth = 0
        for index in range(self.position + 1, len(self.tokens)):
            kind = self.tokens[index].kind
            if kind == "(":
                depth += 1
            elif kind == ")":
                depth -= 1
                if depth == 0:
                    index += 1
                    while self.tokens[index].kind == "NEWLINE":
                        index += 1
                    return self.tokens[index].text == "{"
        return False

    def switch_statement(self) -> Node:
        start = self.expect("switch")
        initializer, subject = self.control_header("switch")
        self.newlines()
        self.expect("{", "switch の本体は { ... } で囲んでください")
        cases = []
        self.separators()
        while self.current.text != "}":
            label = self.current
            if label.kind == "EOF":
                raise KumaError("switch を閉じる } がありません", label)
            if label.text not in {"case", "default"}:
                raise KumaError("switch の本体には case または default が必要です", label)
            self.structural_indent(label)
            self.take()
            values = [self.expression()] if label.text == "case" else []
            self.expect(":")
            self.separators()
            body = []
            while self.current.kind != "EOF" and self.current.text not in {"case", "default", "}"}:
                if self.current.text == "{":
                    body.append(Node("case_block", self.current, extra={"body": self.block(label)}))
                else:
                    body.append(self.statement())
                self.separators()
            cases.append(Node("switch_label", label, children=values, extra={"body": body}))
        closing = self.take()
        self.structural_indent(closing)
        return Node("switch", start, children=[subject], extra={"cases": cases, "initializer": initializer})

    def rep_statement(self) -> Node:
        start = self.expect("rep")
        parenthesized = self.accept("(") is not None
        if parenthesized:
            self.group_depth += 1
            self.soft_newlines()
        name = self.identifier()
        self.soft_newlines()
        self.expect(",", "rep は rep(i, n) または rep i, n と書いてください")
        self.newlines()
        count = self.expression()
        if parenthesized:
            self.soft_newlines()
            self.expect(")")
            self.group_depth -= 1
        missing_body_start = self.current.kind != "NEWLINE" and self.current.text != "{"
        body_position = self.position
        while self.tokens[body_position].kind == "NEWLINE":
            body_position += 1
        first_body = self.tokens[body_position]
        missing_indented_body = (self.current.kind == "NEWLINE" and first_body.text != "{" and
                                 (first_body.kind == "EOF" or first_body.text == "}" or
                                  first_body.indent <= start.indent))
        try:
            body = self.block(start)
        except KumaError as error:
            if count.token.line > start.line and (missing_body_start or missing_indented_body):
                note = ("rep のカンマの後には回数の式が必要です。"
                        "次の行を回数として読んでいるため、回数の書き忘れも確認してください。")
                hint = (error.hint + "\n" if error.hint else "") + note
                if error.code == "KUMA_LAYOUT":
                    raise KumaError(
                        "本体には { ... } または改行と字下げが必要です",
                        count.token,
                        code="KUMA_SYNTAX",
                        hint=hint,
                    ) from error
                error.hint = hint
            raise
        return Node("rep", start, name.text, [count], {"body": body})

    def reference_pattern(self, terminators: set[str], *, diagnose_single=True) -> Node | None:
        """Recognize the contextual prefix only before a complete binding head."""
        start = self.current
        if start.text != "ref":
            return None
        following = self.tokens[self.position + 1]
        if following.kind != "IDENT" and following.text not in {"(", "["}:
            return None
        position, depth = self.position, self.group_depth
        self.take()
        try:
            pattern = self.binding_pattern()
        except KumaError:
            self.position, self.group_depth = position, depth
            return None
        if self.current.text not in terminators:
            self.position, self.group_depth = position, depth
            return None
        if pattern.kind != "bind_tuple":
            if diagnose_single:
                raise KumaError("ref の分割束縛には名前を2つ以上指定してください", start, code="KUMA_BORROW")
            self.position, self.group_depth = position, depth
            return None
        pattern.extra["reference"] = True
        return pattern

    def binding_pattern(self, *, allow_rest=False) -> Node:
        """Names or recursively nested tuple patterns."""

        def atom():
            self.soft_newlines()
            if self.current.text in {"(", "["}:
                opening = self.take().text
                self.group_depth += 1
                pattern = self.binding_pattern(allow_rest=allow_rest)
                self.soft_newlines()
                self.expect(")" if opening == "(" else "]")
                self.group_depth -= 1
                return pattern
            rest = allow_rest and not self.cpp and self.accept("*")
            name = self.identifier()
            return Node("bind_name", name, name.text, extra={"rest_index": 0} if rest else {})

        self.soft_newlines()
        start = self.current
        pattern = atom()
        self.soft_newlines()
        if self.accept(","):
            items = [pattern]
            while True:
                items.append(atom())
                self.soft_newlines()
                if not self.accept(","):
                    break
            rest = [index for index, item in enumerate(items)
                    if item.kind == "bind_name" and "rest_index" in item.extra]
            if len(rest) > 1 or rest and any(item.kind != "bind_name" for item in items):
                raise KumaError("* を使う分割束縛には入れ子のない名前と1つの * を指定してください", start)
            pattern = Node("bind_tuple", start, children=items, extra={"rest_index": rest[0]} if rest else {})
        return pattern

    def structured_pattern(self) -> Node | None:
        if not self.pure_mode or self.current.text not in {"auto", "const"}:
            return None
        index = self.position
        readonly = self.current.text == "const"
        index += readonly
        if self.tokens[index].text != "auto":
            return None
        index += 1
        reference = self.tokens[index].text == "&"
        index += reference
        if self.tokens[index].text != "[":
            return None
        self.position = index
        start = self.take()
        self.group_depth += 1
        try:
            self.soft_newlines()
            names = []
            while True:
                name = self.identifier()
                names.append(Node("bind_name", name, name.text))
                self.soft_newlines()
                if not self.accept(","):
                    break
                self.soft_newlines()
            self.expect("]", "構造化束縛の名前を ] で閉じてください")
        finally:
            self.group_depth -= 1
        return Node("bind_tuple", start, children=names,
                    extra={"reference": reference, "readonly": readonly, "structured": True})

    def for_statement(self) -> Node:
        start = self.expect("for")
        if self.pure_mode and self.parenthesized_semicolon_ahead():
            return self.counted_for_statement(start)
        if self.checked_marker_counted_iterator and self.parenthesized_semicolon_ahead():
            at = self.position + 1
            while self.tokens[at].kind == "NEWLINE":
                at += 1
            if self.tokens[at].kind == "IDENT" and self.tokens[at + 1].text == ":=":
                loop = self.counted_for_statement(start)
                self.mark_checked_counted_iterator(loop)
                return loop
        declared_type = None
        if self.accept("("):
            self.group_depth += 1
            self.soft_newlines()
            pattern = self.structured_pattern()
            marker_reference = False
            if self.checked_marker_range_reference and pattern is None:
                at = self.position + (self.current.text == "const")
                spelling = [token.text for token in self.tokens[at:at + 2]]
                marker_reference = spelling in (["i32", "&"], ["i64", "&"])
            readonly = (self.pure_mode or marker_reference) and pattern is None and bool(self.accept("const"))
            cpp_reference = False
            if pattern is None and (readonly or self.current.text in _TYPE_NAMES | self.user_types
                    or self.standard_type_head() or self.point_type_head()
                    or not self.cpp and self.current.text == "random_engine"):
                declared_type = self.type_name()
                if declared_type == "auto":
                    declared_type = None
                cpp_reference = (self.pure_mode or marker_reference) and bool(self.accept("&"))
                if readonly or cpp_reference:
                    name = self.identifier()
                    pattern = Node("bind_name", name, name.text,
                                   extra={"reference": cpp_reference, "readonly": readonly,
                                          "cpp_reference": cpp_reference})
                    if marker_reference:
                        pattern.extra["checked_marker_range_reference"] = True
            if pattern is None:
                reference = self.reference_pattern({":", ")"})
                if reference and declared_type:
                    raise KumaError("ref の範囲forでは要素型の注釈を省いてください", reference.token, code="KUMA_BORROW")
                pattern = reference or self.binding_pattern(allow_rest=True)
            self.soft_newlines()
            if self.accept(":"):
                self.newlines()
                iterable = self.expression()
                self.soft_newlines()
                self.expect(")")
                self.group_depth -= 1
            else:
                if declared_type or readonly or cpp_reference:
                    raise KumaError("型付き範囲forは for (型 x : iterable) と書いてください", self.current)
                self.expect(")", "C形式のforは未対応です。範囲forまたはrepを使ってください")
                self.group_depth -= 1
                self.expect("in")
                iterable = self.for_iterable()
        else:
            pattern = self.reference_pattern({"in"}) or self.binding_pattern(allow_rest=True)
            self.expect("in", "範囲forは for x in iterable と書いてください")
            iterable = self.for_iterable()
        return Node("for", start, pattern.value, [iterable],
                    {"body": self.block(start), "type": declared_type, "pattern": pattern})

    def counted_for_statement(self, start: Token) -> Node:
        self.expect("(")
        self.group_depth += 1
        try:
            self.soft_newlines()
            initializers = self.pure_control_initializers("for")
            self.soft_newlines()
            self.expect(";")
            self.soft_newlines()
            declared = None if self.current.text == ";" else self.condition_declaration(allow_short=True)
            if declared is not None:
                declaration, value = declared
                condition = [value]
            else:
                declaration = None
                condition = [] if self.current.text == ";" else [self.control_condition()]
            self.soft_newlines()
            self.expect(";")
            self.soft_newlines()
            updates = [] if self.current.text == ")" else self.control_operations(")")
            self.soft_newlines()
            self.expect(")")
        finally:
            self.group_depth -= 1
        return Node("counted_for", start, children=condition,
                    extra={"initializers": initializers, "condition_declaration": declaration,
                           "updates": updates, "body": self.block(start)})

    @staticmethod
    def mark_checked_counted_iterator(loop: Node) -> None:
        def operand(method, name):
            if (method.kind == "method" and method.value == name and len(method.children) == 1
                    and not any(method.extra.get(key) for key in ("pointer", "kwargs", "types"))
                    and method.children[0].kind == "name"):
                return method.children[0].value
            return None

        initial, updates = loop.extra["initializers"], loop.extra["updates"]
        if (len(initial) == 1 and initial[0].kind == "declare" and len(initial[0].value) == 1
                and not initial[0].extra.get("type") and len(loop.children) == 1
                and loop.extra["condition_declaration"] is None and len(updates) == 2
                and all(step.kind == "exprstmt" and step.children[0].kind == "scalar_update"
                        and step.children[0].value == step.children[0].token.text == "++"
                        and step.children[0].children[0].kind == "name" for step in updates)):
            it = initial[0].value[0]
            condition = loop.children[0]
            owner = operand(initial[0].children[0], "begin")
            first, counter = (step.children[0].children[0].value for step in updates)
            if (owner is not None and first == it and len({owner, it, counter}) == 3
                    and condition.kind == "binary" and condition.value == "!="
                    and condition.children[0].kind == "name" and condition.children[0].value == it
                    and operand(condition.children[1], "end") == owner):
                loop.extra["checked_marker_counted_iterator"] = owner, it, counter
                return
        raise KumaError("ヘッダなし混在のC形式forは it := a.begin(); it != a.end(); ++it, ++counter に限ります",
                        loop.token, code="KUMA_SYNTAX")

    def pure_control_initializers(self, keyword: str) -> list[Node]:
        if self.current.text == ";":
            return []
        initializer = self.statement(check_indent=False, end_at=(",",))
        if initializer.kind not in {
                "declare", "declare_group", "ref_declare", "structured_declare", "assign", "exprstmt"}:
            raise KumaError(f"{keyword} の初期化には宣言・代入・式を指定してください", initializer.token)
        self.soft_newlines()
        if initializer.kind in {"assign", "exprstmt"} and self.accept(","):
            self.soft_newlines()
            return [initializer, *self.control_operations(";")]
        return [initializer]

    def control_operations(self, end: str) -> list[Node]:
        operations = []
        while True:
            operations.append(self.assignment_or_expression(self.current, end_at=(",", end)))
            self.soft_newlines()
            if not self.accept(","):
                return operations
            self.soft_newlines()

    def for_iterable(self) -> Node:
        return self.expression()

    def restore_type_trial(self, position: int, depth: int, split_mark: int) -> None:
        self.position = position
        self.group_depth = depth
        for index, token in reversed(self.type_splits[split_mark:]):
            self.tokens[index] = token
        del self.type_splits[split_mark:]

    @staticmethod
    def joined(left: Token, right: Token) -> bool:
        return left.line == right.line and left.column + len(left.text) == right.column

    def queue_stack_type_head(self, name: Token, following: Token) -> bool:
        return (name.text in self.queue_stack_types and name.text not in self.user_types
                and following.text == "<" and self.joined(name, following))

    def adaptor_compressor(self, name: Token, argument: int) -> bool:
        return (self.pure_mode and name.text == "coordinate_compressor"
                and self.tokens[argument].text in QUEUE_STACK
                and self.queue_stack_type_head(self.tokens[argument], self.tokens[argument + 1]))

    def standard_type_head(self, offset=0) -> bool:
        at = self.position + offset
        return (self.pure_v2 and self.tokens[at].text == "std"
                and self.tokens[at + 1].text == "::"
                and self.tokens[at + 2].text in V2_STD_TYPES)

    def type_name(self) -> str:
        self.soft_newlines()
        if self.standard_type_head():
            self.position += 2
            require_std_header(self.current, V2_STD_TYPES[self.current.text], self.standard_headers)
        if self.accept("("):
            self.group_depth += 1
            self.soft_newlines()
            items = [self.type_name()]
            while self.accept(","):
                self.newlines()
                items.append(self.type_name())
            self.soft_newlines()
            self.expect(")", "タプル型を閉じる ) が必要です")
            self.group_depth -= 1
            if len(items) < 2:
                raise KumaError("括弧付きタプル型には2つ以上の型が必要です", self.current)
            return "tuple<" + ",".join(items) + ">"
        name = self.identifier()
        if name.text == "long":
            self.expect("long", "64bit 整数には long long または ll を使ってください")
            return "long long"
        if not self.cpp and name.text == "lazy_segment_tree" and self.accept("<"):
            self.newlines()
            parts = [self.type_name()]
            for index in range(6):
                self.newlines()
                self.expect(",", "lazy_segment_tree の型には S, F と5つの演算関数名が必要です")
                self.newlines()
                parts.append(self.type_name() if index == 0 else self.identifier().text)
            self.newlines()
            self.close_type_arguments()
            return name.text + "<" + ",".join(parts) + ">"
        if ((name.text in {"min_heap", "max_heap", "deque"} and name.text not in self.user_types
                and self.current.text == "<") or self.queue_stack_type_head(name, self.current)
                or (not self.cpp and name.text in {"range_min_static", "wavelet_matrix", "weighted_wavelet_matrix"})
                or (not self.cpp and name.text in {"coordinate_compressor", "fenwick", "range_fenwick", "imos", "imos2d", "optional", "setpq", "list", "matrix", "multiset", "multimap", "unordered_set", "unordered_multiset", "unordered_map", "unordered_multimap", "segment_tree", "disjoint_sparse_table",
                                                  "sliding_window_aggregation", "sparse_table", "subset_sum_counter", "comb",
                                                  "weighted_union_find", "interval_set", "k_smallest_sum", "rolling_hash", "max_flow", "min_cost_flow",
                                                  "range_add_range_sum", "range_add_range_min", "range_add_range_max",
                                                  "range_assign_range_min", "range_assign_range_sum",
                                                  "gauss_jordan_result", "shaped_gauss_jordan_result", "linear_system_result",
                                                  "minimum_spanning_forest", "shortest_path_result", "tree_diameter_result",
                                                  "lowest_common_ancestor", "bellman_ford_result", "floyd_warshall_result", "graph", "dp_options"}
                    and self.current.text == "<")):
            self.expect("<")
            arguments = self.type_arguments_after_open()
            if name.text == "interval_set":
                if len(arguments) not in (1, 2):
                    raise KumaError("interval_set の型引数は端点型と省略可能な件数型です", name)
            else:
                arity = 2 if name.text in ("multimap", "unordered_map", "unordered_multimap", "min_cost_flow") else 1
                if len(arguments) != arity:
                    raise KumaError(f"型引数は{arity}個にしてください", name)
            return name.text + "<" + ",".join(arguments) + ">"
        if name.text == "bitset" and name.text not in self.user_types and self.current.text == "<":
            self.expect("<")
            width = self.bitset_width_literal(name)
            return f"bitset<{width}>"
        if not self.cpp and name.text in {"Point", "Point2", "Point3"} and name.text not in self.user_types and self.accept("<"):
            parts = self.point_type_arguments(name.text)
            return name.text + "<" + ",".join(parts) + ">"
        if not self.cpp and name.text == "array" and self.accept("<"):
            element, length = self.array_type_arguments()
            return f"array<{element},{length}>"
        if not self.cpp and name.text == "modint" and self.accept("<"):
            return f"modint<{self.modulus_argument()}>"
        if not self.cpp and name.text == "dynamic_modint" and self.accept("<"):
            return f"dynamic_modint<{self.modint_id_argument()}>"
        if not self.cpp and name.text == "random_engine":
            return name.text
        if name.text in _SCALARS | {"auto", "max_heap", "min_heap", "coordinate_compressor", "range_fenwick", "fenwick", "union_find", "dfs_result"} | self.user_types:
            return name.text
        if self.pure_v2 and name.text == "vec":
            self.expect("<")
            return "vec<" + ",".join(self.vec_type_arguments()) + ">"
        if name.text in {"vec", "vector", "tuple", "prefix2d", *_CONSTRUCTORS}:
            self.expect("<")
            arguments = self.type_arguments_after_open()
            arity = 2 if name.text in {"dict", "map", "pair"} else 1
            if name.text != "tuple" and len(arguments) != arity:
                raise KumaError(f"{name.text} の型引数は {arity} 個です", name)
            return name.text + "<" + ",".join(arguments) + ">"
        raise KumaError(f"現時点では未対応の型です: {name.text}", name)

    def bitset_width_literal(self, token: Token) -> str:
        if self.current.kind != "NUMBER" or "." in self.current.text:
            raise KumaError("bitset の幅は 0 以上の10進整数リテラルにしてください", self.current)
        width = self.take().text
        if not re.fullmatch(r"[0-9]+", width):
            raise KumaError("bitset の幅は 0 以上の10進整数リテラルにしてください", token)
        self.soft_newlines()
        if self.current.text == ">>":
            marker = self.current
            self.type_splits.append((self.position, marker))
            self.tokens[self.position] = Token(">", ">", marker.line, marker.column + 1, marker.indent)
        else:
            self.expect(">", "bitset の型引数を閉じる > が必要です")
        return width

    def modint_id_argument(self) -> str:
        self.newlines()
        negative = self.accept("-")
        identifier = self.take()
        if identifier.kind != "NUMBER" or not re.fullmatch(r"[0-9]+", identifier.text):
            raise KumaError("dynamic_modint のIDには10進整数リテラルを使ってください", identifier)
        self.newlines()
        self.close_type_arguments()
        return ("-" if negative else "") + identifier.text

    def modulus_argument(self, name: str = "modint") -> str:
        self.newlines()
        modulus = self.take()
        if modulus.kind != "NUMBER" or not re.fullmatch(r"[0-9]+", modulus.text):
            raise KumaError(f"{name} の法には正の10進整数リテラルを使ってください", modulus)
        self.newlines()
        self.close_type_arguments()
        return modulus.text

    def point_type_head(self) -> bool:
        return (not self.cpp and self.current.text in {"Point", "Point2", "Point3"}
                and self.current.text not in self.user_types
                and self.tokens[self.position + 1].text == "<"
                and self.tokens[self.position + 2].text in _SCALARS)

    def point_type_arguments(self, name: str) -> list[str]:
        if name == "Point":
            return list(self.array_type_arguments("Point の次元"))
        return self.type_arguments_after_open()

    def vec_type_arguments(self) -> list[str]:
        """Keep the rank for construction, but use the existing pair element type."""
        self.newlines()
        element = self.type_name()
        self.newlines()
        parts = [element]
        if self.accept(","):
            self.newlines()
            marker = self.current
            if marker.kind == "NUMBER" or marker.text in ("-", "+"):
                parts.append(str(vec_dimension(self.take().text, marker)))
            else:
                other = self.type_name()
                parts = [f"pair<{element},{other}>"]
            self.newlines()
            if self.current.text == ",":
                raise KumaError("vec の型引数は vec<T>、vec<T, 次元数>、vec<T, U> のいずれかです", self.current)
        self.close_type_arguments()
        return parts

    def array_type_arguments(self, size_label: str = "array の長さ") -> tuple[str, str]:
        self.newlines()
        element = self.type_name()
        self.newlines()
        self.expect(",")
        self.newlines()
        length = self.take()
        if length.kind != "NUMBER" or not re.fullmatch(r"[0-9]+", length.text):
            raise KumaError(f"{size_label}には0以上の10進整数リテラルを使ってください", length)
        self.newlines()
        self.close_type_arguments()
        return element, length.text

    def close_type_arguments(self) -> None:
        if self.current.text == ">>":
            token = self.current
            self.type_splits.append((self.position, token))
            self.tokens[self.position] = Token(">", ">", token.line, token.column + 1, token.indent)
        else:
            self.expect(">", "型引数を閉じる > が必要です")

    def type_arguments_after_open(self) -> list[str]:
        self.newlines()
        arguments = [self.type_name()]
        self.newlines()
        while self.accept(","):
            self.newlines()
            arguments.append(self.type_name())
            self.newlines()
        self.close_type_arguments()
        return arguments

    def _grouped_print_argument(self, start: Token) -> bool:
        # A spaced group with a postfix is an argument, not the call to print.
        opening = self.current
        if (self.cpp or start.text != "print" or opening.line != start.line
                or opening.column <= start.column + len(start.text)):
            return False
        closers = {"(": ")", "[": "]", "{": "}"}
        stack = []
        for index in range(self.position, len(self.tokens)):
            token = self.tokens[index]
            if token.kind in closers:
                stack.append(closers[token.kind])
            elif token.kind in closers.values():
                if token.kind != stack.pop():
                    return False
                if not stack:
                    following = self.tokens[index + 1]
                    if following.kind == "[" or following.text in {"++", "--"}:
                        return True
                    # expression_tail also allows a leading dot on a later line.
                    while following.kind == "NEWLINE":
                        index += 1
                        following = self.tokens[index + 1]
                    return following.kind == "." and self.tokens[index + 2].kind == "IDENT"
        return False

    def rhs(self, *, declarator=False) -> Node:
        """Bare calls are allowed only for an entire RHS or statement."""
        start = self.current
        if start.kind == "IDENT" and self.tokens[self.position + 1].text == "=>":
            return self.expression()
        if start.kind != "IDENT" or start.text not in _BARE_CALLS | self.bare_functions:
            return self.expression()
        following = self.tokens[self.position + 1]
        # Explicit debug:: helper calls belong to the C++ namespace, not the Kuma builtin.
        if (self.cpp and start.text == "debug" and following.text == "::" and following.line == start.line
                and following.column == start.column + len(start.text)):
            return self.expression()
        # A bare-call name can also begin an assignment or comparison.
        if (following.text in _ASSIGNMENTS
                or (start.text != "input" and following.text in {"==", "!=", "<", ">", "<=", ">="})):
            return self.expression()
        if start.text in self.bare_functions and (following.kind in {"NEWLINE", "EOF"} or following.text in {";", "}"}):
            return self.expression()  # Preserve function values; zero-argument calls use ().
        self.take()
        types = []
        if start.text == "input" and self.accept("<"):
            types = self.type_arguments_after_open()
        if self.current.text == "(" and not self._grouped_print_argument(start):
            spread = self.named_call_spread(start) if not types else None
            if spread is not None:
                return self.expression_tail(spread, 0)
            arguments, keywords = self.arguments()
            node = Node("call", start, start.text, arguments, {"types": types, "kwargs": keywords})
            return self.expression_tail(node, 0)
        if start.text == "input" and self.current.text in _BINDING_POWER:
            raise KumaError("input を計算に使う場合は input()、個数を指定する場合は input(...) と書いてください", self.current)
        def next_initializer():
            if not declarator or self.current.text != ",":
                return False
            position = self.position + 1
            while self.tokens[position].kind == "NEWLINE":
                position += 1
            return (self.tokens[position].kind == "IDENT"
                    and self.tokens[position + 1].text in ("=", "{"))

        arguments = []
        if not self.at_end() and not next_initializer():
            if self.current.kind == "IDENT" and self.tokens[self.position + 1].text == "=":
                raise KumaError("オプション付きの呼び出しには () が必要です", self.current)
            arguments.append(self.expression())
            while not next_initializer() and self.accept(","):
                self.newlines()
                if self.current.kind == "IDENT" and self.tokens[self.position + 1].text == "=":
                    raise KumaError("オプション付きの呼び出しには () が必要です", self.current)
                arguments.append(self.expression())
        return Node("call", start, start.text, arguments, {"types": types, "kwargs": {}})

    def at_end(self) -> bool:
        return self.current.kind in {"NEWLINE", "EOF"} or self.current.text in {";", "}"}

    def expression(self, minimum: int = 0) -> Node:
        self.soft_newlines()
        start = self.current
        if start.text in {"++", "--"}:
            self.take()
            self.newlines()
            kind = "unary" if self.cpp else "scalar_update"
            left = Node(kind, start, start.text, [self.expression(15)])
        elif start.text in {"+", "-", "!", "~"}:
            self.take()
            self.newlines()
            left = Node("unary", start, start.text, [self.expression(13)])
        elif self.pure_mode and start.text == "*":
            self.take()
            self.newlines()
            left = Node("unary", start, start.text, [self.expression(15)])
        else:
            left = self.primary()
        return self.expression_tail(left, minimum)

    def expression_tail(self, left: Node, minimum: int) -> Node:
        while True:
            self.soft_newlines()
            if self.current.kind == "NEWLINE":
                lookahead = self.position
                while self.tokens[lookahead].kind == "NEWLINE":
                    lookahead += 1
                if self.tokens[lookahead].text == ".":
                    self.position = lookahead
            token = self.current
            if token.text in {"++", "--"}:
                self.take()
                kind = "postfix" if self.cpp else "scalar_update"
                left = Node(kind, token, token.text, [left], {"postfix": True})
                continue
            if token.text in {"(", "["}:
                # An opening delimiter on a later line is not an implicit call.
                previous = self.tokens[self.position - 1]
                if previous.kind == "NEWLINE":
                    break
                if token.text == "(":
                    if left.kind == "name" and left.value in _LATER_CALLS:
                        raise KumaError(f"{left.value} は現時点では未対応です", left.token)
                    spread = self.named_call_spread(left.token) if left.kind == "name" and left.value == left.token.text else None
                    if spread is not None:
                        left = spread
                        continue
                    if not self.cpp and left.kind == "name" and left.value == "trace":
                        arguments, keywords = self.arguments(trace_names=True)
                    else:
                        arguments, keywords = self.arguments()
                    if left.kind == "name":
                        left = Node("call", left.token, left.value, arguments, {"types": [], "kwargs": keywords})
                    else:
                        left = Node("invoke", token, children=[left, *arguments], extra={"kwargs": keywords})
                else:
                    self.take()
                    self.group_depth += 1
                    self.soft_newlines()
                    first = None if self.current.text in {":", "::"} else self.expression()
                    self.soft_newlines()
                    if self.slice_colon():
                        self.soft_newlines()
                        stop = None if self.current.text in {":", "::", "]"} else self.expression()
                        self.soft_newlines()
                        step = None
                        if self.slice_colon():
                            self.soft_newlines()
                            step = None if self.current.text == "]" else self.expression()
                        parts = [first, stop, step]
                        left = Node("slice", token, children=[left, *[p for p in parts if p is not None]],
                                    extra={"present": [p is not None for p in parts]})
                    else:
                        left = Node("index", token, children=[left, first])
                    self.soft_newlines()
                    self.expect("]")
                    self.group_depth -= 1
                continue
            if token.text == "." or (self.cpp and token.text == "->"):
                self.take()
                method = self.identifier()
                if method.text in _LATER_CALLS:
                    raise KumaError(f"{method.text} は現時点では未対応です", method)
                if (not self.cpp and method.text in ("to_edge_list", "write_graph")
                        and self.current.text == "<" and self.tokens[self.position + 1].text in _TYPE_NAMES):
                    self.take()
                    types = self.type_arguments_after_open()
                    arguments, keywords = self.arguments()
                    left = Node("method", method, method.text, [left, *arguments], {"types": types, "kwargs": keywords})
                    continue
                if self.current.text != "(":
                    left = Node("member", method, method.text, [left], {"pointer": token.text == "->"})
                    continue
                if not self.cpp and method.text in ("push", "push_front", "push_back"):
                    arguments, keywords = self.arguments(adaptor_push=True)
                elif self.pure_mode and method.text in ("resize", "assign"):
                    arguments, keywords = self.arguments(fill_braces=True)
                else:
                    arguments, keywords = self.arguments()
                left = Node("method", method, method.text, [left, *arguments], {"kwargs": keywords, "pointer": token.text == "->"})
                continue
            if (not self.cpp and token.text == "<" and left.kind in ("name", "member")
                    and left.value == "range_sum"):
                start = self.position
                self.take()
                edges = []
                while self.current.text in ("true", "false"):
                    edges.append(self.take().text == "true")
                    if self.accept(","):
                        continue
                    if self.accept(">") and self.current.text == "(":
                        arguments, keywords = self.arguments()
                        kind = "call" if left.kind == "name" else "method"
                        left = Node(kind, left.token, left.value, [*left.children, *arguments],
                                    {"kwargs": keywords, "range_edges": edges})
                        break
                    self.position = start
                    break
                else:
                    self.position = start
                if self.position != start:
                    continue
            if token.text == "?" and minimum <= 1:
                self.take()
                self.newlines()
                yes = self.expression()
                self.expect(":")
                self.newlines()
                no = self.expression(1)
                left = Node("ternary", token, children=[left, yes, no])
                continue
            power = _BINDING_POWER.get(token.text)
            if power is None or power < minimum:
                break
            self.take()
            self.newlines()
            right = self.expression(power if token.text == "**" else power + 1)
            if self.chain_comparisons and token.text in RELATIONAL_OPERATORS:
                self.soft_newlines()
                if self.current.text in RELATIONAL_OPERATORS:
                    operands, operators = [left, right], [token]
                    while self.current.text in RELATIONAL_OPERATORS:
                        operators.append(self.take())
                        self.newlines()
                        operands.append(self.expression(power + 1))
                        self.soft_newlines()
                    left = Node("compare_chain", token, children=operands, extra={"operators": operators})
                    continue
            left = Node("binary", token, token.text, [left, right])
        return left

    def formatted_string(self) -> Node | None:
        prefix = self.current
        if prefix.text != "f":
            return None
        quoted = self.tokens[self.position + 1]
        if (quoted.kind not in {"STRING", "CHAR"} or quoted.line != prefix.line
                or quoted.column != prefix.column + len(prefix.text)):
            return None
        self.take()
        return parse_interpolation(self, self.take())

    def write_operand(self) -> Node:
        if self.current.kind != "STRING":
            return self.rhs()
        previous = getattr(self, "_write_literal", None)
        self._write_literal = self.current
        try:
            return self.rhs()
        finally:
            self._write_literal = previous

    def cpp_region(self, start: Token, *, expression: bool) -> Node:
        """Parse the Kuma-visible part, including ordinary typed reference nodes."""
        result = None
        if expression:
            self.expect('<')
            result = self.type_name()
            self.close_type_arguments()
        self.expect('{')
        refs = []
        self.newlines()
        while not self.accept('}'):
            name = self.identifier()
            refs.append(Node('name', name, name.text))
            self.newlines()
        return Node('cpp_expr' if expression else 'cpp_stmt', start, result, refs)

    def primary(self) -> Node:
        self.soft_newlines()
        if self.current is getattr(self, "_write_literal", None):
            return parse_interpolation(self, self.take())
        formatted = self.formatted_string()
        if formatted is not None:
            return formatted
        if self.current.text == "(" and self.parenthesized_lambda():
            return self.lambda_parameters()
        token = self.take()
        if token.kind in {"NUMBER", "STRING", "CHAR"}:
            if token.kind == "NUMBER":
                raw = token.text.lower()
                floating = not raw.startswith(("0x", "0b")) and ("." in raw or "e" in raw or raw.endswith("f"))
                kind = "f64" if floating else "i64"
            else:
                kind = "string" if token.kind == "STRING" else "char"
            return Node("literal", token, token.text, extra={"type": kind})
        if token.text in {"true", "false"}:
            return Node("literal", token, token.text, extra={"type": "bool"})
        if token.kind == "IDENT":
            if self.pure_v2 and token.text == "std" and self.accept("::"):
                name = self.identifier()
                if name.text not in V2_STD_CALLS:
                    raise KumaError("この標準関数は cpp の中で呼び出してください", name, code="KUMA_V2_CPP")
                require_std_header(name, V2_STD_CALLS[name.text], self.standard_headers)
                arguments, keywords = self.arguments()
                return Node("std_call", name, name.text, arguments, {"kwargs": keywords})
            if (self.pure_mode and token.text == "cpp" and self.current.text == "<"
                    and self.current.column == token.column + 3
                    and re.match(CPP_VALUE_PREFIX, self.lines[token.line - 1][token.column - 1:])):
                return self.cpp_region(token, expression=True)
            if self.accept("=>"):
                return self.lambda_body(token, [(token.text, None)])
            if (not self.cpp and token.text in {"scan", "in", "in_tuple", "in_rows"}
                    and [t.text for t in self.tokens[self.position:self.position + 3]] == ["<", ">", "("]):
                self.position += 2
                arguments, keywords = self.arguments()
                return Node("call", token, token.text, arguments, {"kwargs": keywords})
            if not self.cpp and token.text == "between" and self.current.text == "<":
                tail = [t.text for t in self.tokens[self.position + 1:self.position + 6]]
                single = len(tail) >= 3 and tail[0] in ("true", "false") and tail[1:3] == [">", "("]
                double = (len(tail) == 5 and tail[0] in ("true", "false") and tail[1] == ","
                          and tail[2] in ("true", "false") and tail[3:] == [">", "("])
                if single or double:
                    self.position += 3 if single else 5
                    arguments, keywords = self.arguments()
                    endpoints = (tail[0], tail[2] if double else "true")
                    return Node("call", token, "between", arguments, {"kwargs": keywords, "interval_endpoints": endpoints})
            if (not self.cpp and token.text in {"all_adjacent", "any_adjacent", "filter_adjacent"}
                    and self.current.text == "<" and self.tokens[self.position + 1].kind == "NUMBER"
                    and self.tokens[self.position + 2].text == ">" and self.tokens[self.position + 3].text == "("):
                self.take()
                width = self.take()
                self.expect(">")
                arguments, keywords = self.arguments()
                arguments.insert(1 if arguments else 0, Node("literal", width, width.text, extra={"type": "i64"}))
                return Node("call", token, token.text, arguments, {"kwargs": keywords})
            if self.queue_stack_type_head(token, self.current):
                mark, depth, split = self.position, self.group_depth, len(self.type_splits)
                self.take()
                try:
                    types = self.type_arguments_after_open()
                except KumaError:
                    self.restore_type_trial(mark, depth, split)
                else:
                    # A bare user type in queue<T>(x) may be a value in a chained comparison.
                    payload = types[0]
                    known_type = (payload in _SCALARS or payload in FIXED_MODULI
                                  or payload == "long long" or "<" in payload)
                    if self.current.text == "(" and (known_type or self.tokens[self.position + 1].text == ")"):
                        arguments, keywords = self.arguments()
                        return Node("call", token, token.text, arguments, {"types": types, "kwargs": keywords})
                    self.restore_type_trial(mark, depth, split)
            if (not self.cpp and token.text in {"Point", "Point2", "Point3"} and token.text not in self.user_types
                    and self.current.text == "<" and self.tokens[self.position + 1].text in _SCALARS):
                mark, depth, split = self.position, self.group_depth, len(self.type_splits)
                self.take()
                try:
                    types = self.point_type_arguments(token.text)
                except KumaError:
                    self.restore_type_trial(mark, depth, split)
                else:
                    if self.current.text == "(":
                        arguments, keywords = self.arguments()
                        return Node("call", token, token.text, arguments, {"types": types, "kwargs": keywords})
                    self.restore_type_trial(mark, depth, split)
            if not self.cpp and token.text in {"array", "in_array"} and self.accept("<"):
                element, length = self.array_type_arguments()
                arguments, keywords = self.arguments()
                return Node("call", token, token.text, arguments, {"types": [element, length], "kwargs": keywords})
            if not self.cpp and token.text == "modint" and self.accept("<"):
                modulus = self.modulus_argument()
                arguments, keywords = self.arguments()
                return Node("call", token, token.text, arguments, {"types": [modulus], "kwargs": keywords})
            if (not self.cpp and token.text == "convolution" and self.current.text == "<"
                    and self.tokens[self.position + 1].kind == "NUMBER"
                    and self.tokens[self.position + 2].text == ">"
                    and self.tokens[self.position + 3].text == "("):
                self.take()
                modulus = self.modulus_argument(token.text)
                arguments, keywords = self.arguments()
                return Node("call", token, token.text, arguments, {"modulus": modulus, "kwargs": keywords})
            if not self.cpp and token.text in {"dynamic_modint", "set_mod"} and self.accept("<"):
                identifier = self.modint_id_argument()
                arguments, keywords = self.arguments()
                return Node("call", token, token.text, arguments, {"types": [identifier], "kwargs": keywords})
            checked_typed = (not self.cpp and token.text in {
                "lazy_segment_tree", "divisors", "divisor_count", "divisor_sum", "euler_phi", "prime_factorize",
                "prime_factorize_with_sieve", "primes_in_range",
                "primitive_root_prime", "multiplicative_order_prime",
                "gcd_range", "crt",
                "rolling_hash",
                "arith_sum", "geom_sum", "sum_sq", "sum_cu", "nCr", "nPr", "nHr", "comb",
                "weighted_union_find", "interval_set", "k_smallest_sum", "max_flow", "min_cost_flow", "kruskal", "graph", "graph_from_edges", "to_graph",
                "read_weighted_graph", "read_weighted_tree", "to_edge_list", "write_graph", "dp_options",
                "make_segtree", "make_min_segtree", "make_max_segtree",
                "make_range_add_sum_segtree", "make_range_add_min_segtree", "make_range_add_max_segtree",
                "make_sum_segtree", "make_gcd_segtree", "make_and_segtree", "make_or_segtree", "make_xor_segtree",
                "inclusion_exclusion_sum",
                "sum_as",
                "mint_cast", "mint_raw", "mint_mod",
                "scan", "in", "rd", "in_tuple", "in_vector", "in_rows", "in_mat", "in_mat3",
                "in_deque", "in_queue", "in_stack", "in_pq", "in_maxpq", "in_minpq", "in_set", "in_map",
                "recur", "memoize", "optional", "setpq", "in_setpq", "min_heap", "max_heap", "vec", "deque", "list", "in_list_seq", "matrix", "matrix_identity", "multiset", "multimap", "unordered_set", "unordered_multiset", "unordered_map", "unordered_multimap", "in_mset", "in_mmap", "in_uset", "in_umset", "in_umap", "in_ummap", "split", "split_into", "getline_vec", "getline_into", "coordinate_compressor", "imos", "imos2d",
            }
                             and self.current.text == "<"
                             and (self.tokens[self.position + 1].text in _TYPE_NAMES | self.user_types | {"(", "Point", "Point2", "Point3"}
                                  or self.standard_type_head(1)
                                  or self.adaptor_compressor(token, self.position + 1)
                                  or token.text in {"split_into", "getline_into"}
                                  and self.tokens[self.position + 1].text in QUEUE_STACK | {"deque", "min_heap", "max_heap"}))
            if ((checked_typed or token.text in _CONSTRUCTORS or (not self.cpp and token.text in
                    {"range_min_static", "wavelet_matrix", "weighted_wavelet_matrix", "fenwick", "range_fenwick", "segment_tree",
                     "range_add_range_sum", "range_add_range_min", "range_add_range_max",
                     "range_assign_range_min", "range_assign_range_sum",
                     "disjoint_sparse_table", "sliding_window_aggregation", "sparse_table", "subset_sum_counter"}))
                    and self.accept("<")):
                vec = self.pure_v2 and token.text == "vec"
                types = self.vec_type_arguments() if vec else self.type_arguments_after_open()
                spread = self.named_call_spread(token) if checked_typed and self.current.text == "(" else None
                if spread is not None:
                    spread.extra["types"] = types
                    return spread
                arguments, keywords = self.arguments(fill_braces=self.pure_mode and token.text in _COUNTED_SEQUENCES,
                                                      fill_index=int(types[1]) if vec and len(types) == 2 else 1)
                return Node("call", token, token.text, arguments, {"types": types, "kwargs": keywords})
            if token.text == "bitset" and self.accept("<"):
                width = self.bitset_width_literal(token)
                arguments, keywords = self.arguments()
                if not self.pure_mode and (arguments or keywords):
                    raise KumaError("bitset<N>() と書いてください", token)
                return Node("call", token, "bitset", arguments, {"types": [width], "kwargs": keywords})
            if token.text == "input":
                types = self.type_arguments_after_open() if self.accept("<") else []
                if self.current.text == "(":
                    arguments, keywords = self.arguments()
                else:
                    arguments, keywords = [], {}
                return Node("call", token, "input", arguments, {"types": types, "kwargs": keywords})
            return Node("name", token, token.text)
        if token.text == "(":
            self.group_depth += 1
            self.soft_newlines()
            if self.accept(")"):
                self.group_depth -= 1
                return Node("tuple", token)
            first = self.expression()
            self.soft_newlines()
            if self.accept(","):
                elements = [first]
                self.newlines()
                while self.current.text != ")":
                    elements.append(self.expression())
                    self.soft_newlines()
                    if not self.accept(","):
                        break
                    self.newlines()
                self.expect(")")
                self.group_depth -= 1
                return Node("tuple", token, children=elements)
            self.expect(")")
            self.group_depth -= 1
            return first
        if token.text == "{" and not self.cpp:
            return self.dict_spread_literal(token)
        if token.text == "[":
            self.group_depth += 1
            self.soft_newlines()
            elements = []
            while self.current.text != "]":
                spread = self.accept("...")
                if spread:
                    if not self.allow_array_spread:
                        raise KumaError("配列リテラルの ... は純Kumaで使ってください", spread,
                                        code="KUMA_ARRAY_SPREAD")
                    self.soft_newlines()
                    if self.current.kind == "EOF" or self.current.text in ("]", ",", "for"):
                        raise KumaError("... の後に展開する配列を書いてください", spread,
                                        code="KUMA_ARRAY_SPREAD")
                    elements.append(Node("spread_element", spread, children=[self.expression()]))
                else:
                    elements.append(self.expression())
                self.soft_newlines()
                if self.current.text == "for":
                    if any(element.kind == "spread_element" for element in elements):
                        raise KumaError("内包表記の結果には ... を使えません", self.current,
                                        code="KUMA_ARRAY_SPREAD")
                    if len(elements) != 1:
                        raise KumaError("内包表記の結果は1つの式です。組を作る場合は (a, b) と書いてください", self.current)
                    clauses = self.comprehension_clauses()
                    self.expect("]")
                    self.group_depth -= 1
                    return Node("comprehension", token, children=elements, extra={"clauses": clauses})
                if not self.accept(","):
                    break
                self.newlines()
            self.expect("]")
            self.group_depth -= 1
            kind = "array_spread" if any(element.kind == "spread_element" for element in elements) else "array"
            return Node(kind, token, children=elements)
        if token.text == "...":
            raise KumaError("... は配列リテラルの要素として使ってください", token,
                            code="KUMA_ARRAY_SPREAD")
        raise KumaError("式が必要です", token)

    def dict_spread_literal(self, opening: Token) -> Node:
        """Parse dictionary spread or a set/dictionary comprehension."""
        self.group_depth += 1
        try:
            self.soft_newlines()
            parts = []
            has_spread = False
            while self.current.text != "}":
                spread = self.accept("...")
                if spread:
                    if not self.allow_dict_spread:
                        raise KumaError("辞書リテラルの ... は純Kumaで使ってください", spread,
                                        code="KUMA_DICT_SPREAD")
                    self.soft_newlines()
                    if self.current.kind == "EOF" or self.current.text in ("}", ","):
                        raise KumaError("... の後に展開する辞書を書いてください", spread,
                                        code="KUMA_DICT_SPREAD")
                    parts.append(Node("spread_element", spread, children=[self.expression()]))
                    has_spread = True
                else:
                    key = self.expression()
                    self.soft_newlines()
                    colon = self.accept(":")
                    value = self.expression() if colon else None
                    self.soft_newlines()
                    if self.current.text == "for":
                        if self.cpp or parts or not self.allow_dict_spread:
                            raise KumaError("波括弧の内包表記は純Kumaで使い、for の前に式を1つ指定してください", self.current)
                        clauses = self.comprehension_clauses()
                        self.expect("}")
                        kind = "dict_comprehension" if colon else "set_comprehension"
                        fields = [key, value] if colon else [key]
                        return Node(kind, opening, children=fields, extra={"clauses": clauses})
                    if not colon:
                        raise KumaError("辞書の要素は key: value と書いてください", self.current)
                    parts.append(Node("dict_spread_entry", key.token, children=[key, value]))
                self.soft_newlines()
                if not self.accept(","):
                    break
                self.newlines()
            self.expect("}")
            if not has_spread:
                raise KumaError("辞書の波括弧リテラルには ... で展開する辞書が必要です", opening,
                                code="KUMA_DICT_SPREAD", hint="個別の要素から作るなら dict([(key, value)]) を使います。")
            return Node("dict_spread", opening, children=parts)
        finally:
            self.group_depth -= 1

    def parenthesized_lambda(self) -> bool:
        """Recognize a parameter header without changing parser/type state."""
        depth = 0
        for position in range(self.position, len(self.tokens)):
            token = self.tokens[position]
            if token.text == "(":
                depth += 1
            elif token.text == ")":
                depth -= 1
                if depth == 0:
                    return self.tokens[position + 1].text == "=>"
            elif token.kind == "EOF":
                break
        return False

    def parameters(self, *, typed: bool, patterns=None) -> list[tuple[str, str | None]]:
        self.expect("(")
        self.group_depth += 1
        self.soft_newlines()
        parameters = []
        while self.current.text != ")":
            pattern = self.arrow_binding_parameter() if patterns is not None else None
            if pattern is not None:
                patterns[len(parameters)] = pattern
                parameters.append(("", None))
            else:
                annotation = None
                const = bool(self.accept("const"))
                if (self.current.text in _TYPE_NAMES | self.user_types | {"deque", "bitset", "max_heap", "min_heap", "coordinate_compressor", "range_fenwick", "fenwick", "union_find", "dfs_result"}
                        or self.standard_type_head() or self.point_type_head()
                        or (not self.cpp and self.current.text == "random_engine")
                        or (not self.cpp and self.current.text in {"segment_tree", "disjoint_sparse_table", "sliding_window_aggregation",
                                                                  "sparse_table", "subset_sum_counter", "lazy_segment_tree"}
                            and self.tokens[self.position + 1].text == "<")
                        or self.current.text == "("
                        or (self.current.text in self.queue_stack_types
                            and self.queue_stack_type_head(self.current, self.tokens[self.position + 1]))):
                    annotation = self.type_name()
                    if annotation == "auto":
                        annotation = None
                    self.soft_newlines()
                    reference = bool(self.accept("&"))
                    if (reference or const) and annotation is None:
                        raise KumaError("参照引数には型を明示してください", self.current)
                    if const and not reference:
                        raise KumaError("const 引数は const T& と書いてください", self.current)
                    if reference:
                        annotation = ("const " if const else "") + annotation + "&"
                elif typed or const:
                    raise KumaError("通常関数の引数には型が必要です", self.current)
                name = self.identifier()
                if typed and annotation is None:
                    raise KumaError("通常関数の引数型は省略できません", name)
                parameters.append((name.text, annotation))
            self.soft_newlines()
            if not self.accept(","):
                break
            self.newlines()
        self.expect(")")
        self.group_depth -= 1
        return parameters

    def function_body(self, start: Token, name: Token, params, result: str | None) -> Node:
        if result == "auto":
            raise KumaError("通常関数の戻り値型は明示してください", name)
        self.bare_functions.add(name.text)
        self.lambda_depth += 1
        try:
            body = self.block(start)
        finally:
            self.lambda_depth -= 1
        return Node("function", name, name.text, extra={"params": params, "result": result, "body": body, "syntax": start.text})

    def arrow_binding_parameter(self) -> Node | None:
        """Distinguish a binding pattern from a tuple type followed by a name."""
        token = self.current
        if token.text == "ref" and self.tokens[self.position + 1].text == "(":
            if self.cpp:
                raise KumaError("混在モードのアロー分割引数に ref は使えません", token, code="KUMA_BORROW")
            self.take()
            pattern = self.arrow_binding_parameter()
            if pattern is None:
                raise KumaError("ref のアロー引数は ref (x, y) と書いてください", token, code="KUMA_BORROW")
            pattern.extra["reference"] = True
            return pattern
        if token.text == "[":
            raise KumaError("分割引数は ((f, s)) => ... と書いてください", token)
        if token.text != "(":
            return None
        depth = 0
        for i in range(self.position, len(self.tokens)):
            text = self.tokens[i].text
            if text == "(":
                depth += 1
            elif text == ")":
                depth -= 1
                if depth == 0:
                    after = i + 1
                    while self.tokens[after].kind == "NEWLINE":
                        after += 1
                    if self.tokens[after].text not in {")", ","}:
                        return None
                    break
        else:
            return None
        self.expect("(")
        self.group_depth += 1
        pattern = self.binding_pattern()
        self.expect(")")
        self.group_depth -= 1
        if pattern.kind != "bind_tuple":
            raise KumaError("分割引数は ((f, s)) のように名前を2つ以上並べてください", token)
        return pattern

    def lambda_parameters(self) -> Node:
        start = self.current
        patterns = {}
        parameters = self.parameters(typed=False, patterns=patterns)
        names = {name for name, _ in parameters if name}
        if patterns:
            def check_names(pattern):
                if pattern.kind == "bind_name":
                    if pattern.value in names:
                        raise KumaError("アロー関数の分割引数名が重複しています", pattern.token)
                    if pattern.value.startswith("kuma_gen_"):
                        raise KumaError("アロー関数の分割引数には内部名を使えません", pattern.token)
                    names.add(pattern.value)
                else:
                    for child in pattern.children:
                        check_names(child)
            for pattern in patterns.values():
                check_names(pattern)
        self.expect("=>")
        result = self.lambda_body(start, parameters)
        if patterns:
            pattern = patterns.get(0)
            if len(parameters) == 1 and pattern and all(child.kind == "bind_name" for child in pattern.children):
                result.extra["param_pattern"] = pattern
            else:
                result.extra["param_patterns"] = patterns
        return result

    def lambda_body(self, start: Token, parameters: list[tuple[str, str | None]]) -> Node:
        if self.current.text == "{" or self.current.kind == "NEWLINE":
            enclosing_depth = self.group_depth
            self.group_depth = 0
            self.lambda_depth += 1
            try:
                body = self.block(start)
            finally:
                self.group_depth = enclosing_depth
                self.lambda_depth -= 1
            return Node("lambda", start, extra={"params": parameters, "body": body})
        value = self.expression()
        return Node("lambda", start, children=[value], extra={"params": parameters, "expression": True})

    def comprehension_clauses(self) -> list[Node]:
        clauses = []
        while self.current.text in {"for", "if"}:
            token = self.take()
            self.soft_newlines()
            if token.text == "for":
                if reference := self.reference_pattern({"in"}):
                    raise KumaError("内包表記の分割束縛に ref は使えません", reference.token, code="KUMA_BORROW")
                pattern = self.binding_pattern(allow_rest=True)
                self.expect("in", "内包表記は for x in iterable と書いてください")
                iterable = self.expression()
                clauses.append(Node("comp_for", token, pattern.value, [iterable], {"pattern": pattern}))
            else:
                clauses.append(Node("comp_if", token, children=[self.expression()]))
            self.soft_newlines()
        return clauses

    def call_ellipsis(self, position: int) -> tuple[Token | None, int]:
        token = self.tokens[position]
        return (token, 1) if token.text == "..." else (None, 0)

    def named_call_spread(self, callee: Token) -> Node | None:
        """Recognize a prefix ellipsis at an argument boundary."""
        if not self.has_ellipsis:
            return None
        depth, boundary = 0, True
        for position in range(self.position + 1, len(self.tokens)):
            current = self.tokens[position]
            if current.kind == "EOF" or (depth == 0 and current.text in (")", ";", "}")):
                return None
            if current.kind == "NEWLINE":
                continue
            if depth == 0 and boundary and (token := self.call_ellipsis(position)[0]):
                break
            if current.text in ("(", "[", "{"):
                depth += 1
            elif current.text in (")", "]", "}"):
                depth -= 1
            boundary = depth == 0 and current.text == ","
        else:
            return None
        if not self.allow_call_spread:
            raise KumaError("関数の引数の ... は純Kumaまたは対応する標準混在Kumaで使ってください",
                            token, code="KUMA_CALL_SPREAD")
        self.take()
        self.group_depth += 1
        try:
            self.soft_newlines()
            parts = []
            keywords = {}
            while self.current.text != ")":
                spread, width = self.call_ellipsis(self.position)
                if self.current.kind == "IDENT" and self.tokens[self.position + 1].text == "=":
                    name = self.take()
                    if self.cpp or callee.text != "print":
                        raise KumaError("引数の展開とオプション引数は併用できません", name,
                                        code="KUMA_CALL_SPREAD")
                    self.take()
                    self.newlines()
                    if name.text in keywords:
                        raise KumaError(f"オプション {name.text} が重複しています", name)
                    keywords[name.text] = self.expression()
                elif keywords:
                    raise KumaError("位置引数はオプション引数より前に置いてください", self.current)
                elif spread:
                    self.position += width
                    self.soft_newlines()
                    if self.current.kind == "EOF" or self.current.text in (")", ","):
                        raise KumaError("... の後に展開元の式を書いてください", spread,
                                        code="KUMA_CALL_SPREAD")
                    parts.append(Node("spread_element", spread, children=[self.expression()]))
                else:
                    parts.append(self.expression())
                self.soft_newlines()
                if not self.accept(","):
                    break
                self.newlines()
            self.expect(")")
            return Node("call_spread", token, callee.text, parts, {"callee_token": callee, "kwargs": keywords})
        finally:
            self.group_depth -= 1

    def trace_argument_name(self, first: Token, after: Token) -> str:
        if first.line == after.line:
            return self.source_lines[first.line - 1][first.column - 1:after.column - 1].strip()
        lines = [self.source_lines[first.line - 1][first.column - 1:],
                 *self.source_lines[first.line:after.line - 1],
                 self.source_lines[after.line - 1][:after.column - 1]]
        return " ".join(line.strip() for line in lines if line.strip())

    def brace_initializer(self, kind: str) -> Node | None:
        """Try a positional brace initializer; leave dictionary syntax alone."""
        if self.current.text != "{":
            return None
        mark, depth, split = self.position, self.group_depth, len(self.type_splits)
        opening = self.take()
        self.group_depth += 1
        parts = []
        try:
            self.soft_newlines()
            while self.current.text != "}":
                nested = self.brace_initializer(kind) if kind == "direct_init" else None
                parts.append(nested if nested is not None else self.expression())
                self.soft_newlines()
                if not self.accept(","):
                    break
                self.newlines()
            self.expect("}")
        except KumaError:
            self.restore_type_trial(mark, depth, split)
            return None
        self.group_depth = depth
        return Node(kind, opening, "{" if kind == "direct_init" else None, parts)

    def arguments(self, *, trace_names=False, adaptor_push=False, fill_braces=False, fill_index=1, opening="(",
                  brace_elements: str | None = None) -> tuple[list[Node], dict[str, Node]]:
        closing = ")" if opening == "(" else "}"
        self.expect(opening)
        self.group_depth += 1
        arguments = []
        keywords = {}
        self.soft_newlines()
        while self.current.text != closing:
            if self.current.text == "...":
                raise KumaError("引数の展開は名前付き関数への呼び出しに限ります",
                                self.current, code="KUMA_CALL_SPREAD")
            if self.current.kind == "IDENT" and self.tokens[self.position + 1].text == "=":
                name = self.take()
                self.take()
                self.newlines()
                if name.text in keywords:
                    raise KumaError(f"オプション {name.text} が重複しています", name)
                keywords[name.text] = self.expression()
            else:
                if keywords:
                    raise KumaError("位置引数はオプション引数より前に置いてください", self.current)
                first = self.current
                kind = brace_elements or ("adaptor_init" if adaptor_push and not arguments else None)
                if fill_braces and len(arguments) == fill_index:
                    kind = "direct_init"
                argument = self.brace_initializer(kind) if kind else None
                if argument is None:
                    argument = self.expression()
                if trace_names:
                    argument.extra["trace_name"] = self.trace_argument_name(first, self.current)
                arguments.append(argument)
            self.soft_newlines()
            if not self.accept(","):
                break
            self.newlines()
        self.expect(closing)
        self.group_depth -= 1
        return arguments, keywords


def parse(source: str, *, mode: str = "auto", pure_v2=False, standard_headers=frozenset(),
          checked_marker_range_reference: bool = False,
          checked_marker_counted_iterator: bool = False, extra_types=()) -> list[Node]:
    """Parse the complete source or raise a location-bearing KumaError."""
    parser = Parser(source, mode=mode, pure_v2=pure_v2, standard_headers=standard_headers,
                    checked_marker_range_reference=checked_marker_range_reference,
                    checked_marker_counted_iterator=checked_marker_counted_iterator)
    parser.user_types.update(extra_types)
    return parser.program()

@dataclass
class _Segment:
    literal: str | None = None
    expr_source: str | None = None
    expr_offset: int = 0


def _decode_literal_piece(raw: str, token: Token) -> str:
    try:
        value = ast.literal_eval(raw)
    except (SyntaxError, ValueError) as error:
        raise KumaError('文字列・文字リテラルのエスケープを確認してください', token) from error
    if not isinstance(value, str):
        raise KumaError('文字列リテラルが必要です', token)
    return value


def parse_interpolation(owner, token: Token) -> Node:
    """Split a quoted string into literal segments and embedded expressions."""
    raw = token.text
    if len(raw) < 2 or raw[0] not in ('"', "'") or raw[-1] != raw[0]:
        raise KumaError('文字列リテラルが必要です', token)
    delimiter = raw[0]
    segments: list[_Segment] = []
    literal_start = 1
    index = 1

    def flush_literal(end: int) -> None:
        if end <= literal_start:
            return
        piece = _decode_literal_piece(delimiter + raw[literal_start:end] + delimiter, token)
        if piece:
            if segments and segments[-1].literal is not None:
                segments[-1].literal += piece
            else:
                segments.append(_Segment(literal=piece))

    while index < len(raw) - 1:
        ch = raw[index]
        if ch == '\\':
            index += 2
            continue
        if ch == '{':
            if index + 1 < len(raw) - 1 and raw[index + 1] == '{':
                flush_literal(index)
                if segments and segments[-1].literal is not None:
                    segments[-1].literal += '{'
                else:
                    segments.append(_Segment(literal='{'))
                literal_start = index + 2
                index = literal_start
                continue
            flush_literal(index)
            close = index + 1
            depth = 0
            quoted = ''
            while close < len(raw) - 1:
                inner = raw[close]
                if inner == '\\':
                    close += 2
                    continue
                if quoted:
                    if inner == quoted:
                        quoted = ''
                    close += 1
                    continue
                if inner in ('"', "'") and not (inner == "'" and raw[close - 1].isalnum()
                                               and close + 1 < len(raw) and raw[close + 1].isalnum()):
                    quoted = inner
                    close += 1
                    continue
                if inner == '{':
                    depth += 1
                elif inner == '}':
                    if depth == 0:
                        break
                    depth -= 1
                close += 1
            else:
                raise KumaError('文字列内の { } が対応していません', token)
            substring = raw[index + 1:close]
            expr_source = substring.strip()
            if not expr_source:
                raise KumaError('文字列内の {} は式を指定してください', token)
            leading_spaces = len(substring) - len(substring.lstrip())
            segments.append(_Segment(expr_source=expr_source, expr_offset=index + 1 + leading_spaces))
            literal_start = close + 1
            index = literal_start
            continue
        if ch == '}':
            if index + 1 < len(raw) - 1 and raw[index + 1] == '}':
                flush_literal(index)
                if segments and segments[-1].literal is not None:
                    segments[-1].literal += '}'
                else:
                    segments.append(_Segment(literal='}'))
                literal_start = index + 2
                index = literal_start
                continue
            raise KumaError('文字列内の { } が対応していません', token)
        index += 1

    flush_literal(len(raw) - 1)

    texts: list[str] = []
    expressions: list[Node] = []
    specs: list[int | None] = []
    pending_text = ''
    for segment in segments:
        if segment.literal is not None:
            pending_text += segment.literal
        else:
            texts.append(pending_text)
            pending_text = ''
            try:
                sub = Parser(segment.expr_source or '', cpp=owner.cpp, pure_v2=owner.pure_v2,
                             standard_headers=owner.standard_headers)
                sub.allow_array_spread = owner.allow_array_spread
                sub.allow_dict_spread = owner.allow_dict_spread
                sub.allow_call_spread = owner.allow_call_spread
                sub.tokens = [Token(t.kind, t.text, token.line,
                                    token.column + segment.expr_offset + t.column - 1,
                                    token.indent) for t in sub.tokens]
                sub.user_types = owner.user_types
                sub.bare_functions = owner.bare_functions
                expr = sub.expression()
                spec = None
                if sub.current.text == ':':
                    suffix_offset = sub.current.column - token.column - segment.expr_offset + 1
                    suffix = (segment.expr_source or '')[suffix_offset:]
                    precision = re.fullmatch(r'\.([0-9]{1,2})f', suffix)
                    if precision is None:
                        raise KumaError('書式は現時点では .2f のような固定小数点のみ対応しています', token)
                    spec = int(precision.group(1))
                elif not sub.at_end():
                    raise KumaError('ここでは !r / !s / !a・デバッグ用の = は未対応です'
                                    if sub.current.text in {'!', '='} else '式の続きが解釈できません', token)
            except KumaError as error:
                if error.code in ('KUMA_ARRAY_SPREAD', 'KUMA_DICT_SPREAD', 'KUMA_CALL_SPREAD', 'KUMA_V2_CPP'):
                    raise
                raise KumaError('文字列内の式: ' + error.message, token,
                                hint='プレースホルダ内は単一のKuma式にしてください。') from error
            expressions.append(expr)
            specs.append(spec)
    texts.append(pending_text)

    return Node('interpolated', token, children=expressions, extra={'texts': texts, 'specs': specs})
