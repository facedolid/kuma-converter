"""Explicit C++ regions in a checked Kuma v2 program.

The Kuma parser sees the original type and each @binding at its original
location. Native text is opaque to Kuma's optimizer and to header selection.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
import re

from .cpp_bodies import NativeBodies
from .lexer import code_mask, cpp_include_operand, lex
from .model import KumaError, Token
from .native_cpp import source_mode
from .parser import CPP_VALUE_PREFIX, V2_STD_CALLS, require_std_header


_START = re.compile(
    r'(?m)^[ \t]*(?P<directive>#[^\r\n]*)'
    r'|^[ \t]*(?P<statement>cpp(?:[ \t]+(?P<global>global))?[ \t]*\{)'
    rf'|(?<![a-zA-Z_0-9.])(?P<value>{CPP_VALUE_PREFIX})'
)
_BINDING = re.compile(r'@([a-zA-Z_]\w*)?', re.ASCII)
_SLOT = re.compile('\x00([0-9]+)\x00')
_HEADER_PATH = re.compile(r'[a-zA-Z0-9_./+-]+')
_HEADER_EXTENSIONS = {'.h', '.hh', '.hpp', '.hxx'}
_HEADER_DIRECTIVE = re.compile(r'(?m)^[ \t]*#[^\n]*')
_MACRO = re.compile(r'[ \t]*#[ \t]*(?:define|undef)[ \t]+([A-Za-z_]\w*)\b', re.ASCII)
_HEADER_GUARD = re.compile(
    r'\A\s*#[ \t]*ifndef[ \t]+([A-Za-z_]\w*)[ \t]*\r?\n\s*#[ \t]*define[ \t]+\1'
    r'(?:[ \t]+1)?[ \t]*\r?\n(?P<body>.*?)^[ \t]*#[ \t]*endif\s*\Z', re.M | re.S | re.ASCII
)


_BUILD_FLAGS = {'LOCAL', 'NDEBUG'}
_BUILD_FLAG = '(?:' + '|'.join(sorted(_BUILD_FLAGS)) + ')'
_BUILD_IF = re.compile(
    rf'\s*#\s*(?:ifn?def\s+{_BUILD_FLAG}|if(?:\s+|\s*!\s*)defined\b\s*(?:\(\s*{_BUILD_FLAG}\s*\)|{_BUILD_FLAG}))\s*')


def _restore_kuma_macro(name):
    result = f'#undef {name}\n'
    if name in _BUILD_FLAGS:
        result += f'#ifdef kuma_gen_build_{name}\n#define {name} 1\n#endif\n'
    return result


def _native_directives(mask, start=0, end=None, token=None):
    """Keep build conditions in native slots. Never hoist an include out of a branch."""
    branches = []
    for directive in _HEADER_DIRECTIVE.finditer(mask, start, len(mask) if end is None else end):
        line = directive[0]
        if _BUILD_IF.fullmatch(line):
            branches.append(False)
        elif re.fullmatch(r'\s*#\s*else\s*', line) and branches and not branches[-1]:
            branches[-1] = True
        elif re.fullmatch(r'\s*#\s*endif\s*', line) and branches:
            branches.pop()
        elif branches and not _MACRO.match(line):
            raise KumaError('LOCAL・NDEBUG の分岐内に include や他の前処理指令は置けません',
                            token, code='KUMA_V2_CPP')
        else:
            yield directive
    if branches:
        raise KumaError('C++の同じ範囲内で LOCAL・NDEBUG の分岐を #endif で閉じてください',
                        token, code='KUMA_V2_CPP')


def _header_name(name):
    return _HEADER_PATH.fullmatch(name) and '..' not in name.split('/') and not name.startswith('/')


def _linked_path(directory, relative):
    return any((directory / part).is_symlink() for part in (*reversed(relative.parents), relative))


def local_header_names(directory, prefix, reserved):
    """List one directory on demand, under the same boundary as quoted includes."""
    base = prefix[:prefix.rfind('/') + 1]
    if not directory.is_absolute() or (base and not _header_name(base)) or base.startswith('atcoder/'):
        return []
    try:
        if _linked_path(directory, Path(base)):
            return []
        names = []
        for child in (directory / base).iterdir():
            name = base + child.name
            if (not name.startswith(prefix) or child.name.startswith('.') or not _header_name(name)
                    or name in reserved or child.is_symlink()):
                continue
            if child.is_dir():
                if name != 'atcoder':
                    names.append(name + '/')
            elif child.suffix in _HEADER_EXTENSIONS and child.is_file():
                names.append(name)
        return names
    except OSError:
        return []


@cache
def _provider_macros(data: bytes):
    return frozenset(re.findall(r'(?m)^[ \t]*#[ \t]*define[ \t]+([a-zA-Z_]\w*)', data.decode()))


def _global_functions(text):
    """Identify ordinary, unqualified free definitions, excluding members and namespaces."""
    try:
        tokens = lex(text, cpp=True)
    except KumaError:
        return set()
    bodies = NativeBodies(tokens)
    names = set()
    depth = conditional = 0
    for i, token in enumerate(tokens):
        if token.kind == 'CPP_DIRECTIVE':
            # A declaration inside a build condition might not exist. Never
            # inject an unconditional using-declaration for such a name.
            if _BUILD_IF.fullmatch(code_mask(token.text)):
                conditional += 1
            elif conditional and re.match(r'#\s*endif\b', token.text):
                conditional -= 1
        elif token.text == '{':
            depth += 1
        elif token.text == '}':
            depth -= 1
        elif not depth and token.text == 'using' and bodies.text(bodies.next(i)) == 'namespace':
            # Only a namespace imported at file scope affects later C++ regions.
            # Keep its full overload set instead of importing just ::name.
            return set()
        elif not depth and not conditional and i in bodies.functions:
            name = bodies.previous[i]
            if (name >= 0 and tokens[name].kind == 'IDENT'
                    and bodies.text(bodies.previous[name]) not in ('::', 'operator')):
                names.add(tokens[name].text)
    return names


@dataclass
class View:
    kuma: str
    directory: Path | None = None
    includes: list[tuple[str, Token]] = field(default_factory=list)
    globals: list[tuple[int, str]] = field(default_factory=list)
    regions: dict[tuple[int, int], tuple[str, list[tuple[int, int]]]] = field(default_factory=dict)
    spans: list[tuple[int, int]] = field(default_factory=list)
    fragments: list[str] = field(default_factory=list)
    bindings: list[tuple[int, int]] = field(default_factory=list)
    after_headers: str = ''
    using_functions: str = ''
    user_macros: set[str] = field(default_factory=set)
    scoped_macros: tuple[str, ...] = ()
    runtime_features: frozenset | None = None
    print_kinds: frozenset[str] = frozenset()
    stream_ops: set[str] = field(default_factory=set)
    rolling_windows: bool = False
    used_sequence_refinements: bool = False

    @property
    def standard_headers(self):
        return frozenset(name[1:-1] for name, _ in self.includes if name.startswith('<'))

    def preamble(self, headers, filename, acl):
        from .compiler import quote
        roots = set()
        lines = []
        once = set()
        local_bytes = 0

        def emit(literal, parent=Path(), stack=()):
            nonlocal local_bytes
            name = literal[1:-1]
            if not _header_name(name):
                raise KumaError(f'includeのファイル名を確認してください {name}', code='KUMA_V2_CPP')
            quoted = literal.startswith('"')
            relative = parent / name
            local = self.directory / relative if self.directory and quoted else None
            if local is not None and _linked_path(self.directory, relative):
                raise KumaError(f'リンク先のヘッダは展開できません {relative}', code='KUMA_V2_CPP')
            if name in headers or name.startswith('atcoder/'):
                if local is not None and local.exists():
                    raise KumaError(f'同名のヘッダがあります。固定版は <{name}> で指定してください',
                                    code='KUMA_V2_CPP')
                if name.startswith('atcoder/'):
                    if name.removeprefix('atcoder/') not in acl:
                        raise KumaError(f'固定版ACLにこのヘッダはありません {name}', code='KUMA_V2_CPP')
                    literal = f'<{name}>'
                elif name == 'kuma_v2_checked_runtime.hpp':
                    raise KumaError('Kumaの実行時ヘッダは自動で追加します', code='KUMA_V2_CPP')
                else:
                    roots.add(name)
                    literal = f'"{name}"'
            elif quoted:
                if not local or local.suffix not in _HEADER_EXTENSIONS or not local.is_file():
                    raise KumaError(f'手元のヘッダを確認してください {relative}', code='KUMA_V2_CPP')
                if relative in once:
                    return
                if relative in stack:
                    raise KumaError(f'ヘッダの循環参照です {relative}', code='KUMA_V2_CPP')
                local_bytes += local.stat().st_size
                if local_bytes >= 524288 or len(stack) >= 64:
                    raise KumaError(f'自作ヘッダのサイズか参照の深さが上限を超えました {relative}',
                                    code='KUMA_V2_CPP')
                body = local.read_bytes().decode('utf-8-sig')
                if '\0' in body or re.search(r'\\[ \t]*\r?\n', body):
                    raise KumaError(f'ヘッダにNUL文字や行の連結は使えません {relative}', code='KUMA_V2_CPP')
                mask = code_mask(body)
                offset, limit = 0, len(body)
                if (guard := _HEADER_GUARD.fullmatch(mask)) and guard[1] not in _BUILD_FLAGS:
                    # The included declarations and their dependencies must be
                    # active together. A different file using the same guard is
                    # ambiguous, so diagnose it before deduplicating dependencies.
                    once.add(relative)
                    offset, limit = guard.span('body')
                    lines.append(f'#ifdef {guard[1]}\n#error Conflicting include guard: {guard[1]}\n#endif\n')
                    lines.append(self.slot(body[:offset]) + '\n')
                for directive in _native_directives(mask, offset, limit):
                    if macro := _MACRO.match(directive[0]):
                        # Keep the directive at its own position in the native
                        # body. Includes still have to precede any definitions.
                        self.user_macros.add(macro[1])
                        continue
                    if mask[offset:directive.start()].strip():
                        raise KumaError(f'ヘッダの前処理指令は先頭にまとめてください {relative}', code='KUMA_V2_CPP')
                    if offset < directive.start():
                        lines.append(self.slot(body[offset:directive.start()]) + '\n')
                    original = body[directive.start():directive.end()]
                    if re.fullmatch(r'[ \t]*#[ \t]*pragma[ \t]+once\s*', directive[0]):
                        once.add(relative)
                    elif child := cpp_include_operand(original.strip()):
                        emit(child, relative.parent, (*stack, relative))
                    else:
                        raise KumaError(f'自作ヘッダでは二重読み込みの防止、先頭の #include、LOCAL・NDEBUG の分岐、1行の #define と #undef を使えます {relative}',
                                        code='KUMA_V2_CPP')
                    # Retain trailing attribution comments after each directive.
                    offset = directive.start() + len(code_mask(original, keep_literals=True).rstrip())
                number = body.count('\n', 0, offset) + 1
                lines.append(f'#line {number} {quote(str(relative))}\n{self.slot(body[offset:])}\n')
                return
            lines.append(f'#include {literal}\n')

        for literal, token in self.includes:
            try:
                emit(literal)
            except KumaError as error:
                error.token = token
                raise
            except (OSError, UnicodeError) as error:
                raise KumaError(f'ヘッダをUTF-8で読めません {literal}', token, code='KUMA_V2_CPP') from error
        for line, body in self.globals:
            lines.append(f'#line {line} {quote(filename)}\n{self.slot(body)}\n')
        if self.globals or local_bytes:
            lines.append('#line 1 "kuma-v2-generated.cpp"\n')
        names = self.user_macros.copy()
        if any(name.startswith('ac') for name in roots):
            # Native ac.hpp normally redirects print(...) to ::print(...).
            # Keep this behavior for the user's C++, but shield the checked
            # runtime and all generated calls to kuma_rt::print.
            native = [*self.fragments, *(body for body, _ in self.regions.values())]
            names.update(re.findall(r'\b(?:print|println)\b', code_mask('\n'.join(native))))
        self.scoped_macros = tuple(sorted(names))
        for name in self.scoped_macros:
            # A user #define or #undef changes only native build conditions.
            # Kuma trace and assertions still see the compiler's original flags.
            if name in _BUILD_FLAGS:
                lines.insert(0, f'#ifdef {name}\n#define kuma_gen_build_{name}\n#endif\n')
            lines.append(f'#pragma push_macro("{name}")\n' + _restore_kuma_macro(name))
        return ''.join(lines), roots

    def save_lookup(self, headers, acl, roots):
        """Capture the user's C++ lookup environment before the implicit runtime."""
        if not self.regions:
            return ''
        names = set()
        for body, _ in self.regions.values():
            names.update(re.findall(r'[a-zA-Z_]\w*', code_mask(body)))
        collisions = sorted({name for files in (headers, acl) for data in files.values()
                             for name in _provider_macros(data) if name in names and name not in self.scoped_macros})
        self.after_headers = ''.join(f'#pragma pop_macro("{name}")\n' for name in reversed(collisions))
        save = ''.join(f'#pragma push_macro("{name}")\n' for name in collisions)
        # ac.hpp implicitly imports std. Bind user functions before this can
        # add better overloads, leaving explicit imports and argument-dependent
        # lookup to C++. The fragments so far are headers and cpp global blocks.
        prefix = '\n'.join(self.fragments)
        if not any(name.startswith('ac') for name in roots):
            functions = sorted(names & _global_functions(prefix))
            if functions:
                using = ''.join(f'using ::{name};\n' for name in functions)
                save += self.slot('namespace kuma_gen_native_lookup {\n' + using + '}\n') + '\n'
                self.using_functions = ''.join(f'using kuma_gen_native_lookup::{name};\n' for name in functions)
        return save

    def scope(self, body):
        # Let local native declarations shadow the imported functions.
        if self.using_functions and _SLOT.search(body):
            return self.slot(self.using_functions) + '\n{\n' + body + '\n}'
        return body

    def lower(self, compiler, node):
        return lower(compiler, node, self)

    def slot(self, native: str) -> str:
        # Neither raw C++ nor string data may become a bundler directive.
        self.fragments.append(native)
        return f'\0{len(self.fragments) - 1}\0'

    def render(self, generated: str) -> str:
        return _SLOT.sub(lambda m: self.fragments[int(m[1])], generated)


def native_unit(source: str, filename: str) -> bool:
    """A C++ file or a native main owns the translation unit, never an include alone."""
    if Path(filename).suffix == '.cpp' or source_mode(source) == 'cpp':
        return True
    if 'main' not in source:
        return False
    masked = code_mask(source)
    return (not re.search(r'\bcpp(?:[ \t]+global|[ \t]*<[^;\n]+>)?[ \t]*\{|:=', masked)
            and bool(re.search(r'(?m)^[ \t]*(?:int|signed(?:\s+int)?|auto)\s+main\s*\([^;{}]*\)'
                               r'\s*(?:->\s*int\s*)?\{', masked)))


def boundary_error(source, error):
    """Explain the v2 boundary in terms of the source, without suggesting a file mode."""
    if error is None or error.code != 'KUMA_V2_PURE':
        return error
    from .cpp_interop import v2_standard_qualifier
    token = None
    tokens = lex(source, cpp=True)
    for index, candidate in enumerate(tokens):
        if (candidate.text in ('using', 'namespace', 'class', 'template', 'typedef', 'enum', 'concept',
                               'extern', 'union', '__LINE__')
                or candidate.text == '::' and not v2_standard_qualifier(tokens, index)
                or candidate.text == 'int' and tokens[index + 1].text == 'main'):
            token = candidate
            break
    if (token is not None and token.text == 'int'
            and [t.text for t in tokens[index + 1:index + 5]] == ['main', '(', ')', '{']
            and any(t.text == ':=' for t in tokens[index + 5:])):
        return KumaError('C++の宣言や式は範囲を明示してください', token, code='KUMA_V2_CPP',
                         hint='Kumaでは main を自動生成します。int main() { を main: に替え、対応する } を外して'
                              '中のKuma文を1段字下げしてください。C++の文は cpp { ... } に書きます。')
    return KumaError('C++の宣言や式は範囲を明示してください', token, code='KUMA_V2_CPP',
                     hint='型・関数は cpp global { ... }、文は cpp { ... }、式は cpp<T>{...} に書きます。'
                          'Kumaの実行文は行頭か main: の中に置けます。')


def project(source: str, *, editor=False, directory=None) -> View:
    """Keep line numbers and columns, including UTF-16 columns in the editor."""
    view = View(source, directory)
    old_marker = source_mode(source) == 'mixed'
    if not old_marker and '#' not in source and 'cpp' not in source:
        return view
    if '\0' in source:
        raise KumaError('ソースにNUL文字は使えません', code='KUMA_V2_CPP')
    masked = code_mask(source)
    starts = [0, *(m.end() for m in re.finditer(r'\r\n?|\n', source))]
    projected = list(source)
    cursor = 0
    preamble = True

    def blank(start, end):
        for i in range(start, end):
            if source[i] not in '\r\n':
                projected[i] = '  ' if editor and ord(source[i]) > 0xffff else ' '

    if old_marker:
        cursor = starts[1] if len(starts) > 1 else len(source)
        blank(0, cursor)
        view.spans.append((0, cursor))

    while match := _START.search(masked, cursor):
        start = match.start(match.lastgroup)
        line = bisect_right(starts, start)
        column = start - starts[line-1] + 1
        token = Token('CPP', 'cpp' if match['directive'] is None else '#', line, column)
        preamble = preamble and not masked[cursor:start].strip()
        if match['directive'] is not None:
            literal = cpp_include_operand(source[start:match.end()])
            if not literal or not preamble or view.globals:
                raise KumaError('先頭に #include <...> または #include "..." を書いてください',
                                token, code='KUMA_V2_CPP')
            view.includes.append((literal, token))
            blank(start, match.end())
            cursor = match.end()
            view.spans.append((start, cursor))
            continue

        begin = match.end()
        depth = 1
        end = begin
        while end < len(masked):
            if masked[end] == '{':
                depth += 1
            elif masked[end] == '}':
                depth -= 1
                if not depth:
                    break
            end += 1
        if depth:
            raise KumaError('C++の範囲を閉じる } が必要です', token, code='KUMA_V2_CPP')
        body, code = source[begin:end], masked[begin:end]
        if re.search(r'\\[ \t]*\r?\n', body):
            raise KumaError('C++の範囲内では行の連結は使えません', token, code='KUMA_V2_CPP')
        for directive in _native_directives(code, token=token):
            macro = _MACRO.match(directive[0])
            if not match['global'] or not macro:
                raise KumaError('includeは先頭に、1行の #define と #undef は cpp global に書き、条件分岐は LOCAL・NDEBUG に限ってください',
                                token, code='KUMA_V2_CPP')
            view.user_macros.add(macro[1])
        if match['global']:
            if not preamble or column != 1 or '@' in code:
                raise KumaError('cpp global はKumaの実行文より前に置き、Kumaの変数は引数で渡してください',
                                token, code='KUMA_V2_CPP')
            view.globals.append((line, body))
            blank(start, end + 1)
        else:
            preamble = False
            if match['value'] and not body.strip():
                raise KumaError('cpp<T> の中にC++の式を書いてください', token, code='KUMA_V2_CPP')
            blank(begin, end)
            refs = []
            for ref in _BINDING.finditer(code):
                a, b = ref.span()
                if editor:
                    view.bindings.append((begin + a + 1, begin + b))
                    if not ref[1]:
                        continue
                elif not ref[1]:
                    raise KumaError('@ の直後にKumaの変数名を書いてください', token, code='KUMA_V2_CPP')
                refs.append((a, b))
                projected[begin+a+1:begin+b] = ref[1]
            view.regions[line, column] = body, refs
        cursor = end + 1
        view.spans.append((start, cursor))
    view.kuma = ''.join(projected)
    return view


def transferable(t):
    """Only value types with a stable native representation may cross."""
    if t.modulus is not None or t.name in (
            'i32', 'i64', 'i128', 'u32', 'u64', 'u128', 'f64', 'ld', 'char', 'bool', 'string', 'bitset'):
        return True
    if t.name == 'array':
        return transferable(t.args[0])
    return t.name in ('vec', 'deque', 'list', 'pair', 'tuple', 'optional', 'set', 'multiset', 'dict',
                      'multimap', 'unordered_map', 'unordered_multimap', 'unordered_set',
                      'unordered_multiset') and all(map(transferable, t.args))


def callback_signature(compiler, function):
    """Only named Kuma functions have an independent, concrete C++ address."""
    from .compiler import VOID
    if not function or not function.code or not function.result:
        return None
    if function.result != VOID and not transferable(function.result):
        return None
    params = []
    for name, annotation in function.node.extra['params']:
        type_, _ = compiler.parameter(annotation, None, function.node)
        if not transferable(type_):
            return None
        params.append(f'{annotation} {name}')
    return '(' + ', '.join(params) + f') → {function.result}'


def standard_call(compiler, node, *, allow_iterator):
    """Use named Kuma storage for a checked, complete standard-library range."""
    from .compiler import (BOOL, CHAR, F64, I32, I64, INTEGER_TYPES, LD, VOID, RuntimeFeature,
                           explicit_iterator_type)
    name, args = node.value, node.children
    if node.kind == 'call':
        # Only the fallback after Kuma lookup needs a second header check.
        require_std_header(node.token, V2_STD_CALLS[name], compiler.standard_headers)
    arity = 3 if name in ('find', 'accumulate') else 2
    if len(args) != arity or node.extra.get('kwargs') or node.extra.get('types'):
        compiler.fail(f'std::{name} は位置引数を{arity}個取ります', node)
    if name in ('min', 'max'):
        a, b = (compiler.expr(arg) for arg in args)
        if a.type != b.type or a.type not in (*INTEGER_TYPES, F64, LD, CHAR, BOOL):
            compiler.fail(f'std::{name} は同じ型の数値、文字または bool を2個取ります', node)
        return compiler.ordered([a, b], a.type, lambda ns: f'::std::{name}({ns[0]}, {ns[1]})', snapshot=True)

    first, last = args[:2]
    for edge in (first, last):
        if (edge.kind != 'method' or len(edge.children) != 1 or edge.children[0].kind != 'name'
                or any(edge.extra.get(k) for k in ('types', 'kwargs', 'pointer'))):
            compiler.fail(f'std::{name} には a.begin(), a.end() の形で範囲を指定してください', edge)
    if (first.children[0].value != last.children[0].value or
            (first.value, last.value) not in (('begin', 'end'), ('cbegin', 'cend'))):
        compiler.fail('同じ列の begin() と end() を順に指定してください', last, code='KUMA_BORROW')
    owner = compiler.reference_source(first.children[0])
    compiler.reference_source(last.children[0])  # Record both references in the editor.
    if owner.type.name not in ('vec', 'array', 'string', 'deque'):
        compiler.fail(f'std::{name} には配列、固定長配列、文字列、deque を渡してください', first)
    readonly = owner.readonly or first.value == 'cbegin'
    if name in ('sort', 'stable_sort', 'reverse', 'next_permutation', 'prev_permutation'):
        if first.value == 'cbegin':
            compiler.fail('変更する列には begin() と end() を使ってください', first, code='KUMA_BORROW')
        compiler.writable(owner, node)
    element = compiler.loop_element(owner.type, first)
    values = [owner]
    result = VOID if name in ('sort', 'stable_sort', 'reverse') else BOOL
    if name in ('find', 'accumulate'):
        with compiler.protect(owner.origins):
            arg = compiler.expr(args[2])
        values.append(arg)
        if name == 'accumulate':
            if not (arg.type == element and element in (*INTEGER_TYPES, F64, LD)
                    or element == I32 and arg.type == I64):
                compiler.fail('std::accumulate は数値列と同じ型の初期値を使ってください', args[2])
            result = arg.type
        else:
            if not allow_iterator:
                compiler.fail('std::find の結果は変数への束縛・比較・逆参照に使ってください',
                              node, code='KUMA_BORROW')
            # std::find compares the key directly. Keep a Kuma i64 literal intact
            # when searching an int vector, including keys outside int's range.
            compatible = arg.type == element or {arg.type, element} == {I32, I64}
            if not compatible or not compiler.ordered_owned_type_supported(element):
                compiler.fail('std::find は同じ型の値、または i32 と i64 の間で比較できます', args[2])
            compiler.runtime_features.update({RuntimeFeature.ITERATOR_FROM_INDEX, RuntimeFeature.STOCK_VECTOR_INDEX})
            result = explicit_iterator_type(owner.type, readonly)
    elif name != 'reverse' and not compiler.ordered_owned_type_supported(element):
        compiler.fail(f'std::{name} には順序を比較できる要素が必要です', node)

    def emit(ns):
        seq = ns[0]
        begin, end = f'{seq}.{first.value}()', f'{seq}.{last.value}()'
        tail = f', {ns[1]}' if len(ns) > 1 else ''
        call = f'::std::{name}({begin}, {end}{tail})'
        if name == 'find':
            # Keep Kuma's end check and the borrow of the original sequence.
            return f'{result.cpp()}::from_index({seq}, {call} - {begin})'
        if name not in ('reverse', 'accumulate'):
            check = compiler.check_nested_float_key(element, 'v')
            if check:
                return f'([&]() {{ for (const auto& v : {seq}) {{ {check} }} return {call}; }}())'
        return call

    value = compiler.ordered(values, result, emit, borrow=True)
    if name == 'find':
        value.origins = owner.origins
        value.iterator_owner = compiler.iterator_origin(owner)
    return value


def lower(compiler, node, view=None):
    from .compiler import Value, VOID
    result = VOID
    if node.kind == 'cpp_expr':
        result = compiler.parse_type(node.value, node.token)
        if not transferable(result):
            compiler.fail('cpp<T> の結果には数値、文字、文字列、組、標準コンテナなどの値型を指定してください',
                          node, code='KUMA_V2_CPP')
    operands = []
    for child in node.children:
        value = compiler.expr(child)
        if value.function is not None:
            if value.function.code:
                compiler.resolve_named_return(value.function, child)
            if not callback_signature(compiler, value.function):
                compiler.fail('C++へ渡す関数は標準型の引数と戻り値を持つ fn で定義してください',
                              child, code='KUMA_V2_CPP')
            operands.append(f' (::{value.function.code})')
            continue
        if not transferable(value.type) or not value.lvalue:
            compiler.fail('C++へ渡す変数には標準型で表せる値を指定してください', child, code='KUMA_V2_CPP')
        if not value.readonly:
            compiler.writable(value, child)
        operands.append(f'::std::as_const({value.code})' if value.readonly else value.code)
    if view is None:
        # QueryCompiler only needs the type and the checks above.
        return Value('' if result == VOID else f'::std::declval<{result.cpp()}>()', result)
    region = view.regions.get((node.token.line, node.token.column))
    if region is None or len(region[1]) != len(operands):
        compiler.fail('C++の範囲と変数の対応を確認できません', node, code='KUMA_V2_CPP')
    body, refs = region
    parts = []
    cursor = 0
    for (a, b), operand in zip(refs, operands):
        parts.extend((body[cursor:a], operand))
        cursor = b
    code = ''.join((*parts, body[cursor:]))
    if view.scoped_macros:
        # A macro can invoke a second macro or paste its name from tokens.
        # Replay the whole user-defined set, even for indirect references.
        names = view.scoped_macros
        if not view.user_macros:
            identifiers = set(re.findall(r'\b\w+\b', code_mask(body)))
            names = tuple(name for name in names if name in identifiers)
        before = ''.join(f'\n#pragma pop_macro("{name}")\n#pragma push_macro("{name}")\n'
                         for name in names)
        after = ''.join('\n' + _restore_kuma_macro(name) for name in reversed(names))
        if names:
            # Shielding inserts directives; keep __LINE__ and diagnostics at
            # the native call site, including two expressions on one line.
            code = before + f'#line {node.token.line}\n' + code + after
    if result == VOID:
        return Value(view.slot(code) + '\n;', VOID)
    # The expression is evaluated once. Deduce by value so that a C++ lvalue
    # produces an independent Kuma value, with no implicit narrowing or alias.
    return Value('([]<class T>(T value) { static_assert(::std::is_same_v<T, ' + result.cpp()
                 + '>, "Kuma cpp<T>: result type mismatch"); return value; }(('
                 + view.slot(code) + ')))', result)
