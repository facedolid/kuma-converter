"""Kuma v2 source to C++23. No network or submission operations."""
from collections import defaultdict
from functools import cache
import hashlib
from pathlib import Path
import re
import urllib.parse

from .compiler import transpile
from .lexer import code_mask
from .model import KumaError
from .v2_cpp import boundary_error, project
from .v2_libraries import bind as bind_libraries
from .v2_runtime import named_trace, private_trace_calls, standalone, stream_provider
from .v2_preview import CHECKED_RUNTIME_ENTRY, V2Refused, verified_header_bytes

SUPPORTED_HEADER_NAMES = ('ac.hpp', 'ac_advanced.hpp', 'ac_algo.hpp', 'ac_arith_sum_signed.hpp', 'ac_coordinate_compressor.hpp', 'ac_dp.hpp', 'ac_enumeration.hpp', 'ac_fenwick.hpp', 'ac_flow.hpp', 'ac_geometry.hpp', 'ac_graph.hpp', 'ac_graph_algorithms.hpp', 'ac_graph_core.hpp', 'ac_graph_dijkstra.hpp', 'ac_graph_grid.hpp', 'ac_graph_path.hpp', 'ac_graph_shortest_result.hpp', 'ac_graph_value.hpp', 'ac_hash.hpp', 'ac_imos.hpp', 'ac_io.hpp', 'ac_math.hpp', 'ac_matrix.hpp', 'ac_matrix_elimination.hpp', 'ac_matrix_value.hpp', 'ac_ordered_subsequences.hpp', 'ac_point.hpp', 'ac_range.hpp', 'ac_range_add_sum.hpp', 'ac_rerooting.hpp', 'ac_segment_tree.hpp', 'ac_set.hpp', 'ac_swag.hpp', 'ac_text.hpp', 'ac_union_find.hpp', 'ac_visual.hpp', 'kuma.hpp', 'kuma_associative_input.hpp', 'kuma_heap_batch.hpp', 'kuma_heap_order.hpp', 'kuma_integer_range.hpp', 'kuma_integral_cast.hpp', 'kuma_ld_input.hpp', 'kuma_linear_container_input.hpp', 'kuma_sequence_views.hpp', 'kuma_setpq.hpp', 'kuma_slice.hpp', 'kuma_sorted_list.hpp', 'kuma_struct_format.hpp', 'kuma_unsigned_input.hpp', 'kuma_windows.hpp', 'trace.hpp')

IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")

DEFINE_NAME_RE = re.compile(r"^\s*#\s*define\s+(\w+)")

USING_ALIAS_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?using\s+(\w+)\s*="
)

USING_DECL_RE = re.compile(
    r"^\s*using\s+(?:::)?(?:[A-Za-z_]\w*::)+([A-Za-z_]\w*)\s*;"
)

STRUCT_NAME_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:struct|class)\s+(\w+)"
)

ENUM_NAME_RE = re.compile(r"^\s*enum(?:\s+class)?\s+(\w+)")

NAMESPACE_OPEN_RE = re.compile(r"^\s*namespace\s+(\w+)\s*\{")

CONSTEXPR_OBJ_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:inline\s+|constexpr\s+|static\s+)+"
    r".+?\s+(\w+)\s*(?:\{|=|;)"
)

GLOBAL_OBJ_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:const\s+|static\s+|constexpr\s+|inline\s+|volatile\s+|unsigned\s+|signed\s+|long\s+|short\s+)*"
    r"[\w:<>,\*&][\w:<>,\s\*&]*?\s+(\w+)\s*(?:\{[^}]*\}|=\s*[^;()]+|\[[^\]]*\])?\s*;\s*$"
)

FUNC_NAME_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?(?:inline\s+|constexpr\s+|static\s+|explicit\s+)*"
    r"(?:[\w:<>,\*&][\w:<>,\s\*&]*?)\s+(\w+)\s*\("
)

CPP_REFERENCE_TOKENS = re.compile(
    r'(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\])*"'
    r"|(?<!\w)(?:u8|u|U|L)?'(?:\\.|[^'\\])*'"
    r'|(?P<comment>//(?:\\\r?\n|[^\r\n])*|/\*.*?\*/)',
    re.DOTALL,
)

_CXX_KEYWORDS = frozenset(
    {
        "alignas",
        "alignof",
        "and",
        "and_eq",
        "asm",
        "auto",
        "bitand",
        "bitor",
        "bool",
        "break",
        "case",
        "catch",
        "char",
        "class",
        "compl",
        "concept",
        "const",
        "consteval",
        "constexpr",
        "constinit",
        "continue",
        "co_await",
        "co_return",
        "co_yield",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "else",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "float",
        "for",
        "friend",
        "goto",
        "if",
        "inline",
        "int",
        "long",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not",
        "not_eq",
        "nullptr",
        "operator",
        "or",
        "or_eq",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "requires",
        "return",
        "short",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "try",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "while",
        "xor",
        "xor_eq",
    }
)

def _without_requires_expressions(text: str) -> str:
    """Ignore requirement bodies while locating a declaration's actual body."""
    pattern = re.compile(r"\brequires\b\s*")
    position = 0
    while match := pattern.search(text, position):
        prefix = _without_template_prefix(text[:match.start()]).strip()
        # A trailing requires-clause follows the function declarator. Its
        # next brace starts the function body, not a requires-expression.
        if (FUNC_NAME_RE.match(prefix) and "{" not in prefix and
                not re.search(r"\brequires\b", prefix) and
                re.search(r"\)(?:\s*(?:const|noexcept))*\s*(?:->\s*[^{}]+)?$", prefix)):
            position = match.end()
            continue
        start = match.end()
        if start < len(text) and text[start] == "(":
            depth = 1
            start += 1
            while start < len(text) and depth:
                depth += (text[start] == "(") - (text[start] == ")")
                start += 1
            while start < len(text) and text[start].isspace():
                start += 1
        if start >= len(text) or text[start] != "{":
            position = match.end()
            continue
        depth = 1
        end = start + 1
        while end < len(text) and depth:
            depth += (text[end] == "{") - (text[end] == "}")
            end += 1
        if depth:
            break
        text = text[:match.start()] + " " + text[end:]
    return text

def _read_balanced_block(lines: list[str], start: int) -> tuple[list[str], int]:
    block: list[str] = []
    declaration: list[str] = []
    template_head = re.match(r"\s*template\s*<", lines[start]) is not None
    depth = 0
    started = False
    i = start
    while i < len(lines):
        line = lines[i]
        block.append(line)
        if template_head:
            # A lambda in a default argument can have braces and semicolons
            # before the actual declaration starts.
            text = "\n".join(block)
            suffix = _without_template_prefix(text)
            if suffix == text:
                i += 1
                continue
            template_head = False
            line = suffix
        declaration.append(line)
        depth += line.count("{") - line.count("}")
        if "{" in line:
            started = True
        if started and depth == 0:
            if "{" in _without_requires_expressions("\n".join(declaration)):
                return block, i + 1
            # A requires-expression can close before the function declarator.
            started = False
        if not started and line.rstrip().endswith(";"):
            return block, i + 1
        i += 1
    return block, i

def _without_template_prefix(declaration: str) -> str:
    prefix = re.match(r"\s*template\s*<", declaration)
    if prefix is None:
        return declaration
    text = CPP_REFERENCE_TOKENS.sub(lambda token: ' ' * len(token[0]), declaration)
    depth = 1
    group_depth = 0
    for i in range(prefix.end(), len(text)):
        char = text[i]
        if char in "([{":
            group_depth += 1
        elif char in ")]}":
            group_depth -= 1
        elif group_depth:
            continue
        elif char == "<":
            depth += 1
        elif char == ">":
            depth -= 1
            if depth == 0:
                return declaration[i + 1 :]
    return declaration

def _unit_defined_names(text: str, *, is_define: bool = False) -> set[str]:
    """Names introduced by a unit (never locals or class members)."""
    names: set[str] = set()
    if is_define:
        if m := DEFINE_NAME_RE.match(text):
            names.add(m.group(1))
        return names

    # Only inspect the declaration before its first body.  Scanning the whole
    # unit used to mistake ubiquitous locals such as `using R = ...` and class
    # members such as `value_type` for global symbols.  One live `R` then kept
    # nearly every geometry overload in ac.hpp.
    declaration_text = _without_template_prefix(_without_requires_expressions(text))
    if concept := re.match(r"\s*concept\s+(\w+)\s*=", declaration_text):
        return {concept.group(1)}
    brace = declaration_text.find("{")
    declaration = declaration_text if brace < 0 else declaration_text[: brace + 1]
    lines = declaration.splitlines()
    declares_type = False
    for line in lines:
        if m := DEFINE_NAME_RE.match(line):
            names.add(m.group(1))
        if m := USING_ALIAS_RE.match(line):
            names.add(m.group(1))
        if m := USING_DECL_RE.match(line):
            names.add(m.group(1))
        if m := STRUCT_NAME_RE.match(line):
            names.add(m.group(1))
            declares_type = True
        if m := ENUM_NAME_RE.match(line):
            names.add(m.group(1))
            declares_type = True
        if m := NAMESPACE_OPEN_RE.match(line):
            names.add(m.group(1))

    # Function names: only the declarator before the body '{'.
    function_name = ""
    if not declares_type:
        for line in declaration.splitlines():
            if m := FUNC_NAME_RE.match(line):
                function_name = m.group(1)
            else:
                for candidate in re.finditer(r"\b([A-Za-z_]\w*)\s*\(", line):
                    name = candidate.group(1)
                    if name not in _CXX_KEYWORDS and name not in {"decltype", "noexcept"}:
                        function_name = name
                        break
            if function_name:
                break
    if function_name:
        names.add(function_name)
    else:
        for line in lines:
            if m := CONSTEXPR_OBJ_RE.match(line):
                names.add(m.group(1))
            elif m := GLOBAL_OBJ_RE.match(line):
                names.add(m.group(1))
    return names - _CXX_KEYWORDS

PUBLIC_HEADERS_REPO = "facedolid/atcoder-headers"

MARKDOWN_REFERENCE_LINK = re.compile(
    r"""\[[^\r\n]*?\]\(\s*(?:<(?P<angle>[^>\r\n]+)>|(?P<plain>[^\s()]+))(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""
)

REFERENCE_URL = re.compile(r"""(?<![\w:/@%.-])https?://[^\s<>()\[\]"']+""", re.IGNORECASE)

def is_library_reference_url(url: str) -> bool:
    """Accept the exact repository and its immutable GitHub source links."""
    try:
        parsed = urllib.parse.urlsplit(url.rstrip('.,;!?'))
    except ValueError:
        return False
    if parsed.scheme.lower() != 'https' or parsed.netloc.lower() != 'github.com' or parsed.query:
        return False
    parts = parsed.path.strip('/').split('/')
    if len(parts) < 2 or '/'.join(parts[:2]).lower() != PUBLIC_HEADERS_REPO:
        return False
    if len(parts) == 2:
        return True
    if len(parts) >= 4 and re.fullmatch(r'[0-9a-fA-F]{40}', parts[3]):
        return (
            len(parts) == 4 and parts[2] in {'tree', 'commit'}
            or len(parts) == 6 and parts[2] == 'blob'
            and parts[4] == 'include' and parts[5] in SUPPORTED_HEADER_NAMES
        )
    return False

def comment_has_library_reference(comment: str) -> bool:
    text = comment[2:-2] if comment.startswith('/*') else comment[2:]
    targets = [match.group('angle') or match.group('plain') for match in MARKDOWN_REFERENCE_LINK.finditer(text)]
    # A Markdown label or title containing the URL must not hide an unrelated target.
    remaining = MARKDOWN_REFERENCE_LINK.sub(' ', text)
    remaining = re.sub(r'\[[^\r\n]*?\]\([^\r\n]*', ' ', remaining)
    remaining = re.sub(r'\[[^\]\r\n]*\]', ' ', remaining)
    targets.extend(match.group() for match in REFERENCE_URL.finditer(remaining))
    return any(is_library_reference_url(target) for target in targets)

def compact_header_line_comments(source: str) -> str:
    """Omit standalone header commentary in the size retry, keeping line numbers."""
    groups = []
    group = []
    for token in CPP_REFERENCE_TOKENS.finditer(source):
        comment = token.group("comment")
        if not comment or not comment.startswith("//"):
            continue
        line_start = source.rfind("\n", 0, token.start()) + 1
        previous_end = max(0, line_start - 1)
        previous = source[source.rfind("\n", 0, previous_end) + 1:previous_end]
        if (source[line_start:token.start()].strip()
                or previous.rstrip().endswith(("\\", "??/"))
                or "\n" in comment or comment.rstrip().endswith(("\\", "??/"))):
            continue
        if group and line_start != group[-1].end() + 1:
            groups.append(group)
            group = []
        group.append(token)
    if group:
        groups.append(group)
    marker = re.compile(r"https?://|copyright|licen[cs]e|SPDX|permission|attribution|warranty", re.I)
    pieces = []
    start = 0
    for group in groups:
        if any(marker.search(t.group("comment")) or comment_has_library_reference(t.group("comment"))
               for t in group):
            continue
        for token in group:
            if token.group("comment").startswith("// "):
                pieces.append(source[start:token.start()])
                start = token.end()
    pieces.append(source[start:])
    return "".join(pieces)

def compact_header_indent(source: str) -> str:
    """Remove indentation and isolated line comments while keeping physical lines."""
    # A raw string can hold physical newlines, including a spliced delimiter.
    logical = re.sub(r"(?:\\|\?\?/)[ \t\r]*\n", "", source)
    if re.search(r'(?<!\w)(?:u8|[uUL])?R"|\b(?:source_location|__builtin_COLUMN|__COLUMN__)\b', logical):
        return source
    out = []
    continued = False
    for line in source.split("\n"):
        out.append(line if continued else line.lstrip(" \t"))
        continued = line.rstrip(" \t\r").endswith(("\\", "??/"))
    stripped = "\n".join(out)
    # Physical tokens do not recognize a block delimiter joined by a splice.
    if re.search(r'(?:/|\*)(?:(?:\\|\?\?/)[ \t\r]*\n)+(?:/|\*)', source):
        return stripped
    return compact_header_line_comments(stripped)

ACL_DIGEST = "44fe114159113d9472f3b71a0b6e87577306e323ac653ba2815d796bec05603c"

def acl_bytes(root: Path) -> dict[str, bytes]:
    directory = root / "atcoder"
    if any(path.is_symlink() for path in (directory, *directory.parents)):
        raise ValueError("ACL path must not contain symlinks")
    paths = sorted(directory.iterdir())
    if len(paths) != 37 or any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("ACL file set does not match the known provider")
    digest = hashlib.sha256()
    bodies = {}
    for path in paths:
        name = path.name.encode("ascii")
        with path.open("rb") as stream:
            body = stream.read(2_000_001)
        if len(body) > 2_000_000:
            raise ValueError("ACL file is too large")
        digest.update(len(name).to_bytes(4, "big") + name + len(body).to_bytes(8, "big") + body)
        bodies[path.name] = body
    if digest.hexdigest() != ACL_DIGEST:
        raise ValueError("ACL bytes do not match the known provider")
    return bodies

QUOTE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"[ \t]*$', re.M)

ACL_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]atcoder/([^">\n]+)[">][ \t]*$', re.M)

ACL_EXPORTS = {
    'convolution': {'convolution', 'convolution_ll'},
    'dsu': {'dsu'}, 'fenwicktree': {'fenwick_tree'}, 'lazysegtree': {'lazy_segtree'},
    'math': {'crt', 'floor_sum', 'inv_mod', 'pow_mod'},
    'maxflow': {'mf_graph'}, 'mincostflow': {'mcf_graph'},
    'modint': {'modint', 'static_modint', 'dynamic_modint', 'modint998244353', 'modint1000000007',
               'is_static_modint', 'barrett', 'inv_gcd', 'is_prime', 'is_prime_constexpr'},
    'scc': {'scc_graph'}, 'segtree': {'segtree'}, 'twosat': {'two_sat'},
    'string': {'lcp_array', 'suffix_array', 'z_algorithm'},
}

SIZE_PROFILES = {
    'optimized': {},
    'unoptimized': {'optimize': False},
    'base_sequences': {'_base_sequences': True},
    'original': {'_sequence_facts': False},
}

def lower(source, *, filename='entry.kuma', view=None, profile='optimized'):
    generated = transpile(source, filename, _pure_v2=True, _cpp_view=view, **SIZE_PROFILES[profile])
    runtime = '#include "kuma.hpp"\n'
    if generated.count(runtime) != 1 or not generated.startswith('// Generated by Kuma M5.'):
        raise V2Refused('純Kumaの実行時ライブラリを特定できません')
    return generated.replace(runtime, f'#include "{CHECKED_RUNTIME_ENTRY}"\n', 1)

KEEP_MACROS = {'trace', 'trace_idx', 'AC_HAS_ACL', 'AC_RANGE_ALGORITHM_WRAPPER_', 'AC_RANGE_EXTREMA_WRAPPER_'}

OPTIONAL_HELPERS = {'chmin', 'chmax', '::print', 'println', 'print_fixed',
                    'map_if', 'map_vec', 'filter_vec', 'sum_by', 'all_equal',
                    'typed_in', 'I32', 'LL', 'UI32', 'ULL', 'DB', 'LD',
                    'STR', 'CHAR', 'BOOL', 'GETLINE', 'MINT1000000007', 'MINT998244353'}

@cache
def declarations(body, optional_macros=False):
    """Index complete namespace-level declarations in the digest-checked headers only."""
    original = body.decode().splitlines()
    masked = code_mask(body.decode()).splitlines()
    units = []
    i = 0
    while i < len(original):
        start = i
        line = masked[i].strip()
        if not line:
            i += 1
            continue
        names = set()
        wrapper = re.fullmatch(r'AC_RANGE_(?:ALGORITHM|EXTREMA)_WRAPPER_\((\w+)\)', line)
        if wrapper:
            names.add(wrapper[1])
            i += 1
        elif line.startswith('#'):
            macro = re.match(r'#define\s+(\w+)', line) if optional_macros else None
            if macro and macro[1] not in KEEP_MACROS:
                names.add(macro[1])
            while original[i].endswith('\\'):
                i += 1
            i += 1
        elif line == '}' or re.fullmatch(r'namespace [\w:]+ *\{', line):
            i += 1
        else:
            block, i = _read_balanced_block(masked, i)
            # Braced expressions in constraints and default arguments are not bodies.
            while (not block[-1].rstrip().endswith((';', '}'))
                   or sum(part.count('(') - part.count(')') for part in block) > 0):
                if i == len(masked):
                    raise V2Refused('ヘッダの宣言が閉じていません')
                rest, i = _read_balanced_block(masked, i)
                block.extend(rest)
            declaration = '\n'.join(block)
            signature = _without_template_prefix(declaration).partition('{')[0]
            if not re.search(r'\boperator\b|^using namespace ', signature):
                names = _unit_defined_names(declaration)
                if not names:
                    function = re.search(r'\bdecltype\(auto\)\s+(\w+)\s*\(|\((\w+)\)\s*\(', signature)
                    if function:
                        names.add(function[1] or function[2])
        text = '\n'.join(l for l in original[start:i] if l.strip() and not l.lstrip().startswith('//'))
        uses = set(IDENT_RE.findall('\n'.join(masked[start:i])))
        if optional_macros and 'print' in uses and not line.startswith('#'):
            # ac.hpp overloads are separate from kuma_rt::print and <print>.
            if names == {'print'}:
                names = {'::print'}
            if '::print' in text:
                uses.add('::print')
        if line.startswith('#define') and optional_macros:
            for prefix in ('AC_REP_2_', 'AC_COLLECT_BIND_'):
                if prefix in uses:
                    uses.update((prefix + '0', prefix + '1'))
        units.append((names, uses, text + '\n'))
    return units

def select(generated, headers, *, roots=(), native=(), supplied=()):
    """Retain all overloads of each referenced spelling, in the original order."""
    pending = QUOTE.findall(generated)
    # Keep native bytes opaque to the bundler. For explicit fixed libraries,
    # retain the direct providers, ac.hpp and every header declaring a name
    # used by C++, including same-named overloads in sibling dependencies.
    # An include by itself adds no native lookup sites. Reach declarations
    # through Kuma's usual selector until an actual C++ fragment needs them.
    complete = set(roots) if native else set()
    native_names = set()
    native_code = ''
    if roots and native:
        native_code = code_mask('\n'.join(native))
        native_names = set(IDENT_RE.findall(native_code))
        complete.add('ac.hpp')
    # The only transitive users of the pinned visual header are its isolated
    # LOCAL sections in graph and geometry. Preserve direct includes, native
    # namespace access and token-pasted names that cannot be indexed here.
    indirect = '##' in native_code or 'debug' in native_names
    trace = ('trace.hpp' in pending or indirect or
             any(name.startswith(('trace', 'TRACE_')) for name in native_names))
    visual = ('ac_visual.hpp' in pending or indirect or
              any(name.startswith(('graphical', 'braille_', 'AC_VISUAL')) for name in native_names))
    owners = {}
    definitions = defaultdict(list)
    required = set(IDENT_RE.findall(code_mask(generated))) | native_names
    if 'print' in native_names:
        required.add('::print')
    while pending:
        name = pending.pop()
        if name in owners or name in supplied:
            continue
        if name not in headers:
            raise V2Refused(f'未確認のヘッダです {name}')
        data = headers[name]
        if name == 'ac_point.hpp':
            # Structured bindings, reads and unordered containers look up
            # these customizations even when the emitter never names them.
            required.update(('tuple_size', 'tuple_element', 'get', 'hash', 'kuma_fields'))
        if name == 'ac.hpp' and not trace:
            # Implicit Kuma traces include their own named formatter after the
            # runtime. Only an explicit native library needs the C++ macros.
            first = data.index(b'#if defined(LOCAL) && __has_include("trace.hpp")')
            # All other standard includes of trace.hpp are already in ac.hpp.
            extra = b'#ifdef LOCAL\n#include <cstddef>\n#include <variant>\n#endif\n' if complete else b''
            data = data[:first] + extra + data[data.index(b'#include <algorithm>', first):]
        if not visual and name in ('ac_graph_value.hpp', 'ac_graph_algorithms.hpp', 'ac_geometry.hpp'):
            # The matched regions are flat in the verified headers. This does
            # not parse or edit any user-provided preprocessor branch.
            data = re.sub(rb'^#if defined\(LOCAL\) && !?defined\(AC_VISUAL_HPP\)\n.*?^#endif\n',
                          b'', data, flags=re.M | re.S)
        pending.extend(QUOTE.findall(data.decode()))
        if name not in ('trace.hpp', 'kuma_v2_trace.hpp', 'ac_visual.hpp', 'kuma_struct_format.hpp'):
            convenience = name in ('ac.hpp', 'ac_io.hpp')
            units = declarations(data, convenience)
            if name == 'ac_io.hpp':
                # No fixed header calls the declaration macros. A plain Int
                # in a template parameter list is not a request for Int(...).
                units = [(names, uses, body) for names, uses, body in units
                         if not body.startswith('#define ') or body.startswith('#define AC_INPUT_')
                         or names & native_names]
            if name == 'ac.hpp':
                # The runtime uses its own print. Only explicitly included C++
                # can ask for the native print / println macros.
                units = [(names, uses, body) for names, uses, body in units
                         if not (body.startswith('#define ') and names & {'print', 'println'}
                                 and not names & native_names)]
            if (name in complete or native_names and name != CHECKED_RUNTIME_ENTRY
                    and any(names & native_names for names, _, _ in units)):
                # Keep all possible overloads of explicit libraries. An unused
                # shortcut does not participate in unrelated C++ lookup.
                units = [(names if convenience and (body.startswith('#define ') or names & OPTIONAL_HELPERS)
                          else set(), uses, body) for names, uses, body in units]
        else:
            text = data.decode()
            units = [(set(), set(IDENT_RE.findall(text)), text)]
        owners[name] = units
        for names, uses, _ in units:
            if not names:
                required.update(uses)
            for symbol in names:
                definitions[symbol].append(uses)
    queue = list(required)
    while queue:
        for uses in definitions.get(queue.pop(), ()):
            queue.extend(uses - required)
            required.update(uses)
    selected = {name: ''.join(text for names, _, text in units if not names or names & required)
                for name, units in owners.items()}
    # Filter the fixed ACL root, then follow each retained header's own include
    # edges. Imported and qualified names both participate in the same closure.
    if 'ac.hpp' in selected and 'ac.hpp' not in complete:
        selected['ac.hpp'] = selected['ac.hpp'].replace('#include <atcoder/all>', '\n'.join(
            f'#include <atcoder/{name}>' for name, exports in ACL_EXPORTS.items() if exports & required))
    return selected

def inline(generated, selected, acl, *, preamble='', acl_headers=None):
    # The first copy of a dependency can be inside an inactive branch, e.g.
    # trace.hpp's struct formatter with LOCAL off. Preserve first *active* inclusion.
    seen_acl = set()

    def expand(text, seen):
        parts = []
        branches = []
        for line in text.splitlines(keepends=True):
            if line.startswith('#if'):
                branches.append(seen)
                seen = seen.copy()
            elif line.startswith(('#else', '#elif')):
                seen = branches[-1].copy()
            elif line.startswith('#endif'):
                seen = branches.pop()
            match = QUOTE.fullmatch(line.removesuffix('\n'))
            if not match:
                parts.append(line)
                continue
            name = match[1]
            if name in seen:
                continue
            if name not in selected:
                raise V2Refused(f'未解決のヘッダです {name}')
            # Within the same arm even a conditional include is known to
            # have run. Do not carry that fact into a sibling arm or its parent.
            seen.add(name)
            child = selected[name].removeprefix('#pragma once\n')
            if name == 'ac.hpp':
                child = child.replace('#if defined(LOCAL) && __has_include("trace.hpp")', '#ifdef LOCAL')
                child = child.replace('#elif defined(LOCAL) && __has_include(<trace.hpp>)\n#include <trace.hpp>\n', '')
                child = child.replace('#if __has_include(<atcoder/all>)', '#if 1')
            guard = 'kuma_v2_seen_' + name.replace('.', '_')
            parts.append(f'#ifndef {guard}\n#define {guard}\n')
            parts.append(expand(child, seen))
            parts.append('\n#endif\n')
        if branches:
            raise V2Refused('前処理の条件が閉じていません')
        return ''.join(parts)

    def expand_acl(match):
        name = 'atcoder/' + match[1]
        if name in seen_acl:
            return ''
        seen_acl.add(name)
        if match[1] not in acl:
            raise V2Refused(f'固定ACLにないヘッダです {name}')
        return ACL_INCLUDE.sub(expand_acl, acl[match[1]].decode())

    text = expand(preamble + generated, set())
    if acl_headers is not None:
        acl_headers.update(ACL_INCLUDE.findall(text))
    text = ACL_INCLUDE.sub(expand_acl, text)
    if re.search(r'(?m)^\s*#\s*include\s*(?:"|<(?:atcoder/|trace\.hpp))', text):
        raise V2Refused('ヘッダを展開できません')
    return text

def _assemble_checked(filename, headers, acl, view, *, prepared=None, profile='optimized'):
    preamble, roots = prepared if prepared is not None else view.preamble(headers, filename, acl)
    preamble += view.save_lookup(headers, acl, roots)
    generated = lower(view.kuma, filename=filename, view=view, profile=profile)
    private_trace = '#include "trace.hpp"\n' in generated
    if private_trace:
        generated = generated.replace('#include "trace.hpp"\n', '#include "kuma_v2_trace.hpp"\n')
    runtime_headers = {CHECKED_RUNTIME_ENTRY, 'trace.hpp', 'kuma_v2_trace.hpp'}
    libraries = (set(QUOTE.findall(generated)) | roots) - runtime_headers
    core = None
    if all(name.startswith(('ac.', 'ac_')) for name in libraries):
        core = standalone(generated, view.runtime_features, headers, CHECKED_RUNTIME_ENTRY, declarations,
                          libraries=libraries, print_kinds=view.print_kinds)
    supplied = {}
    algorithms = set()
    original = generated
    if core is not None:
        generated, supplied, algorithms = core
        libraries = (set(QUOTE.findall(generated)) | roots) - runtime_headers
    if private_trace:
        # A native include can precede the generated record and integer formatters.
        # Keep that C++ contract intact. The checked formatter is local to Kuma
        # and is always instantiated after the runtime in the LOCAL arm.
        headers = dict(headers)

        def trace_for(providers):
            return named_trace(headers['trace.hpp'], structures='#define kuma_gen_struct_format' in original,
                               wide='void write_wide(' in providers.get(CHECKED_RUNTIME_ENTRY, ''))

        headers['kuma_v2_trace.hpp'] = trace_for(supplied)
    # Keep explicit C++ overload sets and any specialized Kuma providers in
    # the existing dependency closure. The checked core is already complete.
    linked = None
    if supplied and libraries and not roots:
        linked = bind_libraries(generated, libraries, supplied, headers, CHECKED_RUNTIME_ENTRY,
                                declarations, select, QUOTE, native=view.fragments, shared=algorithms)
    ac_helpers = []
    if linked is None:
        if libraries and 'class DynamicModint {' in supplied.get(CHECKED_RUNTIME_ENTRY, ''):
            # When an algorithm depends on the global modint trait, select
            # its matching checked storage from the same lowered program.
            generated, supplied, algorithms = original, {}, set()
            if private_trace:
                headers['kuma_v2_trace.hpp'] = trace_for(supplied)
        selected = select(preamble + generated, headers, roots=roots, native=view.fragments, supplied=supplied)
        selected.update(supplied)
    else:
        generated, selected, ac_helpers = linked
    if private_trace:
        generated = private_trace_calls(generated)
    if view.stream_ops:
        entry = f'#include "{CHECKED_RUNTIME_ENTRY}"\n'
        stream, helpers = stream_provider(
            headers['ac.hpp'], declarations, view.stream_ops,
            shared_wide='void write_wide(' in supplied.get(CHECKED_RUNTIME_ENTRY, ''))
        algorithms.update(helpers)
        generated = generated.replace(entry, entry + stream, 1)
    ac_helpers = sorted(set(ac_helpers) | algorithms)
    acl_headers = set()
    if view.rolling_windows and 'kuma_windows.hpp' in selected:
        # Offset the shared callbacks within the same checked lowering. Only
        # the verified provider is compacted, before framing the original source.
        selected['kuma_windows.hpp'] = compact_header_indent(selected['kuma_windows.hpp'])
    text = inline(generated, selected, acl, preamble=preamble, acl_headers=acl_headers)
    if roots:
        text = compact_header_indent(text)
    text = view.render(text)
    return text, selected, ac_helpers, acl_headers


def assemble_body(source: str, header_root: Path, acl_root: Path, *, directory=None, profile='optimized') -> bytes:
    view = project(source, directory=directory)
    headers = verified_header_bytes(header_root, family='core')
    if not headers:
        raise V2Refused('固定したヘッダと一致しません')
    headers[CHECKED_RUNTIME_ENTRY] = headers.pop('kuma.hpp')
    acl = acl_bytes(acl_root)
    try:
        text, _, _, _ = _assemble_checked('entry.kuma', headers, acl, view, profile=profile)
    except KumaError as error:
        if error.code == 'KUMA_V2_PURE':
            raise boundary_error(view.kuma, error) from error
        raise
    return text.encode('utf-8')
