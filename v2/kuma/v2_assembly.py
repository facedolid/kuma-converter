"""Frozen pure Kuma v2 assembly for pair review. No submit or network operations."""
from collections import defaultdict
from functools import cache
import hashlib
from pathlib import Path
import re

from .compiler import require_pure_v2 as require_pure, transpile
from .lexer import code_mask
from .v2_preview import CHECKED_RUNTIME_ENTRY, V2Refused, verified_header_bytes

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

def lower(source):
    # Use the shared checked lowering exactly once. Never try native C++ or a second converter.
    generated = transpile(source, 'entry.kuma', _pure_v2=True)
    runtime = '#include "kuma.hpp"\n'
    if generated.count(runtime) != 1 or not generated.startswith('// Generated by Kuma M5.'):
        raise V2Refused('純Kumaの実行時ライブラリを特定できません')
    return generated.replace(runtime, f'#include "{CHECKED_RUNTIME_ENTRY}"\n', 1)

@cache
def declarations(body):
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
        units.append((names, set(IDENT_RE.findall('\n'.join(masked[start:i]))), text + '\n'))
    return units

def select(generated, headers):
    """Retain all overloads of each referenced spelling, in the original order."""
    pending = QUOTE.findall(generated)
    trace = 'trace.hpp' in pending
    owners = {}
    definitions = defaultdict(list)
    required = set(IDENT_RE.findall(code_mask(generated)))
    while pending:
        name = pending.pop()
        if name in owners:
            continue
        if name not in headers:
            raise V2Refused(f'未確認のヘッダです {name}')
        data = headers[name]
        if name == 'ac_point.hpp':
            # Structured bindings and unordered containers look up these
            # customizations even when the generated code never names them.
            required.update(('tuple_size', 'tuple_element', 'get', 'hash'))
        if name == 'ac.hpp' and not trace:
            # Only checked trace sites request this header. No other pinned header
            # invokes trace, so its LOCAL-only provider need not enter the closure.
            first = data.index(b'#if defined(LOCAL) && __has_include("trace.hpp")')
            data = data[:first] + data[data.index(b'#include <algorithm>', first):]
        pending.extend(QUOTE.findall(data.decode()))
        if name not in ('trace.hpp', 'ac_visual.hpp', 'kuma_struct_format.hpp'):
            units = declarations(data)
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
    selected['ac.hpp'] = selected['ac.hpp'].replace('#include <atcoder/all>', '\n'.join(
        f'#include <atcoder/{name}>' for name, exports in ACL_EXPORTS.items() if exports & required))
    return selected

def inline(generated, selected, acl):
    # The first copy of a dependency can be inside an inactive branch, e.g.
    # trace.hpp's struct formatter with LOCAL off. Preserve first *active* inclusion.
    unconditional = set()
    seen_acl = set()

    def expand(text, conditional=False):
        parts = []
        depth = 0
        for line in text.splitlines(keepends=True):
            if line.startswith('#if'):
                depth += 1
            if line.startswith('#endif'):
                depth -= 1
            match = QUOTE.fullmatch(line.removesuffix('\n'))
            if not match:
                parts.append(line)
                continue
            name = match[1]
            if name in unconditional:
                continue
            if name not in selected:
                raise V2Refused(f'未解決のヘッダです {name}')
            guarded = conditional or depth != 0
            if not guarded:
                unconditional.add(name)
            child = selected[name].removeprefix('#pragma once\n')
            if name == 'ac.hpp':
                child = child.replace('#if defined(LOCAL) && __has_include("trace.hpp")', '#ifdef LOCAL')
                child = child.replace('#elif defined(LOCAL) && __has_include(<trace.hpp>)\n#include <trace.hpp>\n', '')
                child = child.replace('#if __has_include(<atcoder/all>)', '#if 1')
            guard = 'kuma_v2_seen_' + name.replace('.', '_')
            parts.append(f'#ifndef {guard}\n#define {guard}\n')
            parts.append(expand(child, guarded))
            parts.append('\n#endif\n')
        if depth:
            raise V2Refused('前処理の条件が閉じていません')
        return ''.join(parts)

    def expand_acl(match):
        name = 'atcoder/' + match[1]
        if name in seen_acl:
            return ''
        seen_acl.add(name)
        return ACL_INCLUDE.sub(expand_acl, acl[match[1]].decode())

    # The compiler also requests trace after the runtime. The pinned ac.hpp has
    # already supplied that exact header in the same LOCAL branch.
    text = ACL_INCLUDE.sub(expand_acl, expand(generated.replace('#include "trace.hpp"\n', '')))
    if re.search(r'(?m)^\s*#\s*include\s*(?:"|<(?:atcoder/|trace\.hpp))', text):
        raise V2Refused('ヘッダを展開できません')
    return text

def assemble_body(source: str, header_root: Path, acl_root: Path) -> bytes:
    """Return only the generated body; the submitting tool must frame and check it."""
    require_pure(source)
    headers = verified_header_bytes(header_root, family="core")
    if not headers:
        raise V2Refused("固定したヘッダと一致しません")
    headers[CHECKED_RUNTIME_ENTRY] = headers.pop("kuma.hpp")
    acl = acl_bytes(acl_root)
    generated = lower(source)
    return inline(generated, select(generated, headers), acl).encode("utf-8")
