"""Strict private developer preview for the reviewed checked families.

This selects local compile inputs only. It is not a bundle or release profile.
"""
import hashlib
import json
import os
from pathlib import Path

from .compile_config import stock_compiler_preprocessing

_ROOT = Path(__file__).resolve().parents[1]
_HEADERS_DIGEST = "2ad185eed8602eb8c287bb4bd542bba34064e2cf9d812b1bca94c878441f9560"
_GRAPH_HEADERS_DIGEST = "1a1b0a54cea641676be2f28dafe21cf985f8c19a6424188807dab0148ba65a77"
FAMILIES = ("range-swag", "graph-imos", "core")
CHECKED_RUNTIME_ENTRY = "kuma_v2_checked_runtime.hpp"
_PAIR = ("range.add.sum.signed", "swag.checked")
_LEAVES = {"range": "ac_range_add_sum.hpp", "advanced": "ac_swag.hpp"}
_UNMODELED_ENV = (
    "CPPFLAGS", "CXXFLAGS", "CFLAGS", "SDKROOT", "COMPILER_PATH",
    "CPLUS_INCLUDE_PATH", "KUMA_COMPILE_COMMANDS",
)


def header_digest(bodies: dict[str, bytes]) -> str:
    hashes = {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def verified_header_bytes(root: Path, *, family="range-swag") -> dict[str, bytes]:
    """Check the full known local header closure, without a caller-supplied receipt."""
    if any(path.is_symlink() for path in (root, *root.parents)):
        return {}
    try:
        paths = sorted(root.glob("*.hpp"))
        if len(paths) not in (51, 52) or any(path.is_symlink() or not path.is_file() for path in paths):
            return {}
        bodies = {path.name: path.read_bytes() for path in paths}
        digest = header_digest(bodies)
        allowed = {"range-swag": (_HEADERS_DIGEST, _GRAPH_HEADERS_DIGEST),
                   "graph-imos": (_GRAPH_HEADERS_DIGEST,),
                   "core": (_GRAPH_HEADERS_DIGEST,)}
        return bodies if digest in allowed.get(family, ()) else {}
    except OSError:
        return {}


def physical_headers_match(root: Path) -> bool:
    return bool(verified_header_bytes(root))


class V2Refused(ValueError):
    """The explicit v2 path cannot certify this source or environment."""


def _require_stock_headers(filename: str, root: Path, family: str) -> None:
    if any(os.environ.get(key) for key in _UNMODELED_ENV) or not stock_compiler_preprocessing(filename):
        raise V2Refused("v2 options: use the stock compiler/preprocessor without external flags")
    if not verified_header_bytes(root, family=family):
        raise V2Refused(f"v2 profile: the reviewed {family} header closure is required")
    source_dir = Path(filename).absolute().parent
    try:
        shadowed = source_dir.resolve() != root and any(
            os.path.lexists(source_dir / path.name) for path in root.glob("*.hpp"))
    except (OSError, RuntimeError) as error:
        raise V2Refused("v2 profile: cannot verify the source include directory") from error
    if shadowed:
        raise V2Refused("v2 profile: a source-adjacent header can shadow the verified provider")


def emit(source: str, filename: str, *, family="range-swag") -> str:
    """Unbundled stdout: caller include resolution is not verified."""
    return _emit(source, filename, family=family)


def _emit(source: str, filename: str, *, root=None, checked_runtime=False, family="range-swag") -> str:
    """Select v2 using checked coordinates, or raise without returning C++."""
    from .compiler import transpile
    from .cpp_interop import uses_cpp
    from .lexer import uses_cpp_line_numbers
    from .native_cpp import source_mode

    mode = source_mode(source)
    if (mode == "cpp" or uses_cpp(source) or uses_cpp_line_numbers(source)
            or (mode == "mixed" and not source.startswith("// kuma: mixed\n"))):
        raise V2Refused("v2 source: use checked Kuma without authored C++, directives or line macros")
    if family not in FAMILIES:
        raise V2Refused("v2 options: choose a reviewed v2 family")
    if family == "core" and mode != "auto":
        raise V2Refused("v2 source: core requires pure checked Kuma without a mixed marker")
    _require_stock_headers(filename, _ROOT / "include" if root is None else root, family)
    reports = []
    ordinary = transpile(source, filename, _observe_v2_headers=lambda *receipt: reports.append(receipt))
    if len(reports) != 1:
        raise V2Refused("v2 source: checked Kuma ownership could not be established")
    requests, blockers, start, stop, runtime_span, graph_imos, core = reports[0]
    if family == "core":
        if not core:
            raise V2Refused("v2 feature: core requires only the checked basic I/O and sequence providers")
        expected = replacement = ""
    elif family == "graph-imos":
        if requests or not graph_imos:
            raise V2Refused("v2 feature: graph-imos needs the checked directed i64 matrix, BFS(0), and 1D i64 Imos path")
        expected = '#include "ac_range.hpp"\n'
        replacement = '#include "ac_imos.hpp"\n'
    else:
        if requests != set(_PAIR) or blockers:
            raise V2Refused("v2 feature: only the checked signed RangeAddRangeSum + plain SWAG pair is supported")
        expected = '#include "ac_range.hpp"\n#include "ac_advanced.hpp"\n'
        replacement = "".join(f'#include "{name}"\n' for name in _LEAVES.values())
    if ordinary[start:stop] != expected:
        raise V2Refused("v2 profile: the expected generated header layout could not be verified")
    selected = ordinary[:start] + replacement + ordinary[stop:]
    if checked_runtime:
        if runtime_span is None:
            raise V2Refused("v2 profile: the generated runtime include could not be verified")
        first, last = runtime_span
        if last > start or selected[first:last] != '#include "kuma.hpp"\n':
            raise V2Refused("v2 profile: the generated runtime include could not be verified")
        selected = selected[:first] + f'#include "{CHECKED_RUNTIME_ENTRY}"\n' + selected[last:]
    return selected
