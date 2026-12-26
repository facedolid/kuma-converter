"""Deterministic, read-only inference for pure Kuma v2. No I/O or solution logic."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re

from html.parser import HTMLParser


class _StatementSectionParser(HTMLParser):
    """Collect text blocks under AtCoder's h3 statement sections."""

    _BLOCK_TAGS = {"p", "li", "pre"}
    _HEADING_TAGS = {"h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[tuple[str, str, str]] = []
        self.section = ""
        self.heading_tag: str | None = None
        self.heading: list[str] = []
        self.block_tag: str | None = None
        self.block: list[str] = []
        # AtCoder currently renders formulas as KaTeX with MathML, the TeX
        # annotation, and aria-hidden visual HTML side by side.  Reading all
        # three representations would turn `10^5` into `1051 ... 105`.
        self._katex_depth = 0
        self._annotation_depth = 0
        self._annotation: list[str] = []

    def _flush_block(self) -> None:
        raw = "".join(self.block)
        if self.block_tag == "pre":
            # Preserve rows in input-format blocks.  Collapsing all
            # whitespace here would turn `1 k x` and `2 k` into one row and
            # make finite query-tag extraction impossible.
            text = re.sub(r"[ \t\r\f\v]+", " ", raw)
            text = re.sub(r"\n[ \t]*", "\n", text).strip()
        else:
            text = re.sub(r"\s+", " ", raw).strip()
        if text:
            self.sections.append((self.section, self.block_tag or "", text))
        self.block = []
        self.block_tag = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._katex_depth:
            if self._annotation_depth:
                self._annotation_depth += 1
            elif tag == "annotation":
                self._annotation_depth = 1
                self._annotation = []
            else:
                self._katex_depth += 1
            return

        class_value = next((value for key, value in attrs if key == "class"), None)
        if class_value and any(part.startswith("katex") for part in class_value.split()):
            self._katex_depth = 1
            return

        if tag in self._HEADING_TAGS:
            self._flush_block()
            self.heading_tag = tag
            self.heading = []
        elif tag == "sup" and self.block_tag is not None:
            self.block.append("^{")
        elif tag in self._BLOCK_TAGS and self.block_tag is None and self.heading_tag is None:
            self._flush_block()
            self.block_tag = tag
            self.block = []

    def handle_endtag(self, tag: str) -> None:
        if self._annotation_depth:
            if tag == "annotation" and self._annotation_depth == 1:
                value = "".join(self._annotation).strip()
                if value:
                    self._append_math(value)
                self._annotation = []
                self._annotation_depth = 0
            else:
                self._annotation_depth -= 1
            return
        if self._katex_depth:
            self._katex_depth -= 1
            return

        if self.heading_tag == tag:
            heading = re.sub(r"\s+", " ", "".join(self.heading)).strip()
            self.section = heading
            self.heading_tag = None
            self.heading = []
        elif tag == "sup" and self.block_tag is not None:
            self.block.append("}")
        elif self.block_tag == tag:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._annotation_depth:
            self._annotation.append(data)
        elif self._katex_depth:
            return
        elif self.heading_tag is not None:
            self.heading.append(data)
        elif self.block_tag is not None:
            self.block.append(data)

    def _append_math(self, value: str) -> None:
        # Surround formulas with spaces so adjacent prose and two formulas do
        # not become one identifier after HTML parsing.
        value = f" {value} "
        if self.heading_tag is not None:
            self.heading.append(value)
        elif self.block_tag is not None:
            self.block.append(value)

    def finalize(self) -> list[tuple[str, str, str]]:
        self._flush_block()
        return self.sections

def normalize_math(text: str) -> str:
    text = text.replace("−", "-").replace("–", "-").replace("≤", "<=").replace("≥", ">=")
    text = text.replace("、", ",")
    # Match whole TeX commands: \\le must not corrupt \\left.
    text = re.sub(r"\\(?:leq|le)(?![A-Za-z])", "<=", text)
    text = re.sub(r"\\(?:geq|ge)(?![A-Za-z])", ">=", text)
    text = re.sub(r"\\lt(?![A-Za-z])", "<", text)
    text = re.sub(r"\\gt(?![A-Za-z])", ">", text)
    text = text.replace("\\lvert", "|").replace("\\rvert", "|").replace("\\vert", "|")
    text = text.replace("×", "*").replace("\\times", "*").replace("\\cdot", "*")
    text = text.replace("\\in", " in ")
    text = text.replace("\\,", " ").replace("\\;", " ").replace("\\:", " ")
    text = text.replace("\\ ", " ").replace("\\quad", " ")
    text = re.sub(r"\^\s*\{\s*([^{}]+)\s*\}", r"^\1", text)
    text = re.sub(r"\{([^{}]+)\}", r"\1", text)
    # AtCoder's MathJax text often separates a subscript into three text
    # nodes (`A _ i`).  Join it before matching identifiers so that
    # `0 <= A_i <= 1e9` is not mistaken for a range on `A` or `i`.
    text = re.sub(r"([A-Za-z][A-Za-z0-9]*)\s*_\s*([A-Za-z0-9]+)", r"\1_\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def integer_expression(value: str) -> int | None:
    value = normalize_math(value).replace(" ", "")
    terms = value.split("*")
    if not terms or any(not term for term in terms):
        return None
    result = 1
    try:
        for term in terms:
            match = re.fullmatch(r"([+-]?\d+)(?:(?:\^|[eE])([+-]?\d+))?", term)
            if not match:
                return None
            base = int(match.group(1))
            exponent_text = match.group(2)
            if exponent_text is None:
                term_value = base
            else:
                exponent = int(exponent_text)
                if exponent < 0 or abs(exponent) > 18:
                    return None
                if "e" in term.casefold():
                    term_value = base * 10**exponent
                else:
                    term_value = base**exponent
            result *= term_value
        return result
    except (OverflowError, ValueError):
        return None


@dataclass(frozen=True)
class Read:
    names: tuple[str, ...]
    types: tuple[str, ...]
    size: tuple[str, ...] = ()
    vertical: bool = False
    width: str = ""  # A packed character grid consumes one word per row.
    literal: str = ""  # Preserve the spelling of a number that would lose precision.
    binary: bool = False
    choices: str = ""  # A tagged row with a single explicitly enumerated character.

    def source(self) -> str:
        fields = ", ".join(self.names)
        if self.types == ("line",):
            return fields + ' := input<str>(mode="line")'
        kinds = tuple("str" if t == "char" else t for t in self.types)
        if not self.size and set(kinds) == {"ll"}:
            return fields + " := input"
        if not self.size and set(kinds) == {"str"}:
            return fields + " := input<str>"
        return f"{fields} := input<{', '.join(kinds)}>({', '.join(self.size)})"

    def describe(self) -> str:
        if self.types == ("line",):
            return f"{self.names[0]}（空白を含めて1行）"
        if self.literal:
            return f"{self.names[0]}（{self.literal}を丸めず文字列のまま読みます）"
        kinds = [{"ll": "整数", "str": "文字列", "char": "1文字"}[t] for t in self.types]
        fields = "、".join(f"{name}（{kind}）" for name, kind in zip(self.names, kinds))
        if not self.size:
            return fields
        if self.width and self.vertical:
            return f"{self.names[0]}（{self.size[0]}行、各行{self.width}文字）"
        if len(self.size) == 2:
            return f"{self.names[0]}（{self.size[0]}行 × {self.size[1]}列の整数）"
        unit = "行" if self.vertical else "個"
        return f"{fields}を{self.size[0]}{unit}"


@dataclass(frozen=True)
class Repeat:
    """Each iteration owns its inputs. Empty tagged variants read just the tag."""
    count: str
    body: tuple[Read, ...] = ()
    variants: tuple[tuple[str, Read | None], ...] = ()
    inline: bool = False
    triangle: bool = False  # Strict upper triangle, starting with row 1.
    lower_triangle: bool = False  # Diagonal included, starting at index 0.

    def source(self) -> str:
        header = (f"for row_index in range(1, {self.count})" if self.triangle
                  else f"for row_index in range({self.count})" if self.lower_triangle
                  else f"for _ in range({self.count})")
        lines = [header]
        if self.variants:
            lines.append("    query_type := input")
            for tag, payload in self.variants:
                if payload:
                    lines.extend([f"    if query_type == {tag}", "        " + payload.source()])
        else:
            lines.extend("    " + item.source() for item in self.body)
        return "\n".join(lines)

    def describe(self) -> str:
        if self.variants:
            kinds = "、".join(tag + " は " + (r.describe() if r else "追加の値なし")
                              for tag, r in self.variants)
            return f"クエリを{self.count}件。先頭の整数で分けます。{kinds}"
        if self.triangle:
            return f"{self.body[0].names[0]} の上三角部分を1行ずつ、{self.count} - 1 個から1個まで読みます"
        if self.lower_triangle:
            return f"{self.body[0].names[0]} の対角を含む下三角部分を1行ずつ、1個から{self.count}個まで読みます"
        return f"{self.count}回繰り返します。" + "、".join(r.describe() for r in self.body)


@dataclass(frozen=True)
class Plan:
    reads: tuple[Read | Repeat, ...] = ()
    reason: str = ""
    review: tuple[str, ...] = ()

    @property
    def status(self) -> str:
        return ("prefix" if self.reason else "full") if self.reads else "none"

    @property
    def code(self) -> str:
        return "".join(row.source() + "\n" for row in self.reads)

    @property
    def automatic(self) -> bool:
        return self.status == "full" and not self.review and not any(
            isinstance(r, Read) and r.literal for r in self.reads)

    def referenced_code(self, revision: str) -> str:
        """Distinguish unpublished practice extensions from the pinned reader."""
        if not self.reads:
            return ""
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("入力生成器の公開コミットを確認できません")
        label = "local practice candidate, base " if self.review else ""
        return self.code + f"// Input: {label}https://github.com/facedolid/kuma-converter/blob/{revision}/kuma_input.py\n"

    def preview(self) -> dict:
        return dict(status=self.status, reason=self.reason, code=self.code,
                    rows=[*self.review, *(row.describe() for row in self.reads)])


class _Sections(_StatementSectionParser):
    """Keep physical rows, TeX annotations and subscript boundaries."""
    _var_start = None

    def handle_starttag(self, tag, attrs):
        if not self._katex_depth and self.block_tag:
            if tag == "br":
                self.block.append("\n")
            elif tag == "sub":
                self.block.append("_{")
            elif tag == "var" and self.block_tag == "pre":
                self._var_start = len(self.block)
        super().handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        # Spaces *inside* one TeX formula are not separators. Preserve spaces
        # between distinct <var> elements, and explicit \quad etc. inside one.
        if tag == "var" and self._var_start is not None and not self._katex_depth:
            math = "".join(self.block[self._var_start:])
            if (self.block_tag == "pre" and "\n" not in math and len(math) < 2048
                    and re.match(r"\s*[A-Za-z](?:_\{[^}]*,|\[[\w-]+\]\[)", math)
                    and max(math.count("_{"), math.count("][")) >= 2):
                self.block[self._var_start:] = [re.sub(r"[ \t]+", "", math)]
            self._var_start = None
        if tag == "sub" and self.block_tag and not self._katex_depth:
            self.block.append("}")
        super().handle_endtag(tag)

    def _append_math(self, value):
        if self.block_tag == "pre":
            self.block.append(value)
        else:
            super()._append_math(value)


def _format(line: str) -> str:
    line = line.replace("−", "-").replace("…", "...").replace("⋯", "...").replace("⋮", ":")
    line = re.sub(r"\\vdots\b", ":", line)
    # Adjacent <var>\ldots</var><var>A_{1,N}</var> in a packed grid has
    # no text separator. Only a subscripted identifier may follow directly.
    line = re.sub(r"\\(?:ldots|cdots|dotsc|dots)(?=[A-Za-z]\s*[_\[]|[^A-Za-z]|$)", "...", line)
    # Prefix multi-letter math names so even a language keyword cannot become code.
    line = re.sub(r"\\(?:mathrm|mathit)\{([A-Za-z]{2,12})\}",
                  lambda m: "v_" + m[1] if m[1].lower() not in _LABELS else m[0], line)
    line = re.sub(r"([A-Za-z])\[([0-9A-Za-z-]+)\]\[([0-9A-Za-z-]+)\]", r"\1_{\2,\3}", line)
    line = re.sub(r"\\(?:qquad|quad|[,;: ])", " ", line)
    line = re.sub(r"\s*_\s*", "_", line)
    line = re.sub(r"_\{([^{}]+)\}", lambda m: "_" + re.sub(r"\s", "", m[1]), line)
    return " ".join(line.split())


# Only the following closed grammar can become a binding or dimension.
_NAME = r"(?:[A-Za-z]|v_[A-Za-z]{2,12})"
_SUB = r"(?:[A-Za-z](?:-1|\+[1A-Za-z])?|2\^[A-Za-z](?:-1)?|[0-9]{1,6})"
_CELL = re.compile(rf"({_NAME})_({_SUB})(?:,({_SUB}))?")
_FACT = r"[A-Za-z](?:_(?:[ijk](?:,[ijk])?|[1-9](?:,[ijk])?))?"
_SUBJECT = re.compile(_FACT)
_ALL = r"(?:すべて|全て)"
_NUMBER = re.compile(r"(\d+)(?:(\^|[eE])([+-]?\d+))?")
_LABELS = {"case", "test", "testcase", "query"}
_DECIMAL = re.compile(r"十進法で小数点以下たかだか(?:[1-9]|1[0-8])桁の実数として与えられる")
_PLACEHOLDER = re.compile(
    r"(?P<wrap>\\(?:operatorname|mathrm|text|textrm|texttt|rm)\{|\{\\rm )?"
    r"(?P<label>query|test(?:case)?|case|クエリ|ケース)(?(wrap)\})_(?P<index>[12A-Za-z])", re.I)


def _too_large(text: str, limit: int) -> bool:
    product, end = 1, 0
    for number in _NUMBER.finditer(text):
        base, op, exponent = number.groups("")
        if len(base) > 19 or len(exponent) > 3:
            return True
        power = int(exponent or "1")
        if not 0 <= power <= 63:
            return True
        value = int(base) ** power if op == "^" else int(base) * (10**power if op else 1)
        product = product * value if text[end:number.start()] == "*" else value
        end = number.end()
        if product > limit:
            return True
    return False


def _string_kind(predicate: str) -> str:
    if re.search(r"空白|スペース|空文字|長さ(?:が|は)?0(?!\d)|(?<!\d)0文字|改行|空でも|空である",
                 predicate.replace("空白を含まない", "")):
        return "unknown"
    return "str"


def _subjects(text: str) -> list[str]:
    """Consume an index pair before treating a comma as a list delimiter."""
    fields, offset = [], 0
    while offset < len(text):
        match = _SUBJECT.match(text, offset)
        if not match:
            return []
        fields.append(match[0])
        offset = match.end()
        if offset == len(text):
            return fields
        if text[offset] not in ",と・":
            return []
        offset += 1
    return []


def _bounds(limits: list[str]) -> dict:
    """Collect independent numeric bounds, including comparisons shared by N,M."""
    ranges = {}
    for line in limits:
        parts = re.split(r"(<=?|>=?)", line.rstrip("。"))
        for left, op, right in zip(parts[::2], parts[1::2], parts[2::2]):
            if op.startswith(">"):
                left, right = right, left
            for name in _subjects(left):
                upper = integer_expression(right)
                if upper is None and _too_large(right, 2**31 - 1):
                    upper = 2**31 + 1  # Still out of bounds for a strict comparison.
                if upper is not None:
                    pair = ranges.setdefault(name, [None, None])
                    hi = upper - int(len(op) == 1)
                    pair[1] = hi if pair[1] is None else min(hi, pair[1])
            for name in _subjects(right):
                lower = integer_expression(left)
                if lower is not None:
                    pair = ranges.setdefault(name, [None, None])
                    lo = lower + int(len(op) == 1)
                    pair[0] = lo if pair[0] is None else max(lo, pair[0])
    return ranges


def _in_range(name, bounds):
    lo, hi = bounds.get(name, (None, None))
    return ((lo is None or 0 <= lo < 2**31) and (hi is None or 0 <= hi < 2**31)
            and (lo is None or hi is None or lo <= hi))


def _size(expr, counts, bounds):
    """Translate a checked dimension to Kuma. No general expression evaluation."""
    if expr.isdigit() and 0 < int(expr) < 10**6:
        return str(int(expr))
    match = re.fullmatch(r"(2\^)?([A-Za-z](?:_[1-9])?)(-1|\+[A-Za-z1])?", expr)
    if not match or match[2] not in counts:
        return None
    power, name, change = match.groups()
    lo, hi = bounds.get(name, (None, None))
    if not _in_range(name, bounds):
        return None
    if power:
        if change or lo is None or hi is None or not 0 <= lo <= hi <= 30:
            return None
        return "1 << " + name
    if change == "-1":
        return name + " - 1" if lo is None or lo >= 1 else None
    if change:
        add = change[1]
        other = (1, 1) if add == "1" else bounds.get(add) if add in counts else None
        if not other or None in (lo, hi, *other) or not _in_range(add, bounds) or hi + other[1] >= 2**31:
            return None
        return name + " + " + add
    return name


def _facts(lines: list[str], review=False):
    """Collect positive type statements, without inferring a type from a name."""
    facts, widths = {}, {}
    all_int = numeric_int = False
    numeric = set()

    def mark(key, kind):
        if re.fullmatch(r"[A-Za-z]_[1-9](?:,[ijk])?", key):
            name, _, index = key.partition(",")
            facts.setdefault((name, int(bool(index))), set()).add(kind)
            return
        name, _, index = key.partition("_")
        rank = index.count(",") + 1 if index else 0
        facts.setdefault((name, rank), set()).add(kind)

    for line in lines:
        norm = normalize_math(line).strip().rstrip("。")
        text = re.sub(r"\s+", "", norm).replace("，", ",")
        text = re.sub(r"[(（]1<=?[ijk]<=?[A-Za-z](?:-1)?(?:,1<=?[ijk]<=?[A-Za-z])?[)）]$", "", text)
        text = re.sub(r"([A-Za-z])\[i\]\[j\]", r"\1_i,j", text)
        if review:
            text = text.replace("入力値は", "入力は").replace("および", ",")
            text = text.replace("入力に含まれる数値は", "入力される数値は")
            text = re.sub(r"\(1<=?[ijk]<=?\d{1,6}(?:,1<=?[ijk]<=?\d{1,6})?\)$", "", text)
            enum = re.fullmatch(r"(.+?)in\\lbrace(-?[0-9]+(?:,-?[0-9]+)+)\\rbrace", text)
            if enum:
                for key in _subjects(enum[1]):
                    mark(key, "ll")
                continue
            ordered = re.fullmatch(r"[0-9]+<([A-Za-z])_1<\1_2<\\(?:ldots|cdots|dots)<\1_[A-Z]<=?[0-9^*]+", text)
            if ordered:
                numeric.add(ordered[1] + "_i")
        if re.fullmatch(rf"(?:入力(?:される値|で与えられる値)?|与えられる入力)は{_ALL}は?整数(?:である)?", text) or re.fullmatch(
                r"All (?:input values|values in (?:the )?input) are integers\.?", norm, re.I):
            all_int = True
            continue
        if re.fullmatch(rf"(?:入力される|与えられる)数値は{_ALL}整数(?:である)?", text):
            numeric_int = True
            continue
        # "All numbers" excludes string fields. Only use it with numeric bounds.
        if "<" in text or ">" in text:
            for field in re.split(r"<=?|>=?", text):
                numeric.update(_subjects(field))
        equal_chars = re.fullmatch(r"([A-Za-z]_i,j)=[.#A-Za-z]または\1=[.#A-Za-z]", text)
        if equal_chars:
            mark(equal_chars[1], "char")
        subjects, _, predicate = text.partition("は")
        subjects = re.sub(r"([A-Za-z])_1,\1_2,\\(?:ldots|cdots|dots),\1_[A-Z]$", r"\1_i", subjects)
        names = _subjects(subjects)
        if names and predicate:
            if re.search(r"(?:整数|実数|小数|文字列),?(?:または|又は|あるいは|もしくは|か)", predicate):
                for key in names:
                    mark(key, "unknown")
            elif re.fullmatch(rf"(?:{_ALL}|いずれも|ともに|共に)?(?:正の?|非負の|負の|.{{1,60}}(?:以上|以下|未満)の(?:相異なる)?|[0-9A-Za-z<>=^*+-]+を満たす)?(?:整数|偶数|奇数)(?:である)?", predicate):
                for key in names:
                    mark(key, "ll")
            elif review and re.fullmatch(r"(?:素数|[0-9^*]+以下の正整数|.{1,60}の長さ以下の正の整数)(?:である)?", predicate):
                for key in names:
                    mark(key, "ll")
            elif review and re.fullmatch(r"以下の各条件を満たす文字列長さ[1-9]\d*以上[1-9]\d*以下", predicate):
                for key in names:
                    mark(key, "str")
            elif review and re.fullmatch(r"\(1,2,\\(?:ldots|cdots|dots),[A-Z]\)の順列(?:である)?", predicate):
                for key in names:
                    mark(key + "_i", "ll")
            elif review and re.fullmatch(r"[.#A-Za-z<>^](?:,[.#A-Za-z<>^])+のいずれか(?:である)?", predicate):
                for key in names:
                    mark(key, "char")
            elif re.fullmatch(r"(?:正の|非負の|長さ.{1,20}の)?整数列(?:である)?", predicate):
                for key in names:
                    mark(key + "_i", "ll")
            elif re.fullmatch(r"(?:.*(?:文字列|正しい括弧列)|英[大小]文字(?:と数字)?(?:のみ)?からなる|[A-Za-z]{2,}(?:,[A-Za-z]{2,})+のいずれか)(?:である)?", predicate):
                for key in names:
                    mark(key, _string_kind(predicate))
                    length = re.search(r"長さ([A-Za-z]|[1-9][0-9]{0,5})の", predicate)
                    if length:
                        widths.setdefault(key[0], set()).add(length[1])
            elif re.fullmatch(r"(?:全て|すべて|いずれも)?(?:英[大小]文字(?:(?:もしくは|または)英[大小]文字)?|[.#A-Za-z](?:(?:または|もしくは|か)[.#A-Za-z])+|[.#A-Za-z](?:,[.#A-Za-z])+のいずれか(?:の文字)?)(?:である)?", predicate):
                for key in names:
                    mark(key, "char")
            elif _DECIMAL.fullmatch(predicate):
                for key in names:
                    mark(key, "decimal")
            elif re.search(r"実数|小数|文字列|整数ではない|空白を含む|空文字", predicate):
                for key in names:
                    mark(key, "unknown")
        en = re.fullmatch(rf"({_FACT}(?:(?:, | and ){_FACT})*) (?:is|are) (?:an? )?(integer|(?:.* )?string)s?\.?", norm)
        if en:
            kind = "ll" if en[2] == "integer" else "str"
            if re.search(r"space|\b(?:empty|integer or|number or|length (?:0|zero))\b", en[2], re.I):
                kind = "unknown"
            for key in re.split(r", | and ", en[1]):
                mark(key, kind)
    if numeric_int:
        for key in numeric:
            mark(key, "ll")
    return all_int, facts, widths


def _extent(start: str, last: str):
    """Inclusive, explicitly indexed ranges. Require two anchors for offsets."""
    if start == "1":
        return last if last != "0" else None
    if start == "2" and re.fullmatch("[A-Za-z]", last):
        return last + "-1"
    if start == "0":
        if re.fullmatch(r"(?:2\^)?[A-Za-z]-1", last):
            return last[:-2]
        if re.fullmatch("[A-Za-z]", last):
            return last + "+1"
    return None


def _horizontal(line: str):
    packed = " " not in line
    if packed:
        line = re.sub(r"(?<=\d)(?=[A-Za-z]_)", " ", line.replace("...", " ... "))
    parts = line.split()
    dotted = "..." in parts
    if dotted:
        if len(parts) < 3 or parts[-2] != "..." or parts.count("...") != 1:
            return None
        parts.pop(-2)
    matches = [_CELL.fullmatch(word) for word in parts]
    if len(matches) < 2 or not all(matches):
        return None
    cells = [m.groups() for m in matches]
    name, row, col = cells[0]
    if any(k != name or (j is None) != (col is None) or (col and i != row)
           for k, i, j in cells):
        return None
    axis = 2 if col else 1
    start, last = cells[0][axis], cells[-1][axis]
    if start not in ("0", "1", "2") or (start != "1" and len(cells) < 3):
        return None
    if any(c[axis] != str(i) for i, c in enumerate(cells[:-1], int(start))):
        return None
    if not dotted and (start != "1" or last != str(len(cells))):
        return None
    if last.isdigit() and int(last) < len(cells):
        return None
    width = _extent(start, last)
    if not width or packed and not col:
        return None
    return name, row if col else None, width, packed


def _group(lines: list[str], pos: int, review=False):
    """Return names, rank, dimensions, vertical, packed, next physical row."""
    line = lines[pos]
    words = line.split()
    if words and all(re.fullmatch(_NAME, word) for word in words):
        return tuple(words), 0, (), False, False, pos + 1
    # Several scalar labels, e.g. S_X S_Y or N c_1 c_2. A single x_i
    # must not become a scalar when its remaining rows are missing.
    labels = [w for w in words if not re.fullmatch(_NAME, w)]
    if (2 <= len(labels) <= 8 and all(re.fullmatch(r"[A-Za-z]_[A-Zxy]", w) for w in labels)
            and all(sum(v[0] == w[0] for v in labels) >= 2 for w in labels)):
        return tuple(words), 0, (), False, False, pos + 1
    if (len(words) == 3 and re.fullmatch(_NAME, words[0]) and re.fullmatch(r"[A-Za-z]_1", words[1])
            and words[2] == words[1][0] + "_2"):
        return tuple(words), 0, (), False, False, pos + 1
    if (review and 4 <= len(words) <= 8 and re.fullmatch(_NAME, words[0])
            and re.fullmatch(r"[A-Za-z]_1", words[1])
            and words[1:] == [f"{words[1][0]}_{i}" for i in range(1, len(words))]):
        return tuple(words), 0, (), False, False, pos + 1
    first = _horizontal(line)
    if first and first[1] is None:
        return (first[0],), 1, (first[2],), False, False, pos + 1

    def record(row):
        if first:
            matrix = _horizontal(row)
            if matrix and (matrix[0], *matrix[2:]) == (first[0], *first[2:]):
                return (matrix[0],), matrix[1]
        else:
            cells = [_CELL.fullmatch(token) for token in row.split()]
            if cells and all(cells) and all(m[2] == cells[0][2] for m in cells):
                if all(not m[3] for m in cells):
                    return tuple(m[1] for m in cells), cells[0][2]
                if all(m[3] in ("1", "2") for m in cells) and len({m[1] for m in cells}) > 1:
                    return tuple(m[1] + "_" + m[3] for m in cells), cells[0][2]
        return None

    begin = record(line)
    starts = ("0", "1") if first else ("1", "2") if review else ("1",)
    if not begin or begin[1] not in starts:
        return None
    names, start = begin
    end = pos + 1
    while end < len(lines) and record(lines[end]) == (names, str(end - pos + int(start))):
        end += 1
    if end < len(lines) and re.fullmatch(r"(?::|\.\.\.)(?: (?:[:]|\.{3}|\\ddots))*", lines[end]):
        last = record(lines[end + 1]) if end + 1 < len(lines) else None
        if not last or last[0] != names or (last[1].isdigit() and int(last[1]) <= end - pos):
            return None
        count = _extent(start, last[1])
        if not count or (start != "1" and end - pos < 2):
            return None
        end += 2
    elif end - pos >= 2 and start == "1":
        count = str(end - pos)
    else:
        return None
    if first:
        return names, 2, (count, first[2]), True, first[3], end
    return names, 1, (count,), True, False, end


def _ragged(lines, pos, review=False):
    """A repeated record ends in a vector sized by one of its own columns."""
    if pos + 4 > len(lines):
        return None
    first = lines[pos].split()
    head = []
    for field in first:
        if not re.fullmatch(r"[A-Za-z]_1", field):
            break
        head.append(field[0])
    if not 1 <= len(head) <= 8:
        return None
    inline = len(first) != len(head)
    span = 1 if inline else 2
    end = pos + 3 * span + 1
    if end > len(lines) or lines[pos + 2 * span] not in (":", "..."):
        return None
    tail = first[len(head)] if inline else lines[pos + 1].split()[0]
    last = lines[end - span].split()[0]
    if not re.fullmatch(r"[A-Za-z]_1,1", tail) or not re.fullmatch(r"[A-Za-z]_[A-Za-z]", last):
        return None
    name, bound = tail[0], last[2]
    second = f" {name}_1,2" in (lines[pos] if inline else lines[pos + 1])
    if not second and not review:
        return None
    width = lines[pos + span - 1].rsplit(",", 1)[-1]
    fixed = width if review and re.fullmatch("[A-Za-z]", width) else ""
    def record(i):
        start = " ".join(f"{key}_{i}" for key in head)
        last_col = fixed or f"{head[-1]}_{i}"
        seq = f"{name}_{i},1" + (f" {name}_{i},2" if second else "") + f" ... {name}_{i},{last_col}"
        return [start + " " + seq] if inline else [start, seq]
    if (len(set(head + [name])) != len(head) + 1 or
            lines[pos:end] != record("1") + record("2") + [lines[pos + 2 * span]] + record(bound)):
        return None
    return tuple(head), name, bound, inline, end, fixed


def _triangle(lines, pos, review=False):
    """Match every anchor including the diagonal convention and the final subscript."""
    if pos + 4 > len(lines):
        return None
    if review:
        start = re.fullmatch(r"([A-Za-z])_1,1", lines[pos])
        end = re.fullmatch(r"([A-Za-z])_([A-Za-z]),1 \1_\2,2 \.\.\. \1_\2,\2", lines[pos + 3])
        if (start and end and start[1] == end[1] and lines[pos + 2] in (":", "...")
                and lines[pos + 1] == f"{end[1]}_2,1 {end[1]}_2,2"):
            return end[1], end[2], True
    last = re.fullmatch(r"([A-Za-z])_([A-Za-z])-1,\2", lines[pos + 3])
    if not last:
        return None
    a, n = last.groups()
    if lines[pos:pos + 3] == [f"{a}_1,2 {a}_1,3 ... {a}_1,{n}", f"{a}_2,3 ... {a}_2,{n}", ":"]:
        return a, n, False
    return None


def _numbered(lines, pos):
    """A scalar and columns with the same fixed first subscript, e.g. N_1, u_{1,i}."""
    key = lines[pos]
    if pos + 4 > len(lines) or not re.fullmatch(r"[A-Za-z]_[1-9]", key) or lines[pos + 2] != ":":
        return None
    index = key[-1]
    cells = lines[pos + 1].split()
    if not 1 <= len(cells) <= 8 or not all(re.fullmatch(rf"[A-Za-z]_{index},1", c) for c in cells):
        return None
    fields = tuple(c[:-2] for c in cells)
    if lines[pos + 3] == " ".join(f"{name},{key}-1" for name in fields):
        return key, fields
    return None


def _repeat_header(lines, prose):
    """Recognize only a complete numbered suffix, never an arbitrary extra <pre>."""
    if len(lines) == 1 and re.fullmatch("[A-Za-z]", lines[0]):
        if any(re.search(rf"(?:^|,){lines[0]}個のテストケースが続く。これらはそれぞれ以下の形式で与えられる", s)
               for s in prose):
            return len(lines), "case", lines[0]
    for pos, line in enumerate(lines):
        first = _PLACEHOLDER.fullmatch(line)
        if not first or first["index"] != "1":
            continue
        label = first["label"].lower()
        entries = lines[pos:]
        if len(entries) not in (3, 4) or entries[-2] not in (":", "..."):
            return pos, "", ""
        last = _PLACEHOLDER.fullmatch(entries[-1])
        if (not last or last["label"].lower() != label or not last["index"].isalpha()
                or (len(entries) == 4 and entries[1] != line[:-1] + "2")):
            return pos, "", ""
        kind = "query" if label in ("query", "クエリ") else "case"
        return pos, kind, last["index"]
    return None


def _evidence(lines, widths, review=False):
    """An explicit row count or string length is integral. A range alone isn't."""
    sizes = set()
    pos = 0
    while pos < len(lines):
        group = _group(lines, pos, review)
        if not group:
            break
        names, rank, dims, _, _, pos = group
        sizes.update(d for d in dims if re.fullmatch("[A-Za-z]", d))
        if rank <= 1:
            for name in names:
                sizes.update(widths.get(name, ()))
    return sizes


class _Layout:
    def __init__(self, constraints, limits, bounds, review=False):
        self.all_int, self.facts, self.widths = _facts(constraints, review)
        self.limits = limits
        self.bounds = bounds
        self.literals = {}
        self.review = review
        self.notes = []
        self.binary = set()

    def candidate(self, name, rank, known):
        """Try a single reviewable interpretation. Never infer from sample values."""
        key = name + ("", "_i", "_i,j")[rank]
        if not re.fullmatch("[A-Za-z]", name):
            return known
        if known == {"ll", "str"} and self.all_int and rank == 0 and self.facts.get((name, 0)) == {"str"}:
            if any(re.fullmatch(rf"{name}は0(?:と|,)1(?:のみ)?からなる長さ[A-Za-z]の文字列(?:である)?", c)
                   for c in self.limits):
                self.notes.append(f"{name} は整数指定と文字列指定が重なります。先頭の0を保つ文字列として読みます")
                self.binary.add(name)
                return {"str"}
        if known or key not in self.bounds:
            return known
        lo, hi = self.bounds[key]
        # An explicit integer endpoint on each side, or a named upper bound.
        # Do not treat a bare name, a fraction or an arbitrary inequality as a type.
        named = any(re.fullmatch(rf"[0-9]+<=?{_FACT}(?:,{_FACT})*<=?[A-Za-z]", c)
                    and key in _subjects(re.split(r"<=?", c)[1]) for c in self.limits)
        cardinal = rank == 0 and any(re.search(rf"(?<![A-Za-z_]){name}個(?:以上|以下|の)", c)
                                     for c in self.limits)
        summed = rank == 1 and lo is not None and lo >= 0 and any(
            re.fullmatch(rf"(?:\\displaystyle)?\\sum_i=1\^[A-Za-z]{key}<=?[0-9^*]+", c) for c in self.limits)
        if lo is None or (hi is None and not (named or cardinal or summed)) or (hi is not None and hi < lo):
            return known
        self.notes.append(f"{key} の型は未指定です。整数として読めるか確認してください")
        return {"ll"}

    def types(self, fields, rank, packed=False, *, row_vector=False):
        result = []
        for name in fields:
            known = self.facts.get((name, rank), set()) | ({"ll"} if self.all_int else set())
            if self.review and not packed:
                known = self.candidate(name, rank, known)
            if len(known) != 1 or not known <= {"ll", "str", "char"}:
                if not known and (name if rank == 0 else name + "_i") in self.bounds:
                    raise ValueError(f"{name} は数値の範囲だけでは型を確定できません")
                why = "型の指定が矛盾しています" if len(known) > 1 else "型を確定できません"
                raise ValueError(f"{name} の{why}")
            kind = next(iter(known))
            if packed and kind != "char":
                raise ValueError(f"{name} の各マスが1文字か確認できません")
            if rank == 2 and not packed and kind != "ll" and not (self.review and row_vector):
                raise ValueError("行列の型を確定できません")
            if kind == "str":
                lengths = [rf"\|{name}\|", *self.widths.get(name, ())]
                if any(re.search(rf"(?<!\d)0<={length}(?![A-Za-z0-9_])|{length}>=0(?!\d)", c)
                       for length in lengths for c in self.limits):
                    raise ValueError(f"{name} は空文字列の可能性があります")
            result.append("str" if packed else kind)
        return tuple(result)

    def rows(self, lines, names, counts):
        """Yield complete units only. An unresolved loop never leaves a partial body."""
        def fresh(fields):
            if len(fields) > 8 or len(set(fields)) != len(fields) or names.intersection(fields):
                raise ValueError("変数名が重複しているか列数が多すぎます")
            names.update(fields)

        def size(d):
            value = _size(d, counts, self.bounds)
            if value is None:
                raise ValueError(f"要素数 {d} を固定版で安全に扱えるか確認できません")
            return value

        pos = 0
        while pos < len(lines):
            if lines[pos] in self.literals:
                name = lines[pos]
                fresh((name, name + "_text"))
                yield Read((name + "_text",), ("str",), literal=self.literals[name])
                pos += 1
                continue
            pair = re.fullmatch(r"([A-Za-z])_1\1_2", lines[pos])
            if pair:
                name = pair[1]
                fresh((name,))
                if self.all_int or any(self.facts.get((name + suffix, 0)) != {"char"} for suffix in ("_1", "_2")):
                    raise ValueError(f"{name} の連結された2文字を確認できません")
                yield Read((name,), ("str",), width="2")
                pos += 1
                continue
            numbered = _numbered(lines, pos)
            if numbered:
                key, fields = numbered
                fresh((key,))
                fresh(fields)
                if self.types((key,), 0) != ("ll",):
                    raise ValueError("添字付きの個数を確認できません")
                counts.add(key)
                yield Read((key,), ("ll",))
                yield Read(fields, self.types(fields, 1), (size(key + "-1"),), True)
                pos += 4
                continue
            triangle = _triangle(lines, pos, self.review)
            if triangle:
                name, bound, lower = triangle
                fresh((name,))
                size(bound if lower else bound + "-1")
                width = "row_index + 1" if lower else bound + " - row_index"
                yield Repeat(bound, (Read((name,), self.types((name,), 2), (width,)),),
                             triangle=not lower, lower_triangle=lower)
                pos += 4
                continue
            ragged = _ragged(lines, pos, self.review)
            if ragged:
                head, name, bound, inline, pos, fixed = ragged
                if names.intersection((*head, name)):
                    raise ValueError("可変長の行と外側で変数名が重複しています")
                prefix = Read(head, self.types(head, 1))
                if not fixed and (prefix.types[-1] != "ll" or not _in_range(head[-1] + "_i", self.bounds)):
                    raise ValueError("行ごとの要素数を確認できません")
                values = Read((name,), self.types((name,), 2, row_vector=True), (size(fixed) if fixed else head[-1],))
                yield Repeat(size(bound), (prefix, values), inline=inline)
                continue
            parsed = _group(lines, pos, self.review)
            if not parsed:
                raise ValueError(f"入力形式の {pos+1} 行目以降は未対応です")
            fields, rank, dims, vertical, packed, pos = parsed
            fresh(fields)
            sizes = tuple(size(d) for d in dims)
            kinds = self.types(fields, rank, packed)
            width = sizes[1] if packed else ""
            if rank <= 1 and kinds == ("str",) and fields[0] in self.widths:
                options = self.widths[fields[0]]
                if len(options) != 1:
                    raise ValueError("文字列の長さを確定できません")
                length = next(iter(options))
                if length in counts or length.isdigit():
                    width = length
            if rank == 0:
                counts.update(name for name, kind in zip(fields, kinds) if kind == "ll")
            binary = self.binary.intersection(fields)
            if binary and (len(fields) != 1 or not width):
                raise ValueError("0と1の文字列の長さを確認できません")
            yield Read(fields, kinds, sizes[:1] if packed else sizes, vertical, width, binary=bool(binary))

    def queries(self, formats, count, constraints, names, prose):
        if not 1 <= len(formats) <= 8 or any(len(block) != 1 for block in formats):
            raise ValueError("クエリの行数を確定できません")
        if any(int(n) != len(formats) for p in prose for n in re.findall(r"(\d+)種類(?!目)", p)):
            raise ValueError("クエリの種類数と書式の数が一致しません")
        variants = []
        for i, block in enumerate(formats, 1):
            words = block[0].split()
            if len(formats) > 1 and (not words or words.pop(0) != str(i)):
                raise ValueError("クエリの番号と項目の対応を確定できません")
            if len(words) > 8 or not all(re.fullmatch(r"[A-Za-z](?:_i)?", w) for w in words):
                raise ValueError("クエリに未対応の項目があります")
            fields = tuple(w[0] for w in words)
            if len(set(fields)) != len(words) or names.intersection(fields):
                raise ValueError("クエリの変数名が重複しています")
            # A statement for type 2 must never be used as evidence for type 1.
            scoped = list(constraints)
            for line in self.limits:
                m = re.fullmatch(rf"(?:全て|すべて)の(?:{i}種類目の)?クエリについて,(.+)", line.rstrip("。"))
                if m:
                    scoped.append(m[1].split("であり,")[0])
                if self.review and line.startswith(f"{i}種類目のクエリにおいて"):
                    scoped.append(line.removeprefix(f"{i}種類目のクエリにおいて").removeprefix(","))
            # Numeric ranges outside this variant cannot establish the type of its fields.
            layout = _Layout(scoped, self.limits, {}, self.review)
            kinds = tuple(layout.types((w[0],), int(w.endswith("_i")))[0] for w in words)
            self.notes.extend(layout.notes)
            if len(formats) == 1:
                if not fields:
                    raise ValueError("クエリの項目がありません")
                return Read(fields, kinds, (count,), True)
            choices = ""
            if self.review and kinds == ("char",):
                options = {m[1].replace(",", "") for line in scoped
                           if (m := re.fullmatch(rf"{words[0]}は([A-Za-z](?:,[A-Za-z])+)のいずれか(?:である)?",
                                                 normalize_math(line).replace(" ", "").rstrip("。")))}
                if len(options) > 1:
                    raise ValueError("クエリの文字候補が一致しません")
                choices = next(iter(options), "")
            variants.append((str(i), Read(fields, kinds, choices=choices) if fields else None))
        return Repeat(count, variants=tuple(variants))


def infer(page: str, *, review: bool = False) -> Plan:
    """Use the tagged input/constraint blocks exclusively. Examples are vetoes only."""
    if len(page) > 2_000_000:
        return Plan(reason="ページが大きすぎます")
    parser = _Sections()
    parser.feed(page)
    parser.close()
    blocks = parser.finalize()
    language = ("入力", "制約") if any(h == "入力" for h, _, _ in blocks) else ("Input", "Constraints")
    raw = [v for h, t, v in blocks if h == language[0] and t == "pre"]
    prose = [normalize_math(v).replace(" ", "") for h, t, v in blocks if h == language[0] and t != "pre"]
    constraints = [v for h, _, v in blocks if h == language[1]]
    if any(h in ("入出力", "Input and Output") for h, _, _ in blocks) or any(
            re.search(r"インタラクティブ|対話型|interactive", v, re.I) for h, _, v in blocks if h in language):
        return Plan(reason="対話型・入出力混在の形式は対象外です")
    if any("入力は与えられない" in p for p in prose):
        return Plan(reason="入力のない問題です")
    if (not raw or len(raw) > 10 or sum(map(len, raw)) > 8192 or
            len(constraints) > 128 or any(len(c) > 2048 for c in constraints + prose)):
        return Plan(reason="入力形式を確認できません")
    formats = [[_format(line) for line in block.splitlines() if line.strip()] for block in raw]
    if any(not lines or any(not line for line in lines) for lines in formats):
        return Plan(reason="入力形式が空です")
    lines, *rest = formats
    limits = [normalize_math(c).replace(" ", "").rstrip("。") for c in constraints]
    if review:
        for block in formats:
            for i, line in enumerate(block):
                # A pair of adjacent cells establishes that the row is packed.
                if re.fullmatch(r"([A-Za-z])_([A-Za-z0-9]+),1\1_\2,2 *\.\.\. *\1_\2,[A-Za-z]", line):
                    block[i] = line.replace(" ", "")
    # Keep unrepresentable numeric tokens as text only for standalone scalar
    # rows, with an explicit declaration and confirmation. Never use them as sizes.
    scalars = set(lines) if not rest and all(re.fullmatch("[A-Za-z]", x) for x in lines) else set()
    large = set()
    for c in limits:
        match = re.fullmatch(r"1<=([A-Za-z])<=10\^([1-9][0-9]{1,5})", c)
        if match and int(match[2]) >= 19 and match[1] in scalars and match[1] + "は整数" in limits:
            large.add(match[1])
        elif _too_large(c, 2**63 - 1) or re.search(r"\^\{|\d+\^\d+\^|(?:\d{3,}|[2-9]\d|19)桁", c):
            return Plan(reason="整数の範囲を確認できません")
    bounds = _bounds(limits)
    layout = _Layout(constraints, limits, bounds, review)
    if review and len(lines) == 1 and scalars and not layout.all_int:
        name = lines[0]
        if not layout.facts.get((name, 0)) and any(
                re.fullmatch(rf"{name}は.{{1,96}}(?:名である|ハンドルネームのいずれかと等しい)", c)
                for c in limits):
            return Plan((Read((name,), ("line",)),), review=("確認が必要な候補です。名称を1行の文字列として読みます",))
    for name in scalars:
        kinds = layout.facts.get((name, 0))
        if name in large and kinds == {"ll"}:
            layout.literals[name] = "巨大な整数"
        elif kinds == {"decimal"} and not layout.all_int and f"0<{name}<1" in limits:
            layout.literals[name] = "十進小数"
    header = _repeat_header(lines, prose)
    if rest and not header:
        return Plan(reason="複数の入力形式を区別できません")
    end, kind, bound = header or (len(lines), "", "")
    # An explicit number of indexed rows or the exact length of a string
    # denotes a count. Bare upper/lower bounds cannot establish integral type.
    evidence = _evidence(lines[:end], layout.widths, review)
    if kind:
        evidence.add(bound)
    if kind == "case" and len(rest) == 1:
        evidence.update(_evidence(rest[0], layout.widths, review))
    for name in evidence:
        lower = bounds.get(name, (None, None))[0]
        if (lower is not None and lower >= 0) or (review and lower is None and name in bounds):
            layout.facts.setdefault((name, 0), set()).add("ll")
    reads, names, counts = [], set(), set()
    try:
        reads.extend(layout.rows(lines[:end], names, counts))
        if header:
            size = _size(bound, counts, bounds)
            if not kind or not size or not rest:
                raise ValueError("繰り返し回数と各回の書式を照合できません")
            if any(re.search(r"一例|例えば|たとえば|入力例|例として|こともある|forexample", p, re.I)
                   for p in prose):
                raise ValueError("例示された書式だけでは繰り返しの全体を確認できません")
            if kind == "case":
                if len(rest) != 1:
                    raise ValueError("テストケースの書式が複数あります")
                body = tuple(layout.rows(rest[0], names.copy(), counts.copy()))
                if not body or not all(isinstance(row, Read) for row in body):
                    raise ValueError("ケース内の入れ子の繰り返しを確認できません")
                reads.append(Repeat(size, body))
            else:
                reads.append(layout.queries(rest, size, constraints, names, prose))
    except ValueError as exc:
        return Plan(tuple(reads), str(exc))
    notes = ("確認が必要な入力候補です", *layout.notes) if review else ()
    return Plan(tuple(reads), review=notes)


def _dimension(expr, counts):
    if expr.isdigit():
        return int(expr)
    if expr in counts:
        return counts[expr]
    left, op, right = expr.split()
    value = int(right) if right.isdigit() else counts[right]
    if op == "<<" and left == "1" and 0 <= value <= 30:
        return 1 << value
    if op in ("+", "-"):
        return counts[left] + (value if op == "+" else -value)
    raise ValueError("invalid dimension")


def matches(plan: Plan, sample: str) -> bool:
    """Check physical rows, nested scopes and exact stopping position, with bounded work."""
    if not plan.reads or len(sample) > 131072:
        return False
    if isinstance(plan.reads[0], Read) and plan.reads[0].types == ("line",):
        return len(plan.reads) == 1 and len(sample.splitlines()) == 1 and bool(sample.strip())
    lines = iter(line.split() for line in sample.splitlines() if line.strip())
    counts = {}

    def consume(row, scope, fields=None):
        sizes = [_dimension(d, scope) for d in row.size]
        width = _dimension(row.width, scope) if row.width else None
        if any(d < 0 or d > 2**31-1 for d in sizes) or (width is not None and width < 1):
            return False
        height = sizes[0] if row.vertical else 1
        repeat = sizes[-1] if sizes and (not row.vertical or len(sizes) == 2) else 1
        if not height or not repeat:
            return not fields
        if height * repeat > len(sample) + 1:
            return False
        for _ in range(height):
            values = next(lines) if fields is None else fields
            if len(values) != repeat * len(row.types):
                return False
            for i, value in enumerate(values):
                kind = row.types[i % len(row.types)]
                if kind == "ll":
                    if not re.fullmatch(r"-?[0-9]{1,19}", value) or not -(2**63) <= int(value) < 2**63:
                        return False
                    if plan.review and str(int(value)) != value:
                        return False
                    if not row.size:
                        scope[row.names[i]] = int(value)
                elif kind == "char" and (len(value) != 1 or (row.choices and value not in row.choices)):
                    return False
                elif row.binary and not re.fullmatch("[01]+", value):
                    return False
                elif row.literal == "巨大な整数":
                    if not re.fullmatch("[1-9][0-9]*", value):
                        return False
                elif row.literal == "十進小数":
                    if not re.fullmatch(r"0\.[0-9]{1,18}", value):
                        return False
                elif width is not None and len(value) != width:
                    return False
        return True

    try:
        for row in plan.reads:
            if isinstance(row, Read):
                if not consume(row, counts):
                    return False
                continue
            n = _dimension(row.count, counts)
            if n < int(row.triangle) or n > len(sample) + 1:
                return False
            variants = dict(row.variants)
            for index in range(int(row.triangle), n):
                local = counts.copy()
                if row.triangle or row.lower_triangle:
                    local["row_index"] = index
                if variants:
                    tag, *fields = next(lines)
                    payload = variants[tag]
                    if (payload and not consume(payload, local, fields)) or (not payload and fields):
                        return False
                elif row.inline:
                    start, seq = row.body
                    fields = next(lines)
                    split = len(start.names)
                    if not consume(start, local, fields[:split]) or not consume(seq, local, fields[split:]):
                        return False
                elif not all(consume(item, local) for item in row.body):
                    return False
    except (ValueError, KeyError, StopIteration, RuntimeError):
        return False
    return plan.status == "prefix" or next(lines, None) is None



def ended(page: str, url: str) -> bool:
    """Use the official page's own contest times, never a guessed contest ID cutoff."""
    urls = re.findall(r'<meta\s+property="og:url"\s+content="([^"]+)"', page)
    if len(urls) != 1 or urls[0].split("?")[0] != url:
        return False
    dates = re.findall(r'var (startTime|endTime) = moment\("([^"]+)"\);', page)
    if [name for name, _ in dates] != ["startTime", "endTime"]:
        return False
    try:
        start, end = (datetime.fromisoformat(value) for _, value in dates)
        return start < end <= datetime.now(timezone.utc)
    except (ValueError, TypeError):
        return False


def checked(page: str, inputs: list[str], *, review: bool = False) -> Plan:
    result = infer(page)
    if review and result.status != "full" and inputs:
        candidate = infer(page, review=True)
        # Never extend a prefix with another partial or change a known read.
        if candidate.status == "full" and candidate.reads[:len(result.reads)] == result.reads:
            result = candidate
    if result.reads and (not inputs or not all(matches(result, s) for s in inputs)):
        return Plan(reason="入力例と一致することを確認できません")
    return result


def practice(page: str, slug: str, task: str, inputs: list[str], *, review: bool = False) -> Plan:
    """Public entry point for init, Zed and Mobile. Fail closed on time/task ambiguity."""
    if not re.fullmatch(r"(abc|agc|arc)[0-9]{1,5}", slug) or not re.fullmatch(r"[a-z0-9_]{1,64}", task):
        return Plan(reason="練習用の ABC・ARC・AGC に限ります")
    url = f"https://atcoder.jp/contests/{slug}/tasks/{task}"
    if page.count('id="task-statement"') != 1 or not ended(page, url):
        return Plan(reason="終了を確認できた公式の過去問だけで使えます")
    return checked(page, inputs, review=review)
