"""Tokenize Kuma without discarding physical newlines or source positions."""

from dataclasses import dataclass, field
import re

from .model import KumaError, Token


_NUMBER = re.compile(
    r"(?:0[xX][0-9a-fA-F](?:[0-9a-fA-F]|'(?=[0-9a-fA-F]))*[uUlL]*"
    r"|0[bB][01](?:[01]|'(?=[01]))*[uUlL]*"
    r"|(?:[0-9](?:[0-9]|'(?=[0-9]))*(?:\.(?!\.)[0-9]*(?:'[0-9]+)*)?"
    r"|\.[0-9]+(?:'[0-9]+)*)(?:[eE][+-]?[0-9]+(?:'[0-9]+)*)?[fFlLuU]*)"
)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_OPERATORS = (
    "<<=", ">>=", "..=", ":=", "=>", "==", "!=", "<=", ">=", "**=", "**",
    "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=",
    "|=", "^=", "++", "--", "..", "::", "->",
)
_SINGLE = set("+-*/%<>=!~&|^?:.,;()[]{}")
CPP_LINE_SPLICE = re.compile(r"\\[ \t]*\r?\n")
_CPP_INCLUDE_SPACE = r"[ \t]*(?:/\*(?:[^*\r\n]|\*(?!/))*\*/[ \t]*)*"
_CPP_INCLUDE_DIRECTIVE = re.compile(r"#" + _CPP_INCLUDE_SPACE + r"include\b")
_CPP_INCLUDE_LITERAL = re.compile(
    _CPP_INCLUDE_SPACE + r'("[^"\r\n]+"|<[^>\r\n]+>)' + _CPP_INCLUDE_SPACE + r"(?://[^\r\n]*)?"
)


def logical_cpp_directive(directive: str) -> str:
    return CPP_LINE_SPLICE.sub("", directive)


def cpp_directive_physical_offset(offset: int, splices: list[re.Match[str]]) -> int:
    for splice in splices:
        if splice.start() > offset:
            break
        offset += splice.end() - splice.start()
    return offset


CPP_LINE_NUMBER = re.compile(r"\b(?:__LINE__|__builtin_LINE)\b")


def uses_cpp_line_numbers(source: str) -> bool:
    logical = logical_cpp_directive(source)
    if not CPP_LINE_NUMBER.search(logical):
        return False
    masked = code_mask(logical, directive_mask=True)
    tested = r"(?:__LINE__|__builtin_LINE)"
    defined = re.compile(rf"\bdefined\s*(?:\(\s*{tested}\s*\)|{tested}\b)")
    values = re.sub(r"(?m)^[ \t]*#[ \t]*(?:if|elif)\b[^\n]*",
                    lambda condition: defined.sub("", condition[0]), masked)
    return bool(CPP_LINE_NUMBER.search(values))


@dataclass
class _LineAliasBranch:
    entry: dict[str, str]
    exits: list[dict[str, str]] = field(default_factory=list)
    has_else: bool = False


def cpp_condition_line_aliases(tokens: list[Token]) -> dict[int, frozenset[str]]:
    """Prove chains of object-like aliases to __LINE__ at each condition."""
    bindings: dict[str, str] = {}
    branches: list[_LineAliasBranch] = []
    aliases: dict[int, frozenset[str]] = {}
    for token in tokens:
        if token.kind == "NEWLINE":
            continue
        if token.kind != "CPP_DIRECTIVE":
            bindings = {}
            continue
        directive = code_mask(logical_cpp_directive(token.text), directive_mask=True)
        condition = re.match(r"#\s*(if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\b", directive)
        if condition:
            keyword = condition[1]
            if keyword in ("if", "elif"):
                visible = branches[-1].entry if keyword == "elif" and branches else bindings
                names = set()
                for name in visible:
                    replacement, visited = name, set()
                    while replacement in visible and replacement not in visited:
                        visited.add(replacement)
                        replacement = visible[replacement]
                    if replacement == "__LINE__":
                        names.add(name)
                if names:
                    aliases[token.line] = frozenset(names)
            if keyword in ("if", "ifdef", "ifndef"):
                branches.append(_LineAliasBranch(bindings.copy()))
            elif branches:
                branch = branches[-1]
                branch.exits.append(bindings)
                if keyword == "endif":
                    branches.pop()
                    if not branch.has_else:
                        branch.exits.append(branch.entry)
                    bindings = {name: value for name, value in branch.exits[0].items()
                                if all(arm.get(name) == value for arm in branch.exits[1:])}
                else:
                    branch.has_else |= keyword == "else"
                    bindings = branch.entry.copy()
            else:
                bindings = {}
            continue
        definition = re.fullmatch(r"#\s*define[ \t]+([A-Za-z_]\w*)(?:[ \t]+(.*))?", directive)
        if definition:
            name = definition[1]
            atom = re.fullmatch(r"([\s(]*)([A-Za-z_]\w*)([\s)]*)", definition[2] or "")
            if atom and atom[1].count("(") == atom[3].count(")"):
                bindings[name] = atom[2]
            else:
                bindings.pop(name, None)
            continue
        undefinition = re.fullmatch(r"#\s*undef[ \t]+([A-Za-z_]\w*)[ \t]*", directive)
        if undefinition:
            bindings.pop(undefinition[1], None)
            continue
        # Includes and pragmas can change the definitions behind an alias.
        bindings = {}
    return aliases


def cpp_condition_line_numbers(directive: str, first_line: int, aliases: frozenset[str] = frozenset()) -> str:
    """Keep provable line-number operands independent of the generated layout."""
    logical = logical_cpp_directive(directive)
    if not aliases and "__LINE__" not in logical:
        return directive
    masked = code_mask(logical, directive_mask=True)
    condition = re.match(r"#\s*(?:if|elif)\b", masked)
    if not condition:
        return directive
    parts = []
    splices = list(CPP_LINE_SPLICE.finditer(directive))
    cursor = 0
    protected: list[bool] = []
    previous = ""
    for token in re.finditer(r"\b[A-Za-z_]\w*\b|\S", masked[condition.end():]):
        spelling = token[0]
        if spelling == "(":
            # An invoked macro may stringify or paste its operand.
            function_like = bool(re.fullmatch(r"[A-Za-z_]\w*", previous)
                                 and previous not in {"and", "or", "not", "bitand", "bitor", "xor", "compl", "not_eq"})
            protected.append(function_like or (protected[-1] if protected else False))
        elif spelling == ")" and protected:
            protected.pop()
        elif ((spelling == "__LINE__" or spelling in aliases) and previous != "defined"
              and not (protected and protected[-1])):
            start = cpp_directive_physical_offset(condition.end() + token.start(), splices)
            end = cpp_directive_physical_offset(condition.end() + token.end(), splices)
            line = first_line + directive.count("\n", 0, start)
            parts.extend((directive[cursor:start], str(line), "".join(CPP_LINE_SPLICE.findall(directive[start:end]))))
            cursor = end
        previous = spelling
    return "".join(parts) + directive[cursor:]


def cpp_include_operand(directive: str) -> str | None:
    """Return the quoted or bracketed operand, or an empty string for a nonliteral include."""
    logical = logical_cpp_directive(directive).lstrip()
    start = _CPP_INCLUDE_DIRECTIVE.match(logical)
    if start is None:
        return None
    match = _CPP_INCLUDE_LITERAL.fullmatch(logical, start.end())
    return match[1] if match else ""


def lex(source: str, *, cpp: bool = False) -> list[Token]:
    """Return tokens, including NEWLINE and EOF, with 1-based locations.

    ``indent`` counts characters in a physical line's leading whitespace.
    The parser validates tabs/spaces only on structural lines, so indentation
    used merely to align a continued expression does not create a block.
    """
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[Token] = []
    position = 0
    line = 1
    column = 1
    indent = 0
    line_start = True
    block_comment: Token | None = None

    while position < len(source):
        if line_start:
            start = position
            while position < len(source) and source[position] in " \t":
                position += 1
            indent = position - start
            column += indent
            line_start = False
            if position == len(source):
                break

        character = source[position]
        if character == "\n":
            tokens.append(Token("NEWLINE", "\n", line, column, indent))
            position += 1
            line += 1
            column = 1
            indent = 0
            line_start = True
            continue

        if block_comment is not None:
            if source.startswith("*/", position):
                block_comment = None
                position += 2
                column += 2
            else:
                position += 1
                column += 1
            continue

        if character in " \t":
            position += 1
            column += 1
            continue
        if source.startswith("//", position):
            end = source.find("\n", position)
            if cpp and source[position:end if end >= 0 else len(source)].rstrip(" \t").endswith("\\"):
                raise KumaError("行末バックスラッシュを持つC++コメントは未対応です", Token("COMMENT", "//", line, column, indent), code="KUMA_CPP")
            if end == -1:
                column += len(source) - position
                position = len(source)
            else:
                column += end - position
                position = end
            continue
        if source.startswith("/*", position):
            block_comment = Token("COMMENT", "/*", line, column, indent)
            position += 2
            column += 2
            continue

        # C++ islands must be tokenized before looking inside strings/directives.
        if cpp and character == "#" and column == indent + 1:
            start, first_line, first_column = position, line, column
            while True:
                end = source.find("\n", position)
                if end < 0:
                    end = len(source)
                continued = source[position:end].rstrip(" \t").endswith("\\")
                column += end - position
                position = end
                if not continued or end == len(source):
                    break
                position += 1
                line += 1
                column = 1
            tokens.append(Token("CPP_DIRECTIVE", source[start:position], first_line, first_column, indent))
            continue
        if cpp:
            raw = re.match(r'(?:u8|u|U|L)?R"([^ ()\\\t\n]{0,16})\(', source[position:])
            if raw:
                start, first_line, first_column = position, line, column
                closing = ')' + raw.group(1) + '"'
                end = source.find(closing, position + raw.end())
                if end < 0:
                    raise KumaError("C++ raw string が閉じられていません", Token("CPP_LITERAL", "R", line, column, indent))
                position = end + len(closing)
                text = source[start:position]
                lines = text.split("\n")
                line += len(lines) - 1
                column = len(lines[-1]) + 1 if len(lines) > 1 else column + len(text)
                tokens.append(Token("CPP_LITERAL", text, first_line, first_column, indent))
                continue
        if cpp and character == "\\" and source[position + 1:position + 2] == "\n":
            # Arbitrary line splicing would change token/indent boundaries. Directives
            # are handled above, but other splices must not be silently miscompiled.
            raise KumaError("指令以外のC++行継続は未対応です", Token("INVALID", "\\", line, column, indent), code="KUMA_CPP")

        if character in "\"'":
            quote = character
            start = position
            start_column = column
            position += 1
            column += 1
            closed = False
            while position < len(source):
                character = source[position]
                if character == "\n":
                    raise KumaError(
                        "文字列・文字リテラルの改行には \\n を使ってください",
                        Token("STRING", source[start:position], line, start_column, indent),
                    )
                if character == "\\":
                    if position + 1 >= len(source) or source[position + 1] == "\n":
                        break
                    position += 2
                    column += 2
                    continue
                position += 1
                column += 1
                if character == quote:
                    closed = True
                    break
            if not closed:
                raise KumaError(
                    "文字列・文字リテラルが閉じられていません",
                    Token("STRING", source[start:position], line, start_column, indent),
                )
            kind = "STRING" if quote == '"' else "CHAR"
            tokens.append(Token(kind, source[start:position], line, start_column, indent))
            continue

        number = _NUMBER.match(source, position)
        if number:
            text = number.group()
            tokens.append(Token("NUMBER", text, line, column, indent))
            position += len(text)
            column += len(text)
            continue
        identifier = _IDENTIFIER.match(source, position)
        if identifier:
            text = identifier.group()
            tokens.append(Token("IDENT", text, line, column, indent))
            position += len(text)
            column += len(text)
            continue

        # Pure Kuma uses an ellipsis only for array spread. Preserve the
        # existing mixed/C++ tokenization, including native parameter packs.
        operator = ("..." if not cpp and source.startswith("...", position) else
                    next((op for op in _OPERATORS if source.startswith(op, position)), None))
        if operator is not None:
            if cpp and operator == ".." and source.startswith("...", position):
                previous = next((token for token in reversed(tokens) if token.kind != "NEWLINE"), None)
                if previous and (previous.kind == "IDENT" or previous.text in {")", "]", "}", ">", ">>"}):
                    # A postfix C++ pack expansion must not look like a Kuma range.
                    # Leave prefix dots to the mixed parser's spread recognition.
                    operator = "..."
            tokens.append(Token(operator, operator, line, column, indent))
            position += len(operator)
            column += len(operator)
            continue
        if character in _SINGLE:
            tokens.append(Token(character, character, line, column, indent))
            position += 1
            column += 1
            continue

        message = f"未対応の文字です: {character!r}"
        if character == "#":
            message = "プリプロセッサ指令や # コメントは M1 では未対応です。コメントには // を使ってください"
        elif character.isalpha():
            message = "識別子は ASCII 英数字と _ を使ってください"
        raise KumaError(message, Token("INVALID", character, line, column, indent))

    if block_comment is not None:
        raise KumaError("ブロックコメントが閉じられていません", block_comment)
    tokens.append(Token("EOF", "", line, column, 0))
    return tokens


LINE_END = re.compile(r'[\r\n]')
RAW_LITERAL_START = re.compile(r'(?:u8|u|U|L)?R"([^ ()\\\s]{0,16})\(')
# Skip ordinary code in one search. Numbers must still be consumed as a unit
# so a digit separator cannot start a character literal.
_MASK_START = re.compile(r"""[./0-9"'RuUL]""")


def code_mask(text: str, *, strings: list[tuple[int, int]] | None = None,
              spliced_comments: list[tuple[int, int]] | None = None,
              directive_mask=False, keep_literals=False) -> str:
    """Mask comments and, unless requested, literals without moving offsets."""
    chars = None
    i = 0
    while match := _MASK_START.search(text, i):
        i = match.start()
        number = _NUMBER.match(text, i)
        if number:
            i = number.end()
            continue
        end = i
        block_comment = literal = False
        raw = (RAW_LITERAL_START.match(text, i)
               if text[i] in 'RuUL' and (i == 0 or not (text[i-1].isalnum() or text[i-1] == '_')) else None)
        if raw:
            literal = True
            # Quotes and comment markers inside C++ raw literals are data.
            closing = ')' + raw.group(1) + '"'
            close = text.find(closing, raw.end())
            end = len(text) if close < 0 else close + len(closing)
        elif text.startswith('//', i):
            newline = LINE_END.search(text, i)
            end = newline.start() if newline else len(text)
            if spliced_comments is not None or directive_mask:
                first_end = end
                start = i + 2
                while end < len(text) and text[start:end].rstrip(' \t').endswith('\\'):
                    # Preserve physical positions, including both bytes of CRLF.
                    start = end + (2 if text.startswith('\r\n', end) else 1)
                    newline = LINE_END.search(text, start)
                    end = newline.start() if newline else len(text)
                if spliced_comments is not None and end != first_end:
                    spliced_comments.append((i, end))
        elif text.startswith('/*', i):
            block_comment = True
            end = text.find('*/', i + 2)
            end = len(text) if end < 0 else end + 2
        elif text[i] in '\"\'':
            literal = True
            quote = text[i]
            end = i + 1
            while end < len(text):
                if text[end] == '\\': end += 2; continue
                if text[end] == quote: end += 1; break
                end += 1
            end = min(end, len(text))
            if strings is not None:
                strings.append((i, end))
        if end > i:
            if not literal or not keep_literals:
                if chars is None:
                    chars = list(text)
                for j in range(i, end):
                    if chars[j] not in '\r\n' or (directive_mask and block_comment):
                        chars[j] = ' '
                if directive_mask and literal:
                    # A literal is a token, not leading or trailing whitespace.
                    chars[i] = chars[end - 1] = '@'
            i = end
        else:
            i += 1
    return text if chars is None else ''.join(chars)
