//! Retain native source spans and locate the checked operands within them.
use super::*;

#[derive(Default)]
struct LocalTokens {
    suffix: BTreeMap<usize, String>,
    // Constant checks are anchored to a suffix until render computes
    // the byte positions in the complete native statement.
    checks: BTreeMap<usize, (Token, ScalarBound)>,
    hidden: BTreeSet<usize>,
}

impl Scan<'_> {
    fn body(&self, i: usize, start: usize, in_body: bool) -> bool {
        if i == start {
            return true;
        }
        if self.layout.bodies.contains(&i) {
            // A return type in an indented Kuma function may precede the
            // first braced array initializer. Its '(' belongs to the outer
            // statement, so never classify that initializer as the body.
            if self
                .layout
                .lambdas
                .range(start..i)
                .any(|(_, body)| *body == i)
                || self
                    .layout
                    .functions
                    .range(start..i)
                    .any(|(_, body)| *body == i)
            {
                return true;
            }
        }
        if self.layout.initializers.contains(&i) {
            return false;
        }
        let mut j = i;
        while j > start && self.word(j - 1) == "\n" {
            j -= 1;
        }
        if j == start {
            return true;
        }
        // Sibling blocks can follow immediately after a closing brace.
        // Only a statement scope has such boundaries: braces inside an
        // initializer list must keep their original nesting.
        let before = self.word(j - 1);
        if in_body
            && (matches!(before, "{" | "}" | ";" | ":")
                || j < i && !continued(before, "{") && !matches!(before, "return" | "co_return"))
            || matches!(
                before,
                ")" | "else" | "do" | "try" | "const" | "override" | "noexcept"
            )
        {
            return true;
        }
        let header = &self.tokens[start..i];
        header
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, t)| !matches!(t.text.as_str(), "{" | "}" | ";" | "=" | "return"))
            .any(|(j, t)| {
                matches!(t.text.as_str(), "class" | "struct" | "union" | "namespace")
                    && !self.elaborated(start + j, i)
            })
            && !header
                .iter()
                .rev()
                .take_while(|t| t.text != "{")
                .any(|t| t.text == "enum")
    }

    // Parameter and init-capture names belong to the closure. Its
    // initializers, e.g. the RHS in [x=x+1], use the enclosing scope.
    fn lambda_bindings(
        &self,
        open: usize,
        body: usize,
        last: usize,
        local_types: &BTreeSet<&str>,
        locals: &mut LocalTokens,
    ) {
        let Some(&capture_end) = self.layout.pairs.get(&open) else {
            return;
        };
        if capture_end >= body {
            return;
        }
        let mut captured = BTreeSet::new();
        let mut i = open + 1;
        while i < capture_end {
            let name = self.word(i);
            if self.tokens[i].kind == "IDENT"
                && matches!(self.word(i + 1), "=" | "{" | "(")
                && matches!(self.word(i - 1), "[" | "," | "&")
            {
                locals.hidden.insert(i);
                captured.insert(name);
            }
            if matches!(name, "(" | "{" | "[") {
                i = self.layout.pairs.get(&i).copied().unwrap_or(i);
            }
            i += 1;
        }
        let mut args = self.after_lines(capture_end + 1);
        if self.word(args) == "<" {
            args = self.after_lines(self.after_angles(args, body));
        }
        if args < body && self.word(args) == "(" {
            if let Some(&close) = self.layout.pairs.get(&args).filter(|&&c| c < body) {
                let mut first = args + 1;
                let mut i = first;
                while i <= close {
                    if i == close || self.word(i) == "," {
                        for token in self.declarations_in(first, i, Form::Statement, local_types) {
                            if let Some(begin) = (first..i).find(|&j| self.tokens[j] == token) {
                                for j in begin..last {
                                    if self.word(j) == token.text {
                                        locals.hidden.insert(j);
                                    }
                                }
                            }
                        }
                        first = i + 1;
                    } else if matches!(self.word(i), "(" | "[" | "{") {
                        i = self.layout.pairs.get(&i).copied().unwrap_or(i);
                    } else if self.word(i) == "<" {
                        i = self.after_angles(i, close);
                        continue;
                    }
                    i += 1;
                }
            }
        }
        for j in capture_end + 1..last {
            if captured.contains(self.word(j)) {
                locals.hidden.insert(j);
            }
        }
    }

    // Use the renderer's notion of shadowing when deciding whether a
    // native closure actually needs a record from the enclosing scope.
    pub(super) fn closure_uses(
        &self,
        open: usize,
        close: usize,
        bindings: &BTreeSet<&str>,
    ) -> bool {
        let mut uses = (open + 1..close)
            .filter(|&i| {
                bindings.contains(self.word(i)) && !matches!(self.word(i - 1), "." | "::" | "->")
            })
            .peekable();
        if uses.peek().is_none() {
            return false;
        }
        let mut locals = LocalTokens::default();
        if self.callable_locals(open, close + 1, &mut locals).is_err() {
            return true; // The fragment pass reports the original diagnostic.
        }
        uses.any(|i| !locals.hidden.contains(&i))
    }

    // Process callable bodies one at a time. Class data members and raw
    // cpp blocks are not Kuma local declarations. Nested closures own their
    // own parameters, local scopes and control-statement initializers.
    fn callable_locals(
        &self,
        start: usize,
        end: usize,
        locals: &mut LocalTokens,
    ) -> Result<(), KumaError> {
        let mut local_types = BTreeSet::new();
        for w in self.tokens[start..end].windows(3) {
            if matches!(w[0].text.as_str(), "<" | ",")
                && matches!(w[1].text.as_str(), "typename" | "class")
                && w[2].kind == "IDENT"
            {
                local_types.insert(w[2].text.as_str());
            }
            if w[0].text == "using" && w[1].kind == "IDENT" && w[2].text == "=" {
                local_types.insert(w[1].text.as_str());
            }
        }
        for (&open, &body) in self
            .layout
            .lambdas
            .range(start..end)
            .chain(self.layout.functions.range(start..end))
        {
            let Some(&close) = self.layout.pairs.get(&body) else {
                continue;
            };
            if body <= open || close >= end || close <= body {
                continue;
            }
            if self.word(open) == "[" {
                self.lambda_bindings(open, body, close, &local_types, locals);
            }
            self.embedded_declarations(body, close + 1, locals, &local_types, false)?;
        }
        Ok(())
    }

    // Insert only at token boundaries of statement bodies. Nested lists,
    // captures, for headers, comments and literals retain their original bytes.
    fn render(
        &self,
        start: usize,
        end: usize,
        operands: &[std::ops::Range<usize>],
        locals: &mut LocalTokens,
        separators: &mut [usize],
    ) -> (String, Vec<(std::ops::Range<usize>, Option<Token>)>) {
        let mut out = String::new();
        let mut cursor = self.spans[start].start;
        // A compound requirement such as { ++x } -> std::same_as<T&>
        // is an expression inside a requirements list, not a nested block.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Group {
            Body,
            Requirements,
            Expression,
        }
        let mut groups = Vec::new();
        let mut refs = Vec::new();
        let hidden = &locals.hidden;
        let mut expressions = operands.iter().peekable();
        let mut commas = separators.iter_mut().peekable();
        let mut bound = start;
        let mut prev = start;
        let mut list_end = false;
        for i in start..end {
            let w = self.word(i);
            if (w == "\n" && !self.comment_break(i) || w == "}")
                && matches!(groups.last(), Some(Group::Body | Group::Requirements))
                && prev < i
            {
                let next = self.after_lines(i);
                let control = self.word(prev) == ")"
                    && self.layout.pairs.get(&prev).is_some_and(|&open| {
                        open > 0
                            && matches!(
                                self.word(open - 1),
                                "if" | "while" | "for" | "switch" | "catch"
                            )
                    });
                // Never terminate a callable signature before a brace
                // placed on its own line, even inside a class/namespace.
                let callable = self.word(next) == "{" && self.layout.bodies.contains(&next);
                if !control
                    && !callable
                    && (!continued(self.word(prev), self.word(next))
                        || self.alias_end(start, prev, next))
                    && !matches!(self.word(prev), ";" | "{" | ":" | ",")
                    && (self.word(prev) != "}" || list_end)
                {
                    let at = self.spans[prev].end;
                    if cursor < at {
                        out.push_str(&self.source[cursor..at]);
                        out.push(';');
                        cursor = at;
                    }
                }
            }
            if commas.peek().is_some_and(|pos| **pos == i) {
                *commas.next().unwrap() = out.len() + (self.spans[i].start - cursor);
            }
            if expressions.peek().is_some_and(|r| r.start == i) {
                bound = expressions.next().unwrap().end;
                let range = self.spans[i].start..self.spans[bound - 1].end;
                refs.push((
                    out.len() + (range.start - cursor)..out.len() + (range.end - cursor),
                    None,
                ));
            }
            if i >= bound
                && !hidden.contains(&i)
                && self.tokens[i].kind == "IDENT"
                && !cpp_type(w)
                && (i == start || !matches!(self.word(i - 1), "." | "->" | "::"))
                && self.word(i + 1) != "::"
                && !(self.word(i + 1) == ":"
                    && (i == start || matches!(self.word(i - 1), "{" | "}" | ";" | "\n")))
            {
                let range = &self.spans[i];
                refs.push((
                    out.len() + (range.start - cursor)..out.len() + (range.end - cursor),
                    Some(self.tokens[i].clone()),
                ));
            }
            if w != "\n" {
                list_end = w == "}" && groups.last() == Some(&Group::Expression);
            }
            match w {
                "{" if self.layout.requirements.contains(&i) => groups.push(Group::Requirements),
                "{" if self.body(i, start, groups.last() == Some(&Group::Body)) => {
                    groups.push(Group::Body)
                }
                "{" | "(" | "[" => groups.push(Group::Expression),
                "}" | ")" | "]" => {
                    groups.pop();
                }
                _ => {}
            }
            if let Some(suffix) = locals.suffix.get(&i) {
                let at = self.spans[i].end;
                out.push_str(&self.source[cursor..at]);
                if let Some((_, bound)) = locals.checks.get_mut(&i) {
                    bound.after = Some(out.len() + suffix.len());
                }
                out.push_str(suffix);
                cursor = at;
            }
            if w != "\n" {
                prev = i;
            }
        }
        out.push_str(&self.source[cursor..self.spans[end - 1].end]);
        (out, refs)
    }

    // An outer native call or cast must not erase the checked indexing of
    // an inner Kuma value, e.g. f(a[-1]). Only extract self-contained
    // operands. A native lambda body has its own declarators and lookup.
    fn nested_operands(
        &self,
        start: usize,
        end: usize,
        declared: &[Token],
        operands: &mut Vec<std::ops::Range<usize>>,
    ) {
        let mut i = start;
        while i < end {
            if let Some(&body) = self.layout.lambdas.get(&i) {
                i = self.layout.pairs.get(&body).copied().unwrap_or(body) + 1;
                continue;
            }
            if let Some(r) = operands.iter().find(|r| r.start == i) {
                i = r.end;
                continue;
            }
            let name = self.word(i);
            // A named checked iterator must retain its position and owner.
            // A distance call or a dereferenced position within a stream
            // is one complete Kuma operand, including the leading *.
            if name == "std" && self.word(i + 1) == "::" && self.word(i + 3) == "(" {
                let root = i - usize::from(i > start && self.word(i - 1) == "::");
                let read = root > start
                    && self.word(root - 1) == "*"
                    && (root == start + 1
                        || matches!(self.word(root - 2), "(" | "[" | "," | "=" | "<<" | "return"));
                let method = self.word(i + 2);
                if let Some(&close) = self.layout.pairs.get(&(i + 3)) {
                    if (method == "distance" || read && matches!(method, "next" | "prev"))
                        && close < end
                        && !self.native_expression(i + 4, close)
                    {
                        let first = if method == "distance" { root } else { root - 1 };
                        operands.push(first..close + 1);
                        i = close + 1;
                        continue;
                    }
                }
            }
            if self.tokens[i].kind != "IDENT"
                || self.names.contains(name)
                || declared.iter().any(|decl| decl.text == name)
                || cpp_type(name)
                || cpp_expr(name)
                || (i > start && matches!(self.word(i - 1), "." | "->" | "::"))
            {
                i += 1;
                continue;
            }
            // A checked iterator may only cross the boundary as the
            // result of dereferencing it. Native pointers are in names.
            // Preserve postfix binding in *it++ and never treat a binary
            // multiplication or a pointer declaration as a dereference.
            if i > start
                && self.word(i - 1) == "*"
                && (i == start + 1
                    || matches!(
                        self.word(i - 2),
                        "(" | "[" | "," | "=" | "<<" | ">>" | "return"
                    ))
                && (i + 1 == end
                    || !matches!(
                        self.word(i + 1),
                        "++" | "--" | "(" | "[" | "." | "->" | "::"
                    ))
            {
                operands.push(i - 1..i + 1);
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j + 1 < end {
                let open = match self.word(j) {
                    "[" => j,
                    // A checked record field can be a subexpression of a
                    // native argument or sum. Preserve its qualified storage
                    // name without interpreting a C++ method as a Kuma call.
                    "." if self.tokens[j + 1].kind == "IDENT"
                        && (j + 2 == end
                            || !matches!(
                                self.word(j + 2),
                                "(" | "{" | "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "++" | "--"
                            ) && !(self.word(j + 2) == "<"
                                && self.word(self.after_angles(j + 2, end)) == "(")) =>
                    {
                        j += 2;
                        continue;
                    }
                    "." if matches!(self.word(j + 1), "sum" | "size" | "empty")
                        && self.word(j + 2) == "(" =>
                    {
                        j + 2
                    }
                    _ => break,
                };
                let Some(&close) = self.layout.pairs.get(&open) else {
                    break;
                };
                if close >= end
                    || self.tokens[open..close].iter().any(|t| {
                        self.names.contains(&t.text) || matches!(t.text.as_str(), "::" | "{" | "->")
                    })
                {
                    break;
                }
                j = close + 1;
            }
            if j > i + 1 {
                operands.push(i..j);
            }
            i = j;
        }
        operands.sort_unstable_by_key(|r| r.start);
    }

    // Both a stream insertion and a separate print argument may refer
    // to a field of a checked record. C++ does not know its private names.
    fn checked_output_value(&self, begin: usize, stop: usize) -> bool {
        begin < stop
            && self.tokens[begin..stop]
                .windows(2)
                .any(|p| p[0].kind == "IDENT" && matches!(p[1].text.as_str(), "[" | "."))
            && !self.native_expression(begin, stop)
            && !self.tokens[begin..stop].iter().any(|t| cpp_expr(&t.text))
            && !self.tokens[begin..stop].iter().any(|t| {
                self.names.contains(&t.text) || matches!(t.text.as_str(), "::" | "{" | "->")
            })
    }

    fn stream_values(&self, start: usize, end: usize) -> Vec<std::ops::Range<usize>> {
        let mut operands = Vec::new();
        let mut i = start + usize::from(self.word(start) == "::");
        if self.word(i) == "std" && self.word(i + 1) == "::" {
            i += 2;
        } else if i != start || !self.imported(i) {
            return operands;
        }
        if !matches!(self.word(i), "cout" | "cerr" | "clog") {
            return operands;
        }
        i = self.after_lines(i + 1);
        while i < end && self.word(i) == "<<" {
            let begin = self.after_lines(i + 1);
            i = begin;
            // An insertion binds more tightly than a comparison, ?:,
            // logical/bitwise operators, assignment or comma. Extracting
            // the whole tail would incorrectly parenthesize those operators.
            while i < end
                && !matches!(
                    self.word(i),
                    "<<" | ">>"
                        | "<"
                        | "<="
                        | ">"
                        | ">="
                        | "=="
                        | "!="
                        | "&&"
                        | "||"
                        | "&"
                        | "|"
                        | "^"
                        | "?"
                        | ":"
                        | ","
                        | "="
                        | "+="
                        | "-="
                        | "*="
                        | "/="
                        | "%="
                        | "<<="
                        | ">>="
                        | "&="
                        | "|="
                        | "^="
                        | "and"
                        | "or"
                        | "xor"
                        | "bitand"
                        | "bitor"
                        | "not_eq"
                        | "xor_eq"
                        | "and_eq"
                        | "or_eq"
                )
            {
                if matches!(self.word(i), "(" | "[" | "{") {
                    i = self.layout.pairs.get(&i).copied().unwrap_or(i);
                } else if matches!(
                    self.word(i),
                    "const_cast" | "dynamic_cast" | "static_cast" | "reinterpret_cast"
                ) {
                    let angle = self.after_lines(i + 1);
                    if angle < end && self.word(angle) == "<" {
                        i = self.after_angles(angle, end);
                        continue;
                    }
                }
                i += 1;
            }
            let mut stop = i;
            while stop > begin && self.word(stop - 1) == "\n" {
                stop -= 1;
            }
            if begin < stop {
                operands.push(begin..stop);
            }
        }
        operands
    }

    // Retain the ordinary Kuma keyword parser for print options. A comma
    // inside a capture, argument list, or template-id is not a separator.
    fn output_args(
        &self,
        start: usize,
        end: usize,
        form: Form,
        operands: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<(usize, Vec<Token>, Vec<usize>), KumaError> {
        let mut keys = Vec::new();
        let mut stop = end;
        let mut first = start;
        let mut count = 0;
        let mut separators = Vec::new();
        let mut i = start;
        while i <= end {
            if i == end || self.word(i) == "," {
                let arg = self.after_lines(first);
                if arg >= i {
                    if i == end && count > 0 {
                        stop = stop.min(first - 1);
                        break;
                    }
                    return Err(problem(&self.tokens[start], "出力する式が必要です"));
                }
                if self.tokens[arg].kind == "IDENT" && self.word(arg + 1) == "=" {
                    let key = &self.tokens[arg];
                    if form != Form::Print
                        || !matches!(key.text.as_str(), "sep" | "row_sep" | "end" | "flush")
                    {
                        return Err(problem(key, "この出力オプションは使えません"));
                    }
                    if keys.iter().any(|t: &Token| t.text == key.text) || arg + 2 >= i || count == 0
                    {
                        return Err(problem(
                            key,
                            "print の値の後に各オプションを1回ずつ指定してください",
                        ));
                    }
                    stop = stop.min(first - 1);
                    keys.push(key.clone());
                    operands.push(arg + 2..i);
                } else {
                    if !keys.is_empty() {
                        return Err(problem(
                            &self.tokens[arg],
                            "値は出力オプションの前に置いてください",
                        ));
                    }
                    if self.checked_output_value(arg, i) {
                        operands.push(arg..i);
                    }
                    if count > 0 {
                        separators.push(first - 1);
                    }
                    count += 1;
                }
                first = i + 1;
            } else if matches!(self.word(i), "(" | "[" | "{") {
                i = self.layout.pairs.get(&i).copied().unwrap_or(i);
            } else if self.word(i) == "<"
                && i > start
                && (self.names.contains(self.word(i - 1))
                    || i >= 2 && self.word(i - 2) == "::"
                    || cpp_expr(self.word(i - 1)))
            {
                let after = self.after_angles(i, end);
                if after < end || self.word(end - 1) == ">" {
                    i = after - 1;
                }
            }
            i += 1;
        }
        Ok((stop, keys, separators))
    }

    fn initializers(
        &self,
        decl_start: usize,
        decl_end: usize,
        declarations: &[Token],
        locals: &mut LocalTokens,
        embedded: bool,
    ) -> Result<Vec<String>, KumaError> {
        // Apply the Kuma value-initialization rule to each declarator, not
        // the whole declaration. In particular, int *a, *b = &n initializes a.
        let mut arrays = Vec::new();
        if self.bindings(decl_start, decl_end).is_none()
            && (self.elaborated(decl_start, decl_end)
                || !matches!(
                    self.word(decl_start),
                    "typedef"
                        | "using"
                        | "namespace"
                        | "class"
                        | "enum"
                        | "struct"
                        | "union"
                        | "concept"
                ))
        {
            let (start, end) = (decl_start, decl_end);
            let mut from = start;
            for decl in declarations {
                let Some(offset) = self.tokens[from..end].iter().position(|t| t == decl) else {
                    continue;
                };
                let index = from + offset;
                from = index + 1;
                // Parentheses around just the name do not turn a direct
                // initializer into a function pointer's parameter list.
                let mut after = from;
                if index > start && self.word(index - 1) == "(" && self.word(from) == ")" {
                    after += 1;
                }
                let mut inferred = false;
                while after < end && self.word(after) == "[" {
                    let close = *self
                        .layout
                        .pairs
                        .get(&after)
                        .ok_or_else(|| problem(decl, "配列の ] が必要です"))?;
                    inferred |= close == after + 1;
                    if close == after + 2 && self.word(after + 1) == "0" {
                        return Err(problem(decl, "配列の長さには正の定数を指定してください"));
                    }
                    after = close + 1;
                }
                if after > from && self.word(after - 1) == "]" {
                    arrays.push(decl.text.clone());
                }
                // In int (*p)(int) and int (*p)[N] the initializer goes
                // after the complete declarator rather than next to p.
                if self.word(after) == ")"
                    && self.layout.pairs.get(&after).is_some_and(|&open| {
                        open > start
                            && open < index
                            && matches!(self.word(open + 1), "*" | "**" | "&" | "&&")
                    })
                {
                    after += 1;
                    while after < end && matches!(self.word(after), "(" | "[") {
                        after = self
                            .layout
                            .pairs
                            .get(&after)
                            .copied()
                            .ok_or_else(|| problem(decl, "宣言の括弧を閉じてください"))?
                            + 1;
                    }
                    if self.word(after) == "noexcept" {
                        after += 1;
                    }
                }
                if after == end || self.word(after) == "," {
                    if inferred || index > start && matches!(self.word(index - 1), "&" | "&&") {
                        return Err(problem(decl, "長さを省いた配列や参照には初期値が必要です"));
                    }
                    locals.suffix.insert(after - 1, "{}".into());
                } else if (!embedded || self.word(end) != ";")
                    && self.word(after) == "("
                    && self.word(after + 1) == ")"
                    && after + 2 == end
                {
                    return Err(problem(
                        decl,
                        "空の () は関数宣言です。変数は型と名前、または {} で初期化してください",
                    ));
                }
            }
        }

        Ok(arrays)
    }

    // Some constructs (switch, try and unbraced controls) are a single
    // native statement. Their local names must still shadow Kuma bindings.
    // Inspect only statement boundaries, never class or closure bodies.
    fn embedded_declarations(
        &self,
        start: usize,
        end: usize,
        locals: &mut LocalTokens,
        local_types: &BTreeSet<&str>,
        checked_block: bool,
    ) -> Result<(), KumaError> {
        let mut scopes = vec![end];
        let mut i = start;
        while i < end {
            let head = self.word(i);
            if let Some(&body) = self.layout.lambdas.get(&i) {
                i = self.layout.pairs.get(&body).copied().unwrap_or(body) + 1;
                continue;
            }
            // Methods will be visited independently. Never add initializers
            // to class data members or alter a member's aggregate status.
            if matches!(head, "class" | "struct" | "union" | "enum") && !self.elaborated(i, end) {
                if let Some(open) = (i + 1..end)
                    .take_while(|&j| self.word(j) != ";")
                    .find(|&j| self.word(j) == "{")
                {
                    if let Some(&close) = self.layout.pairs.get(&open) {
                        i = close + 1;
                        continue;
                    }
                }
            }
            if head == "{" {
                if let Some(&close) = self.layout.pairs.get(&i) {
                    if self.layout.requirements.contains(&i) || !self.body(i, start, true) {
                        i = close + 1;
                        continue;
                    }
                    scopes.push(close);
                }
                i += 1;
                continue;
            }
            if head == "}" && scopes.last() == Some(&i) {
                scopes.pop();
                i += 1;
                continue;
            }
            let scope_end = scopes.last().copied().unwrap_or(end).min(end);
            let control = matches!(head, "if" | "for" | "while" | "switch" | "catch");
            let open = i + 1 + usize::from(head == "if" && self.word(i + 1) == "constexpr");
            let (first, stop, after, until, can_default) = if control && self.word(open) == "(" {
                let Some(&close) = self.layout.pairs.get(&open) else {
                    break;
                };
                let first = self.after_lines(open + 1);
                let (sep, init) = self.first_declarator(first, close);
                let until = self.end(i).min(scope_end);
                (first, sep, close + 1, until, init)
            } else if i > start
                && matches!(self.word(i - 1), "{" | ";" | "\n" | ":" | "}")
                && (cpp_type(head)
                    || self.elaborated(i, end)
                    || self.types.contains(head)
                    || local_types.contains(head)
                    || matches!(
                        head,
                        "std"
                            | "atcoder"
                            | "::"
                            | "const"
                            | "static"
                            | "volatile"
                            | "constexpr"
                            | "decltype"
                            | "__typeof__"
                            | "alignas"
                    ))
            {
                let stop = self.end(i).min(scope_end);
                (i, stop, stop, scope_end, true)
            } else {
                i += 1;
                continue;
            };
            if first < stop {
                let declarations = self.declarations_in(first, stop, Form::Statement, local_types);
                if can_default && !declarations.is_empty() {
                    let arrays = self.initializers(first, stop, &declarations, locals, true)?;
                    if !arrays.is_empty() {
                        if control {
                            return Err(problem(
                                &self.tokens[first],
                                "配列を初期化する制御文の本体を {} で囲んでください",
                            ));
                        }
                        let tail = locals.suffix.entry(stop - 1).or_default();
                        tail.push(';');
                        tail.push_str(&array_checks(&arrays));
                        if checked_block && arrays.len() == 1 {
                            if let Some(bound) = self.scalar_bound(first, stop, &declarations) {
                                locals.checks.insert(stop - 1, bound);
                            }
                        }
                    }
                    if self.word(stop) != ";" {
                        if let Some(extra) = locals.suffix.get_mut(&(stop - 1)) {
                            extra.push(';');
                        }
                    }
                }
                for decl in declarations {
                    let Some(index) = (first..stop).find(|&j| self.tokens[j] == decl) else {
                        continue;
                    };
                    locals.hidden.insert(index);
                    // The new range variable is not visible in the range.
                    let active = if self.word(stop) == ":" {
                        after
                    } else {
                        index + 1
                    };
                    for j in active..until {
                        if self.word(j) == decl.text {
                            locals.hidden.insert(j);
                        }
                    }
                }
            }
            i = after.max(i + 1);
        }
        Ok(())
    }

    // Match a complete literal subscript. Parentheses and physical line
    // breaks must not switch a captured Kuma value to unchecked indexing.
    // Leave arithmetic such as a[-1 + 2] and pointer offsets to their owner.
    fn negative_index(&self, i: usize, end: usize) -> Option<(usize, usize)> {
        if self.word(i + 1) != "[" {
            return None;
        }
        let close = *self.layout.pairs.get(&(i + 1))?;
        if close >= end {
            return None;
        }
        let unwrap = |open, mut stop| {
            let mut first = self.after_lines(open);
            while self.word(first) == "(" {
                let last = *self.layout.pairs.get(&first)?;
                if self.after_lines(last + 1) != stop {
                    return None;
                }
                first = self.after_lines(first + 1);
                stop = last;
            }
            Some((first, stop))
        };
        let (minus, stop) = unwrap(i + 2, close)?;
        if self.word(minus) != "-" {
            return None;
        }
        let (n, stop) = unwrap(minus + 1, stop)?;
        (self.tokens.get(n)?.kind == "NUMBER" && self.after_lines(n + 1) == stop)
            .then_some((n, close + 1))
    }

    // In a Kuma-owned block, only a single owning declaration and a
    // corresponding delete statement participate in the lexical check. A
    // placement new or an allocation hidden inside a larger expression is
    // left to an explicit C++ body.
    fn allocation(&self, start: usize, end: usize) -> Option<(usize, Allocation)> {
        let significant = |i: usize| self.tokens[i].kind != "NEWLINE";
        if self.word(start) == "delete" {
            let mut i = self.after_lines(start + 1);
            let array = self.word(i) == "[";
            if array {
                let close = *self.layout.pairs.get(&i)?;
                if self.after_lines(i + 1) != close {
                    return None;
                }
                i = self.after_lines(close + 1);
            }
            if i + 1 != end || self.tokens[i].kind != "IDENT" {
                return None;
            }
            return Some((
                start,
                Allocation::Delete {
                    name: self.word(i).into(),
                    array,
                },
            ));
        }
        let eq = (start..end).find(|&i| self.word(i) == "=")?;
        let new = self.after_lines(eq + 1);
        if new >= end || self.word(new) != "new" {
            return None;
        }
        let id = (start..eq).rev().find(|&i| significant(i))?;
        if self.tokens[id].kind != "IDENT"
            || id == start
            || !matches!(self.word(start), "auto" | "const")
                && !contains(&self.tokens[start..id], "*")
        {
            return None;
        }
        let declared = self.declarations(start, end, Form::Statement);
        if declared.as_slice() != std::slice::from_ref(&self.tokens[id]) {
            return None;
        }
        let ty = self.after_lines(new + 1);
        if ty >= end || self.word(ty) == "(" || !matches!(self.word(end - 1), ")" | "}") {
            return None;
        }
        let init = *self.layout.pairs.get(&(end - 1))?;
        if init <= ty || !matches!(self.word(init), "(" | "{") {
            return None;
        }
        // The initializer must belong to this new-expression. An offset
        // such as new int(8) + (1) cannot be paired with delete.
        let mut array = false;
        let mut i = ty;
        while i < init {
            match self.word(i) {
                "[" => {
                    array = true;
                    i = *self.layout.pairs.get(&i)? + 1;
                }
                "<" => {
                    i = self.after_angles(i, init);
                    if !matches!(self.word(i - 1), ">" | ">>") {
                        return None;
                    }
                }
                "(" if self.word(i - 1) == "decltype" => i = *self.layout.pairs.get(&i)? + 1,
                "::" | "*" | "**" => i += 1,
                _ if matches!(self.tokens[i].kind.as_str(), "NEWLINE" | "IDENT") => i += 1,
                _ => return None,
            }
        }
        if i != init {
            return None;
        }
        Some((
            new,
            Allocation::New {
                name: self.word(id).into(),
                array,
            },
        ))
    }

    // The implicit entry can inspect a named object's bytes and read a
    // reference in an output expression. Integer-to-pointer casts and writes
    // through a cast still require an explicit native context.
    fn inspection_cast(
        &self,
        at: usize,
        end: usize,
        form: Form,
        values: &[std::ops::Range<usize>],
    ) -> bool {
        let cast = self.word(at);
        if !matches!(cast, "reinterpret_cast" | "const_cast")
            || !matches!(
                form,
                Form::Statement | Form::Inferred | Form::Print | Form::Println
            )
        {
            return false;
        }
        let angle = self.after_lines(at + 1);
        if self.word(angle) != "<" {
            return false;
        }
        let after = self.after_angles(angle, end);
        let open = self.after_lines(after);
        if open >= end || self.word(open) != "(" {
            return false;
        }
        let Some(&close) = self.layout.pairs.get(&open) else {
            return false;
        };
        if close >= end {
            return false;
        }
        let words = |from, to| {
            self.tokens[from..to]
                .iter()
                .filter(|t| t.kind != "NEWLINE")
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
        };
        let target = words(angle + 1, after - 1);
        let arg = self.after_lines(open + 1);
        if cast == "const_cast" {
            // Accept a cast only as a complete value, never as a write,
            // an address, a call argument or part of a larger expression.
            let index = values.partition_point(|v| v.end <= at);
            let Some(v) = values.get(index) else {
                return false;
            };
            return self.group_contents(v.start, v.end) == (at, close + 1)
                && target.last() == Some(&"&")
                && arg + 1 == close
                && self.tokens[arg].kind == "IDENT";
        }
        let byte = target
            .into_iter()
            .filter(|w| !matches!(*w, "const" | "volatile"))
            .collect::<Vec<_>>();
        let name = self.after_lines(arg + 1);
        matches!(
            byte.as_slice(),
            ["unsigned", "char", "*"] | ["char", "*"] | ["std", "::", "byte", "*"]
        ) && self.word(arg) == "&"
            && name + 1 == close
            && self.tokens[name].kind == "IDENT"
    }

    // Distinguish a possible GNU runtime extent without changing the
    // declaration. Only the checker can tell whether n in T a[n] names a
    // mutable integer. Keep constant expressions and nested arrays static.
    fn scalar_bound(
        &self,
        start: usize,
        end: usize,
        decls: &[Token],
    ) -> Option<(Token, ScalarBound)> {
        let [decl] = decls else {
            return None;
        };
        let tokens = &self.tokens[start..end];
        let mid = tokens.iter().position(|t| t == decl)?;
        if mid == 0
            || !tokens[..mid].iter().all(|t| {
                matches!(
                    t.text.as_str(),
                    "int"
                        | "char"
                        | "bool"
                        | "signed"
                        | "unsigned"
                        | "short"
                        | "long"
                        | "double"
                        | "float"
                )
            })
        {
            return None;
        }
        let [open, bound, close, rest @ ..] = &tokens[mid + 1..] else {
            return None;
        };
        if open.text != "["
            || bound.kind != "IDENT"
            || close.text != "]"
            || !(rest.is_empty() || rest.iter().map(|t| t.text.as_str()).eq(["{", "}"]))
        {
            return None;
        }
        let ty = tokens[..mid]
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Some((
            bound.clone(),
            ScalarBound {
                element: ty,
                array: decl.text.clone(),
                after: None,
            },
        ))
    }

    pub(super) fn fragment(
        &self,
        start: usize,
        end: usize,
        form: Form,
        operands: &mut Vec<std::ops::Range<usize>>,
    ) -> Result<Fragment, KumaError> {
        let slice = &self.tokens[start..end];
        let module = form == Form::Definition && standard_import(slice);
        let context = if form == Form::Statement && self.local_imports(start, end).is_some() {
            Context::LocalUsing
        } else if start < self.main_end {
            Context::Main
        } else {
            Context::Mixed
        };
        let allocation = if context == Context::Mixed
            && form == Form::Statement
            && slice
                .iter()
                .any(|t| matches!(t.text.as_str(), "new" | "delete"))
        {
            self.allocation(start, end)
        } else {
            None
        };
        let bare_condition = form.is_header() && !matches!(self.word(start + 1), "(" | "constexpr");
        let (decl_start, decl_end, can_default) = if bare_condition {
            (end, end, false)
        } else if form.is_header() {
            let first =
                self.after_lines(start + 2 + usize::from(self.word(start + 1) == "constexpr"));
            let (last, initialized) = self.first_declarator(first, end - 1);
            (first, last, initialized)
        } else {
            (start, end, form == Form::Statement)
        };
        let declarations = if module || context == Context::LocalUsing {
            Vec::new()
        } else {
            self.declarations(decl_start, decl_end, form)
        };
        let output = matches!(form, Form::Print | Form::Println);
        let mut a = if form == Form::Inferred {
            start + 2
        } else {
            start + usize::from(output || form == Form::Return || bare_condition)
        };
        let mut b = end;
        if output && self.word(a) == "(" && self.layout.pairs.get(&a) == Some(&(b - 1)) {
            a += 1;
            b -= 1;
        }
        if a >= b || self.word(b - 1) == "=" {
            return Err(problem(&self.tokens[start], "値を指定してください"));
        }
        let (b, options, mut separators) = if output {
            self.output_args(a, b, form, operands)?
        } else {
            (b, Vec::new(), Vec::new())
        };
        let mut values = self.stream_values(start, end);
        operands.extend(
            values
                .iter()
                .filter(|v| self.checked_output_value(v.start, v.end))
                .cloned(),
        );
        if output && slice.iter().any(|t| t.text == "const_cast") {
            let mut first = a;
            for &stop in separators.iter().chain(std::iter::once(&b)) {
                values.push(first..stop);
                first = stop + 1;
            }
        }
        if !module {
            validate_scopes(
                slice,
                context,
                |i| {
                    let open = start + i;
                    if !self.layout.bodies.contains(&open) {
                        return None;
                    }
                    let close = *self.layout.pairs.get(&open)?;
                    (open < close && close < end).then(|| close - start)
                },
                |i| {
                    allocation.as_ref().is_some_and(|(at, _)| *at == start + i)
                        || self.inspection_cast(start + i, end, form, &values)
                },
            )?;
        }
        if form == Form::PushRange {
            let (first, stop) = self.group_contents(a + 4, b - 1);
            if first + 1 < stop {
                operands.push(first..stop);
            }
        }
        // Arguments to a native call use the same checked expressions as
        // streams, even in assignments, stream extraction or a loop header.
        // A C++ definition or a whole native block owns its local names.
        if form != Form::Definition
            && (form.is_header()
                || !matches!(
                    self.word(start),
                    "{" | "do" | "while" | "if" | "for" | "switch" | "try"
                ))
        {
            self.nested_operands(a, b, &declarations, operands);
        } else if matches!(self.word(start), "if" | "while") && self.word(start + 1) == "(" {
            if let Some(&close) = self.layout.pairs.get(&(start + 1)) {
                // In an unbraced stream statement an iterator comparison
                // and a dereference must both keep their checked owners.
                let branch = self.after_lines(close + 1);
                if close > start + 2
                    && branch + 2 < b
                    && self.word(branch) == "std"
                    && self.word(branch + 1) == "::"
                    && matches!(self.word(branch + 2), "cout" | "cerr" | "clog")
                {
                    if !self.native_expression(start + 2, close)
                        && !self.tokens[start + 2..close]
                            .iter()
                            .any(|t| matches!(t.text.as_str(), ";" | "=" | "auto"))
                    {
                        operands.push(start + 2..close);
                    }
                    self.nested_operands(branch, b, &declarations, operands);
                }
            }
        }
        let mut locals = LocalTokens::default();
        self.callable_locals(a, b, &mut locals)?;
        // A captured Kuma container still owns its negative subscripts.
        // Leave parameters, locals, native pointers and members with C++.
        if form != Form::Definition {
            for i in a..b {
                if self.tokens[i].kind != "IDENT"
                    || locals.hidden.contains(&i)
                    || i > a && matches!(self.word(i - 1), "." | "->" | "::")
                {
                    continue;
                }
                let Some((n, after)) = self.negative_index(i, b) else {
                    continue;
                };
                let name = self.word(i);
                if self.arrays.contains(name) {
                    let digits = self
                        .word(n)
                        .trim_start_matches("0b")
                        .trim_start_matches("0B");
                    if digits.bytes().any(|c| c.is_ascii_hexdigit() && c != b'0') {
                        return Err(problem(
                            &self.tokens[n],
                            "C形式の配列では負の添字を使えません",
                        ));
                    }
                } else if !self.names.contains(name)
                    && !declarations.iter().any(|t| t.text == name)
                    && !operands.iter().any(|r| r.start < after && i < r.end)
                {
                    operands.push(i..after);
                }
            }
            operands.sort_unstable_by_key(|r| r.start);
        }
        let arrays = if can_default {
            self.initializers(decl_start, decl_end, &declarations, &mut locals, false)?
        } else {
            Vec::new()
        };
        if form == Form::Statement
            && matches!(
                self.word(start),
                "{" | "if" | "for" | "while" | "do" | "switch" | "try"
            )
        {
            self.embedded_declarations(start, end, &mut locals, &BTreeSet::new(), true)?;
        } else if form != Form::Definition && contains(slice, ";") {
            // GNU statement expressions have block scope. Keep locals from
            // capturing a Kuma name and apply the same initialization rule.
            for i in a + 1..b {
                if self.word(i - 1) == "(" && self.word(i) == "{" {
                    if let Some(&close) = self.layout.pairs.get(&i) {
                        if close + 1 < b
                            && self.word(close + 1) == ")"
                            && self.word(close - 1) == ";"
                        {
                            self.embedded_declarations(
                                i,
                                close + 1,
                                &mut locals,
                                &BTreeSet::new(),
                                false,
                            )?;
                        }
                    }
                }
            }
        }
        let (mut code, mut references) = self.render(a, b, operands, &mut locals, &mut separators);
        let mut scalar_bounds = BTreeMap::new();
        for (token, bound) in locals.checks.into_values() {
            scalar_bounds.insert((token.line, token.column), bound);
        }
        if form == Form::Statement && arrays.len() == 1 {
            if let Some((token, bound)) = self.scalar_bound(start, end, &declarations) {
                scalar_bounds.insert((token.line, token.column), bound);
            }
        }
        if bare_condition {
            let prefix = format!("{} (", self.word(start));
            for (span, _) in &mut references {
                span.start += prefix.len();
                span.end += prefix.len();
            }
            code.insert_str(0, &prefix);
            code.push(')');
        }
        let mut bare_names = BTreeSet::new();
        // decltype(id) names the declared type. An as_const wrapper would
        // change it to a reference even when the value is already const.
        for window in slice.windows(4) {
            if window[0].text == "decltype"
                && window[1].text == "("
                && window[2].kind == "IDENT"
                && window[3].text == ")"
            {
                bare_names.insert((window[2].line, window[2].column));
            }
        }
        for (&open, _) in self.layout.lambdas.range(start..end) {
            if let Some(&close) = self.layout.pairs.get(&open) {
                for token in &self.tokens[open + 1..close] {
                    if token.kind == "IDENT" {
                        bare_names.insert((token.line, token.column));
                    }
                }
            }
        }
        let mut field_types = Vec::new();
        if form == Form::Definition {
            let mut refs = references.iter();
            for i in start..end {
                if self.scalar_declarator(start, i, end) {
                    if let Some((range, _)) =
                        refs.find(|(_, token)| token.as_ref() == Some(&self.tokens[i]))
                    {
                        field_types.push(range.clone());
                    }
                }
            }
        }
        // Keep the Kuma scalar answer helper for a complete unqualified
        // call with a native condition. User-declared functions take priority.
        let answer_call = matches!(form, Form::Statement | Form::Inferred | Form::Return)
            && self.word(a) == "YN"
            && !self.names.contains("YN")
            && self.word(a + 1) == "("
            && self.layout.pairs.get(&(a + 1)) == Some(&(b - 1))
            && self
                .output_args(a + 2, b - 1, Form::Println, &mut Vec::new())
                .is_ok_and(|(stop, _, separators)| stop == b - 1 && separators.is_empty());
        let binding_type = if form == Form::Statement {
            self.binding_type(start, end, &declarations)
        } else {
            None
        };
        Ok(Fragment {
            source_tokens: start..end,
            binding_type,
            allocation: allocation.map(|(_, op)| op),
            scalar_bounds,
            form,
            code,
            references,
            field_types,
            answer_call,
            declarations,
            declare_after_expression: form == Form::Inferred
                || (form == Form::Loop && self.word(start) == "for" && self.word(decl_end) == ":"),
            bare_names,
            arrays,
            options,
            separators,
        })
    }
}
