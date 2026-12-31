//! Decide on a construct from tokens, before normal Kuma parsing.
use super::*;

impl Scan<'_> {
    // int (*factory(int k))(int) { ... } and references to arrays
    // put another suffix between the parameter list and the body.
    pub(super) fn indirect_functions(&mut self) {
        for (i, group) in self.tokens.windows(4).enumerate() {
            if group[0].text != "("
                || !matches!(self.word(i + 1), "*" | "&" | "&&" | "**")
                || group[2].kind != "IDENT"
                || self.word(i + 3) != "("
            {
                continue;
            }
            let Some(&close) = self.layout.pairs.get(&i) else {
                continue;
            };
            if self.layout.pairs.get(&(i + 3)) != Some(&(close - 1)) {
                continue;
            }
            let mut j = self.after_lines(close + 1);
            if !matches!(self.word(j), "(" | "[") {
                continue;
            }
            while matches!(self.word(j), "(" | "[") {
                let Some(&end) = self.layout.pairs.get(&j) else {
                    break;
                };
                j = self.after_lines(end + 1);
            }
            if self.word(j) == "{" && self.layout.pairs.contains_key(&j) {
                self.layout.functions.insert(i + 3, j);
                self.layout.bodies.insert(j);
            }
        }
    }

    // Kuma owns a field-only record until a C++ construct needs the
    // actual tag and member spellings. In particular, "using B=A" cannot
    // refer to the compiler's private name for a checked record A.
    fn cpp_fields(&self, t: &[Token]) -> bool {
        adjacent(t, "{", "}")
            || t.iter().skip(2).any(|w| {
                self.types.contains(&w.text)
                    || matches!(
                        w.text.as_str(),
                        ":" | "("
                            | "operator"
                            | "="
                            | "unsigned"
                            | "virtual"
                            | "*"
                            | "**"
                            | "&"
                            | "&&"
                            | "["
                            | "friend"
                            | "using"
                            | "typedef"
                            | "struct"
                            | "class"
                            | "union"
                            | "enum"
                            | "float"
                            | "short"
                            | "wchar_t"
                            | "char8_t"
                            | "char16_t"
                            | "char32_t"
                            | "signed"
                            | "volatile"
                    )
            })
            || t.windows(3).any(|w| {
                w[1].text == "long"
                    && w[0].text != "long"
                    && !matches!(w[2].text.as_str(), "long" | "double")
            })
            || t.windows(3)
                .any(|w| w[1].text == "::" && header(&w[0].text, &w[2].text).is_some())
    }

    // In "struct Tag value{...}" the braces initialize value. They do
    // not define Tag. An enum-key or a class-head with final is distinct.
    pub(super) fn elaborated(&self, start: usize, end: usize) -> bool {
        start + 2 < end
            && matches!(self.word(start), "struct" | "class" | "union" | "enum")
            && self.tokens[start + 1].kind == "IDENT"
            && !matches!(self.word(start + 1), "class" | "struct")
            && (matches!(self.word(start + 2), "*" | "**" | "&" | "&&")
                || self.tokens[start + 2].kind == "IDENT" && self.word(start + 2) != "final")
    }

    fn cpp_record_use(&self, start: usize, end: usize) -> bool {
        let mut tags = BTreeSet::from([self.word(start + 1)]);
        let mut bindings = BTreeSet::new();
        let mut closures = BTreeSet::new();
        for i in end..self.tokens.len() {
            let word = self.word(i);
            if matches!(word, "using" | "typedef" | "struct" | "class" | "union") {
                let part = &self.tokens[i..self.end(i)];
                if part.iter().skip(1).any(|w| tags.contains(w.text.as_str())) {
                    // Follow a field through a chain of aggregate types,
                    // but leave a chain used only by Kuma on the checked path.
                    if word != "struct"
                        || self.cpp_fields(part)
                        || self.elaborated(i, i + part.len())
                    {
                        return true;
                    }
                    tags.insert(self.word(i + 1));
                }
            }
            if tags.contains(word) && self.word(i - 1) != "struct" {
                let next = self.word(i + 1);
                if matches!(next, "{" | "*" | "**" | "&&" | "::")
                    || self.word(i - 1) == "<" && self.word(i - 2) == "template"
                    || self.tokens.get(i + 1).is_some_and(|v| v.kind == "IDENT")
                        && self.word(i + 2) == "["
                {
                    return true;
                }
                if self.layout.functions.contains_key(&(i + 2))
                    && adjacent(&self.tokens[i..self.end(i)], "return", "{")
                {
                    return true;
                }
                if !self.layout.lambdas.is_empty() {
                    let mut at = i + 1;
                    // Also recognize the enclosing variable in vector<A> v.
                    while matches!(self.word(at), ">" | ">>" | "&" | "const") {
                        at += 1;
                    }
                    if self.tokens.get(at).is_some_and(|v| v.kind == "IDENT") {
                        bindings.insert(self.word(at));
                    }
                }
            }
            if let Some(&body) = self.layout.lambdas.get(&i) {
                let close = self.layout.pairs.get(&body).copied().unwrap_or(body);
                if self.closure_uses(i, close, &bindings) {
                    return true;
                }
                if matches!(self.word(i - 1), "=" | ":=") {
                    closures.insert(self.word(i - 2));
                }
            }
            if closures.contains(word) && self.word(i + 1) == "(" {
                if let Some(&close) = self.layout.pairs.get(&(i + 1)) {
                    if self.tokens[i + 2..close]
                        .iter()
                        .any(|w| bindings.contains(w.text.as_str()))
                    {
                        return true;
                    }
                }
            }
        }
        // A const T& parameter also appears in Kuma callbacks. Only
        // native function/lambda parameters require the C++ layout.
        self.layout
            .functions
            .iter()
            .chain(&self.layout.lambdas)
            .any(|(&open, &body)| {
                if open >= body
                    || !self.tokens[open..body]
                        .iter()
                        .any(|t| tags.contains(t.text.as_str()))
                {
                    return false;
                }
                if self.word(open) == "(" {
                    let first = (0..open)
                        .rev()
                        .find(|&i| matches!(self.word(i), ";" | "{" | "}" | "\n"))
                        .map_or(0, |i| i + 1);
                    let signature = &self.tokens[first..body];
                    // A braced Kuma function such as i64 norm(const P& p)
                    // remains checked even though its parameter list and
                    // braces also match the C++ layout scanner.
                    if signature.iter().any(|t| self.kuma_type_word(&t.text)) {
                        return false;
                    }
                }
                true
            })
    }

    fn kuma_type_word(&self, name: &str) -> bool {
        matches!(
            name,
            "i32" | "i128" | "u32" | "u64" | "u128" | "str" | "vec" | "dict" | "rep" | "fn" | "def"
        ) || matches!(name, "ll" | "i64") && !self.types.contains(name)
    }

    // In a native definition, locate scalar aliases in declarator type
    // positions only. Never reinterpret a user's type, member or value name.
    pub(super) fn scalar_declarator(&self, start: usize, i: usize, end: usize) -> bool {
        if i <= start + 1
            || i + 1 >= end
            || self.tokens[start].indent != 0
            || !matches!(
                self.word(i),
                "ll" | "i64" | "i32" | "u32" | "u64" | "str" | "string" | "f64" | "ld"
            )
            || self.types.contains(self.word(i))
        {
            return false;
        }
        if self.word(start) == "struct" {
            return matches!(self.word(i - 1), "{" | ";" | "\n" | "const" | "static")
                && self.tokens[i + 1].kind == "IDENT";
        }
        let Some((&open, &body)) = self.layout.functions.range(start..end).next() else {
            return false;
        };
        let before = i - 1 - usize::from(self.word(i - 1) == "const");
        let mut after = i + 1;
        while matches!(self.word(after), "&" | "&&" | "*" | "const") {
            after += 1;
        }
        // Named Kuma parameters still go to the checked function parser.
        before >= open
            && i < body
            && self.word(start) != "template"
            && (before == open || self.word(before) == ",")
            && (matches!(self.word(after), "," | ")")
                || self.word(i) == "string"
                    && self.tokens.get(after).is_some_and(|t| t.kind == "IDENT"))
    }

    // A semicolon at block level distinguishes a statement sequence
    // containing labels or a ternary from a Kuma dictionary literal.
    fn block_separator(&self, start: usize, end: usize) -> bool {
        let mut i = start + 1;
        while i < end {
            if self.word(i) == ";" {
                return true;
            }
            if let Some(&close) = self.layout.pairs.get(&i) {
                i = i.max(close);
            }
            i += 1;
        }
        false
    }

    pub(super) fn group_contents(&self, mut i: usize, mut end: usize) -> (usize, usize) {
        loop {
            while i < end && self.word(i) == "\n" {
                i += 1;
            }
            while i < end && self.word(end - 1) == "\n" {
                end -= 1;
            }
            if end <= i + 1 || self.word(i) != "(" || self.layout.pairs.get(&i) != Some(&(end - 1))
            {
                return (i, end);
            }
            i += 1;
            end -= 1;
        }
    }

    pub(super) fn form(&self, start: usize, end: usize, scope_end: usize) -> Option<Form> {
        use Form::*;
        let t = &self.tokens[start..end];
        let head = self.word(start);
        let second = self.word(start + 1);
        if self.local_imports(start, end).is_some() {
            return Some(Statement);
        }
        if standard_import(t) && self.after_lines(0) == start {
            return Some(Definition);
        }
        // A declaration using := can take an actual native call or closure.
        // Never use this path to recover from a rejected Kuma initializer.
        if second == ":="
            && t.len() > 2
            && t[0].kind == "IDENT"
            && (self.layout.lambdas.range(start + 2..end).next().is_some()
                || (start + 2..end).any(|i| self.names.contains(self.word(i)) || self.imported(i)))
            && !t[2..].iter().any(|w| {
                matches!(
                    w.text.as_str(),
                    "input" | "cpp" | ":=" | "=>" | "**=" | "..="
                )
            })
            && self.native_expression(start + 2, end)
        {
            return Some(Inferred);
        }
        if head == "do"
            && !matches!(second, ":=" | "=")
            && adjacent(t, "while", "(")
            && !t.iter().any(|w| {
                matches!(
                    w.text.as_str(),
                    "input" | ":=" | "cpp" | "print" | "println"
                )
            })
        {
            // Keep the checked post-test loop whenever possible. A native
            // condition (e.g. a C++ closure) needs its complete do statement.
            let begin = self.after_lines(start + 1);
            if self.word(begin) != "{" && begin < end {
                return Some(Statement);
            }
            if let Some(&close) = self.layout.pairs.get(&begin) {
                let test = self.after_lines(close + 1);
                if self.word(test) == "while" && test < end && self.native_expression(test, end) {
                    return Some(Statement);
                }
            }
        }
        // Only an explicit alias followed by an unambiguous declarator
        // can change the meaning of a Kuma bare output keyword here.
        if matches!(head, "read" | "write")
            && self.types.contains(head)
            && t.get(1).is_some_and(|n| n.kind == "IDENT")
            && matches!(self.word(start + 2), "{" | "(")
        {
            return Some(Statement);
        }
        if matches!(
            head,
            "cpp"
                | "do"
                | "fn"
                | "def"
                | "main"
                | "read"
                | "write"
                | "rep"
                | "else"
                | "catch"
                | "finally"
        ) || matches!(second, ":=")
            || t.iter().any(|k| {
                matches!(
                    k.text.as_str(),
                    "cpp" | ":=" | "=>" | "input" | "**=" | "..="
                )
            })
        {
            return None;
        }
        // Accept explicit aliases only when they preserve the Kuma type.
        if ["ll", "i64"].iter().any(|&name| {
            t.iter()
                .map(|x| x.text.as_str())
                .eq(["using", name, "=", "long", "long"])
                || t.iter()
                    .map(|x| x.text.as_str())
                    .eq(["typedef", "long", "long", name])
        }) {
            return Some(Definition);
        }
        if t.iter().enumerate().any(|(i, x)| {
            (i == 0 || !matches!(t[i - 1].text.as_str(), "." | "->"))
                && self.kuma_type_word(&x.text)
                && !self.scalar_declarator(start, start + i, end)
        }) {
            return None;
        }
        let attribute =
            head == "["
                && second == "["
                && self
                    .tokens
                    .get(start + 2)
                    .is_some_and(|t| t.kind == "IDENT")
                && self.layout.pairs.get(&start).is_some_and(|close| {
                    *close + 1 < end && self.tokens[*close + 1].kind == "IDENT"
                });
        // [[value]] and [[std::size(a)]] are nested Kuma lists. Only a
        // scoped attribute outside the expression namespaces is unambiguous.
        if head == "["
            && second == "["
            && self.layout.pairs.get(&start) == Some(&(end - 1))
            && self.word(start + 3) == "::"
            && !matches!(self.word(start + 2), "std" | "atcoder")
            && !self.names.contains(self.word(start + 2))
        {
            return Some(Statement);
        }
        if head == "extern" && matches!(second, "\"C\"" | "\"C++\"") {
            return Some(Definition);
        }
        if self.checked_function(start, end) {
            return None;
        }
        if self.definition(start, end, attribute) {
            return Some(Definition);
        }
        if self.elaborated(start, end) {
            return Some(Statement);
        }
        if head == "struct" {
            // Keep field-only Kuma records checked. A member, inheritance,
            // designated initializer or native declarator needs C++ layout.
            if !contains(t, "{") {
                return (self.word(end) == ";" && t.len() == 2).then_some(Definition);
            }
            let native_record = self.cpp_fields(t)
                || self.cpp_record_use(start, end)
                || self.tokens.windows(2).any(|w| {
                    w[0].text == "." && w[1].text == "*"
                        || w[0].text == "{" && w[1].text == "."
                        || w[0].text == "auto" && w[1].text == "*"
                });
            return native_record.then_some(if t[0].indent == 0 {
                Definition
            } else {
                Statement
            });
        }
        if matches!(head, "class" | "enum" | "union") && t[0].indent == 0 {
            return Some(Definition);
        }
        if matches!(head, "if" | "while" | "switch" | "for" | "try") {
            return self.native_control(start, end).then_some(Statement);
        }
        if head == "{"
            && t[0].indent == 0
            && contains(t, ";")
            && (!contains(t, ":") || self.block_separator(start, end))
            && !self.tokens[..start]
                .iter()
                .rev()
                .find(|t| t.kind != "NEWLINE")
                .is_some_and(|t| matches!(t.text.as_str(), "do" | "else" | "try" | ")"))
        {
            return Some(Statement);
        }
        if head == "{" || (head == "[" && !attribute && !self.layout.lambdas.contains_key(&start)) {
            return None;
        }
        if cpp_head(head) && t.len() > 1 && !matches!(second, "=" | "+=" | "-=" | "++" | "--")
            || attribute
            || second == ":"
                && self
                    .tokens
                    .windows(2)
                    .any(|w| w[0].text == "goto" && w[1].text == head)
        {
            return Some(Statement);
        }
        if (cpp_type(head) || matches!(head, "std" | "const" | "::"))
            && (t.iter().any(|w| w.kind == "IDENT" && !w.text.is_ascii())
                || t.iter().any(|w| native_binding_shadow(&w.text))
                    && (adjacent(t, "std", "::")
                        || self.word(start + usize::from(head == "const")) == "auto"
                            && contains(t, "=")))
            && self
                .declarations(start, end, Statement)
                .iter()
                .any(|n| !n.text.is_ascii() || native_binding_shadow(&n.text))
        {
            return Some(Statement);
        }
        if self.native_declarator(start, end) || self.native_lookup(start, end, scope_end) {
            return Some(Statement);
        }
        if t.len() >= 6
            && t[0].kind == "IDENT"
            && second == "."
            && self.word(start + 3) == "("
            && self.layout.pairs.get(&(start + 3)) == Some(&(end - 1))
        {
            let arg = start + 4;
            let close = end - 1;
            match self.word(start + 2) {
                "push_range" if self.names.contains(head) => {
                    // Check named Kuma views in sema. A qualified C++ range
                    // or a native function still gets ordinary C++ lookup.
                    let (first, stop) = self.group_contents(arg, close);
                    let name = self.word(first);
                    if first < stop
                        && !self.names.contains(name)
                        && (first + 1 == stop && self.tokens[first].kind == "IDENT"
                            || matches!(name, "enumerate_view" | "zip_view" | "product")
                                && self.word(first + 1) == "("
                                && self.layout.pairs.get(&(first + 1)) == Some(&(stop - 1)))
                    {
                        return Some(PushRange);
                    }
                }
                "replace_with_range" if !self.names.contains(head) => {
                    // Integer endpoints select Kuma's checked string edit.
                    // Keep iterator endpoints with the C++ overload.
                    if let Some(comma) = (arg..close).rfind(|&i| self.word(i) == ",") {
                        let (first, stop) = self.group_contents(comma + 1, close);
                        if first + 1 == stop
                            && self.names.contains(self.word(first))
                            && !self.native_expression(arg, comma)
                            && !self.tokens[arg..comma].windows(2).any(|w| {
                                matches!(w[0].text.as_str(), "begin" | "cbegin" | "end" | "cend")
                                    && w[1].text == "("
                            })
                        {
                            return None;
                        }
                    }
                }
                _ => {}
            }
        }
        let native = self.native_expression(start, end);
        native.then_some(match head {
            "print" | "println" if matches!(second, "=" | "+=" | "-=" | "++" | "--" | ".") => {
                Statement
            }
            "print" => Print,
            "println" => Println,
            "return" => Return,
            _ => Statement,
        })
    }

    // Typed functions with braces already belong to Kuma, including on
    // Mobile. Preserve that route unless the signature or usage requires
    // C++ linkage, overloads, declarators or C++ arithmetic conversions.
    fn checked_function(&self, start: usize, end: usize) -> bool {
        let head = self.word(start);
        if !(matches!(head, "int" | "bool" | "char" | "void" | "double")
            || head == "long" && self.word(start + 1) == "long"
            || head == "std"
                && self.word(start + 1) == "::"
                && crate::parser::is_std_type(self.word(start + 2)))
        {
            return false;
        }
        let Some((&open, &body)) = self.layout.functions.range(start..end).next() else {
            return false;
        };
        if open < start + 2
            || body <= open
            || body >= end
            || self.layout.pairs.get(&body) != Some(&(end - 1))
            || !self
                .layout
                .pairs
                .get(&open)
                .is_some_and(|&close| self.after_lines(close + 1) == body)
        {
            return false;
        }
        let name = self.word(open - 1);
        if self.names.contains(name)
            || name == "main"
            || crate::parser::is_bare_call(name)
            || self
                .layout
                .functions
                .iter()
                .any(|(&other, _)| other != open && other > 0 && self.word(other - 1) == name)
            || self.tokens.iter().enumerate().any(|(i, t)| {
                // A bare function used as a pointer or callback needs
                // linkage. A namesake parameter in another function does not.
                i > 0
                    && (i < start || i >= end)
                    && t.text == name
                    && self.word(i + 1) != "("
                    && matches!(
                        self.word(i - 1),
                        "&" | "=" | "(" | "," | "<" | "[" | "?" | ":"
                    )
            })
        {
            return false;
        }
        let signature = &self.tokens[start..body];
        if signature.iter().any(|w| {
            self.names.contains(&w.text)
                || matches!(
                    w.text.as_str(),
                    "*" | "**"
                        | "&&"
                        | "["
                        | "="
                        | "auto"
                        | "..."
                        | "."
                        | ".."
                        | "operator"
                        | "->"
                        | "requires"
                        | "noexcept"
                )
        }) {
            return false;
        }
        // Only count unnamed parameters at the outer level, not the
        // arguments of a type such as std::pair<int, int>.
        let mut arg = open + 1;
        while arg < body {
            if self.word(arg) == "<" {
                arg = self.after_angles(arg, body);
                if matches!(self.word(self.after_lines(arg)), "," | ")") {
                    return false;
                }
            } else {
                if (cpp_type(self.word(arg))
                    || matches!(self.word(arg), "&" | "const")
                    || self.word(arg - 1) == "::" && crate::parser::is_std_type(self.word(arg))
                    || self.scalar_declarator(start, arg, end))
                    && matches!(self.word(self.after_lines(arg + 1)), "," | ")")
                {
                    return false;
                }
                arg += 1;
            }
        }
        for i in body + 1..end {
            let word = self.word(i);
            if cpp_head(word)
                || cpp_expr(word)
                || self.names.contains(word)
                || word == "operator"
                || word == "try" && self.native_control(i, self.end(i).min(end))
                || matches!(word, "if" | "while" | "for" | "switch") && self.native_control(i, end)
            {
                return false;
            }
            if word == "return" {
                let first = self.after_lines(i + 1);
                if self.word(first) == "{" {
                    return false;
                }
                if head == "int" && first < end {
                    let stop = self.end(first).min(end);
                    // A literal alone is checked contextually. Inside an
                    // arithmetic expression Kuma gives it i64, while a
                    // native int return uses C++ promotions and conversions.
                    if self.native_int_result(first, stop) {
                        return false;
                    }
                }
            }
        }
        true
    }

    // Arguments, indices and template parameters have their own type
    // contexts. A signed or parenthesized literal can still be checked as
    // int. Keep an arithmetic result such as n+1 under C++ conversions.
    fn native_int_result(&self, mut first: usize, mut stop: usize) -> bool {
        while stop > first + 1
            && self.word(first) == "("
            && self.layout.pairs.get(&first) == Some(&(stop - 1))
        {
            first += 1;
            stop -= 1;
        }
        let mut arithmetic = false;
        let mut literal = false;
        let mut i = first;
        while i < stop {
            match self.word(i) {
                "size" | "length" | "ssize" if self.word(i + 1) == "(" => return true,
                "(" | "[" | "{" => {
                    let close = self.layout.pairs.get(&i).copied().unwrap_or(i);
                    if i == first
                        && close < stop
                        && self.tokens[i..close].iter().any(|t| t.kind == "NUMBER")
                    {
                        literal = true;
                    }
                    i = close;
                }
                "<" if i >= 2 && self.word(i - 2) == "::" => {
                    i = self.after_angles(i, stop);
                    continue;
                }
                "+" | "-" | "*" | "/" | "%" | "|" | "&" | "^" | "<<" | ">>" | "?" if i > first => {
                    arithmetic = true
                }
                _ => literal |= self.tokens[i].kind == "NUMBER",
            }
            i += 1;
        }
        arithmetic && literal
    }

    fn definition(&self, start: usize, end: usize, attribute: bool) -> bool {
        let t = &self.tokens[start..end];
        let head = self.word(start);
        let second = self.word(start + 1);
        let global_alias = t[0].indent == 0
            && !contains(t, "decltype")
            && (head == "typedef" || head == "using" && self.word(start + 2) == "=");
        // Most variable declarations live in implicit main. A constexpr
        // used by a file-scope C++ function must precede that definition.
        let global_constant = head == "constexpr"
            && t[0].indent == 0
            && cpp_type(second)
            && t.get(2).is_some_and(|name| {
                name.kind == "IDENT"
                    && !cpp_type(&name.text)
                    && self.layout.functions.range(end..).any(|(_, &body)| {
                        self.layout
                            .pairs
                            .get(&body)
                            .is_some_and(|&close| contains(&self.tokens[body..close], &name.text))
                    })
            });
        let definition = matches!(head, "template" | "concept")
            || global_alias
            || global_constant
            || head == "namespace" && contains(t, "{")
            || (cpp_type(head) || head == "std" || self.names.contains(head))
                && contains(t, "(")
                && (adjacent(t, "=", "delete") || contains(t, "operator") && contains(t, "{"));
        let native_fn = (cpp_type(head)
            || self.elaborated(start, end)
            || self.names.contains(head)
            || matches!(
                head,
                "constexpr"
                    | "consteval"
                    | "inline"
                    | "static"
                    | "std"
                    | "decltype"
                    | "const"
                    | "volatile"
            )
            || attribute)
            && self
                .layout
                .functions
                .range(start..end)
                .any(|(&open, &body)| {
                    open > start
                        && body < end
                        && self.word(open - 1) != "main"
                        && !self.tokens[start..open].iter().any(|x| x.text == "=")
                });
        // Without a following definition an empty () is ambiguous in
        // implicit main. A matching definition makes the prototype explicit.
        let prototype = cpp_type(head)
            && self.word(start + 2) == "("
            && self.layout.pairs.get(&(start + 2)) == Some(&(end - 1))
            && (self.word(start + 3) == ")"
                || cpp_type(self.word(start + 3))
                || matches!(self.word(start + 3), "const" | "std")
                || self.types.contains(self.word(start + 3)))
            && self
                .layout
                .functions
                .range(end..)
                .any(|(&open, _)| self.word(open - 1) == second);
        definition || prototype || native_fn && !contains(t, "print") && !contains(t, "println")
    }

    fn condition_end(&self, mut i: usize, end: usize) -> usize {
        while i < end {
            match self.word(i) {
                "\n" | "{" | ";" | "}" => break,
                "(" | "[" => i = self.layout.pairs.get(&i).copied().unwrap_or(i),
                _ => {}
            }
            i += 1;
        }
        i
    }

    // For an indented or mixed body keep only the control header native.
    // A "for" initializer stops at its own separator, not at a comma or
    // semicolon in a nested call. A trailing do/while test has no body.
    pub(super) fn control_header(&self, start: usize, end: usize) -> Option<(Form, usize)> {
        let keyword = self.word(start);
        let form = match keyword {
            "if" => Form::If,
            "while" | "for" => Form::Loop,
            _ => return None,
        };
        let open = start + 1 + usize::from(keyword == "if" && self.word(start + 1) == "constexpr");
        if self.word(open) != "(" {
            if keyword == "for" || open != start + 1 || self.post_test(start) {
                return None;
            }
            let stop = self.condition_end(open, end);
            let body = self.after_lines(stop);
            if stop <= open
                || !matches!(self.word(stop), "{" | "\n")
                || self.word(body) != "{"
                    && !self
                        .tokens
                        .get(body)
                        .is_some_and(|t| t.indent > self.tokens[start].indent)
                || self.tokens[open..stop]
                    .iter()
                    .any(|t| matches!(t.text.as_str(), ":=" | "=" | "input" | "cpp" | "=>" | "..="))
                || !self.native_expression(open, stop)
            {
                return None;
            }
            return Some((form, stop));
        }
        let close = *self.layout.pairs.get(&open)?;
        if close >= end || !matches!(self.word(close + 1), "\n" | "{") {
            return None;
        }
        let header = &self.tokens[open + 1..close];
        if header.iter().any(|t| {
            matches!(
                t.text.as_str(),
                "input" | ":=" | "cpp" | "=>" | "i32" | "str" | "vec" | "dict"
            ) || matches!(t.text.as_str(), "ll" | "i64") && !self.types.contains(&t.text)
        }) {
            return None;
        }
        let first = self.after_lines(open + 1);
        if first >= close {
            return None;
        }
        let (init_end, _) = self.first_declarator(first, close);
        let native_init = self.native_declarator(first, init_end)
            || self.word(first) == "using"
                && self.word(first + 2) == "="
                && self.word(init_end) == ";";
        let lambda = self.layout.lambdas.range(first..close).next().is_some();
        // A C++ lookup in an init-statement can yield a native map
        // iterator, including operator-> in the following body.
        let lookup = init_end < close
            && self.word(init_end) == ";"
            && contains(&self.tokens[first..init_end], "auto")
            && self.tokens[first..init_end].windows(2).any(|w| {
                w[0].text == "."
                    && matches!(w[1].text.as_str(), "find" | "lower_bound" | "upper_bound")
            })
            && adjacent(&self.tokens[init_end..close], ".", "end");
        let needs_header = native_init || lambda || lookup || self.native_control(start, close + 1);
        if !needs_header || keyword == "while" && self.post_test(start) {
            return None;
        }
        // Even an entirely C++-looking body in implicit main can contain
        // Kuma declarations. Lower it statement by statement for value
        // initialization, shadowing and checked subscripts.
        Some((form, close + 1))
    }

    fn post_test(&self, start: usize) -> bool {
        let previous = |mut i: usize| {
            while i > 0 && self.word(i - 1) == "\n" {
                i -= 1;
            }
            i.checked_sub(1)
        };
        previous(start)
            .filter(|&i| self.word(i) == "}")
            .and_then(|i| self.layout.pairs.get(&i))
            .and_then(|&open| previous(open))
            .is_some_and(|i| self.word(i) == "do")
    }

    pub(super) fn first_declarator(&self, mut i: usize, end: usize) -> (usize, bool) {
        while i < end {
            match self.word(i) {
                ";" => return (i, true),
                ":" => return (i, false),
                "(" | "[" | "{" => i = self.layout.pairs.get(&i).copied().unwrap_or(i),
                _ => {}
            }
            i += 1;
        }
        (end, false)
    }

    pub(super) fn body_end(&self, start: usize, after_header: usize) -> usize {
        let mut body = self.after_lines(after_header);
        let mut has_else = self.word(start) == "if";
        loop {
            let mut tail = body;
            if self.word(body) == "{" {
                tail = self.layout.pairs.get(&body).copied().unwrap_or(body) + 1;
            } else {
                while tail < self.tokens.len()
                    && (self.tokens[tail].kind == "NEWLINE"
                        || self.tokens[tail].indent > self.tokens[start].indent)
                {
                    tail += 1;
                }
            }
            let next = self.after_lines(tail);
            if !has_else || self.word(next) != "else" {
                return tail;
            }
            body = self.after_lines(next + 1);
            has_else = self.word(body) == "if";
            if has_else {
                let stop = self.condition_end(body + 1, self.tokens.len());
                body = self.after_lines(stop);
            }
        }
    }

    fn native_control(&self, start: usize, end: usize) -> bool {
        let t = &self.tokens[start..end];
        let head = self.word(start);
        let second = self.word(start + 1);
        // Keep ordinary standard exceptions, handler references and
        // rethrows on the checked path, including inside typed functions.
        if head == "try" {
            if !contains(t, "catch")
                || contains(t, "finally")
                || contains(t, "print")
                || contains(t, "println")
            {
                return false;
            }
            return self.native_expression(start, end)
                || t.windows(4).any(|w| {
                    if w[0].text != "std" || w[1].text != "::" {
                        return false;
                    }
                    let name = w[2].text.as_str();
                    if crate::parser::is_std_exception(name) {
                        return w[3].text == "{";
                    }
                    name != "ranges"
                        && !crate::parser::is_std_type(name)
                        && crate::parser::std_header(name).is_none()
                });
        }
        if second == "constexpr"
            || second == "consteval"
            || contains(t, "fallthrough")
            || head == "for"
                && second == "("
                && (adjacent(t, ":", "{") || adjacent(t, "const", "&"))
            || head == "switch" && contains(t, "using")
        {
            return true;
        }
        if second == "(" {
            let Some(&close) = self.layout.pairs.get(&(start + 1)) else {
                return false;
            };
            if head == "while" && self.post_test(start) {
                return false;
            }
            let single = |close: usize| {
                matches!(self.word(close + 1), ";" | "++" | "--" | "[")
                    || self.tokens.get(close + 1).is_some_and(|token| {
                        token.kind == "IDENT" && !matches!(token.text.as_str(), "and" | "or" | "in")
                    })
            };
            let unbraced = single(close)
                || self.tokens[close + 1..end]
                    .iter()
                    .enumerate()
                    .any(|(j, token)| {
                        let open = close + 2 + j;
                        matches!(token.text.as_str(), "if" | "while" | "for")
                            && self.word(open) == "("
                            && self
                                .layout
                                .pairs
                                .get(&open)
                                .is_some_and(|&last| single(last))
                    });
            let array_decl = self.tokens[start..=close]
                .windows(3)
                .any(|t| cpp_type(&t[0].text) && t[1].kind == "IDENT" && t[2].text == "[");
            if unbraced
                || array_decl
                || self.native_expression(start, close + 1)
                || self.tokens[start..=close]
                    .iter()
                    .any(|x| self.names.contains(&x.text) || x.text == "cin")
            {
                return true;
            }
        }
        false
    }

    // Only a top-level initializer can request C++ unsigned literal
    // conversion. Do not confuse T item(bad=9) with T item=9.
    fn numeric_initializer(&self, mut at: usize, end: usize) -> bool {
        while at + 1 < end {
            match self.word(at) {
                "=" if self.tokens[at + 1].kind == "NUMBER" => return true,
                "(" | "[" | "{" => at = self.layout.pairs.get(&at).copied().unwrap_or(at),
                _ => {}
            }
            at += 1;
        }
        false
    }

    fn native_lookup(&self, start: usize, end: usize, scope_end: usize) -> bool {
        let at = start + usize::from(self.word(start) == "const");
        if self.word(at) != "auto" || at + 5 >= end {
            return false;
        }
        // Insertion results are std::pair<iterator,bool> only for some
        // containers. Leave the decomposition and overload to C++.
        if self.bindings(start, end).is_some() {
            return self.tokens[start..end].windows(3).any(|w| {
                w[0].text == "."
                    && matches!(
                        w[1].text.as_str(),
                        "insert" | "emplace" | "try_emplace" | "insert_or_assign"
                    )
                    && w[2].text == "("
            });
        }
        // Kuma methods can return an index. Select the C++ member only for
        // a whole lookup whose result is used as an iterator in this scope.
        let binding = at + 1 + usize::from(self.word(at + 1) == "const");
        let name = self.word(binding);
        let owner = self.word(binding + 2);
        if self.word(binding + 1) != "="
            || self.word(binding + 3) != "."
            || !matches!(
                self.word(binding + 4),
                "find" | "lower_bound" | "upper_bound"
            )
            || self.word(binding + 5) != "("
            || self.layout.pairs.get(&(binding + 5)) != Some(&(end - 1))
        {
            return false;
        }
        let edge = |j| {
            self.word(j) == owner
                && self.word(j + 1) == "."
                && matches!(self.word(j + 2), "begin" | "cbegin" | "end" | "cend")
                && self.word(j + 3) == "("
                && self.word(j + 4) == ")"
        };
        let mut i = end;
        while i < scope_end {
            if self.tokens[i].indent < self.tokens[start].indent && self.word(i) != "\n" {
                break;
            }
            if let Some(&body) = self.layout.lambdas.get(&i) {
                // Do not infer the enclosing kind from a closure's parameter.
                if self.tokens[i + 1..body].windows(2).any(|w| {
                    w[1].text == name
                        && (cpp_type(&w[0].text) || matches!(w[0].text.as_str(), "*" | "&&"))
                        || w[0].text == name && w[1].text == "="
                }) {
                    i = self.layout.pairs.get(&body).copied().unwrap_or(body) + 1;
                    continue;
                }
            }
            if self.word(i) != name {
                i += 1;
                continue;
            }
            let before = self.word(i - 1);
            let after = self.word(i + 1);
            if cpp_type(before) || after == ":=" || before == "*" && cpp_type(self.word(i - 2)) {
                break;
            }
            if after == "->"
                || before == "*"
                    && matches!(
                        self.word(i - 2),
                        "print" | "println" | "(" | "[" | "," | "=" | "<<" | "return"
                    )
                || matches!(after, "==" | "!=") && edge(i + 2)
                || i >= 6 && matches!(before, "==" | "!=") && edge(i - 6)
                || i >= 10
                    && self.word(i - 10) == "std"
                    && self.word(i - 9) == "::"
                    && self.word(i - 8) == "distance"
                    && self.word(i - 7) == "("
                    && edge(i - 6)
                    && before == ","
            {
                return true;
            }
            i += 1;
        }
        false
    }

    fn parenthesized_declarator(&self, i: usize, end: usize) -> bool {
        i + 3 < end
            && self.word(i) == "("
            && self.tokens[i + 1].kind == "IDENT"
            && self.word(i + 2) == ")"
            && matches!(self.word(i + 3), "(" | "{" | "=" | "[")
    }

    fn native_declarator(&self, start: usize, end: usize) -> bool {
        let t = &self.tokens[start..end];
        let head = self.word(start);
        let mut base = start + usize::from(head == "const");
        base += usize::from(self.word(base) == "::");
        let ty = self.word(base);
        let mut name = base + 1;
        while name < end && cpp_type(self.word(name)) {
            name += 1;
        }
        if cpp_type(ty)
            && name < end
            && (matches!(self.word(name), "*" | "**" | "&&" | "const" | "volatile")
                || self.word(name) == "("
                    && (matches!(self.word(name + 1), "*" | "&")
                        || self.parenthesized_declarator(name, end))
                || self.word(name) == "&"
                    && self.word(name + 2) == "="
                    && !contains(t, "[")
                    && !contains(t, ".")
                    && t.windows(4).any(|w| {
                        w[0].text == "?"
                            && w[1].kind == "IDENT"
                            && w[2].text == ":"
                            && w[3].kind == "IDENT"
                    })
                || self.tokens[name].kind == "IDENT" && self.word(name + 1) == "["
                || ty == "auto"
                    && (adjacent(t, "=", "{") && !adjacent(t, "{", "}") && !contains(t, ":")
                        || adjacent(t, "auto", "(")
                        || adjacent(t, "=", "new")
                        || adjacent(t, "=", "&"))
                || self.word(name + 1) == "::" && self.word(name + 2) == "*"
                || matches!(
                    ty,
                    "short" | "wchar_t" | "char8_t" | "char16_t" | "char32_t" | "float"
                )
                || ty == "long" && !matches!(self.word(base + 1), "long" | "double")
                || matches!(ty, "signed" | "unsigned")
                    && (matches!(self.word(base + 1), "char" | "short")
                        || self.word(base + 1) == "long" && self.word(base + 2) != "long"
                        || ty == "unsigned" && self.numeric_initializer(name, end))
                || head == "const"
                    && ty != "auto"
                    && self.word(name) == "&"
                    && name + 4 == end
                    && self.word(name + 2) == "="
                    && self.tokens[name + 3].kind == "NUMBER")
        {
            return true;
        }
        if self.word(base + 1) == "::"
            && (ty == "std" && self.word(base + 2) == "string"
                || ty == "atcoder" && crate::acl::type_header(self.word(base + 2)).is_some())
            && (matches!(
                self.word(base + 3),
                "*" | "**" | "const" | "volatile" | "&&"
            ) || self.word(base + 4) == "[")
        {
            return true;
        }
        if ty == "std" && self.word(base + 1) == "::" && self.word(base + 3) == "<" {
            let declarator = self.after_angles(base + 3, end);
            if declarator < end
                && (matches!(
                    self.word(declarator),
                    "*" | "**" | "const" | "volatile" | "::"
                ) || matches!(self.word(base + 2), "pair" | "tuple")
                    && declarator > base + 4
                    && contains(&self.tokens[base + 4..declarator], "const")
                    || self.tokens[base + 4..end].windows(3).any(|w| {
                    w[0].text == "std"
                        && w[1].text == "::"
                        && matches!(
                            w[2].text.as_str(),
                            "greater" | "less" | "hash" | "equal_to" | "allocator"
                        )
                }) || self.tokens[declarator].kind == "IDENT"
                    && self.word(declarator + 1) == "[")
            {
                return true;
            }
        }
        // A leading const qualifies the deduced object, not the element types.
        let start = start + usize::from(head == "const");
        if self.word(start) == "std"
            && self.word(start + 1) == "::"
            && self.word(start + 2) != "string"
            && crate::standard::type_header(self.word(start + 2)).is_some()
            && self
                .tokens
                .get(start + 3)
                .is_some_and(|n| n.kind == "IDENT")
            && matches!(self.word(start + 4), "(" | "{")
            && self
                .layout
                .pairs
                .get(&(start + 4))
                .is_some_and(|c| *c > start + 5)
            && !contains(t, "=")
            && (contains(t, ",")
                || self.tokens[start + 5].kind != "IDENT"
                || self.names.contains(self.word(start + 5))
                || contains(&self.tokens[..start], self.word(start + 5)))
        {
            return true;
        }
        false
    }

    // Checked Kuma tuples have at least two fields. Keep zero- and
    // one-field std::tuple specializations on the C++ side of the boundary.
    fn short_standard_tuple(&self, open: usize, end: usize) -> bool {
        if matches!(self.word(open), "(" | "{") {
            return self.layout.pairs.get(&open) == Some(&self.after_lines(open + 1));
        }
        if self.word(open) != "<" {
            return false;
        }
        let mut depth = 1;
        for i in open + 1..end {
            match self.word(i) {
                "," if depth == 1 => return false,
                "<" => depth += 1,
                ">" => depth -= 1,
                ">>" => depth -= 2,
                _ => {}
            }
            if depth <= 0 {
                return true;
            }
        }
        false
    }

    // Indexed reads use Kuma's checked tuple accessor. Selecting by type
    // or writing through the reference requires the C++ overload set.
    fn native_get(&self, open: usize, end: usize) -> bool {
        if self.word(open) != "<" {
            return false;
        }
        let first = self.after_lines(open + 1);
        if cpp_type(self.word(first))
            || self.word(first) == "std"
            || self.types.contains(self.word(first))
        {
            return true;
        }
        let call = self.after_angles(open, end);
        self.word(call) == "("
            && self.layout.pairs.get(&call).is_some_and(|&close| {
                close + 1 < end
                    && matches!(
                        self.word(close + 1),
                        "=" | "+="
                            | "-="
                            | "*="
                            | "/="
                            | "%="
                            | "|="
                            | "&="
                            | "^="
                            | "<<="
                            | ">>="
                            | "++"
                            | "--"
                    )
            })
    }

    pub(super) fn native_expression(&self, start: usize, end: usize) -> bool {
        let t = &self.tokens[start..end];
        let head = self.word(start);
        let second = self.word(start + 1);
        // A non-empty braced list on a plain assignment or container
        // insertion is not a Kuma dictionary. Keep declarations (where
        // the checker knows the destination type) on the checked path.
        let list_target = !contains(t, ":")
            && !adjacent(t, "{", "}")
            && (t.first().is_some_and(|token| token.kind == "IDENT")
                && second == "="
                && self.word(start + 2) == "{"
                || t.windows(3)
                    .any(|w| w[0].text == "]" && w[1].text == "=" && w[2].text == "{")
                    && second == "["
                || t.windows(4).any(|w| {
                    w[0].text == "."
                        && matches!(w[1].text.as_str(), "push_back" | "push_front" | "insert")
                        && w[2].text == "("
                        && w[3].text == "{"
                }));
        let assignment_expr = t.windows(3).any(|w| {
            w[0].text == "("
                && w[1].kind == "IDENT"
                && matches!(
                    w[2].text.as_str(),
                    "+=" | "-=" | "*=" | "/=" | "%=" | "<<=" | ">>=" | "|=" | "&=" | "^="
                )
        });
        let conditional_target = head == "("
            && self.layout.pairs.get(&start).is_some_and(|&close| {
                close + 1 < end
                    && self.word(close + 1) == "="
                    && contains(&self.tokens[start + 1..close], "?")
            });
        list_target
            || adjacent(t, "(", "{") && contains(t, ";")
            || t.len() > 4 && second == "=" && t[2].kind == "IDENT" && t[3].text == "="
            || assignment_expr
            || conditional_target
            || self.layout.lambdas.range(start..end).next().is_some()
            || matches!(head, "print" | "println")
                && second == "["
                && contains(t, "{")
                && contains(t, "]")
            || t.iter().enumerate().any(|(n, tok)| {
                let i = start + n;
                let word = tok.text.as_str();
                cpp_literal(tok)
                    || n > 0
                        && cpp_type(word)
                        && self.word(i + 1) == "{"
                        && matches!(self.word(i - 1), "=" | "(" | "," | "return")
                    || tok.kind == "NUMBER" && native_number(word, self.word(i + 1))
                    || tok.kind == "STRING"
                        && self.tokens.get(i + 1).is_some_and(|n| n.kind == "STRING")
                    || cpp_expr(word)
                        && (matches!(self.word(i + 1), "(" | "<") || word == "nullptr")
                    || word == "not"
                        && i + 1 < end
                        && !matches!(self.word(i + 1), "=" | ":=" | ";" | "," | ")")
                    || matches!(
                        word,
                        "and"
                            | "or"
                            | "xor"
                            | "bitand"
                            | "bitor"
                            | "and_eq"
                            | "or_eq"
                            | "xor_eq"
                            | "not_eq"
                            | "compl"
                    ) && n > 0
                        && i + 1 < end
                    || word == "std"
                        && self.word(i + 1) == "::"
                        && (self.word(i + 2) == "string"
                            && self.word(i + 3) == "::"
                            && self.word(i + 4) == "npos"
                            || self.word(i + 2) == "tuple" && self.short_standard_tuple(i + 3, end)
                            || self.word(i + 2) == "get" && self.native_get(i + 3, end)
                            || self.word(i + 2) == "vector" && self.word(i + 3) == "("
                            || matches!(
                                self.word(i + 2),
                                "set"
                                    | "multiset"
                                    | "unordered_set"
                                    | "unordered_multiset"
                                    | "map"
                                    | "multimap"
                                    | "unordered_map"
                                    | "unordered_multimap"
                                    | "deque"
                                    | "list"
                                    | "stack"
                                    | "queue"
                            ) && matches!(self.word(i + 3), "(" | "{"))
                    || word == "std"
                        && self.word(i + 1) == "::"
                        && matches!(self.word(i + 2), "min" | "max" | "minmax")
                        && self.word(i + 3) == "("
                        && self.word(i + 4) == "{"
                    || n > 0
                        && self.word(i - 1) == "."
                        && self.word(i + 1) == "("
                        && matches!(word, "to_ulong" | "to_ullong")
                    || word == "&" && self.word(i + 2) == "::"
                    || self.word(i + 1) == "::" && header(word, self.word(i + 2)).is_some()
                    || word == "std"
                        && self.word(i + 1) == "::"
                        && self.word(i + 2) == "ranges"
                        && self.word(i + 3) == "::"
                        && RANGES.iter().any(|&(method, _)| method == self.word(i + 4))
                    || self.imported(i)
                    || self.names.contains(word)
                        && (n == 0
                            || !matches!(self.word(i - 1), "." | "->" | "::")
                            || self.word(i - 1) == "::"
                                && self.word(i + 1) == "::"
                                && self.types.contains(word))
                    || word == "<=" && self.word(i + 1) == ">"
            })
            || t.windows(4).any(|w| {
                w[0].text == "("
                    && cpp_type(&w[1].text)
                    && w[2].text == ")"
                    && matches!(w[3].kind.as_str(), "IDENT" | "NUMBER" | "CHAR")
            })
            || adjacent(t, "{", ".")
            || contains(t, ".*")
            || adjacent(t, ".", "*")
            || contains(t, "->")
    }

    pub(super) fn bindings(&self, start: usize, end: usize) -> Option<std::ops::Range<usize>> {
        let mut i = start;
        while i < end && matches!(self.word(i), "constexpr" | "static" | "const" | "volatile") {
            i += 1;
        }
        if self.word(i) != "auto" {
            return None;
        }
        i += 1;
        while i < end && matches!(self.word(i), "const" | "volatile") {
            i += 1;
        }
        if matches!(self.word(i), "&" | "&&") {
            i += 1;
        }
        if i >= end || self.word(i) != "[" {
            return None;
        }
        self.layout.pairs.get(&i).map(|&close| i + 1..close)
    }

    fn enumerators(&self, mut i: usize, end: usize, out: &mut Vec<Token>) {
        while i < end && !matches!(self.word(i), "{" | ";") {
            i += 1;
        }
        if self.word(i) != "{" {
            return;
        }
        let Some(&close) = self.layout.pairs.get(&i) else {
            return;
        };
        i = self.after_lines(i + 1);
        while i < close && i < end {
            if self.tokens[i].kind == "IDENT" {
                out.push(self.tokens[i].clone());
            }
            while i < close && self.word(i) != "," {
                if matches!(self.word(i), "(" | "[" | "{") {
                    i = self.layout.pairs.get(&i).copied().unwrap_or(i);
                }
                i += 1;
            }
            i = self.after_lines(i + 1);
        }
    }

    // A native initializer does not make a known destination type opaque.
    // Retain the declaration (including attributes) verbatim, then let
    // subsequent Kuma expressions use the normal checked name and methods.
    pub(super) fn binding_type(
        &self,
        start: usize,
        end: usize,
        declared: &[Token],
    ) -> Option<(String, bool)> {
        let [decl] = declared else { return None };
        if !decl.text.is_ascii()
            || native_binding_shadow(&decl.text) && !function_shadow(&decl.text)
        {
            return None;
        }
        let at = start + self.tokens[start..end].iter().position(|t| t == decl)?;
        if at + 1 < end && !matches!(self.word(at + 1), "=" | "{") {
            return None;
        }
        let mut first = start;
        if self.word(first) == "[" && self.word(first + 1) == "[" {
            first = *self.layout.pairs.get(&first)? + 1;
        }
        let readonly = self.word(first) == "const";
        first += usize::from(readonly);
        if first >= at {
            return None;
        }
        // Preserve C++'s integral promotions for mutable unsigned values.
        if self.word(first) == "unsigned" && !readonly {
            return None;
        }
        let mut spelling = &self.tokens[first..at];
        if self.word(first) == "auto" {
            // Only the value functions return T. Do not infer a type from
            // arbitrary templates, member constants or conversion operators.
            if first + 1 != at || self.word(at + 4) != "numeric_limits" {
                return None;
            }
            let rhs: Vec<_> = self.tokens[at + 1..end]
                .iter()
                .map(|t| t.text.as_str())
                .collect();
            let ["=", "std", "::", "numeric_limits", "<", ty @ .., ">", "::", method, "(", ")"] =
                rhs.as_slice()
            else {
                return None;
            };
            if !matches!(
                *method,
                "max" | "min" | "lowest" | "epsilon" | "infinity" | "quiet_NaN" | "denorm_min"
            ) {
                return None;
            }
            if readonly && ty == ["std", "::", "size_t"] {
                // Keep decltype and native calls in size_t. A checked read
                // uses the unsigned 64-bit value on the supported targets.
                return Some(("u64".into(), true));
            }
            spelling = &self.tokens[at + 6..end - 5];
        }
        if spelling.iter().enumerate().any(|(i, t)| {
            !matches!(
                t.text.as_str(),
                "std"
                    | "::"
                    | "<"
                    | ">"
                    | ">>"
                    | ","
                    | "int"
                    | "unsigned"
                    | "signed"
                    | "long"
                    | "double"
                    | "bool"
                    | "char"
            ) && !(i > 0
                && spelling[i - 1].text == "::"
                && matches!(
                    t.text.as_str(),
                    "string" | "vector" | "pair" | "list" | "deque"
                ))
        }) {
            return None;
        }
        Some((crate::parser::storage_annotation(spelling)?, readonly))
    }

    pub(super) fn declarations(&self, start: usize, end: usize, form: Form) -> Vec<Token> {
        self.declarations_in(start, end, form, &BTreeSet::new())
    }

    pub(super) fn declarations_in(
        &self,
        mut start: usize,
        end: usize,
        form: Form,
        local_types: &BTreeSet<&str>,
    ) -> Vec<Token> {
        if form == Form::Inferred {
            return vec![self.tokens[start].clone()];
        }
        if matches!(
            form,
            Form::Print | Form::Println | Form::Return | Form::PushRange | Form::Integer
        ) {
            return Vec::new();
        }
        if let Some(names) = self.bindings(start, end) {
            return self.tokens[names]
                .iter()
                .filter(|t| t.kind == "IDENT")
                .cloned()
                .collect();
        }
        let mut out = Vec::new();
        if self.word(start) == "template" && self.word(start + 1) == "<" {
            start = self.after_angles(start + 1, end);
            if self.word(start) == "requires" {
                // A constraint can precede the return type on the same line.
                // The layout already located the defining parameter list.
                if let Some((&open, _)) = self.layout.functions.range(start..end).next() {
                    if open > start {
                        out.push(self.tokens[open - 1].clone());
                    }
                    return out;
                }
            }
        }
        if start >= end {
            return out;
        }
        if self.word(start) == "[" && self.word(start + 1) == "[" {
            start = self.layout.pairs.get(&start).copied().unwrap_or(start) + 1;
        }
        while start < end
            && matches!(
                self.word(start),
                "const"
                    | "constexpr"
                    | "static"
                    | "inline"
                    | "consteval"
                    | "volatile"
                    | "constinit"
                    | "thread_local"
                    | "typedef"
                    | "explicit"
                    | "typename"
                    | "\n"
            )
        {
            start += 1;
        }
        if self.word(start) == "alignas" && self.word(start + 1) == "(" {
            start = self
                .layout
                .pairs
                .get(&(start + 1))
                .copied()
                .unwrap_or(start)
                + 1;
        }
        let elaborated = self.elaborated(start, end);
        if elaborated {
            start += 1;
        }
        if matches!(
            self.word(start),
            "struct" | "enum" | "class" | "namespace" | "union" | "using" | "concept"
        ) {
            let tag = self.word(start);
            let name = start
                + 1
                + usize::from(matches!(self.word(start + 1), "class" | "enum" | "struct"));
            if name < end && self.tokens[name].kind == "IDENT" {
                out.push(self.tokens[name].clone());
            }
            if tag == "namespace" && self.word(start + 1) == "{" {
                for j in start + 2..end {
                    if self.tokens[j].kind == "IDENT" && cpp_type(self.word(j - 1)) {
                        out.push(self.tokens[j].clone());
                    }
                }
            }
            if tag == "using" && self.word(start + 1) == "enum" {
                out.clear();
                // A scoped enum can have a fixed underlying type and the
                // using-enum declaration can name an alias.
                let mut target = self.word(name);
                for i in (0..start).rev() {
                    if self.word(i) == "using"
                        && self.word(i + 1) == target
                        && self.word(i + 2) == "="
                    {
                        target = self.word(i + 3);
                    }
                    if self.word(i) == "enum" && (i == 0 || self.word(i - 1) != "using") {
                        let tag =
                            i + 1 + usize::from(matches!(self.word(i + 1), "class" | "struct"));
                        if self.word(tag) == target {
                            self.enumerators(tag + 1, start, &mut out);
                            break;
                        }
                    }
                }
            }
            if tag == "enum" && name == start + 1 {
                self.enumerators(name + 1, end, &mut out);
            }
            return out;
        }
        if form == Form::Definition {
            if self.word(start) == "extern" {
                // Names at linkage scope are visible in the enclosing namespace.
                // Skip function bodies and never export a parameter or local.
                let mut pos = self.after_lines(start + 2);
                let last = if self.word(pos) == "{" {
                    pos += 1;
                    end.saturating_sub(1)
                } else {
                    end
                };
                while pos < last {
                    let stop = self.end(pos).min(last);
                    if pos < stop && self.word(pos) != "extern" {
                        out.extend(self.declarations_in(pos, stop, form, local_types));
                    }
                    pos =
                        self.after_lines(stop + usize::from(self.word(stop) == ";" || stop == pos));
                }
                return out;
            }
            if let Some((&open, _)) = self.layout.functions.range(start..end).next() {
                if open > start {
                    out.push(self.tokens[open - 1].clone());
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
        if self.word(start) == "::" {
            start += 1;
        }
        // These names are functions. In std::get<I>(a) = value or
        // std::tie(a) = tuple, (a) is an argument, never a declarator.
        // The same distinction applies to calls with a dereference (*p).
        if self.word(start) == "std"
            && self.word(start + 1) == "::"
            && (crate::standard::function(self.word(start + 2))
                .is_some_and(|f| f.header != "functional")
                || matches!(
                    self.word(start + 2),
                    "tie" | "move" | "forward" | "ref" | "cref" | "as_const" | "invoke" | "apply"
                ))
        {
            return out;
        }
        if !elaborated
            && !cpp_type(self.word(start))
            && !matches!(
                self.word(start),
                "std" | "atcoder" | "decltype" | "__typeof__"
            )
            && !self.types.contains(self.word(start))
            && !(self.imported(start)
                && (crate::standard::type_header(self.word(start)).is_some()
                    || crate::acl::type_header(self.word(start)).is_some()
                    || matches!(self.word(start + 1), "<" | "*" | "&")
                    || self
                        .tokens
                        .get(start + 1)
                        .is_some_and(|t| t.kind == "IDENT")))
            && !local_types.contains(self.word(start))
        {
            return out;
        }
        let mut i = start + 1;
        if matches!(self.word(start), "decltype" | "__typeof__") && self.word(i) == "(" {
            i = self.layout.pairs.get(&i).copied().unwrap_or(i) + 1;
        }
        while i < end && cpp_type(self.word(i)) {
            i += 1;
        }
        // Nested member types may follow the closing angle bracket,
        // e.g. std::vector<int>::const_iterator.
        while i < end {
            match self.word(i) {
                "::" => i += 2,
                "<" => i = self.after_angles(i, end),
                _ => break,
            }
        }
        while i < end {
            while i < end
                && matches!(
                    self.word(i),
                    "*" | "**" | "&" | "&&" | "const" | "volatile" | "\n"
                )
            {
                i += 1;
            }
            if i < end && self.word(i) == "(" && matches!(self.word(i + 1), "*" | "**" | "&" | "&&")
            {
                i += 2;
            } else if self.parenthesized_declarator(i, end) {
                i += 1;
            }
            if i + 2 < end && self.word(i + 1) == "::" && self.word(i + 2) == "*" {
                i += 3;
            }
            if i >= end || self.tokens[i].kind != "IDENT" {
                break;
            }
            out.push(self.tokens[i].clone());
            while i < end && self.word(i) != "," {
                if matches!(self.word(i), "(" | "[" | "{") {
                    i = self.layout.pairs.get(&i).copied().unwrap_or(i);
                }
                i += 1;
            }
            i += 1;
        }
        out
    }
}
