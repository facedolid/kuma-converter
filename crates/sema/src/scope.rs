//! Lexical names for Kuma expressions and block statements.
use crate::{
    Diagnostic, Location, Type,
    check::editor::{Occurrence, Trace},
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Debug)]
pub struct Symbol {
    pub code: String,
    pub ty: Type,
    pub origins: BTreeSet<String>,
    pub readonly: bool,
    pub case_constant: Option<crate::switch::CaseValue>,
    pub dictionary_entry: bool,
    pub(crate) iterator_owner: Option<Box<(Type, usize)>>,
    pub definition: Option<Location>,
}

#[derive(Clone, Debug)]
pub struct Constant {
    pub code: String,
    pub ty: Type,
    pub constant: Option<i128>,
}

#[derive(Debug)]
pub struct Scope {
    blocks: Vec<BTreeMap<String, Symbol>>,
    iterators: Vec<(usize, String)>,
    inherited: Vec<Symbol>,
    pub(crate) trace: Option<Trace>,
    counter: u64,
    pub(crate) effects: crate::check::Effects,
    pub(crate) uses_power: bool,
    pub(crate) observing: bool,
    pure_v2: bool,
    pub(crate) ac_header: bool,
    compact_names: bool,
}

impl Scope {
    /// Includes live positions hidden by inner bindings until their blocks end.
    pub(crate) fn live_borrows(&self) -> impl Iterator<Item = &Symbol> {
        self.iterators
            .iter()
            .map(|(depth, name)| &self.blocks[*depth][name])
            .chain(&self.inherited)
    }

    pub(crate) fn compact_names(&self) -> bool {
        self.compact_names
    }

    pub fn new(pure_v2: bool, compact_names: bool) -> Self {
        Self {
            blocks: vec![BTreeMap::new()],
            iterators: vec![],
            inherited: vec![],
            trace: None,
            counter: 0,
            effects: Default::default(),
            uses_power: false,
            observing: false,
            pure_v2,
            ac_header: false,
            compact_names,
        }
    }

    /// Block-local bindings disappear on both success and diagnostic return.
    /// C++ temporary numbers are shared with the enclosing block.
    pub fn with_block<R>(&mut self, body: impl FnOnce(&mut Self) -> R) -> R {
        let positions = self.iterators.len();
        self.blocks.push(BTreeMap::new());
        let value = body(self);
        self.iterators.truncate(positions);
        self.blocks.pop();
        value
    }

    /// A closure sees its lexical bindings, but a hidden iterator still guards
    /// its owner at invocation. Keep names, editor traces and effects shared.
    pub(crate) fn with_captures<R>(
        &mut self,
        captures: &BTreeMap<String, Symbol>,
        check: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let inherited = self.inherited.len();
        let positions = std::mem::take(&mut self.iterators);
        self.inherited.extend(
            positions
                .iter()
                .map(|(depth, name)| self.blocks[*depth][name].clone()),
        );
        let outer = self.blocks.split_off(1);
        self.blocks.push(captures.clone());
        let value = self.with_block(check);
        self.blocks.pop();
        self.blocks.extend(outer);
        self.iterators = positions;
        self.inherited.truncate(inherited);
        value
    }

    /// Inferred callees can be checked while a different function is being
    /// checked. Only top-level function names are visible in the new body.
    pub(crate) fn with_globals<R>(&mut self, check: impl FnOnce(&mut Self) -> R) -> R {
        let saved = self.blocks.split_off(1);
        let positions = self
            .iterators
            .split_off(self.iterators.partition_point(|(depth, _)| *depth == 0));
        let result = check(self);
        self.blocks.extend(saved);
        self.iterators.extend(positions);
        result
    }

    pub(crate) fn at_site<R>(&mut self, site: Location, body: impl FnOnce(&mut Self) -> R) -> R {
        let Some(trace) = self.trace.as_mut() else {
            return body(self);
        };
        let saved = trace.header.replace(site);
        let value = body(self);
        if let Some(trace) = self.trace.as_mut() {
            trace.header = saved;
        }
        value
    }

    pub(crate) fn record_use(&mut self, name: &str, site: Location) {
        if self.trace.is_none() {
            return;
        }
        let Some(symbol) = self.find(name) else {
            return;
        };
        let Some(definition) = symbol.definition else {
            return;
        };
        let entry = Occurrence {
            site,
            definition,
            ty: symbol.ty.clone(),
        };
        if let Some(trace) = self.trace.as_mut() {
            trace.occurrences.push(entry);
        }
    }

    pub(crate) fn probe_start(&self) -> (u64, usize) {
        (
            self.counter,
            self.trace.as_ref().map_or(0, |t| t.occurrences.len()),
        )
    }

    pub(crate) fn repeat_probes(
        &mut self,
        (counter, first): (u64, usize),
        extra: u64,
    ) -> Result<(), Diagnostic> {
        let growth = (self.counter - counter).checked_mul(extra);
        self.counter = growth
            .and_then(|d| self.counter.checked_add(d))
            .filter(|v| *v <= u64::MAX / 2)
            .ok_or_else(|| crate::value::unsupported("overload nesting"))?;
        if let Some(t) = &mut self.trace {
            let end = t.occurrences.len();
            // Keep adversarial nesting from multiplying an editor trace
            // indefinitely. The final checked pass still records every use.
            if end.saturating_add((end - first).saturating_mul(extra as usize)) <= 65_536 {
                for _ in 0..extra {
                    t.occurrences.extend_from_within(first..end);
                }
            }
        }
        Ok(())
    }

    pub fn fresh(&mut self, suffix: &str) -> String {
        self.counter += 1;
        if self.compact_names && !suffix.starts_with("fn_") {
            format!("kuma_gen_{}", self.counter)
        } else {
            format!("kuma_gen_{suffix}_{}", self.counter)
        }
    }

    pub fn bind(&mut self, name: &str, ty: Type) -> Result<&mut Symbol, Diagnostic> {
        self.bind_reference(name, ty, None)
    }

    pub(crate) fn bind_reference(
        &mut self,
        name: &str,
        ty: Type,
        iterator_owner: Option<Box<(Type, usize)>>,
    ) -> Result<&mut Symbol, Diagnostic> {
        self.bind_symbol(name, ty, iterator_owner, false)
    }

    pub(crate) fn bind_declared(
        &mut self,
        name: &str,
        ty: Type,
        spelling: Option<&str>,
    ) -> Result<&mut Symbol, Diagnostic> {
        let cpp_name = self.pure_v2
            && matches!(
                spelling,
                Some("int" | "long long" | "char" | "bool" | "double")
            )
            && kuma_syntax::cpp23::function_shadow(name);
        self.bind_symbol(name, ty, None, cpp_name)
    }

    pub(crate) fn bind_native(&mut self, name: &str, ty: Type) -> Result<&mut Symbol, Diagnostic> {
        self.bind_symbol(
            name,
            ty,
            None,
            kuma_syntax::cpp23::native_binding_shadow(name),
        )
    }

    fn bind_symbol(
        &mut self,
        name: &str,
        ty: Type,
        iterator_owner: Option<Box<(Type, usize)>>,
        allow_shadow: bool,
    ) -> Result<&mut Symbol, Diagnostic> {
        if name.starts_with("kuma_gen_") {
            return Err(name_error("kuma_gen_ は生成器用の予約接頭辞です"));
        }
        if !allow_shadow && RESERVED.binary_search(&name).is_ok() {
            return Err(name_error(format!(
                "{name} は 予約名です。別の変数名を使ってください"
            )));
        }
        if self.blocks.last().unwrap().contains_key(name) {
            return Err(
                name_error(format!("{name} は宣言済みです")).with_hint(format!(
                    "既存の値を更新するなら {name} = ... と書いてください。"
                )),
            );
        }
        if ty.is_iterator() || iterator_owner.is_some() {
            self.iterators
                .push((self.blocks.len() - 1, name.to_owned()));
        }
        let code = self.fresh(&format!("v_{name}"));
        let symbol = Symbol {
            definition: self.trace.as_mut().and_then(|trace| trace.bind(name, &ty)),
            origins: BTreeSet::from([code.clone()]),
            code,
            ty,
            readonly: false,
            case_constant: None,
            dictionary_entry: false,
            iterator_owner,
        };
        Ok(self
            .blocks
            .last_mut()
            .unwrap()
            .entry(name.to_owned())
            .or_insert(symbol))
    }

    pub(crate) fn local_mut(&mut self, name: &str) -> Option<&mut Symbol> {
        self.blocks.last_mut()?.get_mut(name)
    }

    pub fn find(&self, name: &str) -> Option<&Symbol> {
        self.blocks.iter().rev().find_map(|block| block.get(name))
    }

    // Unqualified lookup in a generated declaration can see a local
    // C++ type called std. Do not change the spelling of a user's tokens.
    pub(crate) fn standard_root(&self) -> &'static str {
        if self.find("std").is_some_and(|s| s.code == "std") {
            "::std"
        } else {
            "std"
        }
    }

    /// Qualify the head and template arguments of a generated storage
    /// type-id. Type::cpp uses '<' and ', ' between type arguments. A
    /// qualified name like ::std::pair must not acquire a second prefix.
    pub(crate) fn storage_type(&self, ty: &Type) -> Option<String> {
        let cpp = ty.cpp()?;
        if self.standard_root() == "std" || !cpp.contains("std::") {
            return Some(cpp);
        }
        let mut result = String::with_capacity(cpp.len());
        for arg in cpp.split_inclusive(['<', ',']) {
            let name = arg.trim_start();
            result.push_str(&arg[..arg.len() - name.len()]);
            if name.starts_with("std::") {
                result.push_str("::");
            }
            result.push_str(name);
        }
        Some(result)
    }

    /// Require one independent owner, including shadowed scopes. Iteration
    /// aliases and borrowed parameters must not authorize sorted lookup.
    pub(crate) fn independent(&self, name: &str) -> Option<&Symbol> {
        let s = self.find(name)?;
        (s.origins.len() == 1
            && s.origins.contains(&s.code)
            && s.ty.name != "function"
            && !self
                .blocks
                .iter()
                .flat_map(|b| b.values())
                .any(|other| !std::ptr::eq(s, other) && other.origins.contains(&s.code)))
        .then_some(s)
    }

    // Without an explicit ac.hpp these remain ordinary Kuma identifiers.
    fn legacy_char_hint(&self, name: &str) -> Option<String> {
        (self.pure_v2 && matches!(name, "X" | "O")).then(|| {
            format!(
                "変数なら先に宣言してください。旧 ac.hpp の定数 {name} を指す場合は '{}' と書けます。",
                name.to_ascii_lowercase()
            )
        })
    }

    pub fn lookup(&self, name: &str) -> Result<&Symbol, Diagnostic> {
        self.find(name).ok_or_else(|| {
            let target = Matches::new(name);
            let candidate = self
                .blocks
                .iter()
                .flat_map(|block| block.keys())
                .filter_map(|key| target.score(key).map(|score| (score, key)))
                .max_by(|(a, left), (b, right)| a.total_cmp(b).then(left.cmp(right)));
            let hint = match candidate {
                Some((_, key)) => format!("{key} の書き間違いではありませんか。"),
                None => self.legacy_char_hint(name).unwrap_or_else(|| {
                    "使う前に名前を宣言してください。アロー関数の捕捉名も定義時に確定します。"
                        .to_owned()
                }),
            };
            name_error(format!("未宣言の名前です: {name}")).with_hint(hint)
        })
    }

    /// A value reference already determined to be free by the syntax visitor.
    /// A built-in constant does not need a capture.
    pub fn capture_value(&self, name: &str) -> Result<Option<&Symbol>, Diagnostic> {
        if let Some(symbol) = self.find(name) {
            if matches!(
                symbol.ty.name.as_str(),
                "iterator" | "const_iterator" | "reverse_iterator" | "const_reverse_iterator"
            ) {
                return Err(Diagnostic::new(
                    "イテレータをアローに捕捉できません。逆参照した値を束縛してから使ってください",
                )
                .with_code("KUMA_BORROW"));
            }
            return Ok(Some(symbol));
        }
        if matches!(
            name,
            "kGrid4"
                | "kGrid8"
                | "dx4"
                | "dy4"
                | "dx8"
                | "dy8"
                | "rolling_hash_modulus"
                | "rolling_hash_default_base"
        ) || self.v2_constant(name).is_some()
        {
            return Ok(None);
        }
        let mut error = Diagnostic::new(format!(
            "定義位置から参照できない名前です: {name}。後方参照・再帰は未対応です"
        ));
        error.hint = self.legacy_char_hint(name);
        Err(error)
    }

    pub fn v2_constant(&self, name: &str) -> Option<Constant> {
        if !self.pure_v2 || self.find(name).is_some() {
            return None;
        }
        let (code, ty, constant) = match name {
            "X" if self.ac_header => ("'x'", "char", None),
            "O" if self.ac_header => ("'o'", "char", None),
            "INF" => ("::INF", "i64", Some((1 << 60) - 1)),
            "PI" => ("::PI", "ld", None),
            "EPS" => ("::EPS", "ld", None),
            "rolling_hash_modulus" => (
                "static_cast<long long>(::ac_detail::algorithm::RollingHashStorage::modulus)",
                "i64",
                None,
            ),
            "rolling_hash_default_base" => (
                "static_cast<long long>(::ac_detail::algorithm::RollingHashStorage::default_base)",
                "i64",
                None,
            ),
            "MOD998244353" => ("998244353", "i32", Some(998244353)),
            "MOD1000000007" => ("1000000007", "i32", Some(1000000007)),
            _ => return None,
        };
        Some(Constant {
            code: code.to_owned(),
            ty: Type::named(ty),
            constant,
        })
    }
}

fn name_error(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_NAME")
}

/// Python's get_close_matches compares each declared name to the missing
/// name, always in that order. The longest common block splits the search
/// into two independent rectangles, with earlier indices winning ties.
struct Matches {
    word: Vec<char>,
    positions: HashMap<char, Vec<usize>>,
}

impl Matches {
    fn new(name: &str) -> Self {
        let word: Vec<char> = name.chars().collect();
        let mut positions: HashMap<char, Vec<usize>> = HashMap::new();
        for (j, &ch) in word.iter().enumerate() {
            positions.entry(ch).or_default().push(j);
        }
        // SequenceMatcher excludes popular characters from the seed index.
        if word.len() >= 200 {
            positions.retain(|_, js| js.len() <= word.len() / 100 + 1);
        }
        Self { word, positions }
    }

    fn score(&self, key: &str) -> Option<f64> {
        let b = &self.word;
        let a: Vec<char> = key.chars().collect();
        let total = (a.len() + b.len()) as f64;
        if 2.0 * a.len().min(b.len()) as f64 / total < 0.7 {
            return None;
        }
        let mut pending = vec![(0, a.len(), 0, b.len())];
        let mut matched = 0;
        let mut lengths = vec![0; b.len() + 1];
        let mut last_row = vec![0; b.len() + 1];
        while let Some((lo, hi, start, end)) = pending.pop() {
            let (mut x, mut y, mut size) = (lo, start, 0);
            last_row[start..=end].fill(0);
            for (i, ch) in a.iter().enumerate().take(hi).skip(lo) {
                let Some(js) = self.positions.get(ch) else {
                    continue;
                };
                // Descend to keep the preceding row intact for repeated letters.
                let from = js.partition_point(|&j| j < start);
                let to = js.partition_point(|&j| j < end);
                for &j in js[from..to].iter().rev() {
                    let n = if i > lo && j > start && last_row[j] == i {
                        lengths[j] + 1
                    } else {
                        1
                    };
                    lengths[j + 1] = n;
                    last_row[j + 1] = i + 1;
                    if n > size || (n == size && i + 1 == x + size) {
                        (x, y, size) = (i + 1 - n, j + 1 - n, n);
                    }
                }
            }
            while x > lo && y > start && a[x - 1] == b[y - 1] {
                x -= 1;
                y -= 1;
                size += 1;
            }
            while x + size < hi && y + size < end && a[x + size] == b[y + size] {
                size += 1;
            }
            if size == 0 {
                continue;
            }
            matched += size;
            if x > lo && y > start {
                pending.push((lo, x, start, y));
            }
            if x + size < hi && y + size < end {
                pending.push((x + size, hi, y + size, end));
            }
        }
        let score = 2.0 * matched as f64 / total;
        (score >= 0.7).then_some(score)
    }
}

// Sorted for binary search. The oracle checks the entire set.
pub(crate) const RESERVED: &[&str] = &[
    "EOF",
    "SortedList",
    "abs",
    "aho_corasick",
    "all",
    "any",
    "auto",
    "bool",
    "break",
    "char",
    "class",
    "comb",
    "contains",
    "continue",
    "count",
    "debug",
    "def",
    "dict",
    "discard_line",
    "double",
    "dp_options",
    "else",
    "enumerate",
    "enumerate_view",
    "every",
    "f64",
    "false",
    "filter",
    "flush",
    "fn",
    "for",
    "function",
    "heavy_light",
    "i128",
    "i32",
    "i64",
    "if",
    "imos",
    "imos2d",
    "in",
    "input",
    "int",
    "interval_set",
    "k_smallest_sum",
    "lazy",
    "ld",
    "len",
    "ll",
    "long",
    "longlong",
    "map",
    "max",
    "max_flow",
    "min",
    "min_cost_flow",
    "mint1000000007",
    "mint998244353",
    "modint",
    "namespace",
    "pair",
    "print",
    "range",
    "range_add_range_max",
    "range_add_range_min",
    "range_add_range_sum",
    "range_assign_range_min",
    "range_assign_range_sum",
    "range_min_static",
    "read",
    "reduce",
    "rep",
    "return",
    "reverse",
    "reversed",
    "rolling_hash",
    "scc_graph",
    "set",
    "size",
    "some",
    "sort",
    "sorted",
    "str",
    "string",
    "struct",
    "subset_sum_counter",
    "sum",
    "template",
    "trie",
    "true",
    "tuple",
    "two_sat",
    "u128",
    "u32",
    "u64",
    "using",
    "vec",
    "vector",
    "void",
    "wavelet_matrix",
    "weighted_wavelet_matrix",
    "while",
    "write",
    "zip",
    "zip_view",
];
