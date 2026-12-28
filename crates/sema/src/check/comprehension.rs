//! Collection comprehensions and algorithms over checked sequences.
use super::{
    Checker, Result,
    dictionary::{nested_check, ordered_keys, source_type},
};
use crate::{
    Diagnostic, Type,
    binding::Pattern,
    infer::{self, Context},
    program::{Clause, Collection, Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "next_greater_indices"
            | "next_smaller_indices"
            | "sliding_window_min"
            | "sliding_window_max"
            | "lis_member_indices"
            | "lis_indices"
            | "lis_length"
            | "inversion_count"
            | "prefix_lis_query"
    )
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

struct Collector<'n, 'a> {
    body: &'n Expr<'a>,
    collection: Collection,
    mapped: Option<&'n Expr<'a>>,
    expected: Option<&'n Type>,
    output: String,
}

// A fusion proof cannot allocate C++ names or record editor references.
// Only pairs and tuples are decomposed here, unlike eager Point bindings.
fn pattern_types<'a>(
    pattern: &Pattern<'a>,
    ty: &Type,
    names: &mut BTreeMap<&'a str, Type>,
) -> bool {
    match pattern {
        Pattern::Name(name, _) => {
            names.insert(*name, ty.clone());
            true
        }
        Pattern::Tuple(fields, _) if matches!(ty.name.as_str(), "pair" | "tuple") => {
            fields.len() == ty.args.len()
                && fields
                    .iter()
                    .zip(&ty.args)
                    .all(|(p, t)| pattern_types(p, t, names))
        }
        _ => false,
    }
}

impl Checker<'_> {
    pub(super) fn comprehension(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Comprehension {
            clauses,
            collection,
        } = &node.kind
        else {
            return Err(unsupported("comprehension"));
        };
        let (body, mapped) = match (collection, node.args.as_slice()) {
            (Collection::Vector | Collection::Set, [body]) => (body, None),
            (Collection::Dict, [key, value]) => (key, Some(value)),
            _ => return Err(unsupported("comprehension")),
        };
        let collector = Collector {
            body,
            collection: *collection,
            mapped,
            expected: hint.filter(|t| match collection {
                Collection::Vector => t.name == "vec",
                Collection::Set => matches!(t.name.as_str(), "set" | "unordered_set"),
                Collection::Dict => matches!(t.name.as_str(), "dict" | "unordered_map"),
            }),
            output: scope.fresh("collected"),
        };
        if !matches!(clauses.first(), Some(Clause::For { .. })) {
            return Err(Diagnostic::new("内包表記にはforが必要です"));
        }
        let (code, result) = self.collect_clauses(scope, &collector, clauses, protected)?;
        let output = collector.output;
        Ok(Value::new(
            format!(
                "([&]() {{ {} {output};\n{code}\nreturn {output}; }}())",
                cpp(&result)?
            ),
            result,
        ))
    }

    fn collect_clauses(
        &mut self,
        scope: &mut Scope,
        collector: &Collector<'_, '_>,
        clauses: &[Clause<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let Some((clause, tail)) = clauses.split_first() else {
            let output = &collector.output;
            let hint = collector.expected.and_then(|t| t.args.first());
            let mut value = self.expr(scope, collector.body, hint, protected)?;
            value.ty.owned(false)?;
            if let Some(expected) = hint {
                value = value.convert(expected, Context::Implicit)?;
            }
            if collector.collection == Collection::Vector {
                return Ok((
                    format!("{output}.emplace_back({});", value.code),
                    Type::new("vec", vec![value.ty]),
                ));
            }
            let default = if collector.collection == Collection::Dict {
                "dict"
            } else {
                "set"
            };
            let kind = collector.expected.map_or(default, |t| t.name.as_str());
            let hashed = matches!(kind, "unordered_map" | "unordered_set");
            super::projections::check_key_work(&self.records, &value.ty)?;
            if hashed {
                if !super::sets::hashable(&value.ty) {
                    return Err(Diagnostic::new(format!("{kind} のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください")).at(collector.body.site));
                }
            } else if !super::dictionary::supports_key(Some(&self.records), &value.ty) {
                return Err(Diagnostic::new(format!(
                    "{kind} のキー型には比較できる所有値を使ってください"
                ))
                .at(collector.body.site));
            }
            // Assemble the key, including finite/growth checks, before evaluating the mapped value.
            let key = scope.fresh("key");
            let mut check = super::dictionary::key_check(&self.records, scope, &value.ty, &key);
            if hashed {
                check.push_str(&super::dictionary::hash_growth(scope, output, &key, true));
            }
            let prepare = format!("{{ {} {key} = {}; {check}", cpp(&value.ty)?, value.code);
            if let Some(mapped) = collector.mapped {
                let hint = collector.expected.and_then(|t| t.args.get(1));
                let mut item = self.expr(scope, mapped, hint, protected)?;
                item.ty.owned(false)?;
                if let Some(expected) = hint {
                    item = item.convert(expected, Context::Implicit)?;
                }
                if !super::spread::storage(&self.records, &item.ty)? {
                    return Err(
                        Diagnostic::new("辞書の内包表記には格納できる値を使ってください")
                            .at(mapped.site),
                    );
                }
                return Ok((
                    format!(
                        "{prepare}{output}.insert_or_assign(std::move({key}), {}); }}",
                        item.code
                    ),
                    Type::new(kind, vec![value.ty, item.ty]),
                ));
            }
            return Ok((
                format!("{prepare}{output}.insert(std::move({key})); }}"),
                Type::new(kind, vec![value.ty]),
            ));
        };
        match clause {
            Clause::If { site, condition } => {
                let test = self.expr(scope, condition, None, protected)?;
                infer::condition(&test.ty).map_err(|e| e.at(*site))?;
                let (body, ty) = self.collect_clauses(scope, collector, tail, protected)?;
                Ok((format!("if ({}) {{\n{body}\n}}", test.code), ty))
            }
            Clause::For {
                site,
                pattern,
                source,
            } => {
                let compact = self.compact_loop(scope, source, protected)?;
                let mut values = if compact.is_some() {
                    let range = Value::new("", Type::named("range"));
                    self.record(source, &range);
                    range
                } else {
                    self.window_source(scope, source, pattern, protected)?
                };
                let item_type = values.ty.loop_element().map_err(|e| e.at(*site))?;
                let item_cpp = cpp(&item_type)?;
                let snapshot = values.ty.name == "SortedList";
                if snapshot {
                    values.origins.clear();
                }
                let iterable = compact.is_none().then(|| scope.fresh("iterable"));
                let item = scope.fresh("item");
                let (bindings, body, ty) = scope.with_block(|scope| {
                    let bindings = if matches!(pattern, Pattern::Unpack(..)) {
                        scope.unpack(pattern, &item_type, &item, true)?
                    } else {
                        if !super::windows::bind_row(scope, source, pattern, &item_type, &item)? {
                            scope.bind_pattern(
                                pattern,
                                &item_type,
                                &item,
                                true,
                                &values.origins,
                            )?;
                        }
                        String::new()
                    };
                    let mut guarded = protected.clone();
                    guarded.extend(values.origins);
                    let (body, ty) = self.collect_clauses(scope, collector, tail, &guarded)?;
                    Ok::<_, Diagnostic>((bindings, body, ty))
                })?;
                if let Some(range) = compact {
                    let code = format!(
                        "{} {{\nconst {item_cpp} {item} = {};\n{bindings}\n{body}\n}}",
                        range.head, range.item
                    );
                    return Ok((
                        if range.setup.is_empty() {
                            code
                        } else {
                            format!("{{\n{}{code}\n}}", range.setup)
                        },
                        ty,
                    ));
                }
                let name = iterable.expect("a materialized sequence has a local binding");
                let input = if snapshot {
                    format!("({}).snapshot()", values.code)
                } else {
                    values.code
                };
                let view = if values.ty.name == "interval_set" {
                    ".interval_view()"
                } else {
                    ""
                };
                Ok((
                    format!(
                        "{{ auto&& {name} = {input};\nfor (const {item_cpp}& {item} : {name}{view}) {{\n{bindings}\n{body}\n}}\n}}"
                    ),
                    ty,
                ))
            }
        }
    }

    /// A single loop and zero or more guards may be consumed directly by
    /// sum. Nested loops retain their ordinary collection and error order.
    pub(super) fn comprehension_sum(
        &mut self,
        scope: &mut Scope,
        root: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Option<Value>> {
        let (
            E::Comprehension {
                collection: Collection::Vector,
                clauses,
            },
            [body],
        ) = (&root.kind, root.args.as_slice())
        else {
            return Ok(None);
        };
        let [
            Clause::For {
                source, pattern, ..
            },
            guards @ ..,
        ] = clauses.as_slice()
        else {
            return Ok(None);
        };
        if guards
            .iter()
            .any(|clause| matches!(clause, Clause::For { .. }))
        {
            return Ok(None);
        }
        // Keep the source visit even on fallback. In compact mode it may
        // be the only visit requesting the integer range runtime.
        let nested = std::mem::replace(&mut self.probing, true);
        let preview = self.expr(scope, source, None, protected);
        self.probing = nested;
        let preview = preview?;
        if preview.ty.name == "deque" {
            return Ok(None);
        }
        let element = preview.ty.iter_element()?;
        let mut names = BTreeMap::new();
        if preview.ty.name.ends_with("_view") || !pattern_types(pattern, &element, &mut names) {
            return Ok(None);
        }
        let lookup = |name: &str| {
            names
                .get(name)
                .cloned()
                .or_else(|| Some(scope.find(name)?.ty.clone()))
        };
        let read = |expr| super::map_sum::read_type_with(expr, &lookup);
        if !guards
            .iter()
            .all(|clause| matches!(clause, Clause::If {condition, ..} if read(condition).is_some()))
            || !read(body).is_some_and(|t| t.is_number())
        {
            return Ok(None);
        }
        let compact = self.compact_loop(scope, source, protected)?;
        let (sequence, prefix) = if compact.is_some() {
            self.record(source, &preview);
            (preview, String::new())
        } else if let Some(plan) = self.borrow_iteration_source(scope, source, false, protected)? {
            plan
        } else {
            (self.expr(scope, source, None, protected)?, String::new())
        };
        let item = scope.fresh("fused_item");
        let output = scope.fresh("fused_sum");
        let mut lines = Vec::new();
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let saved = std::mem::replace(&mut scope.observing, true);
        let lowered = scope.with_block(|scope| -> Result<Value> {
            scope.bind_pattern(pattern, &element, &item, true, &sequence.origins)?;
            for clause in guards {
                if let Clause::If { condition, site } = clause {
                    let test = self.expr(scope, condition, None, &guarded)?;
                    infer::condition(&test.ty).map_err(|e| e.at(*site))?;
                    lines.push(format!("if (!({})) continue;", test.code));
                }
            }
            self.expr(scope, body, None, &guarded)
        });
        scope.observing = saved;
        let value = lowered?;
        let (result, output_cpp) = if value.ty.name == "f64" {
            lines.push(format!("{output} += {};", value.code));
            (Type::named("f64"), "double")
        } else {
            lines.push(format!("if (__builtin_add_overflow({output}, {}, &{output})) throw ::std::overflow_error(\"sum: result does not fit the element type\");", value.code));
            (Type::named("i64"), "long long")
        };
        self.record(root, &Value::new("", Type::new("vec", vec![value.ty])));
        let (setup, head) = if let Some(range) = compact {
            lines.insert(0, format!("const long long {item} = {};", range.item));
            (range.setup, range.head)
        } else {
            let seq = scope.fresh("fused_source");
            (
                format!("{prefix} auto&& {seq} = {};", sequence.code),
                format!("for (const auto& {item} : {seq})"),
            )
        };
        let code = format!(
            "([&]() {{ {setup} {output_cpp} {output}{{}};\n{head} {{\n{}\n}} return {output}; }}())",
            lines.join("\n")
        );
        Ok(Some(Value::new(code, result)))
    }

    pub(super) fn sequence_algorithm(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if matches!(
            node.kind,
            E::Call {
                name: "prefix_lis_query",
                ..
            } | E::KeywordCall {
                name: "prefix_lis_query",
                ..
            }
        ) {
            return self.prefix_lis(scope, node, protected);
        }
        let (name, typed, strict) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), None),
            E::KeywordCall {
                name: name @ ("lis_member_indices" | "lis_indices" | "lis_length"),
                keywords,
                ..
            } => {
                let [("strict", flag)] = keywords.as_slice() else {
                    return Err(Diagnostic::new(format!(
                        "{name}(a[, strict]) と書いてください"
                    )));
                };
                (*name, false, Some(flag))
            }
            E::KeywordCall {
                name: "inversion_count",
                ..
            } => return Err(Diagnostic::new("inversion_count(a) と書いてください")),
            E::KeywordCall { .. } => {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            _ => return Err(unsupported("sequence algorithm")),
        };
        let inversion = name == "inversion_count";
        let lis = matches!(name, "lis_member_indices" | "lis_indices" | "lis_length");
        let ordered = inversion || lis;
        let sliding = matches!(name, "sliding_window_min" | "sliding_window_max");
        let arity = node.args.len();
        if lis && (!(1..=2).contains(&arity) || arity == 2 && strict.is_some()) {
            return Err(Diagnostic::new(format!(
                "{name}(a[, strict]) と書いてください"
            )));
        }
        if inversion && arity != 1 {
            return Err(Diagnostic::new("inversion_count(a) と書いてください"));
        }
        if !ordered && (typed || arity != if sliding { 2 } else { 1 }) {
            let args = if sliding { "列, 幅" } else { "列" };
            return Err(Diagnostic::new(format!("{name}({args}) と書いてください")));
        }
        let arg = &node.args[0];
        let empty = (ordered && matches!(arg.kind, E::Array) && arg.args.is_empty())
            .then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, arg, empty.as_ref(), protected)?;
        let site = if ordered { arg.site } else { node.site };
        if !source_type(&sequence.ty) {
            return Err(Diagnostic::new(format!("{name} は対応する列に使ってください")).at(site));
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(arg.site))?;
        super::projections::check_key_work(&self.records, &element)?;
        let comparable = if ordered {
            super::dictionary::key_supported(&element)
        } else {
            self.can_order(&element)
        };
        if !comparable {
            let qualifier = if ordered { "対応する" } else { "" };
            return Err(Diagnostic::new(format!(
                "{name} は{qualifier}順序付き所有値に使ってください"
            ))
            .at(site));
        }
        let mut args = vec![sequence];
        if let Some(second) = node.args.get(1).or(strict) {
            let mut guarded = protected.clone();
            guarded.extend(args[0].origins.iter().cloned());
            let value = self.expr(scope, second, None, &guarded)?;
            if lis && value.ty.name != "bool" {
                return Err(Diagnostic::new("strict は bool にしてください").at(second.site));
            }
            if sliding && !value.ty.is_integer() {
                return Err(Diagnostic::new(format!("{name} の幅は整数にしてください")));
            }
            args.push(value);
        }
        let kind = args[0].ty.name.as_str();
        let result = match name {
            "lis_length" => Type::named("i32"),
            "inversion_count" => Type::named("i64"),
            _ => Type::new(
                "vec",
                vec![if sliding {
                    element.clone()
                } else {
                    Type::named("i32")
                }],
            ),
        };
        if kind == "range" {
            let routine = match name {
                "lis_member_indices" => "range_lis_indices<true>",
                "lis_indices" => "range_lis_indices<false>",
                "lis_length" => "range_lis_length",
                "inversion_count" => "range_inversion_count",
                "sliding_window_min" => "range_sliding_window<true>",
                "sliding_window_max" => "range_sliding_window<false>",
                "next_smaller_indices" => "range_next_indices<false>",
                _ => "range_next_indices<true>",
            };
            return ordered_keys(scope, &args, result, true, |_, ns| {
                format!("::kuma_rt::{routine}({})", ns.join(", "))
            });
        }
        if ordered {
            scope.effects.uses_ordered_subsequences = true;
        } else {
            scope.effects.uses_range = true;
        }
        let item = cpp(&element)?;
        let output = cpp(&result)?;
        ordered_keys(scope, &args, result, true, |scope, names| {
            let input = &names[0];
            let index_view = matches!(kind, "enumerate_view" | "zip_view" | "product_view");
            let rows = index_view
                || matches!(
                    kind,
                    "dict" | "multimap" | "unordered_map" | "unordered_multimap"
                );
            let limit = if inversion {
                "static_cast<std::size_t>(std::numeric_limits<int>::max()) - 1"
            } else {
                "static_cast<std::size_t>(std::numeric_limits<int>::max())"
            };
            let actual = |source: &str| {
                if kind == "SortedList" {
                    format!("{source}.snapshot()")
                } else {
                    source.to_owned()
                }
            };
            if ordered {
                let size = if index_view {
                    format!(
                        "::kuma_rt::bounded_sequence_length({input}, static_cast<::i128>({limit}) + 1)"
                    )
                } else {
                    format!("{input}.size()")
                };
                let error = format!("throw std::length_error(\"{name}: input too large\"); ");
                let mut checks = format!("if ({size} > {limit}) {error}");
                let entry = scope.fresh("ordered_item");
                let sequence = scope.fresh("ordered_input");
                let validate = nested_check(scope, &element, &entry);
                if rows {
                    checks.push_str(&format!("std::vector<{item}> {sequence}; for (const auto& {entry} : {input}) {{ if ({sequence}.size() == {limit}) {error}{validate}{sequence}.emplace_back({entry}); }} "));
                } else {
                    checks.push_str(&format!("const auto& {sequence} = {}; ", actual(input)));
                    if !validate.is_empty() {
                        checks.push_str(&format!(
                            "for (const auto& {entry} : {sequence}) {{ {validate}}} "
                        ));
                    }
                }
                let strict = names.get(1).map_or_else(String::new, |n| format!(", {n}"));
                return format!("([&]() {{ {checks}return ::{name}({sequence}{strict}); }}())");
            }
            let error = format!("\"{name}: too many elements\"");
            let bound = |var: &str| {
                format!("if ({var}.size() > {limit}) throw std::out_of_range({error}); ")
            };
            let rows_of = |var: &str| {
                if rows {
                    format!("::kuma_rt::checked_ordered_rows<{item}>({var}, {error})")
                } else {
                    actual(var)
                }
            };
            let validate = super::adaptors::finite(&self.records, scope, &element, "item");
            let finite = if validate.is_empty() {
                String::new()
            } else {
                format!("for (const auto& item : input) {{ {validate} }} ")
            };
            if !sliding {
                let checks = if rows { String::new() } else { bound("input") };
                return format!(
                    "([&]() {{ const auto& input = {}; {checks}{finite}return ::{name}(input); }}())",
                    rows_of(input)
                );
            }
            let empty = format!("return {output}{{}}; ");
            let (before, after) = if index_view {
                (
                    format!("if (width <= 0) {empty}"),
                    format!("if (static_cast<::u128>(width) > input.size()) {empty}"),
                )
            } else {
                (
                    format!(
                        "{}if (width <= 0 || static_cast<::u128>(width) > source.size()) {empty}",
                        bound("source")
                    ),
                    String::new(),
                )
            };
            format!(
                "([&]() {{ const auto& source = {input}; auto width = {}; {before}const auto& input = {}; {after}{finite}return ::{name}(input, static_cast<int>(width)); }}())",
                names[1],
                rows_of("source")
            )
        })
    }
}
