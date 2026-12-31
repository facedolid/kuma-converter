//! Indexed sequence edits snapshot operands before mutating a borrowed owner.
use super::{
    Checker, HeaderFeature, Result, dictionary,
    projections::{check_key_work, projection_guard},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn indexed(name: &str) -> bool {
    matches!(
        name,
        "insert_at"
            | "emplace_at"
            | "erase_at"
            | "erase_range"
            | "pop_at"
            | "emplace_front"
            | "emplace_back"
    )
}

fn positional(node: &Expr<'_>) -> bool {
    matches!(&node.kind, E::Call { types, .. } if types.is_empty())
}

fn character_or_element(ty: &Type) -> Type {
    if ty.name == "string" {
        Type::named("char")
    } else {
        ty.args[0].clone()
    }
}

impl Checker<'_> {
    pub(super) fn indexed_edit(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((source, args)) = node.args.split_first() else {
            return Err(unsupported(name));
        };
        let receiver = self.expr(scope, source, None, protected)?;
        let kind = receiver.ty.name.as_str();
        let end = matches!(name, "emplace_front" | "emplace_back");
        let inserting = matches!(name, "insert_at" | "emplace_at");
        let index_count = match name {
            "erase_range" => 2,
            _ if end => 0,
            _ => 1,
        };
        let arity = match name {
            "emplace_at" => !args.is_empty(),
            "insert_at" => args.len() == 2,
            _ => end || args.len() == index_count,
        };
        let supported = match kind {
            "vec" => name != "emplace_front",
            "deque" | "list" => true,
            "string" => !end && name != "emplace_at",
            _ => false,
        };
        if !supported || !arity || !positional(node) {
            let modifier = if end { "対応する" } else { "" };
            return Err(Diagnostic::new(format!(
                "{name} は{modifier}可変の列に位置引数を指定して使ってください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let element = character_or_element(&receiver.ty);
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = Vec::with_capacity(index_count + 1);
        for arg in &args[..index_count] {
            values.push(self.expr(scope, arg, None, &guarded)?);
        }
        if values.iter().any(|arg| !arg.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の添字は整数にしてください"
            )));
        }
        if name == "insert_at" {
            let arg = &args[1];
            let value = self.expr(scope, arg, Some(&element), &guarded)?;
            values.push(element_cast(scope, value, &element).map_err(|e| e.at(arg.site))?);
        } else if end || name == "emplace_at" {
            values.push(self.emplace_value(scope, node, &receiver.ty, &guarded)?);
        }
        let result = if name == "pop_at" {
            element
        } else {
            Type::named("void")
        };
        let owner = scope.fresh("tmp");
        let edit = snapshots(scope, &values, result, |ns| {
            if end {
                let op = if name == "emplace_back" {
                    "push_back"
                } else {
                    "push_front"
                };
                return format!("{owner}.{op}(std::move({}))", ns[0]);
            }
            let helper = if kind == "vec" { "vector" } else { "sequence" };
            let (operation, operands) = if inserting {
                ("insert_at", format!("{}, std::move({})", ns[0], ns[1]))
            } else {
                (name, ns.join(", "))
            };
            format!("::kuma_rt::{helper}_{operation}({owner}, {operands})")
        })?;
        let ret = if edit.ty.name == "void" {
            ""
        } else {
            "return "
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {ret}{}; }}())",
                receiver.code, edit.code
            ),
            edit.ty,
        ))
    }
}

pub(super) fn range_method(name: &str) -> bool {
    matches!(
        name,
        "insert_range" | "assign_range" | "append_range" | "prepend_range" | "replace_with_range"
    )
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn incoming(source: &Value) -> String {
    if source.ty.name == "SortedList" {
        format!("({}).snapshot()", source.code)
    } else {
        source.code.clone()
    }
}

impl Checker<'_> {
    pub(super) fn range_edit(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((base, args)) = node.args.split_first() else {
            return Err(unsupported(name));
        };
        if matches!(node.kind, E::KeywordCall { .. }) {
            return Err(Diagnostic::new("この操作には位置引数を指定してください"));
        }
        let receiver = self.expr(scope, base, None, protected)?;
        let kind = receiver.ty.name.as_str();
        if name == "insert_range"
            && matches!(
                kind,
                "set"
                    | "multiset"
                    | "dict"
                    | "multimap"
                    | "unordered_set"
                    | "unordered_multiset"
                    | "unordered_map"
                    | "unordered_multimap"
            )
        {
            return self.associative_batch(scope, node, &receiver, protected);
        }
        let count = match name {
            "insert_range" => 1,
            "replace_with_range" => 2,
            _ => 0,
        };
        let supported = match name {
            "prepend_range" => matches!(kind, "deque" | "list"),
            "replace_with_range" => kind == "string",
            _ => matches!(kind, "vec" | "string" | "deque" | "list"),
        };
        if !supported || args.len() != count + 1 || !positional(node) {
            return Err(Diagnostic::new(format!(
                "{kind} の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let element = character_or_element(&receiver.ty);
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut bounds = Vec::with_capacity(count);
        for arg in &args[..count] {
            bounds.push(self.expr(scope, arg, None, &guarded)?);
        }
        for (arg, bound) in args.iter().zip(&bounds) {
            if !bound.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の位置は整数にしてください")).at(arg.site),
                );
            }
        }
        let operand = &args[count];
        let literal = matches!(operand.kind, E::Array);
        let source = if literal && element.is_integer() {
            self.checked_integer_literal(scope, operand, &element, &guarded)?
        } else {
            let hint = literal.then(|| Type::new("vec", vec![element.clone()]));
            self.expr(scope, operand, hint.as_ref(), &guarded)?
        };
        // Opaque named C++ ranges are read directly, with the element type
        // checked by the compiler. Preserve the transactional edit below.
        let native_chars = name == "replace_with_range"
            && matches!(operand.kind, E::Name(_))
            && source.ty.name == kuma_syntax::cpp23::OPAQUE_TYPE;
        if !native_chars && !dictionary::source_type(&source.ty) {
            return Err(
                Diagnostic::new(format!("{name} には走査できる列を渡してください"))
                    .at(operand.site),
            );
        }
        let item = scope.fresh("element");
        let batch = scope.fresh("sequence_batch");
        let recv = scope.fresh("sequence");
        let item_type = if native_chars {
            Type::named("char")
        } else {
            source.ty.loop_element().map_err(|e| e.at(operand.site))?
        };
        let value = Value::new(&item, item_type);
        let cast = element_cast(scope, value, &element).map_err(|e| e.at(operand.site))?;
        // Snapshot every converted row before mutation. The input may be the
        // destination itself or a view into the destination's storage.
        let mut body = format!("auto&& {recv} = {}; ", receiver.code);
        let mut offsets = Vec::with_capacity(count);
        for bound in &bounds {
            let offset = scope.fresh("offset");
            write!(body, "const auto {offset} = {}; ", bound.code).unwrap();
            offsets.push(offset);
        }
        let rows = scope.fresh("source");
        write!(body, "auto&& {rows} = {}; ", incoming(&source)).unwrap();
        let pos = scope.fresh("position");
        let (limit, commit) = match name {
            "assign_range" => (
                format!("{recv}.max_size()"),
                format!("{recv}.swap({batch});"),
            ),
            "replace_with_range" => {
                let first = scope.fresh("first");
                let last = scope.fresh("last");
                for (id, offset) in [&first, &last].into_iter().zip(offsets) {
                    write!(body,"const auto {id} = ::kuma_rt::checked_vector_index({offset}, {recv}.size(), true, \"replace_with_range: index out of range\"); ").unwrap();
                }
                write!(body,"if ({first} > {last}) throw std::out_of_range(\"replace_with_range: reversed interval\"); ").unwrap();
                (
                    format!("({recv}.max_size() - ({recv}.size() - ({last} - {first})))"),
                    format!("{recv}.replace({first}, {last} - {first}, {batch});"),
                )
            }
            _ => {
                let position = match name {
                    "insert_range" => format!(
                        "::kuma_rt::sequence_index_iterator({recv}, {}, true)",
                        offsets[0]
                    ),
                    "prepend_range" => format!("{recv}.begin()"),
                    _ => format!("{recv}.end()"),
                };
                write!(body, "auto {pos} = {position}; ").unwrap();
                let commit = if kind == "list" {
                    format!("{recv}.splice({pos}, {batch});")
                } else {
                    format!(
                        "{recv}.insert({pos}, std::make_move_iterator({batch}.begin()), std::make_move_iterator({batch}.end()));"
                    )
                };
                (format!("({recv}.max_size() - {recv}.size())"), commit)
            }
        };
        let too_long = format!("throw std::length_error(\"{name}: result too large\");");
        if source.ty.name == "range" {
            write!(
                body,
                "if (::kuma_rt::sequence_length({rows}) > {limit}) {too_long} "
            )
            .unwrap();
        }
        write!(
            body,
            "{} {batch}; for (const auto& {item} : {rows}) {{ ",
            cpp(&receiver.ty)?
        )
        .unwrap();
        if native_chars {
            // Built-in arrays may contain a terminator. Require an explicit
            // view length rather than guessing how many bytes to copy.
            write!(body, "static_assert(!::std::is_array_v<::std::remove_cvref_t<decltype({rows})>> && ::std::is_same_v<::std::remove_cvref_t<decltype({item})>, char>, \"Kuma: expected a char range, e.g. std::string_view(data, size)\"); ").unwrap();
        }
        write!(
            body,
            "if ({batch}.size() == {limit}) {too_long} {batch}.push_back({}); }} {commit}",
            cast.code
        )
        .unwrap();
        Ok(Value::new(
            format!("([&]() {{ {body} }}())"),
            Type::named("void"),
        ))
    }

    fn associative_batch(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [_, arg] = node.args.as_slice() else {
            return Err(Diagnostic::new("insert_range(列) と書いてください"));
        };
        if !positional(node) {
            return Err(Diagnostic::new("insert_range(列) と書いてください"));
        }
        receiver.writable_in(scope, protected)?;
        let key = &receiver.ty.args[0];
        let mapped = receiver.ty.args.len() == 2;
        let entry = if mapped {
            Type::new("pair", receiver.ty.args.clone())
        } else {
            key.clone()
        };
        let hint = (matches!(arg.kind, E::Array) && arg.args.is_empty())
            .then(|| Type::new("vec", vec![entry.clone()]));
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let source = self.expr(scope, arg, hint.as_ref(), &guarded)?;
        if !dictionary::source_type(&source.ty) {
            return Err(
                Diagnostic::new("insert_range には走査できる列を渡してください").at(arg.site),
            );
        }
        let item = scope.fresh("element");
        let batch = scope.fresh("insert_batch");
        let recv = scope.fresh("associative");
        let row = source.ty.loop_element().map_err(|e| e.at(arg.site))?;
        let parts = if mapped {
            if !matches!(row.name.as_str(), "pair" | "tuple") || row.args.len() != 2 {
                return Err(Diagnostic::new(
                    "辞書の insert_range にはキーと値の組の列を渡してください",
                )
                .at(arg.site));
            }
            let mut values = Vec::with_capacity(2);
            for (i, (actual, target)) in row.args.into_iter().zip(&entry.args).enumerate() {
                let value = Value::new(format!("std::get<{i}>({item})"), actual);
                values.push(
                    value
                        .convert(target, Context::Implicit)
                        .map_err(|e| e.at(arg.site))?
                        .code,
                );
            }
            values.join(", ")
        } else {
            Value::new(&item, row)
                .convert(key, Context::Implicit)
                .map_err(|e| e.at(arg.site))?
                .code
        };
        check_key_work(&self.records, key)?;
        let staged = format!("{batch}.back(){}", if mapped { ".first" } else { "" });
        let check = projection_guard(&self.records, scope, key, &staged)?;
        let growth = if receiver.ty.name.starts_with("unordered_") {
            scope.effects.header_features.insert(HeaderFeature::Hash);
            let unique = matches!(receiver.ty.name.as_str(), "unordered_set" | "unordered_map");
            format!("::ac_detail::algorithm::check_hash_batch_growth<{unique}>({recv}, {batch}); ")
        } else {
            String::new()
        };
        let code = format!(
            "([&]() {{ auto&& {recv} = {}; std::vector<{}> {batch}; for (const auto& {item} : ({})) {{ {batch}.emplace_back({parts}); {check}}} {growth}for (auto&& {item} : {batch}) {recv}.insert(std::move({item})); }}())",
            receiver.code,
            cpp(&entry)?,
            incoming(&source)
        );
        Ok(Value::new(code, Type::named("void")))
    }
}
