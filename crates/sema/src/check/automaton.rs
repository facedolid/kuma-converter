//! Byte-oriented Aho-Corasick. Materialize non-string char inputs exactly once.
use super::{
    Checker, Result,
    dictionary::{ordered_keys, source_type},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn text(
    scope: &mut Scope,
    arg: &Expr<'_>,
    value: Value,
    op: &str,
    max: &str,
) -> Result<Value> {
    if value.ty.name == "string" {
        return Ok(value);
    }
    if !source_type(&value.ty) || value.ty.loop_element()?.name != "char" {
        return Err(
            Diagnostic::new(format!("{op} には文字列または char の列を指定してください"))
                .at(arg.site),
        );
    }
    let sorted = value.ty.name == "SortedList";
    let origins = value.origins.clone();
    let mut result = ordered_keys(
        scope,
        &[value],
        Type::named("string"),
        true,
        |scope, names| {
            let owner = &names[0];
            let data = if sorted {
                format!("{owner}.values_view()")
            } else {
                owner.clone()
            };
            let out = scope.fresh("text");
            let count = scope.fresh("count");
            let limit = scope.fresh("limit");
            let max = if max.is_empty() {
                format!("static_cast<::i128>({out}.max_size()) + 1")
            } else {
                max.to_owned()
            };
            format!(
                "([&]() {{ std::string {out}; const auto {limit} = {max}; const auto {count} = ::kuma_rt::bounded_sequence_length({owner}, {limit}); if ({count} >= {limit}) throw std::length_error(\"{op}: too many bytes\"); {out}.reserve(static_cast<std::size_t>({count})); for (char byte : {data}) {out}.push_back(byte); return {out}; }}())"
            )
        },
    )?;
    result.origins = origins;
    Ok(result)
}

pub(super) fn invalid(name: &str) -> Diagnostic {
    Diagnostic::new(format!("aho_corasick の {name} の引数を確認してください"))
}

pub(super) fn call(scope: &mut Scope, name: &str, values: &[Value]) -> Result<Value> {
    let ty = match name {
        "build" => Type::named("void"),
        "terminal_ids" | "match_counts" => Type::new("vec", vec![Type::named("i32")]),
        _ => Type::named("i32"),
    };
    ordered_with_borrow(scope, values, ty, true, |names| {
        format!("{}.{name}({})", names[0], names[1..].join(", "))
    })
}

impl Checker<'_> {
    pub(super) fn automaton(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, alphabet) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), node.args.first()),
            E::KeywordCall {
                name: "aho_corasick",
                keywords,
                ..
            } => {
                let [("alphabet", value)] = keywords.as_slice() else {
                    return Err(Diagnostic::new("aho_corasick([alphabet]) と書いてください"));
                };
                if !node.args.is_empty() {
                    return Err(Diagnostic::new("aho_corasick([alphabet]) と書いてください"));
                }
                ("aho_corasick", &[][..], Some(value))
            }
            _ => return Err(unsupported("aho_corasick")),
        };
        if name == "aho_corasick" {
            if node.args.len() > 1 || !types.is_empty() {
                return Err(Diagnostic::new("aho_corasick([alphabet]) と書いてください"));
            }
            let mut values = Vec::new();
            if let Some(arg) = alphabet {
                let value = self.expr(scope, arg, None, protected)?;
                values.push(text(scope, arg, value, "aho_corasick alphabet", "257")?);
            }
            scope.effects.uses_text = true;
            return ordered_with_borrow(
                scope,
                &values,
                Type::named("aho_corasick"),
                true,
                |names| format!("::CheckedAhoCorasick({})", names.join(", ")),
            );
        }
        let Some((source, args)) = node.args.split_first() else {
            return Err(invalid(name));
        };
        let owner = self.expr(scope, source, None, protected)?;
        if owner.ty.name != "aho_corasick" {
            return Err(unsupported(&format!("{}.{name}", owner.ty)));
        }
        let arity = match name {
            "build" | "pattern_count" => 0,
            "step" => 2,
            _ => 1,
        };
        if args.len() != arity || !types.is_empty() {
            return Err(invalid(name));
        }
        if matches!(name, "add" | "build") {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut values = vec![owner];
        for arg in args {
            values.push(self.expr(scope, arg, None, &guarded)?);
        }
        if matches!(name, "add" | "match_counts") {
            let max = if name == "add" {
                "static_cast<::i128>(std::numeric_limits<int>::max())"
            } else {
                "static_cast<::i128>(std::numeric_limits<int>::max()) + 1"
            };
            let value = values.pop().unwrap();
            values.push(text(
                scope,
                &args[0],
                value,
                &format!("aho_corasick.{name}"),
                max,
            )?);
        } else if !args.is_empty() {
            if !values[1].ty.is_integer() || name == "step" && values[2].ty.name != "char" {
                return Err(Diagnostic::new(
                    "aho_corasick の状態は整数、step の文字は char にしてください",
                ));
            }
            if name == "step" {
                let cpp = values[1]
                    .ty
                    .cpp()
                    .ok_or_else(|| unsupported("step state"))?;
                values[1].code = format!("static_cast<{cpp}>({})", values[1].code);
            }
        }
        call(scope, name, &values)
    }
}
