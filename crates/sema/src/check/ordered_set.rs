//! Pure set(...) and multiset(...) construction, including typed empty sources.
use super::{
    Checker, Result,
    dictionary::{noninteger_point, ordered_keys, source_type},
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
    records::Records,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn ordered_set(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, keywords) = match &node.kind {
            E::Call {
                name,
                types,
                method: false,
            } => (*name, types.as_slice(), false),
            E::KeywordCall {
                name,
                method: false,
                ..
            } => (*name, &[][..], true),
            _ => return Err(unsupported("ordered set")),
        };
        let multi = name == "multiset";
        // Python's multiset rejects the call shape first. set parses all
        // explicit types and evaluates positional arguments before checking
        // the number of source sequences.
        if multi && (keywords || types.len() > 1 || node.args.len() > 1) {
            return Err(Diagnostic::new("multiset の型引数と引数を確認してください"));
        }
        let mut key = None;
        for spelling in types {
            let ty = parse_type_with_records(spelling, self.records.names())?;
            scope.effects.annotation(&ty);
            key = Some(ty);
        }
        if keywords || types.len() > 1 {
            return Err(Diagnostic::new(
                "コンテナ型の型引数・引数を確認してください",
            ));
        }
        let mut key = key.or_else(|| hint.filter(|ty| ty.name == name)?.args.first().cloned());
        let source = if let Some(arg) = node.args.first() {
            let expected = key.as_ref().map(|ty| Type::new("vec", vec![ty.clone()]));
            let value = self.expr(scope, arg, expected.as_ref(), protected)?;
            for extra in &node.args[1..] {
                self.expr(scope, extra, None, protected)?;
            }
            if node.args.len() != 1 || !source_type(&value.ty) {
                return Err(if multi {
                    Diagnostic::new("multiset には走査できる列を渡してください").at(arg.site)
                } else {
                    Diagnostic::new("set の構築には走査できる列を1つ指定してください")
                });
            }
            let item = value.ty.loop_element().map_err(|e| e.at(arg.site))?;
            item.owned(false).map_err(|e| e.at(arg.site))?;
            if key.as_ref().is_some_and(|expected| expected != &item) {
                return Err(if multi {
                    Diagnostic::new("multiset の型引数と列の要素型を揃えてください").at(arg.site)
                } else {
                    Diagnostic::new("set の要素型と元の列の要素型を揃えてください")
                });
            }
            key = Some(item);
            Some(value)
        } else {
            None
        };
        let key = key.filter(|k| multi || k.name != "void").ok_or_else(|| {
            Diagnostic::new(if multi {
                "空の multiset には型引数を指定してください"
            } else {
                "空コンテナには set<i64>() / dict<string,i64>() などの型が必要です"
            })
        })?;
        check_key_work(&self.records, &key)?;
        let plain = accepts_key(&self.records, &key, KeyOrder::Plain);
        let valid = plain
            || accepts_key(&self.records, &key, KeyOrder::Optional)
            || accepts_key(&self.records, &key, KeyOrder::Collection);
        if multi && !valid {
            return Err(Diagnostic::new(
                "multiset のキー型には比較できる所有値を使ってください",
            ));
        }
        if !multi
            && contains(&self.records, &key, |t| {
                t.name == "Point" && noninteger_point(t)
            })
        {
            return Err(Diagnostic::new(
                "辞書・集合のキーにする Point の座標は整数にしてください",
            ));
        }
        let ty = Type::new(name, vec![key.clone()]);
        let cpp = ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))?;
        let Some(source) = source else {
            let empty = format!("{cpp}{{}}");
            return if multi {
                Ok(Value::new(empty, ty))
            } else {
                ordered(scope, &[], ty, |_| empty)
            };
        };
        if !multi && source.ty.name == "vec" {
            if plain
                && contains(&self.records, &key, |t| {
                    matches!(t.name.as_str(), "f64" | "ld")
                })
            {
                return ordered(scope, &[source], ty, |ns| format!("::to_set({})", ns[0]));
            }
            // Even a vacuous key check reserves the loop's temporary first.
            let item = scope.fresh("set_key");
            let check = if valid {
                projection_guard(&self.records, scope, &key, &item)?
            } else {
                String::new()
            };
            return ordered(scope, &[source], ty, |ns| {
                let rows = &ns[0];
                let make = format!("{cpp}({rows}.begin(), {rows}.end())");
                if check.is_empty() {
                    make
                } else {
                    format!(
                        "([&]() {{ for (const auto& {item} : {rows}) {{ {check} }} return {make}; }}())"
                    )
                }
            });
        }
        let check = if valid && (!multi || !plain) {
            projection_guard(&self.records, scope, &key, "key")?
        } else {
            String::new()
        };
        let validate = if multi && check.is_empty() {
            String::new()
        } else {
            format!(", [](const auto& key) {{ {check} }}")
        };
        from_sequence(scope, source, ty, &validate)
    }
}

// Duplicate-preserving containers must check the full input length before
// insertion. Unique keys may collapse, except for a set built from a range.
pub(super) fn from_sequence(
    scope: &mut Scope,
    source: Value,
    ty: Type,
    validate: &str,
) -> Result<Value> {
    let cpp = ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))?;
    let name = ty.name.clone();
    let preserves = matches!(
        name.as_str(),
        "multiset" | "multimap" | "unordered_multiset" | "unordered_multimap"
    ) || matches!(name.as_str(), "set" | "unordered_set")
        && source.ty.name == "range";
    let sorted = source.ty.name == "SortedList";
    ordered_keys(scope, &[source], ty, true, |scope, ns| {
        let owner = &ns[0];
        let rows = if sorted {
            format!("{owner}.values_view()")
        } else {
            owner.clone()
        };
        let call = format!("::kuma_rt::associative_from_rows<{cpp}>({rows}{validate})");
        if !preserves {
            return call;
        }
        let limit = scope.fresh("limit");
        format!(
            "([&]() {{ const auto {limit} = {cpp}{{}}.max_size(); if (::kuma_rt::bounded_sequence_length({owner}, static_cast<::i128>({limit}) + 1) > {limit}) throw std::length_error(\"{name}: sequence exceeds max_size\"); return {call}; }}())"
        )
    })
}

pub(super) fn contains(records: &Records<'_>, ty: &Type, test: fn(&Type) -> bool) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().any(|f| contains(records, &f.ty, test)));
    }
    test(ty) || ty.args.iter().any(|t| contains(records, t, test))
}
