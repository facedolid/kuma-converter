//! Copying collection operations. Predicates and projections borrow each item.
use super::{
    Checker, Result, dictionary,
    distinct::borrow,
    projections::{self, KeyOrder},
    records::Records,
    spread::equality,
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "sorted_copy" | "filter_vec" | "map_vec" | "map_if" | "to_str" | "to_set" | "flat_map"
    )
}

fn element_type(name: &str, ty: &Type, arg: &Expr<'_>, source: bool) -> Result<Type> {
    let flatten = name == "flat_map";
    if (dictionary::source_type(ty) && ty.name != "window_row")
        || flatten
            && (matches!(ty.name.as_str(), "Point" | "window_row")
                || source && ty.name == "windows_view")
    {
        return ty.loop_element().map_err(|e| e.at(arg.site));
    }
    Err(Diagnostic::new(format!(
        "{name} には対応する所有コレクション、整数範囲、または列を表すビューを使ってください"
    ))
    .at(arg.site))
}

// Equality keys include vectors. Only to_set also permits nested optionals.
fn contains_optional(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().any(|f| contains_optional(records, &f.ty)));
    }
    ty.name == "optional" || ty.args.iter().any(|t| contains_optional(records, t))
}

enum Callback {
    Predicate,
    Project,
    Flatten,
    Compare,
}

impl Checker<'_> {
    fn collect_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        kind: Callback,
        element: &Type,
        guarded: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let function = self.expr(scope, arg, None, guarded)?;
        if function.ty.name != "function" {
            let error = match kind {
                Callback::Predicate => "述語には1引数の関数を指定してください",
                Callback::Compare => "比較には2引数の関数を指定してください",
                _ => "変換には1引数の関数を指定してください",
            };
            return Err(Diagnostic::new(error).at(arg.site));
        }
        let pair;
        let types = if matches!(kind, Callback::Compare) {
            pair = [element.clone(), element.clone()];
            pair.as_slice()
        } else {
            std::slice::from_ref(element)
        };
        let (code, ty) = if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, &function)?;
            if matches!(kind, Callback::Flatten) {
                self.apply_flat_callback(scope, &closure, types, guarded)?
            } else {
                self.apply_callback(scope, &closure, types, guarded, Some(0))?
            }
        } else {
            self.named_callback(scope, arg, types)?
        };
        match kind {
            Callback::Predicate if ty.name != "bool" => {
                return Err(Diagnostic::new("述語は bool を返してください").at(arg.site));
            }
            Callback::Compare if ty.name != "bool" => {
                return Err(Diagnostic::new("比較は bool を返してください").at(arg.site));
            }
            Callback::Flatten if ty.name == "range" => (),
            Callback::Flatten | Callback::Project => ty.owned(false).map_err(|e| e.at(arg.site))?,
            _ => (),
        }
        Ok((code, ty))
    }

    pub(super) fn collect_values(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, plain) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { .. } => {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            _ => return Err(unsupported("collection operation")),
        };
        let args = &node.args;
        let arity = match name {
            "sorted_copy" => matches!(args.len(), 1 | 2),
            "to_set" | "to_str" => args.len() == 1,
            "map_if" => args.len() == 3,
            _ => args.len() == 2,
        };
        if !arity || !plain {
            return Err(Diagnostic::new(format!(
                "{name} の列と関数の引数を確認してください"
            )));
        }
        let hint = empty_array(&args[0]).then(|| {
            Type::new(
                "vec",
                vec![Type::named(if name == "to_str" { "char" } else { "i64" })],
            )
        });
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let element = element_type(name, &source.ty, &args[0], true)?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());

        let mut predicate = None;
        let mut project = None;
        let mut compare = None;
        let mut mapped = element.clone();
        if matches!(name, "filter_vec" | "map_if") {
            predicate = Some(
                self.collect_callback(scope, &args[1], Callback::Predicate, &element, &guarded)?
                    .0,
            );
        }
        let flatten = name == "flat_map";
        if matches!(name, "map_vec" | "map_if" | "flat_map") {
            let arg = &args[args.len() - 1];
            let kind = if flatten {
                Callback::Flatten
            } else {
                Callback::Project
            };
            let (callback, result) = self.collect_callback(scope, arg, kind, &element, &guarded)?;
            project = Some(callback);
            mapped = result;
        }
        if name == "sorted_copy" && args.len() == 2 {
            compare = Some(
                self.collect_callback(scope, &args[1], Callback::Compare, &element, &guarded)?
                    .0,
            );
        }
        if name == "to_str" && element.name != "char" {
            return Err(Diagnostic::new("to_str には char の列を使ってください").at(args[0].site));
        }
        let ordered = name == "to_set" || name == "sorted_copy" && compare.is_none();
        if ordered {
            projections::check_key_work(&self.records, &element)?;
            let order = if name == "to_set" {
                KeyOrder::Optional
            } else {
                KeyOrder::Plain
            };
            let vector_key = equality(&self.records, &element, true)
                && (name == "to_set" || !contains_optional(&self.records, &element));
            if !projections::accepts_key(&self.records, &element, order) && !vector_key {
                return Err(Diagnostic::new(format!(
                    "{name} には順序づけられる値を使ってください"
                )));
            }
        }
        let output_element = if flatten {
            element_type(name, &mapped, &args[1], false)?
        } else {
            mapped.clone()
        };
        output_element.owned(false)?;
        let result = match name {
            "to_str" => Type::named("string"),
            "to_set" => Type::new("set", vec![output_element]),
            _ => Type::new("vec", vec![output_element]),
        };
        let output = result
            .cpp()
            .ok_or_else(|| unsupported(&result.to_string()))?;
        borrow(scope, &source, result, |scope, owner| {
            let sequence = if source.ty.name == "SortedList" {
                format!("{owner}.snapshot()")
            } else {
                owner.to_owned()
            };
            let mut lines = vec![format!("{output} output;")];
            if let Some(code) = &predicate {
                lines.push(format!("auto predicate = {code};"));
            }
            if let Some(code) = &project {
                lines.push(format!("auto project = {code};"));
            }
            lines.push(format!("for (const auto& item : {sequence}) {{"));
            if predicate.is_some() {
                lines.push("if (!predicate(item)) continue;".into());
            }
            if flatten {
                lines.push("const auto inner = project(item);".into());
                if mapped.name == "range" {
                    lines.push("if (::kuma_rt::sequence_length(inner) > output.max_size() - output.size()) throw std::length_error(\"flat_map: output exceeds max_size\");".into());
                }
                let row = if mapped.name == "SortedList" {
                    "inner.snapshot()"
                } else {
                    "inner"
                };
                lines.push(format!(
                    "for (const auto& value : {row}) output.emplace_back(value);"
                ));
            } else {
                if ordered {
                    lines.push(projections::projection_guard(
                        &self.records,
                        scope,
                        &element,
                        "item",
                    )?);
                }
                let value = if project.is_some() {
                    "project(item)"
                } else {
                    "item"
                };
                let operation = match name {
                    "to_set" => "emplace",
                    "to_str" => "push_back",
                    _ => "emplace_back",
                };
                lines.push(format!("output.{operation}({value});"));
            }
            lines.push("}".into());
            if name == "sorted_copy" {
                let comparator = compare.as_deref().unwrap_or("std::less<>{}");
                lines.push(format!(
                    "std::sort(output.begin(), output.end(), {comparator});"
                ));
            }
            lines.push("return output;".into());
            Ok(format!("([&]() {{ {} }}())", lines.join(" ")))
        })
    }
}
