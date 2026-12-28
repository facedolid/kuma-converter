//! Sequence callbacks. Lower projections before the predicate but
//! pass both to the runtime in its predicate-first argument order.
mod binary;

use super::{
    Checker, Result,
    dictionary::ordered_keys,
    utility::{empty_array, item, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if method && matches!(name, "and_then" | "or_else") {
        return true;
    }
    (method || scope.find(name).is_none())
        && matches!(
            name,
            "copy_if"
                | "remove_copy_if"
                | "replace_copy_if"
                | "transform"
                | "partition"
                | "stable_partition"
                | "partition_copy"
        )
}

fn vector(item: Type) -> Type {
    Type::new("vec", vec![item])
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

fn actual_source(kind: &str, source: &str, element: &str, split: bool, bounded: bool) -> String {
    match kind {
        "SortedList" if bounded => format!("{source}.values_view()"),
        "SortedList" => format!("{source}.snapshot()"),
        "enumerate_view" | "zip_view" | "product_view" | "dict" | "multimap" | "unordered_map"
        | "unordered_multimap" => format!("::kuma_rt::forward_values<{element}>({source})"),
        "range" if split => format!("::kuma_rt::forward_values<{element}>({source})"),
        _ if split => format!("std::as_const({source})"),
        _ => source.to_owned(),
    }
}

fn destination_element(name: &str, value: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !matches!(
        value.ty.name.as_str(),
        "vec" | "array" | "deque" | "list" | "matrix" | "string"
    ) {
        return Err(Diagnostic::new(format!(
            "{name} の書き込み先には変更可能な列を指定してください"
        ))
        .at(arg.site));
    }
    value.ty.loop_element().map_err(|e| e.at(arg.site))
}

impl Checker<'_> {
    // The caller has already checked and recorded the callback expression.
    fn sequence_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        value: &Value,
        elements: &[Type],
        guarded: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, value)?;
            self.apply_callback(scope, &closure, elements, guarded, Some(0))
        } else {
            self.named_callback(scope, arg, elements)
        }
    }

    fn sequence_projection(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        element: &Type,
        guarded: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let value = self.expr(scope, arg, None, guarded)?;
        if value.ty.name != "function" {
            return Err(Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site));
        }
        let projected =
            self.sequence_callback(scope, arg, &value, std::slice::from_ref(element), guarded)?;
        projected.1.owned(false).map_err(|e| e.at(arg.site))?;
        Ok(projected)
    }

    pub(super) fn dispatch_predicate(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed, options) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, false, keywords.as_slice()),
            _ => return Err(unsupported("sequence predicate")),
        };
        let args = &node.args;
        let inplace = matches!(name, "partition" | "stable_partition");
        let split = name == "partition_copy";
        let transform = name == "transform";
        // Check optional callbacks before the arity and keyword guards for
        // sequences. The latter consume a receiver probe on a valid method.
        let mut first = None;
        if matches!(name, "transform" | "and_then" | "or_else")
            && matches!(
                node.kind,
                E::Call { method: true, .. } | E::KeywordCall { method: true, .. }
            )
            && let Some(source) = args.first()
        {
            let probe = transform && options.is_empty() && !typed && (2..=7).contains(&args.len());
            let receiver =
                self.receiver_with_probes(scope, node, source, protected, u64::from(probe))?;
            if receiver.ty.name == "optional" {
                return self.optional_callback(scope, node, name, receiver, protected);
            }
            if !transform {
                return Err(unsupported(name));
            }
            first = Some(receiver);
        }
        let replace = name == "replace_copy_if";
        let required = if replace { 3 } else { 2 };
        if !options.is_empty() && !(inplace || name == "copy_if") {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        let invalid_options = typed
            || options
                .iter()
                .any(|(key, _)| !matches!(*key, "start" | "end"));
        let max_args = match name {
            "copy_if" | "remove_copy_if" => 5,
            "replace_copy_if" => 6,
            "partition_copy" | "transform" => 7,
            _ => 3,
        };
        if invalid_options
            || !(required..=max_args).contains(&args.len())
            || (split && matches!(args.len(), 4 | 5))
        {
            let hint = match name {
                "copy_if" => "copy_if の列、位置、述語の引数を確認してください".into(),
                "transform" => "transform の列、関数、射影の引数を確認してください".into(),
                "remove_copy_if" | "replace_copy_if" => {
                    format!("{name} の列、値または述語、射影の引数を確認してください")
                }
                _ => format!("{name}(列, 述語[, 射影]) と書いてください"),
            };
            return Err(Diagnostic::new(hint));
        }
        if transform {
            return self.sequence_transform(scope, node, first, protected);
        }
        let writing = args.len() > required + 1;
        let offset = match (writing, split) {
            (false, _) => 0,
            (true, true) => 4,
            (true, false) => 2,
        };
        // An empty source inherits the destination element type. Evaluate
        // the first destination only once even when it supplies that hint.
        let mut first = None;
        let mut replacement = None;
        let default = if empty_array(&args[0]) {
            let ty = if writing {
                let dest = self.expr(scope, &args[1], None, protected)?;
                let ty = if name == "copy_if" {
                    item(&dest.ty).ok_or_else(|| {
                        Diagnostic::new("copy_if には対応する列を渡してください").at(args[1].site)
                    })?
                } else {
                    destination_element(name, &dest, &args[1])?
                };
                first = Some(dest);
                ty
            } else if replace {
                let value = self.expr(scope, &args[2], None, protected)?;
                let ty = value.ty.clone();
                replacement = Some(value);
                ty
            } else {
                Type::named("i64")
            };
            Some(vector(ty))
        } else {
            None
        };
        let source = self.expr(scope, &args[0], default.as_ref(), protected)?;
        let kind = source.ty.name.clone();
        if inplace {
            if !matches!(
                kind.as_str(),
                "vec" | "array" | "deque" | "string" | "list" | "matrix"
            ) {
                return Err(
                    Diagnostic::new(format!("{name} は変更可能な列に使ってください"))
                        .at(args[0].site),
                );
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
        }
        let element = item(&source.ty).ok_or_else(|| {
            Diagnostic::new(format!("{name} には対応する列を渡してください")).at(args[0].site)
        })?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let mut operands = vec![source];
        for index in (1..=offset).step_by(2) {
            let arg = &args[index];
            let dest = match first.take() {
                Some(v) => v,
                None => self.expr(scope, arg, None, &guarded)?,
            };
            // copy_if diagnoses the call; the other operations point to the
            // destination expression. Aliasing an input is valid here.
            let output = if name == "copy_if" {
                let ty = destination_element(name, &dest, node)?;
                dest.writable_in(scope, protected)
                    .map_err(|e| e.at(node.site))?;
                ty
            } else {
                dest.writable_in(scope, protected)
                    .map_err(|e| e.at(arg.site))?;
                destination_element(name, &dest, arg)?
            };
            let site = if split { arg.site } else { args[0].site };
            crate::infer::coerce(&element, &output, None, Context::Implicit)
                .map_err(|e| e.at(site))?;
            guarded.extend(dest.origins.iter().cloned());
            let start = &args[index + 1];
            let position = self.expr(scope, start, None, &guarded)?;
            if !position.ty.is_integer() {
                let msg = if name == "copy_if" {
                    "copy_if の位置には整数を指定してください".to_owned()
                } else {
                    format!("{name} の書き込み位置は整数にしてください")
                };
                return Err(Diagnostic::new(msg).at(start.site));
            }
            operands.extend([dest, snapshot(position)?]);
        }
        let (mut start, mut end) = (None, None);
        for (key, arg) in options {
            let bound = self.expr(scope, arg, None, &guarded)?;
            if !bound.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(arg.site),
                );
            }
            let slot = if *key == "start" {
                &mut start
            } else {
                &mut end
            };
            *slot = Some(operands.len());
            operands.push(snapshot(bound)?);
        }

        let callback = &args[1 + offset];
        let match_update = matches!(name, "remove_copy_if" | "replace_copy_if");
        let predicate = if match_update {
            None
        } else {
            let value = self.expr(scope, callback, None, &guarded)?;
            if value.ty.name != "function" {
                let message = if name == "copy_if" {
                    "copy_if には1引数の述語を指定してください"
                } else {
                    "述語には1引数の関数を指定してください"
                };
                return Err(Diagnostic::new(message).at(callback.site));
            }
            Some(value)
        };
        let projection = args
            .get(required + offset)
            .map(|arg| self.sequence_projection(scope, arg, &element, &guarded))
            .transpose()?;
        let key = projection.as_ref().map_or(&element, |(_, ty)| ty);
        let predicate = match predicate {
            Some(v) => v,
            None => {
                let v = self.expr(scope, callback, None, &guarded)?;
                if v.ty.name != "function" {
                    return Err(
                        Diagnostic::new("述語には1引数の関数を指定してください").at(callback.site)
                    );
                }
                v
            }
        };
        let (operation, returned) = self.sequence_callback(
            scope,
            callback,
            &predicate,
            std::slice::from_ref(key),
            &guarded,
        )?;
        if returned.name != "bool" {
            return Err(Diagnostic::new("述語は bool を返してください").at(callback.site));
        }
        if replace {
            let arg = &args[2 + offset];
            let value = match replacement.take() {
                Some(v) => v,
                None => self.expr(scope, arg, Some(&element), &guarded)?,
            };
            let value = value
                .convert(&element, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            operands.push(snapshot(value)?);
        }
        let result = if writing && split {
            Type::new("pair", vec![Type::named("i64"); 2])
        } else if inplace || writing {
            Type::named("i64")
        } else if split {
            Type::new("pair", vec![vector(element.clone()); 2])
        } else {
            vector(element.clone())
        };
        let input = cpp(&element)?;
        let projection = projection.map_or_else(String::new, |(code, _)| format!(", {code}"));
        let bounded = !options.is_empty();
        ordered_keys(scope, &operands, result, true, |scope, ns| {
            let source = &ns[0];
            let start = start.map_or("0", |i| ns[i].as_str());
            let end = end.map(|i| ns[i].as_str());
            if inplace {
                let stable = name == "stable_partition";
                let routine = format!("::kuma_rt::sequence_partition<{stable}>");
                if bounded {
                    let end = end.map_or_else(|| format!("{source}.size()"), str::to_owned);
                    let validate = if dynamic(&element) {
                        "[](const auto& interval) { ::kuma_rt::validate_current_modints(interval); }"
                    } else {
                        "nullptr"
                    };
                    return format!(
                        "{routine}({source}, {start}, {end}, {validate}, {operation}{projection})"
                    );
                }
                let call = format!("{routine}({source}, {operation}{projection})");
                if dynamic(&element) {
                    return format!(
                        "([&]() {{ ::kuma_rt::validate_current_modints({source}); return {call}; }}())"
                    );
                }
                return call;
            }
            let actual = actual_source(&kind, source, &input, split, bounded);
            let replacement = if replace {
                format!(", {}", ns[1 + offset])
            } else {
                String::new()
            };
            let routine = match name {
                "remove_copy_if" => "remove_copy",
                "replace_copy_if" => "replace_copy",
                other => other,
            };
            let call = |value: &str| {
                let selected = format!(
                    "::kuma_rt::sequence_{routine}<{input}>({value}, {operation}{replacement}{projection})"
                );
                if !writing {
                    return selected;
                }
                if split {
                    return format!(
                        "::kuma_rt::sequence_partition_write({selected}, {})",
                        ns[1..].join(", ")
                    );
                }
                let write = format!(
                    "::kuma_rt::sequence_copy_to<false>({selected}, {}, {})",
                    ns[1], ns[2]
                );
                if replace {
                    return format!(
                        "([&]() {{ ::kuma_rt::validate_sized_copy_capacity({}, {}, {source}); return {write}; }}())",
                        ns[1], ns[2]
                    );
                }
                write
            };
            if bounded {
                let interval = scope.fresh("copy_interval");
                let end = end.unwrap_or("std::nullopt");
                let selected = call(&interval);
                format!(
                    "([&]() {{ const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {end}); return {selected}; }}())"
                )
            } else {
                call(&actual)
            }
        })
    }
}
