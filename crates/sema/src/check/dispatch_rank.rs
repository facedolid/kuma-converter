//! Projection calls use the same unary callback contract as search. Only
//! min_by and max_by observe the item through a read-only reference.
use super::{
    Checker, Result,
    dictionary::nested_check,
    utility::{empty_array, item},
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match &node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => (*name, *method),
        _ => return false,
    };
    match name {
        "argmin" | "argmax" | "min_by" | "max_by" => method || scope.find(name).is_none(),
        "kth_largest_by" | "kth_smallest_by" => method,
        _ => false,
    }
}

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string")
}

// The input may have no natural ordering. Only the callback result is
// compared, and its supported set is narrower than that of input values.
fn projected_item(ty: &Type) -> bool {
    match ty.name.as_str() {
        "array" => ty.args.first().is_some_and(projected_item),
        "pair" | "tuple" | "optional" | "vec" | "deque" | "list" | "queue" | "stack" | "set"
        | "multiset" | "dict" | "multimap" | "unordered_set" | "unordered_multiset"
        | "unordered_map" | "unordered_multimap" => ty.args.iter().all(projected_item),
        _ => scalar(ty) || ty.is_modint() || ty.name.starts_with("record:"),
    }
}

fn comparable(ty: &Type, compound: bool) -> bool {
    match ty.name.as_str() {
        "tuple" | "pair" => ty.args.iter().all(|t| comparable(t, compound)),
        "optional" | "vec" | "array" | "deque" | "list" if compound => {
            ty.args.first().is_some_and(|t| comparable(t, compound))
        }
        _ => scalar(ty),
    }
}

fn validation(scope: &mut Scope, key: &Type, ranked: bool) -> String {
    if ranked {
        if comparable(key, false) {
            return String::new();
        }
        let check = nested_check(scope, key, "projected");
        return if check.is_empty() {
            ", [](const auto&) {}".to_owned()
        } else {
            format!(", [](const auto& projected) {{ {check}}}")
        };
    }
    if key.is_numeric() {
        return String::new();
    }
    // Extrema reject NaNs, but allow infinities. Allocate the validator
    // name before visiting the key, even when no floating field is found.
    let reject = scope.fresh("reject_nan");
    let check = nested_check(scope, key, "projected");
    if check.is_empty() {
        return ", [](const auto&, const char*) {}".to_owned();
    }
    // The traversal contains only generated field and iterator names.
    let check = check.replace(
        "::ac_detail::validate_ordered_finite(",
        &format!("{reject}("),
    );
    format!(
        ", [](const auto& projected, const char* message) {{ {{ const auto {reject} = [&](auto value) {{ if (std::isnan(value)) throw std::domain_error(message); }}; {check}}} }}"
    )
}

impl Checker<'_> {
    pub(super) fn dispatch_rank(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), false),
            E::KeywordCall { name, keywords, .. } => (*name, false, !keywords.is_empty()),
            _ => return Err(unsupported("projected selection")),
        };
        let args = &node.args;
        let ranked = matches!(name, "kth_smallest_by" | "kth_largest_by");
        if ranked && (typed || kwargs || args.len() != 3) {
            return Err(Diagnostic::new(format!("{name}(k, key) と書いてください")));
        }
        if !ranked && (kwargs || args.len() != 2) {
            return Err(Diagnostic::new(format!(
                "{name}(列, 関数) または 列.{name}(関数) と書いてください"
            )));
        }
        let hint = empty_array(&args[0]).then(|| Type::new("vec", vec![Type::named("i64")]));
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let element = item(&source.ty).filter(projected_item).ok_or_else(|| {
            let requirement = if ranked { "要素型" } else { "所有値" };
            Diagnostic::new(format!(
                "{name} は対応する{requirement}の列に使ってください"
            ))
        })?;
        let rank = if ranked {
            let rank = self.expr(scope, &args[1], None, protected)?;
            if !rank.ty.is_integer() {
                return Err(Diagnostic::new(format!(
                    "{name} の順位は整数にしてください"
                )));
            }
            Some(rank)
        } else {
            None
        };
        let callback = &args[if ranked { 2 } else { 1 }];
        let returns_value = matches!(name, "min_by" | "max_by");
        let (key, key_type) = if self.is_local_arrow(scope, callback) {
            let mut guarded = protected.clone();
            guarded.extend(source.origins.iter().cloned());
            self.expression_callback(scope, callback, &element, &guarded, returns_value)?
        } else {
            if self.expr(scope, callback, None, protected)?.ty.name != "function" {
                return Err(Diagnostic::new(format!(
                    "{name} のキーには1引数の関数を指定してください"
                )));
            }
            self.search_callback(scope, callback, &element)?
        };
        if !comparable(&key_type, true) {
            return Err(Diagnostic::new(format!(
                "{name} のキーには比較できるスカラー・組・列・optional を使ってください"
            )));
        }
        let validation = validation(scope, &key_type, ranked);
        let kind = source.ty.name.as_str();
        let view = matches!(
            kind,
            "range" | "zip_view" | "enumerate_view" | "product_view"
        );
        let suffix = if kind == "SortedList" {
            ".values_view()"
        } else {
            ""
        };
        let ty = element
            .cpp()
            .ok_or_else(|| unsupported(&element.to_string()))?;
        let maximum = matches!(name, "argmax" | "max_by" | "kth_largest_by");
        if let Some(rank) = rank {
            return ordered_with_borrow(scope, &[source, rank], element, true, |names| {
                let (input, k) = (&names[0], &names[1]);
                if view {
                    format!("::kuma_rt::kth_view<{maximum}, {ty}>({input}, {k}, {key}{validation})")
                } else {
                    format!(
                        "::kuma_rt::kth_by<{maximum}, {ty}>({input}{suffix}, {input}.size(), {k}, {key}{validation})"
                    )
                }
            });
        }
        let input = scope.fresh("extreme_source");
        let template = if kind == "vec" {
            maximum.to_string()
        } else {
            format!("{maximum}, {ty}")
        };
        let mut operands = format!("{input}{suffix}");
        let routine = match (returns_value, kind) {
            (true, "vec") => "projected_extreme_value",
            (true, _) => "projected_extreme_range_value",
            (false, _) if view => "projected_extreme_view_index",
            (false, _) => {
                if kind != "vec" {
                    operands.push_str(&format!(", {input}.size()"));
                }
                "projected_extreme_index"
            }
        };
        // The runtime planner selects these helpers directly from their
        // qualified calls. The operand already recorded its range/view flags.
        Ok(Value::new(
            format!(
                "([&]() {{ const auto& {input} = {}; return ::kuma_rt::{routine}<{template}>({operands}, {key}{validation}); }}())",
                source.code
            ),
            if returns_value {
                element
            } else {
                Type::named("i32")
            },
        ))
    }
}
