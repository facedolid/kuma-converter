//! Select by rank. Ordered inputs use checked offsets. A disposable sort on
//! an integer vector can instead select directly from the original owner.
use super::{
    Checker, Result,
    dictionary::{nested_check, source_type},
    facts::{Fact, comparator_order},
    group_values::projectable,
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "kth_smallest" | "kth_largest" | "kth_smallest_by" | "kth_largest_by"
    )
}

fn key_supported(ty: &Type, compound: bool) -> bool {
    match ty.name.as_str() {
        "char" | "string" | "bool" => true,
        "tuple" | "pair" => ty.args.iter().all(|t| key_supported(t, compound)),
        "optional" | "vec" | "array" | "deque" | "list" if compound => {
            ty.args.first().is_some_and(|t| key_supported(t, compound))
        }
        _ => ty.is_numeric(),
    }
}

fn offset(source: &str, rank: &str, reverse: bool) -> String {
    let pos = format!("::kuma_rt::kth_offset({source}.size(), {rank})");
    if reverse {
        format!("{source}.size() - ({pos} + 1)")
    } else {
        pos
    }
}

impl Checker<'_> {
    pub(super) fn rank_value(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, invalid) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, .. } => (*name, true),
            _ => return Err(unsupported("rank method")),
        };
        let large = name.contains("largest");
        let keyed = name.ends_with("_by");
        let args = &node.args;
        if invalid || args.len() != 2 + usize::from(keyed) {
            let form = if keyed { "(k, key)" } else { "(k)" };
            return Err(Diagnostic::new(format!("{name}{form} と書いてください")));
        }
        let hint = empty_array(&args[0]).then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let bad_source = || Diagnostic::new(format!("{name} は対応する要素型の列に使ってください"));
        if !source_type(&sequence.ty) {
            return Err(bad_source());
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        let valid = if keyed {
            projectable(&element)
        } else {
            key_supported(&element, true)
        };
        if !valid {
            return Err(bad_source());
        }
        let rank = self.expr(scope, &args[1], None, protected)?;
        if !rank.ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} の順位は整数にしてください"
            )));
        }
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported(&element.to_string()))?;
        let order = if keyed {
            None
        } else {
            self.facts.order(scope, &args[0], &sequence)
        };
        if !keyed
            && order.is_none()
            && self.facts.active()
            && element.is_integer()
            && matches!(args[1].kind, E::Literal { .. } | E::Name(_))
            && let Some((source, known)) = self.rank_owner(scope, &args[0], &sequence.ty)
        {
            let first = matches!(args[1].kind, E::Literal { .. }) && rank.integer == Some(1);
            let body = self.rank_integer(source, known, large, &rank.code, first);
            return Ok(Value::new(
                format!("([&]() -> {cpp} {{ {body} }}())"),
                element,
            ));
        }
        let (key, ty) = if keyed {
            let mut guarded = protected.clone();
            guarded.extend(sequence.origins.iter().cloned());
            let (code, ty) = self.order_callback(
                scope,
                &args[2],
                std::slice::from_ref(&element),
                &guarded,
                false,
                Diagnostic::new(format!("{name} のキーには1引数の関数を指定してください")),
            )?;
            if !key_supported(&ty, true) {
                return Err(Diagnostic::new(format!(
                    "{name} のキーには比較できるスカラー・組・列・optional を使ってください"
                )));
            }
            (code, ty)
        } else {
            ("std::identity{}".to_string(), element.clone())
        };
        let validation = if key_supported(&ty, false) {
            String::new()
        } else {
            let check = nested_check(scope, &ty, "projected");
            if check.is_empty() {
                ", [](const auto&) {}".to_owned()
            } else {
                format!(", [](const auto& projected) {{ {check}}}")
            }
        };
        let view = matches!(
            sequence.ty.name.as_str(),
            "range" | "zip_view" | "enumerate_view" | "product_view"
        );
        let sorted = sequence.ty.name == "SortedList";
        ordered_with_borrow(scope, &[sequence, rank], element, true, |ns| {
            let (source, k) = (&ns[0], &ns[1]);
            if let Some(order) = order {
                let pos = offset(source, k, (order == "less") == large);
                return format!("{source}[{pos}]");
            }
            if view {
                return format!(
                    "::kuma_rt::kth_view<{large}, {cpp}>({source}, {k}, {key}{validation})"
                );
            }
            let actual = if sorted {
                format!("{source}.values_view()")
            } else {
                source.clone()
            };
            format!(
                "::kuma_rt::kth_by<{large}, {cpp}>({actual}, {source}.size(), {k}, {key}{validation})"
            )
        })
    }

    fn rank_owner<'a>(
        &self,
        scope: &'a Scope,
        source: &Expr<'_>,
        ty: &Type,
    ) -> Option<(&'a str, Option<Fact>)> {
        let name = match &source.kind {
            E::Name(name) => *name,
            E::Call { name: "sorted", .. } | E::KeywordCall { name: "sorted", .. }
                if scope.find("sorted").is_none() && !self.records.contains("sorted") =>
            {
                let plain = matches!(&source.kind,E::Call{types,..} if types.is_empty() && source.args.len()==1);
                if !plain && comparator_order(source).is_none() {
                    return None;
                }
                let E::Name(name) = source.args.first()?.kind else {
                    return None;
                };
                name
            }
            _ => return None,
        };
        let v = scope.independent(name)?;
        (v.ty.name == "vec" && v.ty == *ty && v.iterator_owner.is_none())
            .then(|| (v.code.as_str(), self.facts.known(scope, name)))
    }

    fn rank_integer(
        &mut self,
        source: &str,
        known: Option<Fact>,
        large: bool,
        k: &str,
        first: bool,
    ) -> String {
        if self.facts.refined()
            && let Some(order @ (Fact::Ascending | Fact::Descending)) = known
        {
            self.facts.used_refinements = true;
            let index = offset(source, k, (order == Fact::Descending) != large);
            return format!("return {source}[{index}];");
        }
        let pos = offset(source, k, false);
        if first {
            let op = if large { "max_element" } else { "min_element" };
            format!("(void){pos}; return *std::ranges::{op}({source});")
        } else {
            let order = if large { "greater" } else { "less" };
            format!(
                "const auto offset = {pos}; auto copy = {source}; std::ranges::nth_element(copy, copy.begin() + offset, std::{order}<>{{}}); return copy[offset];"
            )
        }
    }
}
