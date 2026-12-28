//! Specialize a comparison against one invariant bound on an ordered vec.
//! Keep the checked predicate for inequalities, including mixed signedness.
use super::{Checker, facts};
use crate::{
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::Value,
};

enum Comparison {
    Threshold { smaller: bool },
    Equality { negate: bool },
}

struct Query<'n, 'a> {
    name: &'a str,
    receiver: &'n Expr<'a>,
    bound: &'n Expr<'a>,
    comparison: Comparison,
}

fn query<'n, 'a>(scope: &Scope, node: &'n Expr<'a>) -> Option<Query<'n, 'a>> {
    let E::Call { name, types, .. } = &node.kind else {
        return None;
    };
    if !matches!(
        *name,
        "all"
            | "any"
            | "some"
            | "every"
            | "count"
            | "filter"
            | "count_if"
            | "all_of"
            | "any_of"
            | "none_of"
    ) || !types.is_empty()
        || scope.find(name).is_some()
    {
        return None;
    }
    let [receiver, arrow] = node.args.as_slice() else {
        return None;
    };
    let (E::Lambda { params }, [body]) = (&arrow.kind, arrow.args.as_slice()) else {
        return None;
    };
    let ([param], E::Binary(op), [left, right]) =
        (params.as_slice(), &body.kind, body.args.as_slice())
    else {
        return None;
    };
    let is_param = |expr: &Expr<'_>| matches!(expr.kind, E::Name(n) if n == *param);
    let (bound, flipped) = match (is_param(left), is_param(right)) {
        (true, false) => (right, false),
        (false, true) => (left, true),
        _ => return None,
    };
    if !matches!(bound.kind, E::Name(_) | E::Literal { ty: "i64", .. }) {
        return None;
    }
    let comparison = match *op {
        "<" | "<=" | ">" | ">=" => Comparison::Threshold {
            smaller: matches!(*op, "<" | "<=") != flipped,
        },
        "==" | "!=" if matches!(*name, "count" | "filter" | "count_if") => Comparison::Equality {
            negate: *op == "!=",
        },
        _ => return None,
    };
    Some(Query {
        name: match *name {
            "filter" | "count_if" => "count",
            "some" => "any",
            "every" => "all",
            _ => name,
        },
        receiver,
        bound,
        comparison,
    })
}

/// A matched arrow only reads its parameter and the bound. Check these
/// outside the usual expression recursion, where a lambda is a barrier.
pub(super) fn observes(proofs: &mut facts::Facts, scope: &Scope, node: &Expr<'_>) -> bool {
    let mode = proofs.mode;
    query(scope, node).is_some_and(|q| {
        if proofs.refined() && matches!(q.comparison, Comparison::Equality { .. }) {
            proofs.used_refinements = true;
        }
        (!matches!(q.comparison, Comparison::Equality { .. })
            || mode == facts::SequenceMode::Refined)
            && matches!(
                mode,
                facts::SequenceMode::Previous | facts::SequenceMode::Refined
            )
            && facts::observes(proofs, scope, q.receiver, "")
            && facts::observes(proofs, scope, q.bound, "")
    })
}

impl Checker<'_> {
    pub(super) fn threshold_reduce(
        &mut self,
        scope: &Scope,
        node: &Expr<'_>,
        sequence: &Value,
        source: &str,
        predicate: &str,
    ) -> Option<String> {
        if !self.facts.extended() {
            return None;
        }
        let q = query(scope, node)?;
        let order = self.facts.order(scope, q.receiver, sequence)?;
        let item = sequence.ty.args.first()?;
        if !item.is_integer() {
            return None;
        }
        let bound = match q.bound.kind {
            E::Name(name) => {
                let symbol = self.facts.invariant(scope, name)?;
                if !symbol.ty.is_integer() {
                    return None;
                }
                Value::new(&symbol.code, symbol.ty.clone())
            }
            E::Literal { raw, .. } => Value::integer_literal(raw, false).ok()?,
            _ => return None,
        };
        match q.comparison {
            Comparison::Threshold { smaller } => {
                // Before sequence refinements only signed i32/i64 operands
                // qualified, including the bound when it is a named value.
                if [item, &bound.ty]
                    .iter()
                    .any(|t| !matches!(t.name.as_str(), "i32" | "i64"))
                {
                    if !self.facts.refined() {
                        return None;
                    }
                    self.facts.used_refinements = true;
                }
                let prefix = smaller == (order == "less");
                Some(reduce(q.name, source, predicate, prefix))
            }
            // Equality may hold in the middle. Only use equal_range when the
            // C++ bounds comparison has the same type as the sequence items.
            Comparison::Equality { negate } if self.facts.refined() && item == &bound.ty => {
                self.facts.used_refinements = true;
                let length = format!(
                    "std::ranges::equal_range({source}, {}, std::{order}<>{{}}).size()",
                    bound.code
                );
                let count = if negate {
                    format!("{source}.size() - {length}")
                } else {
                    length
                };
                Some(format!("static_cast<long long>({count})"))
            }
            _ => None,
        }
    }
}

fn reduce(name: &str, source: &str, predicate: &str, prefix: bool) -> String {
    if name == "count" {
        let length = if prefix {
            format!("std::ranges::partition_point({source}, {predicate}) - {source}.begin()")
        } else {
            format!(
                "{source}.end() - std::ranges::partition_point({source}, std::not_fn({predicate}))"
            )
        };
        return format!("static_cast<long long>({length})");
    }
    let every = matches!(name, "all" | "all_of");
    let edge = if prefix != every { "front" } else { "back" };
    let test = format!("({predicate})({source}.{edge}())");
    if every {
        format!("({source}.empty() || {test})")
    } else if name == "none_of" {
        format!("!(!{source}.empty() && {test})")
    } else {
        format!("(!{source}.empty() && {test})")
    }
}
