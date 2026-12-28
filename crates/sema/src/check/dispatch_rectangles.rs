//! Rectangles own a snapshot of the board. The runtime checks row widths
//! when constructing the view, even if no rectangle is subsequently visited.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

// Avoid probing the receiver here. Ordinary aggregate all/count_if calls
// keep their own overload resolution and temporary numbering.
fn receiver_is(scope: &Scope, receiver: &Expr<'_>, kind: &str) -> bool {
    match &receiver.kind {
        E::Name(name) => scope.find(name).is_some_and(|s| s.ty.name == kind),
        E::Resolved(value) => value.0.ty.name == kind,
        E::Call {
            name: "rectangles",
            method: true,
            ..
        }
        | E::KeywordCall {
            name: "rectangles",
            method: true,
            ..
        } => kind == "rectangles_view",
        _ => false,
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call {
        name, method: true, ..
    }
    | E::KeywordCall {
        name, method: true, ..
    }) = node.kind
    else {
        return false;
    };
    let Some(receiver) = node.args.first() else {
        return false;
    };
    match name {
        "rectangles" | "is_point_symmetric" => true,
        "count_if" => receiver_is(scope, receiver, "rectangles_view"),
        "all" => receiver_is(scope, receiver, "rectangle"),
        _ => false,
    }
}

impl Checker<'_> {
    pub(super) fn dispatch_rectangles(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, extra) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, keywords, .. } => (*name, !keywords.is_empty()),
            _ => return Err(unsupported("rectangle method")),
        };
        let Some((source, args)) = node.args.split_first() else {
            return Err(unsupported("rectangle receiver"));
        };
        let receiver = self.expr(scope, source, None, protected)?;
        scope.effects.add("RECTANGLES");
        if extra || args.len() != usize::from(matches!(name, "count_if" | "all")) {
            return Err(Diagnostic::new(format!(
                "{name} の引数の個数を確認してください"
            )));
        }
        let kind = receiver.ty.name.as_str();
        let element = match name {
            "rectangles" => {
                if kind != "vec"
                    || !receiver
                        .ty
                        .args
                        .first()
                        .is_some_and(|row| matches!(row.name.as_str(), "string" | "vec"))
                {
                    return Err(Diagnostic::new(
                        "rectangles() は文字列の配列か二次元配列に使ってください",
                    ));
                }
                return Ok(Value::new(
                    format!("::kuma_rt::kuma_gen_make_rectangles({})", receiver.code),
                    Type::new("rectangles_view", vec![receiver.ty]),
                ));
            }
            "is_point_symmetric" => {
                if kind != "rectangle" {
                    return Err(Diagnostic::new(
                        "is_point_symmetric() は rectangles() の要素に使ってください",
                    ));
                }
                return Ok(Value::new(
                    format!("({}).is_point_symmetric()", receiver.code),
                    Type::named("bool"),
                ));
            }
            "count_if" if kind == "rectangles_view" => receiver.ty.iter_element()?,
            "all" if kind == "rectangle" => {
                let row = receiver
                    .ty
                    .args
                    .first()
                    .and_then(|grid| grid.args.first())
                    .ok_or_else(|| unsupported("rectangle row"))?;
                row.iter_element()?
            }
            _ => return Err(unsupported(name)),
        };
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let predicate = &args[0];
        let (callback, result) = if predicate.is_arrow() {
            self.expression_callback(scope, predicate, &element, &guarded, true)?
        } else {
            let value = self.expr(scope, predicate, None, &guarded)?;
            if value.ty.name != "function" {
                return Err(
                    Diagnostic::new("述語には1引数の関数を指定してください").at(predicate.site)
                );
            }
            self.search_callback(scope, predicate, &element)?
        };
        if result.name != "bool" {
            return Err(Diagnostic::new("述語は bool を返してください").at(predicate.site));
        }
        let output = Type::named(if name == "count_if" { "i64" } else { "bool" });
        ordered_with_borrow(scope, &[receiver], output, true, |ns| {
            format!("{}.{name}({callback})", ns[0])
        })
    }
}
