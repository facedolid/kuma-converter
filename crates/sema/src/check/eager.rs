//! Eager enumeration materializes a vector of tuples. It never keeps an
//! iterator or a reference to the source alive after construction.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn enumerate(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let view = matches!(
            &node.kind,
            E::Call {
                name: "enumerate_view",
                ..
            } | E::KeywordCall {
                name: "enumerate_view",
                ..
            }
        );
        let keywords = match &node.kind {
            E::KeywordCall { keywords, .. } => keywords.as_slice(),
            _ => &[],
        };
        let (sequence, start) = match (node.args.as_slice(), keywords) {
            ([source], []) => (source, None),
            ([source, n], []) | ([source], [("start", n)]) => (source, Some(n)),
            _ => return Err(Diagnostic::new("enumerate(a, start=0) と書いてください")),
        };
        let borrow = self.options.optimize && sequence.pure() && start.is_none_or(Expr::pure);
        let source = self.expr(scope, sequence, None, protected)?;
        let element = match (source.ty.name.as_str(), source.ty.args.as_slice()) {
            ("deque", [t]) if !view => t.clone(),
            _ => source.ty.iter_element()?,
        };
        let i64_ty = Type::named("i64");
        let start = match start {
            None => Value::new("0LL", i64_ty.clone()),
            Some(expr) => {
                let n = self.expr(scope, expr, None, protected)?;
                match n.ty.name.as_str() {
                    "i32" | "i64" => n.convert(&i64_ty, Context::Implicit)?,
                    _ if n.ty.is_integer() => {
                        scope.effects.add("ENUMERATE_START");
                        Value::new(
                            format!("::kuma_rt::checked_enumerate_start({})", n.code),
                            i64_ty.clone(),
                        )
                    }
                    _ => return Err(Diagnostic::new("enumerateの開始番号は整数にしてください")),
                }
            }
        };
        if view {
            scope.effects.add("ENUMERATE_VIEW");
            let result = Type::new("enumerate_view", vec![source.ty.clone(), element]);
            let ty = result
                .cpp()
                .ok_or_else(|| unsupported("enumerate_view element"))?;
            return crate::value::ordered(scope, &[source, start], result, |ns| {
                format!("{ty}{{std::move({}), {}}}", ns[0], ns[1])
            });
        }
        let cpp = element.cpp().ok_or_else(|| unsupported(&element.name))?;
        let result = Type::new("vec", vec![Type::new("tuple", vec![i64_ty, element])]);
        scope.effects.add("EAGER_ENUMERATE");
        ordered_with_borrow(scope, &[source, start], result, borrow, |names| {
            format!("kuma_rt::enumerate<{cpp}>({}, {})", names[0], names[1])
        })
    }
}
