//! Fixed-size arrays carry their element type and extent into the initializer.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    input,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn array_constructor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        _hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice()),
            E::KeywordCall { name, .. } => (*name, &[][..]),
            _ => return Err(unsupported("fixed array constructor")),
        };
        let read = name == "in_array";
        let max_args = if read { 0 } else { 1 };
        if types.len() != 2 || node.args.len() > max_args {
            return Err(Diagnostic::new(if read {
                "in_array<T,N>() と書いてください"
            } else {
                "array<T,N>([配列]) と書いてください"
            }));
        }
        let result = parse_type_with_records(
            &format!("array<{},{}>", types[0], types[1]),
            self.records.names(),
        )?;
        scope.effects.annotation(&result);
        result.owned(false)?;
        if let Some(arg) = node.args.first() {
            let value = self.expr(scope, arg, Some(&result), protected)?;
            if value.ty.name == "Point" {
                return self.copy_coordinates(scope, value, result, arg.site);
            }
            value.ty.owned(false).map_err(|e| e.at(arg.site))?;
            return value
                .convert(&result, Context::Implicit)
                .map_err(|e| e.at(arg.site));
        }
        let cpp = result
            .cpp()
            .ok_or_else(|| unsupported(&result.to_string()))?;
        let code = if read {
            if !self.array_readable(scope, &result)? {
                return Err(Diagnostic::new(
                    "in_array の要素型には入力できる固定形状の型を使ってください",
                ));
            }
            scope.effects.input(&[], &[], &result);
            input::guard(
                self.options.filename,
                node.site,
                &format!("::kuma_rt::read<{cpp}>()"),
            )
        } else {
            format!("{cpp}{{}}")
        };
        Ok(Value::new(code, result))
    }

    // Record names are leaves in Type. Follow their declared fields once each
    // and collect field reader features without enabling stock record input.
    fn array_readable(&self, scope: &mut Scope, result: &Type) -> Result<bool> {
        let mut pending = vec![result];
        let mut visited = BTreeSet::new();
        while let Some(ty) = pending.pop() {
            if let Some(name) = ty.name.strip_prefix("record:") {
                if visited.insert(name) {
                    for field in self.records.get(name)?.fields.iter().rev() {
                        scope.effects.input_type(&field.ty);
                        pending.push(&field.ty);
                    }
                }
                continue;
            }
            match ty.name.as_str() {
                "array" | "optional" | "Point" => pending.push(&ty.args[0]),
                "tuple" | "pair" => pending.extend(ty.args.iter().rev()),
                _ if !input::readable(ty)? => return Ok(false),
                _ => {}
            }
        }
        Ok(true)
    }
}
