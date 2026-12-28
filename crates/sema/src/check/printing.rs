//! Keyword arguments are evaluated after all printed operands. Retain
//! source order for option assignments and for diagnostics on bad options.
use super::{Checker, Result, dictionary::ordered_keys};
use crate::{
    Diagnostic, Type,
    infer::Context,
    output,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::Value,
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn print_options(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        debug: bool,
        keywords: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut values = node
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .zip(&node.args)
            .map(|(v, arg)| output::summary(scope, v, debug).map_err(|e| e.at(arg.site)))
            .collect::<Result<Vec<_>>>()?;
        let row = match values.as_slice() {
            [v] if !debug
                && v.ty.name == "windows_view"
                && keywords
                    .iter()
                    .all(|(_, e)| matches!(e.kind, E::Literal { .. })) =>
            {
                Some(Type::new("window_row", v.ty.args.clone()))
            }
            _ => None,
        };
        let window = row.as_ref().and_then(output::numeric_window);
        if window.is_none() {
            for value in &values {
                output::check(&value.ty, debug)?;
            }
        }
        let opts = self.output_options(scope, keywords, protected)?;
        if let (Some(row), Some(element)) = (&row, window) {
            let result = output::print_windows(scope, &values[0], element, &opts)?;
            scope.effects.print(&[Value::new("", row.clone())]);
            return Ok(result);
        }
        scope.effects.uses_struct_format |=
            values.iter().any(|v| self.records.describes(&v.ty, debug));
        scope.effects.print(&values);
        let count = values.len();
        let borrow = scope.observing
            || self.options.optimize
                && node.args.iter().all(Expr::pure)
                && keywords.iter().all(|(_, expr)| expr.pure());
        let (keys, args): (Vec<_>, Vec<_>) = opts.into_iter().unzip();
        values.extend(args);
        ordered_keys(
            scope,
            &values,
            Type::named("void"),
            borrow,
            |scope, names| {
                let options = scope.fresh("options");
                let assignments =
                    output::option_assignments(&options, keys.into_iter(), &names[count..]);
                let call = output::render(&names[..count], &values[..count], debug, &options);
                format!("[&]() {{ kuma_rt::PrintOptions {options}; {assignments} {call}; }}()")
            },
        )
    }

    // The syntax map is keyed by spelling. Both ordinary and expanded calls
    // must type-check and evaluate the option expressions in source order.
    pub(super) fn output_options<'k>(
        &mut self,
        scope: &mut Scope,
        keywords: &[(&'k str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Vec<(&'k str, Value)>> {
        if keywords
            .iter()
            .any(|(key, _)| !matches!(*key, "sep" | "row_sep" | "end" | "flush"))
        {
            return Err(Diagnostic::new("未知の print オプションです"));
        }
        let mut keywords: Vec<_> = keywords.iter().collect();
        keywords.sort_by_key(|(_, expr)| (expr.site.line, expr.site.column));
        let mut opts = Vec::with_capacity(keywords.len());
        for &(key, expr) in &keywords {
            let ty = Type::named(if *key == "flush" { "bool" } else { "string" });
            let value = self
                .expr(scope, expr, Some(&ty), protected)?
                .convert(&ty, Context::Implicit)?;
            opts.push((*key, value));
        }
        Ok(opts)
    }
}
