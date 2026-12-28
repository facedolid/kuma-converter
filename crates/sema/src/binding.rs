//! Destructuring an existing value in a callback, loop or comprehension.
use crate::{Diagnostic, Location, Type, scope::Scope};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Pattern<'a> {
    Name(&'a str, Location),
    Tuple(Vec<Self>, Location),
    /// The enclosing pattern has a rest index. Top-level rest bindings
    /// require separate lowering and cannot be nested in this projection.
    Rest(Location),
}

impl Scope {
    /// `code` must name a materialized value. Each leaf refers directly to
    /// a projection of that value, preserving its own fresh origin as well.
    ///
    /// Like Compiler.bind_pattern, this binds left to right. If a later
    /// child fails, earlier bindings remain until the enclosing block exits.
    pub fn bind_pattern(
        &mut self,
        pattern: &Pattern<'_>,
        ty: &Type,
        code: &str,
        readonly: bool,
        origins: &BTreeSet<String>,
    ) -> Result<(), Diagnostic> {
        match pattern {
            Pattern::Rest(at) => {
                return Err(Diagnostic::new("入れ子の * による分割束縛は未対応です").at(*at));
            }
            Pattern::Name(name, at) => self.at_site(*at, |scope| {
                let symbol = scope
                    .bind(name, ty.clone())
                    .map_err(|error| error.at(*at))?;
                symbol.code = code.to_owned();
                symbol.readonly = readonly;
                symbol.origins.extend(origins.iter().cloned());
                Ok::<_, Diagnostic>(())
            })?,
            Pattern::Tuple(children, at) => {
                let fields = ty.binding_fields();
                if fields.len() != children.len() {
                    return Err(Diagnostic::new(
                        "分割束縛の形をタプル・pair・Pointの形と一致させてください",
                    )
                    .at(*at));
                }
                for (i, (child, field)) in children.iter().zip(fields).enumerate() {
                    let access = if ty.name == "Point" {
                        format!("({code})[{i}]")
                    } else {
                        format!("std::get<{i}>({code})")
                    };
                    self.bind_pattern(child, &field, &access, readonly, origins)?;
                }
            }
        }
        Ok(())
    }
}
