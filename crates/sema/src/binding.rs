//! Destructuring an existing value in a callback, loop or comprehension.
use crate::{Diagnostic, Location, Type, scope::Scope};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Pattern<'a> {
    Name(&'a str, Location),
    Tuple(Vec<Self>, Location),
    /// A top-level starred element copies a slice of the source into new storage.
    Unpack(Vec<Self>, usize, Location),
    /// The enclosing pattern has a rest index. Top-level rest bindings
    /// require separate lowering and cannot be nested in this projection.
    Rest(Location),
}

impl Scope {
    /// Always materialize each part of a star binding. Writes to a copied
    /// element or the middle vector cannot alias the original collection.
    pub(crate) fn unpack(
        &mut self,
        pattern: &Pattern<'_>,
        ty: &Type,
        owner: &str,
        readonly: bool,
    ) -> Result<String, Diagnostic> {
        let Pattern::Unpack(fields, rest, site) = pattern else {
            return Err(crate::value::unsupported("star binding"));
        };
        let before = *rest;
        let after = fields
            .len()
            .checked_sub(before)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| crate::value::unsupported("star position"))?;
        let needed = before + after;
        let short = || Diagnostic::new("分割代入の前後に必要な要素数が足りません").at(*site);
        let mut out = Vec::new();
        let mut parts = Vec::with_capacity(fields.len());
        let cpp = |t: &Type| t.cpp().ok_or_else(|| crate::value::unsupported(&t.name));
        match ty.name.as_str() {
            "tuple" | "pair" => {
                if ty.args.len() < needed {
                    return Err(short());
                }
                let end = ty.args.len() - after;
                let at = |i: usize| format!("std::get<{i}>({owner})");
                parts.extend((0..before).map(|i| (ty.args[i].clone(), at(i))));
                let middle = Type::new("tuple", ty.args[before..end].to_vec());
                let values = (before..end).map(at).collect::<Vec<_>>().join(", ");
                parts.push((middle.clone(), format!("{}{{{values}}}", cpp(&middle)?)));
                parts.extend((end..ty.args.len()).map(|i| (ty.args[i].clone(), at(i))));
            }
            "vec" | "array" | "deque" | "string" | "Point" | "window_row" => {
                let item = ty.loop_element()?;
                if matches!(ty.name.as_str(), "array" | "Point") {
                    if ty
                        .args
                        .get(1)
                        .and_then(|t| t.name.parse::<usize>().ok())
                        .is_none_or(|size| size < needed)
                    {
                        return Err(short());
                    }
                } else if needed > 0 {
                    out.push(format!("if ({owner}.size() < {needed}) throw std::invalid_argument(\"分割代入の要素数が足りません\");"));
                }
                let mut first = format!("std::begin({owner})");
                let mut last = format!("std::end({owner})");
                if before > 0 {
                    first.push_str(&format!(" + {before}"));
                }
                if after > 0 {
                    last.push_str(&format!(" - {after}"));
                }
                let middle = Type::new("vec", vec![item.clone()]);
                parts.extend((0..before).map(|i| (item.clone(), format!("{owner}[{i}]"))));
                parts.push((
                    middle.clone(),
                    format!("{}({first}, {last})", cpp(&middle)?),
                ));
                parts.extend(
                    (1..=after)
                        .rev()
                        .map(|i| (item.clone(), format!("{owner}[{owner}.size() - {i}]"))),
                );
            }
            _ => {
                return Err(Diagnostic::new(
                    "* を使う分割代入には配列・deque・文字列・Point・組を渡してください",
                )
                .at(*site));
            }
        }
        for (field, (ty, init)) in fields.iter().zip(parts) {
            let Pattern::Name(name, at) = field else {
                return Err(Diagnostic::new("入れ子の * による分割束縛は未対応です").at(*site));
            };
            let storage = cpp(&ty)?;
            let declaration = self.at_site(*at, |scope| {
                let symbol = scope.bind(name, ty).map_err(|e| e.at(*at))?;
                symbol.readonly = readonly;
                Ok::<_, Diagnostic>(format!("{storage} {} = {init};", symbol.code))
            })?;
            out.push(declaration);
        }
        Ok(out.join(" "))
    }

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
            Pattern::Rest(at) | Pattern::Unpack(_, _, at) => {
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
