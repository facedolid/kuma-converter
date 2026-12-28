//! Sliding-window aggregation with a stored binary operation.
use super::{
    Checker, Result,
    segment::{self, Operator},
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    functions::{Mode, Parameter},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const FAMILY: &str = "sliding_window_aggregation";

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. } | E::KeywordCall { name, method, .. } => (name, method),
        _ => return false,
    };
    if !method {
        return name == FAMILY && scope.find(name).is_none();
    }
    if !matches!(
        name,
        "size"
            | "empty"
            | "front"
            | "back"
            | "prod"
            | "clear"
            | "reserve"
            | "push_back"
            | "pop_front"
    ) {
        return false;
    }
    let Some(receiver) = node.args.first() else {
        return false;
    };
    match receiver.kind {
        E::Name(name) => scope.find(name).is_some_and(|s| s.ty.name == FAMILY),
        E::Call {
            name: FAMILY,
            method: false,
            ..
        } => scope.find(FAMILY).is_none(),
        _ => false,
    }
}

// The two checked range structures share the operator whitelist. Keep
// diagnostics at the supplied operator while naming the requested structure.
fn operator_error(mut error: Diagnostic) -> Diagnostic {
    if let Some(message) = error.message.strip_prefix("segment_tree ") {
        error.message = format!("{FAMILY} {message}");
    }
    error
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    pub(super) fn swag(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types, keywords) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } => (*name, *method, &[][..], true),
            _ => return Err(unsupported(FAMILY)),
        };
        if method && super::range_tables::handles(scope, node) {
            // Preserve current-modulus validation and checked wide capacity.
            return self.range_tables(scope, node, hint, protected);
        }
        if method {
            return self.swag_access(scope, node, name, keywords || !types.is_empty(), protected);
        }
        let args = node.args.as_slice();
        // A two-argument form can also be an additive source and identity.
        // Only a known callable selects the empty custom queue overload.
        let empty = match args {
            [op, _] if op.is_arrow() => true,
            [
                Expr {
                    kind: E::Name(n), ..
                },
                _,
            ] => scope.find(n).is_some_and(|s| s.ty.name == "function"),
            _ => false,
        };
        if args.len() < 3 && !empty {
            if keywords || types.len() > 1 {
                return Err(Diagnostic::new(format!(
                    "{FAMILY} の型指定と引数を確認してください"
                )));
            }
            return self.range_tables(scope, node, hint, protected);
        }
        if keywords || types.len() > 1 || args.len() > 3 {
            return Err(Diagnostic::new(format!(
                "{FAMILY}(列, 演算関数, 単位元) と書いてください"
            )));
        }
        let op = &args[args.len() - 2];
        let unit = &args[args.len() - 1];
        let invalid = || {
            Diagnostic::new(format!(
                "{FAMILY} の演算には通常関数かアロー関数を指定してください"
            ))
            .at(op.site)
        };
        let arity =
            || Diagnostic::new(format!("{FAMILY} の演算関数は同型の引数2個が必要です")).at(op.site);
        let mut named = None;
        let closure = if op.is_arrow() {
            let closure = self.validate_arrow(scope, op)?;
            self.record(op, &Value::new("", Type::named("function")));
            Some(closure)
        } else {
            let E::Name(name) = op.kind else {
                return Err(invalid());
            };
            let binding = scope.lookup(name).map_err(|e| e.at(op.site))?.code.clone();
            scope.record_use(name, op.site);
            if let Some(c) = self.closures.get(&binding) {
                Some(c)
            } else {
                if !scope.with_globals(|s| s.find(name).is_some_and(|sym| sym.code == binding))
                    || !self.functions.contains_key(name)
                {
                    return Err(invalid());
                }
                named = Some(name);
                None
            }
        };
        let annotations = if let Some(c) = &closure {
            for s in c.captures.values() {
                if super::projections::has_dynamic(&s.ty) {
                    return Err(unsupported("dynamic aggregation capture"));
                }
                if !segment::supported(&self.records, &s.ty)? {
                    return Err(Diagnostic::new(format!(
                        "{FAMILY} のアロー演算で捕捉できない型です: {}",
                        s.ty
                    ))
                    .at(op.site));
                }
            }
            if matches!(c.node.kind, E::PatternLambda { .. }) {
                return Err(arity());
            }
            c.node
                .arrow()
                .ok_or_else(arity)?
                .into_iter()
                .map(|(name, _)| name.to_owned())
                .zip(c.annotations.iter().cloned())
                .collect::<Vec<_>>()
        } else {
            self.functions[named.ok_or_else(invalid)?]
                .signature
                .params
                .iter()
                .map(|p| (p.name.clone(), Some(p.clone())))
                .collect()
        };
        if annotations.len() != 2 {
            return Err(arity());
        }
        let declared = types
            .first()
            .map(|text| parse_type_with_records(text, self.records.names()))
            .transpose()?;
        let target = hint
            .filter(|t| t.name == FAMILY && closure.is_some())
            .and_then(|t| t.args.first());
        let requested = declared.as_ref().or(target);
        let parameter = annotations
            .iter()
            .find_map(|(_, p)| p.as_ref().map(|p| p.ty.clone()));
        let mut inferred = if closure.is_some() {
            requested.cloned().or(parameter)
        } else {
            parameter
        };
        let mut identity = None;
        if inferred.is_none() && (empty || super::utility::empty_array(&args[0])) {
            let value = self.expr(scope, unit, None, protected)?;
            inferred = Some(value.ty.clone());
            identity = Some(value);
        }
        let element_hint = inferred.clone().unwrap_or_else(|| Type::named("i64"));
        let source = if empty {
            let ty = Type::new("vec", vec![element_hint]);
            Value::new(format!("{}{{}}", cpp(&ty)?), ty)
        } else {
            let force = closure.is_some() && inferred.is_some() && matches!(args[0].kind, E::Array);
            self.tree_source(scope, &args[0], requested, &element_hint, force, protected)?
        };
        let incoming = source.ty.loop_element().map_err(|_| {
            Diagnostic::new(format!("{FAMILY} には走査できる列を渡してください")).at(args[0].site)
        })?;
        let element = requested.cloned().unwrap_or_else(|| incoming.clone());
        if element != incoming && !(element.is_integer() && incoming.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{FAMILY} の列の要素型は {element} に揃えてください"
            ))
            .at(args[0].site));
        }
        if super::projections::has_dynamic(&element) {
            return Err(unsupported("dynamic aggregation source"));
        }
        if !segment::supported(&self.records, &element)? {
            return Err(Diagnostic::new(format!(
                "{FAMILY} の要素型は対応する所有値または固定法modintにしてください"
            )));
        }
        let params = annotations
            .into_iter()
            .map(|(name, p)| {
                p.unwrap_or_else(|| Parameter {
                    name,
                    ty: element.clone(),
                    mode: Mode::Value,
                })
            })
            .collect::<Vec<_>>();
        let incompatible = || {
            Diagnostic::new(format!(
                "{FAMILY} の関数は要素型を2つ受け取り、{element} を返してください"
            ))
            .at(op.site)
        };
        if params
            .iter()
            .any(|p| p.ty != element || p.mode == Mode::Ref)
        {
            return Err(incompatible());
        }
        let source =
            super::range_tables::check_source(scope, &args[0], source, FAMILY, Some(&element))?;
        let (callback, materialize) = if let Some(c) = &closure {
            let code = self
                .segment_arrow(scope, c, params, &element, protected)
                .map_err(|e| operator_error(e).at(op.site))?;
            (code, !c.captures.is_empty())
        } else {
            let name = named.ok_or_else(invalid)?;
            self.resolve(scope, name)?;
            let f = &self.functions[name];
            if f.signature.result.as_ref() != Some(&element) {
                return Err(incompatible());
            }
            Operator {
                records: &self.records,
                locals: params.into_iter().map(|p| (p.name, p.ty)).collect(),
            }
            .validate(self, f.body, None)
            .map_err(|e| operator_error(e).at(op.site))?;
            (format!("&{}", f.signature.code), true)
        };
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let unit = match identity {
            Some(value) => value,
            None => self.expr(scope, unit, closure.is_some().then_some(&element), &guarded)?,
        };
        let unit = element_cast(scope, unit, &element)?;
        let result = Type::new(FAMILY, vec![element]);
        scope.effects.annotation(&result);
        let out = cpp(&result)?;
        if !materialize {
            return ordered_with_borrow(scope, &[source, unit], result, true, |ns| {
                format!("{out}({}, {}, {callback})", ns[0], ns[1])
            });
        }
        let op = Value::new(callback, Type::named("function"));
        ordered_with_borrow(scope, &[source, op, unit], result, true, |ns| {
            format!("{out}({}, {}, {})", ns[0], ns[2], ns[1])
        })
    }

    fn swag_access(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        invalid: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [receiver, args @ ..] = node.args.as_slice() else {
            return Err(unsupported(FAMILY));
        };
        // Earlier overload candidates inspect this receiver before SWAG.
        // The visits affect both generated temporary names and navigation.
        let probes = match name {
            "front" | "back" => 2,
            "size" => 21,
            "empty" => 8,
            "clear" => 4,
            _ => 1,
        };
        let owner = self.receiver_with_probes(scope, node, receiver, protected, probes)?;
        let (FAMILY, [element]) = (owner.ty.name.as_str(), owner.ty.args.as_slice()) else {
            return Err(unsupported(FAMILY));
        };
        if super::projections::has_dynamic(element) {
            return Err(unsupported("dynamic aggregation method"));
        }
        let output = match name {
            "front" | "back" | "prod" => element.clone(),
            "size" => Type::named("i64"),
            "empty" => Type::named("bool"),
            "clear" | "reserve" | "push_back" | "pop_front" => Type::named("void"),
            _ => return Err(unsupported(&format!("{FAMILY}.{name}"))),
        };
        let arity = usize::from(matches!(name, "push_back" | "reserve"));
        if invalid || args.len() != arity {
            return Err(Diagnostic::new(format!(
                "{FAMILY} の {name} の引数を確認してください"
            )));
        }
        if output.name == "void" {
            owner.writable_in(scope, protected)?;
        }
        let mut method = name;
        let mut values = vec![];
        if let Some(arg) = args.first() {
            let mut guarded = protected.clone();
            guarded.extend(owner.origins.iter().cloned());
            let mut value = self.expr(scope, arg, None, &guarded)?;
            if name == "push_back" {
                value = element_cast(scope, value, element).map_err(|e| e.at(arg.site))?;
            } else if !value.ty.is_integer() {
                return Err(Diagnostic::new(
                    "reserve の容量には非負整数を指定してください",
                ));
            } else if !matches!(value.ty.name.as_str(), "i32" | "i64") {
                method = "reserve_wide";
            }
            values.push(value);
        }
        values.insert(0, owner);
        ordered_with_borrow(scope, &values, output, true, |ns| {
            format!("{}.checked_range().{method}({})", ns[0], ns[1..].join(", "))
        })
    }
}
