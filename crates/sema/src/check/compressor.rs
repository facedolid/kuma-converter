//! Coordinate compression owns a sorted copy. Lookup operations never
//! expose a reference to that storage, including the bool specialization.
use super::{
    Checker, Result,
    dictionary::{source_type, try_ordered_keys},
    projections::{check_key_work, projection_guard},
    utility::empty_array,
    vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

const COMPRESSOR: &str = "coordinate_compressor";

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if !method {
        return name == COMPRESSOR && scope.find(name).is_none();
    }
    let Some(base) = node.args.first() else {
        return false;
    };
    if !matches!(
        name,
        "index" | "lower_bound" | "upper_bound" | "size" | "value" | "values" | "indices"
    ) {
        return false;
    }
    match &base.kind {
        E::Name(label) => scope.find(label).is_some_and(|v| v.ty.name == COMPRESSOR),
        E::Resolved(value) => value.0.ty.name == COMPRESSOR,
        E::Call {
            name: COMPRESSOR,
            method: false,
            ..
        } => scope.find(COMPRESSOR).is_none(),
        E::Index
            if super::utility::declared_type(scope, base)
                .is_some_and(|ty| ty.name == COMPRESSOR) =>
        {
            true
        }
        _ => matches!(name, "index" | "indices" | "lower_bound" | "upper_bound"),
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn vec_of(element: &Type) -> Type {
    Type::new("vec", vec![element.clone()])
}

fn validate_each(values: &str, guard: &str) -> String {
    if guard.is_empty() {
        String::new()
    } else {
        format!("for (const auto& x : {values}) {{ {guard} }} ")
    }
}

fn rows(ty: &Type, owner: &str) -> String {
    if ty.name == "SortedList" {
        format!("{owner}.values_view()")
    } else {
        owner.to_owned()
    }
}

impl Checker<'_> {
    pub(super) fn compressor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types, named) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } => (*name, *method, &[][..], true),
            _ => return Err(unsupported(COMPRESSOR)),
        };
        if method {
            let owner = node.args.first().ok_or_else(|| unsupported(COMPRESSOR))?;
            // size is probed by other containers, values by dictionaries.
            let extra = match name {
                "size" => 18,
                "values" => 1,
                _ => 0,
            };
            let receiver = self.receiver_with_probes(scope, node, owner, protected, extra)?;
            if matches!(name, "lower_bound" | "upper_bound")
                && super::map_entries::associative(&receiver.ty.name)
            {
                return self.entry_lookup(scope, node, name, receiver, protected);
            }
            return self.compressor_query(scope, node, receiver, protected);
        }
        if named || types.len() > 1 || node.args.len() > 1 {
            return Err(Diagnostic::new(
                "coordinate_compressor<T>([列]) と書いてください",
            ));
        }
        let explicit = types
            .first()
            .map(|s| parse_type_with_records(s, self.records.names()))
            .transpose()?
            .or_else(|| {
                hint.filter(|t| t.name == COMPRESSOR)
                    .and_then(|t| t.args.first().cloned())
            });
        let mut input = None;
        let mut incoming = Type::named("i64");
        if let Some(arg) = node.args.first() {
            let value = if let Some(t) = explicit
                .as_ref()
                .filter(|t| t.is_integer() && matches!(arg.kind, E::Array))
            {
                self.checked_integer_literal(scope, arg, t, protected)?
            } else {
                let hint = explicit
                    .as_ref()
                    .map(vec_of)
                    .or_else(|| empty_array(arg).then(|| vec_of(&incoming)));
                self.expr(scope, arg, hint.as_ref(), protected)?
            };
            if !source_type(&value.ty) {
                return Err(Diagnostic::new(
                    "coordinate_compressor には走査できる列を渡してください",
                )
                .at(arg.site));
            }
            incoming = value.ty.loop_element().map_err(|e| e.at(arg.site))?;
            input = Some(value);
        }
        // The historical untyped compressor promotes i32 rows to i64.
        let element = explicit.unwrap_or_else(|| {
            if incoming.name == "i32" {
                Type::named("i64")
            } else {
                incoming.clone()
            }
        });
        check_key_work(&self.records, &element)?;
        let key = match (element.name.as_str(), element.args.as_slice()) {
            ("queue" | "stack", [key]) => key,
            _ => &element,
        };
        if !self.can_order(key) {
            return Err(Diagnostic::new(
                "coordinate_compressor の要素型には比較可能な所有値を使ってください",
            ));
        }
        if input.is_some()
            && incoming != element
            && !(incoming.is_integer() && element.is_integer())
        {
            return Err(Diagnostic::new(
                "coordinate_compressor の要素型と列の要素型を揃えてください",
            ));
        }
        let result = Type::new(COMPRESSOR, vec![element.clone()]);
        scope.effects.annotation(&result);
        let ctor = cpp(&result)?;
        let Some(source) = input else {
            return Ok(Value::new(format!("{ctor}{{}}"), result));
        };
        try_ordered_keys(
            scope,
            std::slice::from_ref(&source),
            result,
            true,
            |scope, ns| {
                let owner = &ns[0];
                let guard = projection_guard(&self.records, scope, &element, "x")?;
                if source.ty.name == "vec" && incoming == element {
                    let finite = validate_each(owner, &guard);
                    return Ok(format!(
                        r#"([&]() {{ if ({owner}.size() > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::length_error("coordinate_compressor: size too large"); {finite}return {ctor}({owner}); }}())"#
                    ));
                }
                let rows = rows(&source.ty, owner);
                let count = scope.fresh("count");
                let data = scope.fresh("values");
                let ty = cpp(&element)?;
                let converted = if incoming == element {
                    format!("::kuma_rt::sequence_as_vector<{ty}>({rows}, {count})")
                } else {
                    let out = scope.fresh("converted_values");
                    let row = scope.fresh("element");
                    let cast = element_cast(scope, Value::new(&row, incoming), &element)?;
                    format!(
                        "([&]() {{ std::vector<{ty}> {out}; {out}.reserve(static_cast<std::size_t>({count})); for (const auto& {row} : {rows}) {out}.emplace_back({}); return {out}; }}())",
                        cast.code
                    )
                };
                let finite = validate_each(&data, &guard);
                Ok(format!(
                    r#"([&]() {{ const auto {count} = ::kuma_rt::acl_sequence_length({owner}); if ({count} > std::numeric_limits<int>::max()) throw std::length_error("coordinate_compressor: size too large"); auto {data} = {converted}; {finite}return {ctor}(std::move({data})); }}())"#
                ))
            },
        )
    }

    /// A call returning a compressor may only be identified after a different
    /// candidate has visited the source. Only values() probes the dictionary
    /// first and therefore needs another editor occurrence.
    pub(super) fn compressor_member(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(
            node.kind,
            E::Call { name: "values", .. } | E::KeywordCall { name: "values", .. }
        ) {
            return self.compressor_query(scope, node, receiver, protected);
        }
        let source = node.args.first().ok_or_else(|| unsupported(COMPRESSOR))?;
        let actual = self.expr(scope, source, None, protected)?;
        if actual.ty != receiver.ty {
            return Err(unsupported(COMPRESSOR));
        }
        self.compressor_query(scope, node, actual, protected)
    }

    fn compressor_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, invalid) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, .. } => (*name, true),
            _ => return Err(unsupported(COMPRESSOR)),
        };
        let arity = if matches!(name, "size" | "values") {
            1
        } else {
            2
        };
        if invalid || node.args.len() != arity {
            return Err(Diagnostic::new(format!(
                "coordinate_compressor の {name} の引数を確認してください"
            )));
        }
        self.compressor_access(scope, receiver, name, node.args.get(1), protected)
    }

    pub(super) fn compressor_access(
        &mut self,
        scope: &mut Scope,
        receiver: Value,
        name: &str,
        argument: Option<&Expr<'_>>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (COMPRESSOR, [element]) = (receiver.ty.name.as_str(), receiver.ty.args.as_slice())
        else {
            return Err(unsupported(name));
        };
        check_key_work(&self.records, element)?;
        let owner = scope.fresh(COMPRESSOR);
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let tail = if name == "indices" {
            self.compressor_indices(
                scope,
                &owner,
                element,
                argument.ok_or_else(|| unsupported(name))?,
                &guarded,
            )?
        } else {
            let mut inputs = Vec::new();
            if let Some(arg) = argument {
                let index_ty = Type::named("i64");
                let expected = if name == "value" { &index_ty } else { element };
                let mut query = self.expr(scope, arg, Some(expected), &guarded)?;
                if name == "value" {
                    if !query.ty.is_integer() {
                        return Err(Diagnostic::new(
                            "coordinate_compressor の添字には整数を使ってください",
                        )
                        .at(arg.site));
                    }
                } else {
                    query = element_cast(scope, query, element).map_err(|e| e.at(arg.site))?;
                }
                inputs.push(query);
            }
            let output = match name {
                "values" => vec_of(element),
                "value" => element.clone(),
                _ => Type::named("i32"),
            };
            try_ordered_keys(scope, &inputs, output, true, |scope, ns| {
                if name == "size" {
                    return Ok(format!("{owner}.size()"));
                }
                if name == "values" {
                    return Ok(format!("{}({owner}.values())", cpp(&vec_of(element))?));
                }
                let key = &ns[0];
                if name == "value" {
                    return Ok(format!(
                        r#"{owner}.values()[::kuma_rt::checked_vector_index({key}, {owner}.values().size(), false, "coordinate_compressor: invalid index")]"#
                    ));
                }
                let check = projection_guard(&self.records, scope, element, key)?;
                Ok(match name {
                    "lower_bound" => {
                        format!("([&]() {{ {check}return {owner}.lower_bound({key}); }}())")
                    }
                    "upper_bound" => format!(
                        "([&]() {{ {check}const auto& v = {owner}.values(); return static_cast<int>(std::upper_bound(v.begin(), v.end(), {key}) - v.begin()); }}())"
                    ),
                    "index" => format!(
                        r#"([&]() {{ {check}int i = {owner}.lower_bound({key}); if (i == {owner}.size() || {owner}.values()[i] != {key}) throw std::out_of_range("coordinate_compressor: value not found"); return i; }}())"#
                    ),
                    _ => return Err(unsupported(name)),
                })
            })?
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; return {}; }}())",
                receiver.code, tail.code
            ),
            tail.ty,
        ))
    }

    fn compressor_indices(
        &mut self,
        scope: &mut Scope,
        owner: &str,
        element: &Type,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let plain = element.is_integer() && matches!(arg.kind, E::Array) && !arg.args.is_empty();
        let hint = (!plain).then(|| vec_of(element));
        let query = self.expr(scope, arg, hint.as_ref(), protected)?;
        if !source_type(&query.ty) {
            return Err(
                Diagnostic::new("indices の引数には走査できる列を指定してください").at(arg.site),
            );
        }
        let actual = query.ty.loop_element().map_err(|e| e.at(arg.site))?;
        if actual != *element && !(element.is_integer() && actual.is_integer()) {
            return Err(Diagnostic::new(format!(
                "indices の列の要素型は {element} に揃えてください"
            ))
            .at(arg.site));
        }
        try_ordered_keys(
            scope,
            std::slice::from_ref(&query),
            vec_of(&Type::named("i32")),
            true,
            |scope, ns| {
                let src = &ns[0];
                let rows = rows(&query.ty, src);
                let finite = projection_guard(&self.records, scope, element, "x")?;
                let (binding, conversion) = if actual == *element {
                    ("x", String::new())
                } else {
                    let item = element_cast(scope, Value::new("entry", actual.clone()), element)
                        .map_err(|e| e.at(arg.site))?;
                    ("entry", format!("const auto x = {}; ", item.code))
                };
                let (reserve, item) = if query.ty.name == "vec" {
                    (
                        format!("result.reserve({rows}.size()); "),
                        "auto".to_string(),
                    )
                } else {
                    (
                        format!(
                            r#"const auto limit = result.max_size(); const auto n = ::kuma_rt::bounded_sequence_length({src}, static_cast<::i128>(limit) + 1); if (n > limit) throw std::length_error("coordinate_compressor: too many queries"); result.reserve(static_cast<std::size_t>(n)); "#
                        ),
                        cpp(&actual)?,
                    )
                };
                Ok(format!(
                    r#"([&]() {{ std::vector<int> result; {reserve}for (const {item}& {binding} : {rows}) {{ {conversion}{finite}int i = {owner}.lower_bound(x); if (i == {owner}.size() || {owner}.values()[i] != x) throw std::out_of_range("coordinate_compressor: value not found"); result.push_back(i); }} return result; }}())"#
                ))
            },
        )
    }
}
