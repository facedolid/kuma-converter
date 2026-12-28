//! Free list/deque constructors and their contextual element types.
use super::{Checker, Result, dictionary, vector::element_cast};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Checker<'_> {
    pub(super) fn linear(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (kind, types, keywords) = match &node.kind {
            E::Call {
                name,
                types,
                method: false,
            } => (*name, types.as_slice(), false),
            E::KeywordCall {
                name,
                method: false,
                ..
            } => (*name, &[][..], true),
            E::DirectInit { braced: false } => (
                hint.ok_or_else(|| unsupported("linear type"))?
                    .name
                    .as_str(),
                &[][..],
                false,
            ),
            _ => return Err(unsupported("linear constructor")),
        };
        let args = &node.args;
        if keywords || types.len() > 1 || args.len() > 2 {
            return Err(Diagnostic::new(format!(
                "{kind}<T>([列]) または {kind}<T>(個数[, 初期値]) と書いてください"
            )));
        }
        let contextual = hint
            .filter(|ty| ty.name == kind)
            .and_then(|ty| ty.args.first());
        // deque() defaults to i64 even in a typed declaration. Its contextual
        // type applies to count constructors and integer sequence conversions.
        let explicit = types
            .first()
            .map(|raw| parse_type_with_records(raw, self.records.names()))
            .transpose()?;
        if let Some(ty) = &explicit {
            scope.effects.annotation(ty);
        }
        let direct = matches!(node.kind, E::DirectInit { .. });
        let element = explicit
            .as_ref()
            .or_else(|| contextual.filter(|_| direct || kind == "list"));
        let Some(first) = args.first() else {
            let result =
                self.linear_type(kind, element.cloned().unwrap_or_else(|| Type::named("i64")))?;
            return Ok(Value::new(format!("{}{{}}", cpp(&result)?), result));
        };
        let target = element.or_else(|| contextual.filter(|ty| ty.is_integer()));
        let source = if args.len() == 2 {
            self.expr(scope, first, None, protected)?
        } else if matches!(first.kind, E::Array)
            && let Some(ty) = target.filter(|ty| ty.is_integer())
        {
            let mut entries = Vec::with_capacity(first.args.len());
            for arg in &first.args {
                let value = self.expr(scope, arg, Some(ty), protected)?;
                entries.push(element_cast(scope, value, ty).map_err(|e| e.at(arg.site))?);
            }
            let array = Type::new("vec", vec![ty.clone()]);
            let storage = cpp(&array)?;
            let value = snapshots(scope, &entries, array, |ns| {
                format!("{storage}{{{}}}", ns.join(", "))
            })?;
            self.record(first, &value);
            value
        } else {
            // A bare input always reads a count.
            let bare_input = matches!(&first.kind, E::Call { name: "input", types, method: false } if types.is_empty())
                && first.args.is_empty();
            let expected = if bare_input {
                None
            } else {
                element
                    .cloned()
                    .or_else(|| super::utility::empty_array(first).then(|| Type::named("i64")))
                    .map(|ty| Type::new("vec", vec![ty]))
            };
            self.expr_with_copy(
                scope,
                first,
                expected.as_ref(),
                hint.filter(|_| direct),
                protected,
            )?
        };
        if args.len() == 2 || source.ty.is_integer() {
            if !source.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{kind} の長さは整数にしてください")).at(first.site),
                );
            }
            let mut values = vec![source];
            let mut ty = element.or(contextual).cloned();
            if let Some(arg) = args.get(1) {
                let fill = self.expr(scope, arg, ty.as_ref(), protected)?;
                fill.ty.owned(false).map_err(|e| e.at(arg.site))?;
                let wanted = ty.get_or_insert_with(|| fill.ty.clone());
                values.push(element_cast(scope, fill, wanted).map_err(|e| e.at(arg.site))?);
            }
            let result = self.linear_type(kind, ty.unwrap_or_else(|| Type::named("i64")))?;
            return counted(scope, &values, result);
        }
        if !dictionary::source_type(&source.ty) {
            return Err(Diagnostic::new(format!(
                "{kind} の構築には走査できる列を指定してください"
            ))
            .at(first.site));
        }
        let incoming = source.ty.loop_element().map_err(|e| e.at(first.site))?;
        let selected = if incoming.is_integer() {
            target
        } else {
            element
        }
        .unwrap_or(&incoming);
        if selected != &incoming && !(selected.is_integer() && incoming.is_integer()) {
            return Err(
                Diagnostic::new(format!("{kind} の構築では列と要素型を揃えてください"))
                    .at(first.site),
            );
        }
        let result = self.linear_type(kind, selected.clone())?;
        copy_sequence(scope, source, incoming, result).map_err(|e| e.at(first.site))
    }

    fn linear_type(&self, kind: &str, element: Type) -> Result<Type> {
        let result = Type::new(kind, vec![element]);
        result.owned(false)?;
        if kind == "deque" && !self.deque_payload(&result.args[0])? {
            return Err(Diagnostic::new("deque には対応する所有値を使ってください"));
        }
        Ok(result)
    }

    // Unlike a sorted container, a deque does not need an ordering for
    // stored values. A nested set still requires comparable keys.
    pub(super) fn deque_payload(&self, element: &Type) -> Result<bool> {
        let mut pending = vec![(element, false)];
        let mut visited = BTreeSet::new();
        while let Some((ty, key)) = pending.pop() {
            if let Some(name) = ty.name.strip_prefix("record:") {
                if visited.insert((name, key)) {
                    pending.extend(
                        self.records
                            .get(name)?
                            .fields
                            .iter()
                            .map(|field| (&field.ty, key)),
                    );
                }
                continue;
            }
            if ty.is_numeric() || (!key && ty.is_modint()) {
                continue;
            }
            match ty.name.as_str() {
                "bool" | "char" | "string" => {}
                "Point" | "bitset" if !key => {}
                "descending_integral_key"
                    if !key && ty.args.first().is_some_and(Type::is_integer) => {}
                "pair" | "tuple" | "optional" | "vec" => {
                    pending.extend(ty.args.iter().map(|t| (t, key)))
                }
                "list" | "deque" | "matrix" | "queue" | "stack" | "dict" if !key => {
                    pending.extend(ty.args.iter().map(|t| (t, false)))
                }
                "array" | "set" if !key => {
                    let Some(item) = ty.args.first() else {
                        return Ok(false);
                    };
                    pending.push((item, ty.name == "set"));
                }
                _ => return Ok(false),
            }
        }
        Ok(true)
    }
}

pub(super) fn counted(scope: &mut Scope, values: &[Value], result: Type) -> Result<Value> {
    let storage = cpp(&result)?;
    let kind = result.name.clone();
    scope.effects.add("STOCK_VECTOR_INDEX");
    snapshots(scope, values, result, |names| {
        let size = format!(
            "::kuma_rt::checked_vector_index({}, {storage}{{}}.max_size(), true, \"{kind}: size must be in 0..max_size\")",
            names[0]
        );
        match names.get(1) {
            Some(fill) => format!("{storage}({size}, {fill})"),
            None => format!(
                "[]<class Sequence>(std::size_t n) -> Sequence {{ \
                if constexpr (std::is_default_constructible_v<typename Sequence::value_type>) return Sequence(n); \
                if (n != 0) throw std::invalid_argument(\"{kind}: this element type needs a fill value\"); \
                return {{}}; }}.template operator()<{storage}>({size})"
            ),
        }
    })
}

fn copy_sequence(scope: &mut Scope, source: Value, incoming: Type, result: Type) -> Result<Value> {
    let storage = cpp(&result)?;
    if source.ty == result {
        return ordered_with_borrow(scope, &[source], result, true, |ns| {
            format!("{storage}({})", ns[0])
        });
    }
    if source.ty.name == "vec" && incoming == result.args[0] {
        return ordered_with_borrow(scope, &[source], result, true, |ns| {
            format!("{storage}({0}.begin(), {0}.end())", ns[0])
        });
    }
    let owner = scope.fresh("tmp");
    let output = scope.fresh("output");
    let limit = scope.fresh("limit");
    let count = scope.fresh("count");
    let item = scope.fresh("item");
    let iterable = if source.ty.name == "SortedList" {
        format!("{owner}.values_view()")
    } else {
        owner.clone()
    };
    let cast = element_cast(scope, Value::new(&item, incoming), &result.args[0])?;
    let length = match source.ty.name.as_str() {
        "range" => format!("{owner}.length()"),
        "enumerate_view" | "zip_view" | "product_view" => {
            scope.effects.add("VIEW_LENGTH");
            format!("::kuma_rt::bounded_sequence_length({owner}, static_cast<::i128>({limit}) + 1)")
        }
        _ => format!("{owner}.size()"),
    };
    let kind = &result.name;
    let code = format!(
        "([&]() {{ auto&& {owner} = {}; return ([&]() {{ {storage} {output}; \
        const auto {limit} = {output}.max_size(); const auto {count} = {length}; \
        if ({count} > {limit}) throw std::length_error(\"{kind}: sequence exceeds max_size\"); \
        for (const auto& {item} : {iterable}) {output}.emplace_back({}); return {output}; }}()); }}())",
        source.code, cast.code
    );
    Ok(Value::new(code, result))
}

// The checked list/deque members use a receiver binding and two nested
// returns. Free size(a) and len(a) retain their generic reduction lowering.
pub(super) fn query(scope: &mut Scope, node: &Expr<'_>, receiver: &Value) -> Result<Value> {
    let E::Call {
        name,
        method: true,
        types,
    } = &node.kind
    else {
        return Err(unsupported("linear query"));
    };
    let kind = &receiver.ty.name;
    if node.args.len() != 1 || !types.is_empty() {
        return Err(
            Diagnostic::new(format!("{kind} の {name} の引数を確認してください")).at(node.site),
        );
    }
    let owner = scope.fresh(kind);
    let (result, body) = match *name {
        "size" => (
            "i64",
            format!(
                "if ({owner}.size() > static_cast<size_t>(std::numeric_limits<long long>::max())) \
             throw std::length_error(\"{kind}: size too large\"); return static_cast<long long>({owner}.size());"
            ),
        ),
        "empty" => ("bool", format!("return {owner}.empty();")),
        _ => return Err(unsupported(name)),
    };
    Ok(Value::new(
        format!(
            "([&]() {{ auto&& {owner} = {}; return ([&]() {{ return ([&]() {{ {body} }}()); }}()); }}())",
            receiver.code
        ),
        Type::named(result),
    ))
}

impl Checker<'_> {
    pub(super) fn linear_push(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call {
            name,
            method: true,
            types,
            ..
        } = &node.kind
        else {
            return Err(unsupported("linear push"));
        };
        let kind = &receiver.ty.name;
        if !types.is_empty() || node.args.len() != 2 {
            return Err(
                Diagnostic::new(format!("{kind} の {name} の引数を確認してください")).at(node.site),
            );
        }
        receiver
            .writable_in(scope, protected)
            .map_err(|e| e.at(node.site))?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let arg = &node.args[1];
        // Push infers its operand independently. Convert to the stored type
        // only after checking the argument, while guarding the receiver.
        let element = receiver.ty.args.first().ok_or_else(|| unsupported(kind))?;
        let item = if matches!(arg.kind, E::DirectInit { .. }) {
            if !matches!(element.name.as_str(), "pair" | "tuple" | "Point")
                && !element.name.starts_with("record:")
            {
                return Err(Diagnostic::new(format!(
                    "{kind}.{name}({{...}}) は pair・tuple・Point・構造体の要素に使ってください"
                ))
                .at(arg.site));
            }
            self.emplace_value(scope, arg, &receiver.ty, &guarded)?
        } else {
            let value = self.expr(scope, arg, None, &guarded)?;
            element_cast(scope, value, element).map_err(|e| e.at(arg.site))?
        };
        let owner = scope.fresh(kind);
        let action = crate::value::ordered(scope, &[item], Type::named("void"), |ns| {
            format!("([&]() {{ {owner}.{name}({}); }}())", ns[0])
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {}; }}())",
                receiver.code, action.code
            ),
            action.ty,
        ))
    }
}

impl Checker<'_> {
    /// Reads copy the element, while popv/popb borrow the container exactly once.
    pub(super) fn list_end(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, named) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty()),
            E::KeywordCall { name, method, .. } => (*name, *method, true),
            _ => return Err(unsupported("list end")),
        };
        let kind = receiver.ty.name.as_str();
        let ch = Type::named("char");
        let element = match (kind, receiver.ty.args.as_slice()) {
            ("list" | "deque", [element]) => element,
            ("vec", [element]) if name == "popb" => element,
            ("string", []) if name == "popb" => &ch,
            ("queue" | "stack" | "min_heap" | "max_heap" | "setpq", [element, ..])
                if !method && name == "popv" =>
            {
                element
            }
            _ => return Err(unsupported("list receiver")),
        };
        if matches!(name, "popv" | "popb") {
            if named || node.args.len() != 1 {
                return Err(Diagnostic::new(if method {
                    format!("{kind} の {name} は引数を取りません")
                } else {
                    format!("{name}(変更可能なコンテナ) と書いてください")
                })
                .at(node.site));
            }
            let site = if method { node.site } else { node.args[0].site };
            receiver
                .writable_in(scope, protected)
                .map_err(|e| e.at(site))?;
            return ordered_with_borrow(
                scope,
                std::slice::from_ref(receiver),
                element.clone(),
                true,
                |ns| {
                    let owner = &ns[0];
                    format!(
                        r#"([&]() {{ if ({owner}.empty()) throw std::out_of_range("{name}: empty"); return ::{name}({owner}); }}())"#
                    )
                },
            );
        }
        if named || node.args.len() != 1 {
            return Err(
                Diagnostic::new(format!("{kind} の {name} の引数を確認してください")).at(node.site),
            );
        }
        let (result, ret) = match name {
            "front" | "back" => (element.clone(), "return "),
            "pop_front" | "pop_back" | "clear" => {
                receiver
                    .writable_in(scope, protected)
                    .map_err(|e| e.at(node.site))?;
                (Type::named("void"), "")
            }
            _ => return Err(unsupported(name)),
        };
        let owner = scope.fresh(kind);
        let action = crate::value::ordered(scope, &[], result, |_| {
            let check = if name == "clear" {
                String::new()
            } else {
                format!(r#"if ({owner}.empty()) throw std::out_of_range("{kind}: empty"); "#)
            };
            format!("([&]() {{ {check}{ret}{owner}.{name}(); }}())")
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {owner} = {}; {ret}{}; }}())",
                receiver.code, action.code
            ),
            action.ty,
        ))
    }
}
