//! Pure-v2 vec construction. The parser expands vec<T,U> to a pair element
//! and keeps a numeric second argument for the ranked constructor.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

// checked_integer_argument is more permissive than implicit conversion. A
// nonconstant length or element must still be checked at the point of use.
pub(super) fn element_cast(scope: &mut Scope, value: Value, target: &Type) -> Result<Value> {
    if !value.ty.is_integer() || !target.is_integer() || &value.ty == target {
        return value.convert(target, Context::Implicit);
    }
    let from = value.ty.name.as_str();
    let to = target.name.as_str();
    let code = match (from, to) {
        (_, "u32" | "u64" | "u128") => {
            scope.effects.add("STOCK_UNSIGNED_CAST");
            let operand = if matches!(from, "i32" | "i64" | "i128") {
                format!("static_cast<::i128>({})", value.code)
            } else {
                value.code
            };
            format!(
                "::kuma_rt::checked_unsigned_cast<{}>({operand})",
                cpp(target)?
            )
        }
        ("u128", _) => {
            scope.effects.add("INTEGRAL_CAST");
            format!(
                "::kuma_rt::checked_integral_cast<{}>({})",
                cpp(target)?,
                value.code
            )
        }
        ("i128" | "u32" | "u64", "i32" | "i64") => {
            let checked = format!("::ac_detail::checked_ll({}, \"{to}\")", value.code);
            if to == "i32" {
                scope.effects.add("INTEGRAL_CAST");
                format!("::kuma_rt::checked_integral_cast<int>({checked})")
            } else {
                checked
            }
        }
        ("i64", "i32") if value.integer.is_none() => {
            scope.effects.add("INTEGRAL_CAST");
            format!("::kuma_rt::checked_integral_cast<int>({})", value.code)
        }
        _ => return value.convert(target, Context::Implicit),
    };
    Ok(Value::new(code, target.clone()))
}

impl Checker<'_> {
    /// C++ list-initialization already evaluates its elements in order. Use
    /// their checked spellings directly, without introducing temporaries.
    pub(super) fn vector_list(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.vector_list_with_acl(scope, args, ty, protected, false)
    }

    pub(super) fn vector_list_with_acl(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        ty: &Type,
        protected: &BTreeSet<String>,
        acl: bool,
    ) -> Result<Value> {
        let elem = ty
            .args
            .first()
            .ok_or_else(|| unsupported("vector element"))?;
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            if args.len() == 1 && !(elem.name == "pair" && matches!(arg.kind, E::Tuple)) {
                let value = self.expr_with_copy(scope, arg, Some(elem), Some(ty), protected)?;
                if &value.ty == ty {
                    value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                    return Ok(value);
                }
                values.push(value);
            } else {
                values.push(self.vector_element(scope, arg, Some(elem), protected)?);
            }
        }
        for value in &values {
            value.ty.owned(false)?;
        }
        let entries = values
            .into_iter()
            .map(|v| {
                if acl && v.ty.is_integer() && elem.is_modint() {
                    return Ok(format!("{}({})", cpp(elem)?, v.code));
                }
                v.convert(elem, Context::Implicit).map(|v| v.code)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Value::new(
            format!("{}{{{}}}", cpp(ty)?, entries.join(", ")),
            ty.clone(),
        ))
    }

    /// A tuple literal in a pair-vector slot is a pair, unlike a tuple variable.
    pub(super) fn vector_element(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        element: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some(pair) = element.filter(|t| t.name == "pair" && matches!(arg.kind, E::Tuple))
        else {
            return self.expr(scope, arg, element, protected);
        };
        let value = self
            .pair(scope, &arg.args, &[], Some(pair), protected)
            .map_err(|e| e.at(arg.site))?;
        self.record(arg, &value);
        Ok(value)
    }

    pub(super) fn pair(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut fields = Vec::new();
        for spelling in types {
            let ty = parse_type_with_records(spelling, self.records.names())?;
            scope.effects.annotation(&ty);
            fields.push(ty);
        }
        if !fields.is_empty() && fields.len() != 2 {
            return Err(Diagnostic::new(
                "コンテナ型の型引数・引数を確認してください",
            ));
        }
        if fields.is_empty()
            && let Some(ty) = hint.filter(|t| t.name == "pair")
        {
            fields.clone_from(&ty.args);
        }
        let mut values = Vec::with_capacity(args.len());
        for (index, field) in args.iter().enumerate() {
            let expected = if args.len() == 2 {
                fields.get(index)
            } else {
                None
            };
            values.push(self.expr(scope, field, expected, protected)?);
        }
        if values.len() != 2 {
            return Err(Diagnostic::new("pair(a, b) と書いてください"));
        }
        for v in &values {
            v.ty.owned(false)?;
        }
        if fields.is_empty() {
            fields = values.iter().map(|v| v.ty.clone()).collect();
        }
        let values = values
            .into_iter()
            .zip(&fields)
            .map(|(v, t)| v.convert(t, Context::Implicit))
            .collect::<Result<Vec<_>>>()?;
        let pair = Type::new("pair", fields);
        let ty = cpp(&pair)?;
        // The compiler elides temporaries for two numeric constants. Value
        // tracks integral constants, so inspect floating literal arithmetic too.
        fn numeric_literal(expr: &Expr<'_>) -> bool {
            match (&expr.kind, expr.args.as_slice()) {
                (
                    E::Literal {
                        ty: "f64" | "i64", ..
                    },
                    _,
                ) => true,
                (E::Unary("+" | "-"), [child]) => numeric_literal(child),
                (E::Binary("+" | "-" | "*"), [a, b]) => numeric_literal(a) && numeric_literal(b),
                _ => false,
            }
        }
        if values
            .iter()
            .zip(args)
            .all(|(v, field)| v.integer.is_some() || (v.ty.name == "f64" && numeric_literal(field)))
        {
            return Ok(Value::new(
                format!("{ty}{{{}, {}}}", values[0].code, values[1].code),
                pair,
            ));
        }
        ordered(scope, &values, pair, |ns| {
            format!("{ty}{{{}}}", ns.join(", "))
        })
    }

    pub(super) fn vector(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let rank = if let [spelling, raw] = types {
            let rank = match raw.parse::<usize>() {
                Ok(n @ 1..=128) => n,
                Ok(0) => {
                    return Err(Diagnostic::new(
                        "vec の次元数には正の10進整数リテラルを使ってください",
                    )
                    .with_code("KUMA_SYNTAX"));
                }
                _ => {
                    return Err(Diagnostic::new("vec の次元数が大きすぎます（上限は128）")
                        .with_code("KUMA_SYNTAX"));
                }
            };
            if args.len() != rank && args.len() != rank + 1 {
                if let [arg] = args {
                    let target = parse_type_with_records(
                        &format!("vec<{spelling},{raw}>"),
                        self.records.names(),
                    )?;
                    let value = self.expr(scope, arg, Some(&target), protected)?;
                    if value.ty == target {
                        value.ty.owned(false)?;
                        return Ok(value);
                    }
                }
                return Err(Diagnostic::new(format!(
                    "vec<T, {rank}> には長さを{rank}個、必要なら最後に初期値を1個指定してください"
                )));
            }
            rank
        } else if types.len() > 1 || args.len() > 2 {
            return Err(Diagnostic::new(
                "vec<T>([列]) または vec<T>(個数[, 初期値]) と書いてください",
            ));
        } else {
            1
        };
        let mut element = if let Some(spelling) = types.first() {
            let ty = parse_type_with_records(spelling, self.records.names())?;
            scope.effects.annotation(&ty);
            Some(ty)
        } else {
            hint.filter(|t| t.name == "vec")
                .and_then(|t| t.args.first())
                .cloned()
        };
        let Some(first) = args.first() else {
            let result = Type::new("vec", vec![element.unwrap_or_else(|| Type::named("i64"))]);
            result.owned(false)?;
            return Ok(Value::new(format!("{}{{}}", cpp(&result)?), result));
        };

        let single = types.len() != 2 && args.len() == 1;
        let source = if single && matches!(first.kind, E::Array) {
            if let Some(target) = element.as_ref().filter(|t| t.is_integer()) {
                let mut entries = Vec::new();
                for item in &first.args {
                    let value = self.expr(scope, item, Some(target), protected)?;
                    entries.push(element_cast(scope, value, target).map_err(|e| e.at(item.site))?);
                }
                let ty = Type::new("vec", vec![target.clone()]);
                let storage = cpp(&ty)?;
                let array = ordered(scope, &entries, ty, |ns| {
                    format!("{storage}{{{}}}", ns.join(", "))
                })?;
                self.record(first, &array);
                array
            } else {
                let target = element
                    .clone()
                    .or_else(|| first.args.is_empty().then(|| Type::named("i64")))
                    .map(|ty| Type::new("vec", vec![ty]));
                self.expr(scope, first, target.as_ref(), protected)?
            }
        } else {
            self.expr(scope, first, None, protected)?
        };
        if single && !source.ty.is_integer() {
            return collect(scope, source, element).map_err(|e| e.at(first.site));
        }
        // Check nested vector depth with the same annotation rule. The first
        // expression is evaluated before this check in the reference compiler.
        if let [spelling, dimension] = types {
            parse_type_with_records(
                &format!("vec<{spelling},{dimension}>"),
                self.records.names(),
            )?;
        }
        let mut values = vec![source];
        for (i, axis) in args[..rank].iter().enumerate() {
            if i > 0 {
                values.push(self.expr(scope, axis, None, protected)?);
            }
            if !values[i].ty.is_integer() {
                return Err(Diagnostic::new("vec の長さは整数にしてください").at(axis.site));
            }
        }
        if let Some(arg) = args.get(rank) {
            let fill = self.vector_element(scope, arg, element.as_ref(), protected)?;
            fill.ty.owned(false).map_err(|e| e.at(arg.site))?;
            let target = element.get_or_insert_with(|| fill.ty.clone());
            values.push(element_cast(scope, fill, target).map_err(|e| e.at(arg.site))?);
        }
        let elem = element.unwrap_or_else(|| Type::named("i64"));
        let specialize = self.facts.refined() && elem.is_integer();
        self.facts.used_refinements |= specialize && values.len() == rank;
        counted(scope, values, rank, elem, specialize)
    }
}

pub(super) fn counted(
    scope: &mut Scope,
    values: Vec<Value>,
    rank: usize,
    mut result: Type,
    specialize: bool,
) -> Result<Value> {
    let mut levels = Vec::with_capacity(rank);
    for _ in 0..rank {
        result = Type::new("vec", vec![result]);
        levels.push(cpp(&result)?);
    }
    result.owned(false)?;
    scope.effects.add("STOCK_VECTOR_INDEX");
    // Snapshot all axes and the optional fill in source order, before checking
    // any size or allocating a row. The next fresh names belong to size checks.
    let mut code = String::from("([&]() { ");
    let mut names = Vec::new();
    for value in values {
        let name = scope.fresh("tmp");
        write!(code, "{} {name} = {}; ", cpp(&value.ty)?, value.code).unwrap();
        names.push(name);
    }
    code.push_str("return ");
    if rank > 1 {
        code.push_str("([&]() { ");
    }
    let mut axes = Vec::new();
    for (name, storage) in names.iter().zip(levels.into_iter().rev()) {
        let check = format!(
            "::kuma_rt::checked_vector_index({name}, {storage}{{}}.max_size(), true, \"vec: size must be in 0..max_size\")"
        );
        let size = if rank > 1 {
            let size = scope.fresh("size");
            write!(code, "const auto {size} = {check}; ").unwrap();
            size
        } else {
            check
        };
        axes.push((storage, size));
    }
    let (storage, size) = axes.pop().ok_or_else(|| unsupported("vec rank"))?;
    let mut body = if let Some(fill) = names.get(rank) {
        format!("{storage}({size}, {fill})")
    } else if specialize {
        format!("{storage}({size})")
    } else {
        format!(
            "[]<class Sequence>(std::size_t n) -> Sequence {{ \
            if constexpr (std::is_default_constructible_v<typename Sequence::value_type>) return Sequence(n); \
            if (n != 0) throw std::invalid_argument(\"vec: this element type needs a fill value\"); \
            return {{}}; }}.template operator()<{storage}>({size})"
        )
    };
    for (storage, size) in axes.into_iter().rev() {
        body = format!("({size} == 0 ? {storage}{{}} : {storage}({size}, {body}))");
    }
    if rank > 1 {
        write!(code, "return {body}; }}())").unwrap();
    } else {
        code.push_str(&body);
    }
    code.push_str("; }())");
    Ok(Value::new(code, result))
}

fn collect(scope: &mut Scope, source: Value, hint: Option<Type>) -> Result<Value> {
    let kind = source.ty.name.as_str();
    if !matches!(
        kind,
        "vec"
            | "array"
            | "list"
            | "matrix"
            | "deque"
            | "SortedList"
            | "set"
            | "dict"
            | "string"
            | "window_row"
            | "multiset"
            | "multimap"
            | "unordered_set"
            | "unordered_multiset"
            | "unordered_map"
            | "unordered_multimap"
            | "range"
            | "enumerate_view"
            | "zip_view"
            | "product_view"
    ) {
        return Err(Diagnostic::new(
            "vec の構築には走査できる列を指定してください",
        ));
    }
    let incoming = source.ty.loop_element()?;
    let target = hint.unwrap_or_else(|| incoming.clone());
    if target != incoming && !(target.is_integer() && incoming.is_integer()) {
        return Err(Diagnostic::new("vec の構築では列と要素型を揃えてください"));
    }
    let result = Type::new("vec", vec![target.clone()]);
    result.owned(false)?;
    let storage = cpp(&result)?;
    if result == source.ty {
        return ordered_with_borrow(scope, &[source], result, true, |ns| {
            format!("{storage}({})", ns[0])
        });
    }
    let owner = scope.fresh("tmp");
    let output = scope.fresh("output");
    let limit = scope.fresh("limit");
    let count = scope.fresh("count");
    let item = scope.fresh("item");
    let iterable = if kind == "SortedList" {
        format!("{owner}.values_view()")
    } else {
        owner.clone()
    };
    let length = match kind {
        "range" => format!("{owner}.length()"),
        "enumerate_view" | "zip_view" | "product_view" => {
            scope.effects.add("VIEW_LENGTH");
            format!("::kuma_rt::bounded_sequence_length({owner}, static_cast<::i128>({limit}) + 1)")
        }
        _ => format!("{owner}.size()"),
    };
    let cast = element_cast(scope, Value::new(&item, incoming), &target)?;
    let code = format!(
        "([&]() {{ auto&& {owner} = {}; return ([&]() {{ {storage} {output}; \
        const auto {limit} = {output}.max_size(); const auto {count} = {length}; \
        if ({count} > {limit}) throw std::length_error(\"vec: sequence exceeds max_size\"); \
        {output}.reserve(static_cast<std::size_t>({count})); for (const auto& {item} : {iterable}) {output}.emplace_back({}); \
        return {output}; }}()); }}())",
        source.code, cast.code
    );
    Ok(Value::new(code, result))
}
