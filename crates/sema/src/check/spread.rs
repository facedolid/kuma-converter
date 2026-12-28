//! Array and dictionary spreads retain the evaluation order of the literal.
//! In particular, each source is consumed before evaluating the next entry.
use super::{
    Checker, Result, dictionary,
    projections::{self, KeyOrder},
    records::Records,
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

const LENGTH: &str =
    "throw std::length_error(\"array spread: length does not match fixed array\");";
const CAPACITY: &str = "throw std::length_error(\"array spread: result exceeds max_size\");";

fn array_error(s: impl Into<String>) -> Diagnostic {
    Diagnostic::new(s).with_code("KUMA_ARRAY_SPREAD")
}

fn dict_error(s: impl Into<String>) -> Diagnostic {
    Diagnostic::new(s).with_code("KUMA_DICT_SPREAD")
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

pub(super) fn equality(records: &Records<'_>, ty: &Type, key: bool) -> bool {
    let child = |t: &Type| equality(records, t, key);
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|record| record.fields.iter().all(|field| child(&field.ty)));
    }
    match ty.name.as_str() {
        "char" | "string" | "bool" => true,
        "array" | "deque" | "list" if !key => ty.args.first().is_some_and(child),
        "vec" | "tuple" | "pair" | "optional" => !ty.args.is_empty() && ty.args.iter().all(child),
        "set" | "dict" if !key => ty
            .args
            .iter()
            .enumerate()
            .all(|(i, t)| equality(records, t, i == 0)),
        _ => ty.is_numeric() || !key && ty.is_modint(),
    }
}

fn ordered(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(name) = ty.name.strip_prefix("record:") {
        return records
            .get(name)
            .is_ok_and(|r| r.fields.iter().all(|f| ordered(records, &f.ty)));
    }
    match ty.name.as_str() {
        "tuple" | "pair" | "optional" => ty.args.iter().all(|t| ordered(records, t)),
        "Point" | "descending_integral_key" => ty.args.first().is_some_and(Type::is_integer),
        "char" | "string" | "bool" => true,
        _ => ty.is_numeric() || ty.is_modint(),
    }
}

pub(super) fn storage(records: &Records<'_>, ty: &Type) -> Result<bool> {
    projections::check_key_work(records, ty)?;
    Ok(equality(records, ty, false) || ordered(records, ty))
}

fn empty_array(node: &Expr<'_>) -> bool {
    matches!(node.kind, E::Array) && node.args.is_empty()
}

fn array_copy(
    value: Value,
    element: &Type,
    dest: &str,
    source: &str,
    append: &str,
    index: Option<&str>,
) -> Result<String> {
    let copy = if matches!(value.ty.name.as_str(), "vec" | "array") {
        let item = &value.ty.args[0];
        if item != element {
            let cast = Value::new("item", item.clone()).convert(element, Context::Implicit)?;
            format!("for (const auto& item : {source}) {append}({});", cast.code)
        } else if index.is_some() {
            format!("for (const auto& item : {source}) {append}(item);")
        } else {
            format!("{dest}.insert({dest}.end(), {source}.begin(), {source}.end());")
        }
    } else {
        let (remaining, error, push) = if let Some(index) = index {
            (
                format!("{dest}.size() - {index}"),
                LENGTH,
                format!("{append}(static_cast<{}>(item))", cpp(element)?),
            )
        } else {
            (
                format!("{dest}.max_size() - {dest}.size()"),
                CAPACITY,
                format!("{dest}.emplace_back(item)"),
            )
        };
        let size = format!(
            "::kuma_rt::bounded_sequence_length({source}, static_cast<::i128>({remaining}) + 1)"
        );
        let view = if value.ty.name == "SortedList" {
            ".values_view()"
        } else {
            ""
        };
        format!("if ({size} > {remaining}) {error} for (const auto& item : {source}{view}) {push};")
    };
    Ok(format!("{{ auto&& {source} = {}; {copy} }}", value.code))
}

impl Checker<'_> {
    pub(super) fn array_spread(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        // Only an explicit destination can widen real elements. Inference
        // from an earlier source must not leak an expected type into a later one.
        let mut target = hint
            .filter(|t| matches!(t.name.as_str(), "vec" | "array"))
            .cloned();
        let context = target
            .as_ref()
            .map(|t| Type::new("vec", vec![t.args[0].clone()]));
        let mut known = 0usize;
        let mut dynamic = false;
        let mut values = Vec::new();
        for part in &node.args {
            if !matches!(part.kind, E::SpreadElement) {
                let value =
                    self.expr(scope, part, context.as_ref().map(|t| &t.args[0]), protected)?;
                value.ty.owned(false).map_err(|e| e.at(part.site))?;
                values.push((part, value));
                known += 1;
                continue;
            }
            let [operand] = part.args.as_slice() else {
                return Err(unsupported("array spread source"));
            };
            if empty_array(operand) {
                continue;
            }
            let expected = context
                .as_ref()
                .filter(|_| matches!(operand.kind, E::Array | E::ArraySpread));
            let value = self.expr(scope, operand, expected, protected)?;
            if !dictionary::source_type(&value.ty) {
                return Err(array_error("... の展開元には走査できる列を使ってください")
                    .with_hint(format!("指定された式の型は {} です。", value.ty))
                    .at(part.site));
            }
            let item = value.ty.loop_element().map_err(|e| e.at(operand.site))?;
            if !storage(&self.records, &item)? {
                return Err(
                    array_error("... の展開元には対応する要素型の列を使ってください")
                        .with_hint(format!("指定された要素型は {item} です。"))
                        .at(part.site),
                );
            }
            let to = &target
                .get_or_insert_with(|| Type::new("vec", vec![item.clone()]))
                .args[0];
            let widen = context.is_some()
                && matches!(value.ty.name.as_str(), "vec" | "array")
                && ((to.name == "f64" && matches!(item.name.as_str(), "i32" | "i64"))
                    || to.name == "ld" && item.is_integer());
            if to != &item && !widen {
                return Err(array_error(format!(
                    "展開元は {to} に揃えてください（指定は {item}）"
                ))
                .at(part.site));
            }
            if value.ty.name == "array" {
                let length = value.ty.args[1]
                    .name
                    .parse::<usize>()
                    .map_err(|_| unsupported("spread length"))?;
                known = known.saturating_add(length);
            } else if matches!(operand.kind, E::Array) {
                known = known.saturating_add(operand.args.len());
            } else {
                dynamic = true;
            }
            values.push((part, value));
        }
        let target = if let Some(ty) = target {
            ty
        } else {
            if values.is_empty() {
                return Err(array_error(
                    "空配列だけを展開する場合は vec<T> の型を指定してください",
                ));
            }
            let items = values.iter().map(|(_, v)| v.ty.clone()).collect::<Vec<_>>();
            Type::new("vec", vec![infer::common_type(&items)?])
        };
        let element = &target.args[0];
        if !storage(&self.records, element)? {
            return Err(array_error(format!(
                "... を含む配列リテラルの要素型には対応していません: {element}"
            )));
        }
        let dest = scope.fresh("spread_result");
        let mut lines = vec![format!("{} {dest}{{}};", cpp(&target)?)];
        let (index, append) = if target.name == "array" {
            let length = target.args[1]
                .name
                .parse::<usize>()
                .map_err(|_| unsupported("spread length"))?;
            if known > length || !dynamic && known != length {
                return Err(array_error(
                    "展開後の要素数を固定長配列の長さに揃えてください",
                ));
            }
            let index = scope.fresh("spread_index");
            let append = scope.fresh("spread_append");
            let check = if dynamic {
                format!("if ({index} == {dest}.size()) {LENGTH} ")
            } else {
                String::new()
            };
            lines.push(format!("[[maybe_unused]] std::size_t {index} = 0;"));
            lines.push(format!("[[maybe_unused]] auto {append} = [&](auto&& item) {{ {check}{dest}[{index}++] = std::forward<decltype(item)>(item); }};"));
            (Some(index), append)
        } else {
            (None, format!("{dest}.push_back"))
        };
        for (part, value) in values {
            if matches!(part.kind, E::SpreadElement) {
                lines.push(
                    array_copy(
                        value,
                        element,
                        &dest,
                        &scope.fresh("spread_source"),
                        &append,
                        index.as_deref(),
                    )
                    .map_err(|e| e.at(part.site))?,
                );
            } else {
                let converted = value
                    .convert(element, Context::Implicit)
                    .map_err(|e| e.at(part.site))?;
                lines.push(format!("{append}({});", converted.code));
            }
        }
        if let Some(index) = index
            && dynamic
        {
            lines.push(format!("if ({index} != {dest}.size()) {LENGTH}"));
        }
        lines.push(format!("return {dest};"));
        Ok(Value::new(
            format!("([&]() {{ {} }}())", lines.join(" ")),
            target,
        ))
    }
}

fn map_type(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "dict" | "unordered_map")
}

fn invalid_fields(ty: &Type, part: &Expr<'_>) -> Diagnostic {
    dict_error("展開元には対応する値型の辞書または (キー, 値) の列を使ってください")
        .with_hint(format!("指定された式の型は {ty} です。"))
        .at(part.site)
}

fn fields(ty: &Type, part: &Expr<'_>) -> Result<Vec<Type>> {
    if map_type(ty) {
        return Ok(ty.args.clone());
    }
    if dictionary::source_type(ty) {
        let row = ty.loop_element().map_err(|e| e.at(part.args[0].site))?;
        if matches!(row.name.as_str(), "pair" | "tuple") && row.args.len() == 2 {
            return Ok(row.args);
        }
    }
    Err(invalid_fields(ty, part))
}

fn compatible(actual: &Type, expected: &Type) -> bool {
    actual == expected || actual.name == "i32" && expected.name == "i64"
}

impl Checker<'_> {
    fn spread_rows(
        &mut self,
        scope: &mut Scope,
        part: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [source] = part.args.as_slice() else {
            return Err(unsupported("dict spread operand"));
        };
        let hint = if empty_array(source) {
            let target = hint.filter(|t| map_type(t)).ok_or_else(|| {
                dict_error("空の行を展開するには辞書の型を指定してください").at(part.site)
            })?;
            Some(Type::new(
                "vec",
                vec![Type::new("pair", target.args.clone())],
            ))
        } else {
            None
        };
        self.expr(scope, source, hint.as_ref(), protected)
    }

    fn spread_field(
        &mut self,
        scope: &mut Scope,
        expr: &Expr<'_>,
        ty: &Type,
        kind: &str,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let literal = matches!(expr.kind, E::Array | E::ArraySpread | E::Tuple);
        let value = self.expr(scope, expr, literal.then_some(ty), protected)?;
        if !compatible(&value.ty, ty) {
            return Err(
                dict_error(format!("辞書の{kind}には {ty} を使ってください"))
                    .with_hint(format!("指定された式の型は {} です。", value.ty))
                    .at(expr.site),
            );
        }
        value
            .convert(ty, Context::Implicit)
            .map(|v| v.code)
            .map_err(|e| e.at(expr.site))
    }

    pub(super) fn dict_spread(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        // Determine the type from the first spread, even if literal entries
        // precede it. Emit the cached expression only at its original position.
        let first = node
            .args
            .iter()
            .find(|n| matches!(n.kind, E::SpreadElement))
            .ok_or_else(|| unsupported("dict without spread"))?;
        let source = self.spread_rows(scope, first, hint, protected)?;
        let inferred = fields(&source.ty, first)?;
        let target = if map_type(&source.ty) {
            source.ty.clone()
        } else {
            hint.filter(|h| map_type(h))
                .cloned()
                .unwrap_or_else(|| Type::new("dict", inferred.clone()))
        };
        let [key, data] = target.args.as_slice() else {
            return Err(unsupported("spread dictionary type"));
        };
        if !storage(&self.records, data)? {
            return Err(invalid_fields(&target, first));
        }
        if hint.is_some_and(|h| h != &target) {
            return Err(dict_error(format!(
                "展開を含む辞書リテラルの型は {target} です"
            )));
        }
        projections::check_key_work(&self.records, key)?;
        if target.name == "unordered_map" {
            let point = key.name == "Point"
                && key
                    .args
                    .first()
                    .is_some_and(|t| matches!(t.name.as_str(), "i32" | "i64" | "u32" | "u64"));
            if !point
                && !key.is_numeric()
                && !matches!(key.name.as_str(), "string" | "char" | "bool")
            {
                return Err(Diagnostic::new("unordered_map のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください").at(first.site));
            }
        } else if !projections::accepts_key(&self.records, key, KeyOrder::Optional)
            && !projections::accepts_key(&self.records, key, KeyOrder::Collection)
        {
            return Err(
                Diagnostic::new("dict のキー型には比較できる所有値を使ってください").at(first.site),
            );
        }
        let dest = scope.fresh("dict_spread_result");
        let mut lines = vec![format!("{} {dest};", cpp(&target)?)];
        let mut cached = Some((source, inferred));
        for part in &node.args {
            if matches!(part.kind, E::SpreadElement) {
                let (incoming, row) = if let Some(saved) = cached.take() {
                    saved
                } else {
                    let value = self.spread_rows(scope, part, Some(&target), protected)?;
                    if map_type(&value.ty) && value.ty != target {
                        return Err(dict_error(format!(
                            "展開する辞書の型を {target} に揃えてください"
                        ))
                        .with_hint(format!("指定された式の型は {} です。", value.ty))
                        .at(part.site));
                    }
                    let row = fields(&value.ty, part)?;
                    (value, row)
                };
                if !row.iter().zip(&target.args).all(|(a, b)| compatible(a, b)) {
                    return Err(dict_error(format!(
                        "展開する行のキーと値を {key}、{data} に揃えてください"
                    ))
                    .at(part.site));
                }
                let k = scope.fresh("dict_spread_key");
                let v = scope.fresh("dict_spread_value");
                let guard = projections::projection_guard(&self.records, scope, key, &k)?;
                let owner = scope.fresh("dict_spread_source");
                let view = if incoming.ty.name == "SortedList" {
                    ".values_view()"
                } else {
                    ""
                };
                lines.push(format!("{{ auto&& {owner} = {}; for (const auto& [{k}, {v}] : {owner}{view}) {{ {guard}{dest}.insert_or_assign({k}, {v}); }} }}",incoming.code));
            } else {
                let [a, b] = part.args.as_slice() else {
                    return Err(unsupported("dict spread entry"));
                };
                let kcode = self.spread_field(scope, a, key, "キー", protected)?;
                let vcode = self.spread_field(scope, b, data, "値", protected)?;
                let k = scope.fresh("dict_spread_key");
                let v = scope.fresh("dict_spread_value");
                let guard = projections::projection_guard(&self.records, scope, key, &k)?;
                lines.push(format!("{{ {} {k} = {kcode}; {guard}{} {v} = {vcode}; {dest}.insert_or_assign(std::move({k}), std::move({v})); }}",cpp(key)?,cpp(data)?));
            }
        }
        lines.push(format!("return {dest};"));
        Ok(Value::new(
            format!("([&]() {{ {} }}())", lines.join(" ")),
            target,
        ))
    }
}
