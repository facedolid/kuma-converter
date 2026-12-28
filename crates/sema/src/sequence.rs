//! Ordinary subscript reads after the receiver and index have been checked.
//! The expression visitor protects the receiver's origins during index checking.
//! Iterator and dictionary access require additional mutation/borrow handling.
use crate::{
    Diagnostic, Type,
    scope::Scope,
    value::{Value, unsupported},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexRead {
    pub value: Value,
    /// Add RuntimeFeature.STOCK_INDEX to the enclosing translation unit.
    pub stock_index: bool,
    /// Propagate this distinction to later borrow and mutation checks.
    pub vector_slot: bool,
}

pub fn index(scope: &mut Scope, sequence: Value, index: Value) -> Result<IndexRead, Diagnostic> {
    let kind = sequence.ty.name.as_str();
    match kind {
        "tuple" | "pair" => {
            return Ok(IndexRead {
                value: sequence.tuple_index(scope, &index, false)?,
                stock_index: false,
                vector_slot: false,
            });
        }
        "dict"
        | "unordered_map"
        | "graph"
        | "coordinate_compressor"
        | "iterator"
        | "const_iterator"
        | "reverse_iterator"
        | "const_reverse_iterator" => {
            return Err(unsupported(&format!("{}[...]", sequence.ty)));
        }
        "matrix" | "SortedList" | "windows_view" | "window_row" => {
            return copied_index(scope, &sequence, &index);
        }
        "bitset" => {
            if !matches!(index.ty.name.as_str(), "i32" | "i64") {
                return Err(Diagnostic::new("bitset の添字は整数にしてください"));
            }
        }
        "vec" | "array" | "string" | "deque" | "Point" if index.ty.is_integer() => {}
        _ => {
            return Err(Diagnostic::new(
                "添字には配列・固定長配列・文字列・deque・Point と整数を使ってください",
            )
            .with_hint(format!(
                "添字を付ける対象の型は {}、添字の型は {} です。",
                sequence.ty, index.ty
            )));
        }
    }

    let bitset = kind == "bitset";
    let target = if bitset {
        Type::named("bool")
    } else {
        sequence
            .ty
            .loop_element()
            .map_err(|_| unsupported(&sequence.ty.to_string()))?
    };
    // Keep checked_index's reference (including proxy types) only for an
    // lvalue receiver. A temporary container dies at the end of this lambda.
    let ret = if sequence.lvalue {
        "decltype(auto)".to_owned()
    } else {
        target
            .cpp()
            .ok_or_else(|| unsupported(&target.to_string()))?
    };
    let owner = scope.fresh(if bitset { "bitset" } else { "tmp" });
    let position = scope.fresh(if bitset { "bitset_index" } else { "tmp" });
    let guard = if kind == "Point" && matches!(index.ty.name.as_str(), "i32" | "i64" | "i128") {
        format!(r#"if ({position} < 0) throw std::out_of_range("Point index out of range"); "#)
    } else {
        String::new()
    };
    let get = if bitset {
        format!("{owner}[{position}]")
    } else {
        format!("kuma_rt::checked_index({owner}, {position})")
    };
    let code = format!(
        "([&]() -> {ret} {{ auto&& {owner} = {}; auto {position} = {}; {guard}return {get}; }}())",
        sequence.code, index.code
    );
    let mut value = Value::new(code, target);
    value.lvalue = sequence.lvalue;
    value.readonly = sequence.readonly;
    if sequence.lvalue {
        value.origins = sequence.origins;
        value.iterator_owner = sequence.iterator_owner;
    }
    Ok(IndexRead {
        value,
        stock_index: matches!(kind, "vec" | "array" | "string" | "Point"),
        vector_slot: kind == "vec",
    })
}

/// These subscripts always produce independent values, even for an lvalue.
fn copied_index(
    scope: &mut Scope,
    sequence: &Value,
    index: &Value,
) -> Result<IndexRead, Diagnostic> {
    let kind = sequence.ty.name.as_str();
    if !index.ty.is_integer() {
        return Err(Diagnostic::new(match kind {
            "matrix" => "matrix の行添字には整数を使ってください",
            "SortedList" => "SortedListの添字は整数にしてください",
            _ => "windows の添字は整数にしてください",
        }));
    }
    let target = sequence
        .ty
        .loop_element()
        .map_err(|_| unsupported(&sequence.ty.to_string()))?;
    let windows = matches!(kind, "windows_view" | "window_row");
    let cpp = if windows {
        target
            .cpp()
            .ok_or_else(|| unsupported(&target.to_string()))?
    } else {
        String::new()
    };
    let owner = scope.fresh("tmp");
    let position = scope.fresh("tmp");
    let get = match kind {
        "matrix" => format!("kuma_rt::checked_index({owner}.values, {position})"),
        "SortedList" => format!("{owner}[{position}]"),
        _ => format!("static_cast<{cpp}>(kuma_rt::checked_index({owner}, {position}))"),
    };
    let code = format!(
        "([&]() {{ auto&& {owner} = {}; auto&& {position} = {}; return {get}; }}())",
        sequence.code, index.code
    );
    Ok(IndexRead {
        value: Value::new(code, target),
        stock_index: windows,
        vector_slot: false,
    })
}
