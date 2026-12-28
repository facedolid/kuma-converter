//! Positional calls to a resolved named Kuma function. The expression visitor
//! handles name lookup, keyword validation and spread expansion separately.
use crate::{
    Diagnostic, Location, Type,
    functions::{Mode, Parameter, Signature},
    infer::Context,
    scope::Scope,
    value::{Value, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

#[derive(Clone, Debug)]
pub struct Argument {
    pub value: Value,
    pub location: Location,
    /// True only for a name node, not a field, subscript, or other lvalue.
    pub is_name: bool,
}

pub(crate) fn reference_mode(value: &Value) -> Mode {
    if value.readonly {
        Mode::Const
    } else {
        Mode::Ref
    }
}

fn identifier(code: &str) -> bool {
    let mut bytes = code.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Use this variant when argument expressions have already been checked.
pub fn invoke(
    scope: &mut Scope,
    signature: &Signature,
    args: Vec<Argument>,
    site: Location,
    protected: &BTreeSet<String>,
) -> Result<Value, Diagnostic> {
    let mut args = args.into_iter();
    invoke_with(
        scope,
        signature,
        args.len(),
        site,
        protected,
        |_, _, _, _| Ok(args.next().expect("arity was checked before evaluation")),
    )
}

/// The callback evaluates an argument with its expected type and the roots
/// protected by previous references. It is never called after an error.
/// Pass the resolved return type in signature.result.
pub fn invoke_with(
    scope: &mut Scope,
    signature: &Signature,
    argc: usize,
    site: Location,
    protected: &BTreeSet<String>,
    evaluate: impl FnMut(&mut Scope, usize, &Type, &BTreeSet<String>) -> Result<Argument, Diagnostic>,
) -> Result<Value, Diagnostic> {
    let values = arguments(scope, signature, argc, site, protected, evaluate)?;
    emit(scope, signature, values, site)
}

// Return inference is allowed to start only after all the arguments have
// passed their checks. Otherwise an earlier argument error could be masked.
pub(crate) fn arguments(
    scope: &mut Scope,
    signature: &Signature,
    argc: usize,
    site: Location,
    protected: &BTreeSet<String>,
    mut evaluate: impl FnMut(
        &mut Scope,
        usize,
        &Type,
        &BTreeSet<String>,
    ) -> Result<Argument, Diagnostic>,
) -> Result<Vec<Value>, Diagnostic> {
    checked_arguments(
        scope,
        signature.params.iter().map(|p| (Some(p), false)),
        argc,
        site,
        protected,
        |scope, i, ty, guarded| evaluate(scope, i, ty.expect("named parameter"), guarded),
    )
}

// Unannotated arrow parameters specialize to each argument's actual type.
// They still participate in left-to-right evaluation under prior borrows.
pub(crate) fn checked_arguments<'p>(
    scope: &mut Scope,
    params: impl ExactSizeIterator<Item = (Option<&'p Parameter>, bool)>,
    argc: usize,
    site: Location,
    protected: &BTreeSet<String>,
    mut evaluate: impl FnMut(
        &mut Scope,
        usize,
        Option<&Type>,
        &BTreeSet<String>,
    ) -> Result<Argument, Diagnostic>,
) -> Result<Vec<Value>, Diagnostic> {
    if params.len() != argc {
        return Err(Diagnostic::new(format!("引数は{}個必要です", params.len())).at(site));
    }
    let mut borrowed = protected.clone();
    let mut mutable = BTreeSet::new();
    let mut values = Vec::with_capacity(argc);
    for (i, (param, reference_pattern)) in params.enumerate() {
        let Argument {
            value,
            location,
            is_name,
        } = evaluate(scope, i, param.map(|p| &p.ty), &borrowed)?;
        // A ref pattern borrows the entire actual with its own mutability.
        // It shares the overlap and stability checks for typed references.
        let inferred = reference_pattern.then(|| Parameter {
            name: String::new(),
            ty: value.ty.clone(),
            mode: reference_mode(&value),
        });
        let Some(param) = param.or(inferred.as_ref()) else {
            if value.ty.name != "function" {
                value.ty.owned(false).map_err(|e| e.at(site))?;
            }
            values.push(value);
            continue;
        };
        if value.ty.name == "function" {
            return Err(Diagnostic::new("型注釈付きの引数には関数値を渡せません").at(location));
        }
        if !(param.ty.name == "lazy_segment_tree" && value.ty.name == "lazy_segment_tree") {
            value.ty.owned(false).map_err(|e| e.at(site))?;
        }
        if param.mode == Mode::Value {
            values.push(
                value
                    .convert(&param.ty, Context::Implicit)
                    .map_err(|e| e.at(location))?,
            );
            continue;
        }
        if value.ty != param.ty {
            return Err(Diagnostic::new("参照引数の型は完全に一致させてください").at(location));
        }
        if param.mode == Mode::Ref {
            // The argument is evaluated under the extended protection above,
            // but writable() itself is checked under the enclosing protection.
            value
                .writable_in(scope, protected)
                .map_err(|e| e.at(location))?;
            if !is_name || !identifier(&value.code) {
                return Err(Diagnostic::new(
                    "変更可能な参照には変数全体を渡してください。要素・フィールド参照は未対応です",
                )
                .at(location));
            }
            if !value.origins.is_disjoint(&borrowed) {
                return Err(
                    Diagnostic::new("同じ所有元を変更可能な参照引数と共有できません").at(location),
                );
            }
            mutable.extend(value.origins.iter().cloned());
        } else if !value.origins.is_disjoint(&mutable) {
            return Err(
                Diagnostic::new("const参照と変更可能な参照の所有元が重複しています").at(location),
            );
        }
        borrowed.extend(value.origins.iter().cloned());
        values.push(value);
    }

    Ok(values)
}

pub(crate) fn emit(
    scope: &mut Scope,
    signature: &Signature,
    values: Vec<Value>,
    site: Location,
) -> Result<Value, Diagnostic> {
    let params = &signature.params;
    let argc = values.len();
    let result = signature
        .result
        .as_ref()
        .ok_or_else(|| unsupported("unresolved function result").at(site))?;
    // Allocate names only after checking all arguments. Materializing a typed
    // local also consumes a vector<bool> proxy before evaluating the next arg.
    let mut code = String::from("([&]() { ");
    let mut args = Vec::with_capacity(argc);
    for (param, value) in params.iter().zip(values) {
        if value.ty.name == "function" {
            continue;
        }
        let ty = value
            .ty
            .cpp()
            .ok_or_else(|| unsupported(&value.ty.to_string()).at(site))?;
        let name = scope.fresh("arg");
        let (prefix, suffix) = match param.mode {
            Mode::Value => ("", ""),
            Mode::Ref => ("", "&"),
            Mode::Const => ("const ", "&"),
        };
        write!(code, "{prefix}{ty}{suffix} {name} = {}; ", value.code).unwrap();
        args.push(if param.mode == Mode::Value {
            format!("std::move({name})")
        } else {
            name
        });
    }
    if result.name != "void" {
        code.push_str("return ");
    }
    write!(code, "({})({}); }}())", signature.code, args.join(", ")).unwrap();
    Ok(Value::new(code, result.clone()))
}
