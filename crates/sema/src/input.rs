//! Pure v2 positional input. Dimensions have already been checked as expressions.
//! The caller handles keyword forms separately (including line and EOF input).
use crate::{
    Diagnostic, Location, Type,
    scope::Scope,
    value::{Value, ordered, quote, unsupported},
};
use std::fmt::Write;

const BAD_BASE: &str = "input の長さ指定または基底型を確認してください";
const BAD_DIM: &str = "input の次元は整数で指定してください";

fn shape(message: &str) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_SHAPE")
}

pub(crate) fn readable(ty: &Type) -> Result<bool, Diagnostic> {
    readable_with_records(ty, &mut unknown_record)
}

fn unknown_record(_: &Type) -> Result<bool, Diagnostic> {
    Err(unsupported("input<record>"))
}

pub(crate) fn readable_with_records(
    ty: &Type,
    record: &mut impl FnMut(&Type) -> Result<bool, Diagnostic>,
) -> Result<bool, Diagnostic> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        ("optional", [elem]) | ("array" | "Point", [elem, _]) => {
            readable_with_records(elem, record)
        }
        ("tuple" | "pair", fields) => {
            for field in fields {
                if !readable_with_records(field, record)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (name, _) if name.starts_with("record:") => record(ty),
        (name, _) => Ok(ty.is_numeric()
            || ty.is_modint()
            || matches!(name, "char" | "string" | "bool" | "bitset")),
    }
}

pub(crate) fn guard(filename: &str, site: Location, expr: &str) -> String {
    guarded("std", filename, site, expr)
}

fn guarded(root: &str, filename: &str, site: Location, expr: &str) -> String {
    let location = quote(&format!(
        "{filename}:{}:{}: input: ",
        site.line, site.column
    ));
    format!(
        "([&]() {{ try {{ return {expr}; }} catch (const {root}::exception& kuma_gen_error) {{ throw {root}::runtime_error({location} + {root}::string(kuma_gen_error.what())); }} }}())"
    )
}

/// Resolve the input shape before evaluating any dimension expressions.
/// Only the enclosing checker can inspect the fields of a declared record.
pub(crate) fn base_type(
    explicit: &[Type],
    rank: usize,
    expected: Option<&Type>,
    mut record: impl FnMut(&Type) -> Result<bool, Diagnostic>,
) -> Result<Type, Diagnostic> {
    if rank > 2 {
        return Err(shape("現在の input は0〜2次元に対応しています"));
    }
    let base = match explicit {
        [] => {
            let Some(mut ty) = expected else {
                return Ok(Type::named("i64"));
            };
            for _ in 0..rank {
                let ("vec", [element]) = (ty.name.as_str(), ty.args.as_slice()) else {
                    return Err(shape("input の次元数と代入先の型が一致しません"));
                };
                ty = element;
            }
            ty.clone()
        }
        [ty] => ty.clone(),
        many => Type::new("tuple", many.to_vec()),
    };
    if !readable_with_records(&base, &mut record)? {
        return Err(shape(BAD_BASE).with_hint(
            "配列には input(n)、行列には input(h, w) のように長さを指定してください。",
        ));
    }
    Ok(base)
}

/// Lower input(), input<T,...>(), input(n), and input(h,w). The explicit
/// parameters win over an expected type. Assignment conversion follows later.
pub fn input_call(
    scope: &mut Scope,
    filename: &str,
    site: Location,
    explicit: &[Type],
    dims: &[Value],
    expected: Option<&Type>,
) -> Result<Value, Diagnostic> {
    if let [ty] = explicit
        && ty.name == "set"
    {
        let validator =
            crate::check::input_set_validator(scope, ty, dims.len()).map_err(|e| e.at(site))?;
        return read_set(scope, filename, site, ty, &dims[0], site, validator);
    }
    let base = base_type(explicit, dims.len(), expected, unknown_record).map_err(|e| e.at(site))?;
    input_with_base(scope, filename, site, base, dims)
}

pub(crate) fn input_with_base(
    scope: &mut Scope,
    filename: &str,
    site: Location,
    base: Type,
    dims: &[Value],
) -> Result<Value, Diagnostic> {
    if dims.iter().any(|d| !d.ty.is_integer()) {
        return Err(Diagnostic::new(BAD_DIM).at(site));
    }
    let cpp = scope
        .storage_type(&base)
        .ok_or_else(|| unsupported(&base.to_string()).at(site))?;
    let result = dims.iter().fold(base, |ty, _| Type::new("vec", vec![ty]));
    let function = ["read", "read_vec", "read_mat"][dims.len()];
    let mut value = ordered(scope, dims, result, |names| {
        let sizes = names
            .iter()
            .map(|name| format!("::kuma_rt::checked_input_dimension({name})"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("kuma_rt::{function}<{cpp}>({sizes})")
    })
    .map_err(|e| e.at(site))?;
    value.code = guarded(scope.standard_root(), filename, site, &value.code);
    Ok(value)
}

/// Input failures point at the call. Only the count type error points at
/// the dimension, whose expression has already been evaluated exactly once.
pub(crate) fn read_set(
    scope: &Scope,
    filename: &str,
    site: Location,
    ty: &Type,
    count: &Value,
    count_site: Location,
    validator: String,
) -> Result<Value, Diagnostic> {
    if !count.ty.is_integer() {
        return Err(
            Diagnostic::new("input<set<T>> の要素数には整数を指定してください").at(count_site),
        );
    }
    let cpp = scope
        .storage_type(ty)
        .ok_or_else(|| unsupported(&ty.to_string()).at(site))?;
    let code = format!(
        "::kuma_rt::read_counted_associative<{cpp}>(::kuma_rt::checked_input_dimension({}){validator})",
        count.code
    );
    Ok(Value::new(
        guarded(scope.standard_root(), filename, site, &code),
        ty.clone(),
    ))
}

/// Lower a multiple-name declaration. Add the declaration's location to errors
/// without a site. Diagnostics on the input call itself already carry its site.
pub fn split_input(
    scope: &mut Scope,
    filename: &str,
    site: Location,
    names: &[&str],
    explicit: &[Type],
    dims: &[Value],
) -> Result<String, Diagnostic> {
    split_arity(names.len(), explicit.len(), dims.len()).map_err(|e| e.at(site))?;
    let shape =
        split_shape(names.len(), explicit, dims.len(), unknown_record).map_err(|e| e.at(site))?;
    lower_split(scope, filename, site, names, shape, dims)
}

/// Check arity before resolving names in the type list or the count.
pub(crate) fn split_arity(names: usize, types: usize, rank: usize) -> Result<(), Diagnostic> {
    if names < 2 {
        return Err(unsupported("split input arity"));
    }
    match rank {
        0 if types > 1 && types != names => Err(Diagnostic::new(
            "inputの型の数と分割宣言の名前の数を揃えてください",
        )
        .with_code("KUMA_SYNTAX")),
        1 if types != names => Err(Diagnostic::new(
            "分割宣言で個数付き input を使うには、変数の数と input<> の型の数を一致させてください",
        )),
        0 | 1 => Ok(()),
        _ => Err(Diagnostic::new(
            "分割宣言では個数・次元付きの input は使えません",
        )),
    }
}

pub(crate) enum SplitShape<'a> {
    Single(Type),
    Columns(&'a [Type]),
}

/// Resolve every fresh field before checking the count expression.
pub(crate) fn split_shape(
    names: usize,
    explicit: &[Type],
    rank: usize,
    mut record: impl FnMut(&Type) -> Result<bool, Diagnostic>,
) -> Result<SplitShape<'_>, Diagnostic> {
    match rank {
        0 => {
            // A single scalar annotation repeats for each name. Compound types
            // keep their own fields. Some parsers already repeat the scalar.
            let repeated;
            let types = match explicit {
                [] => {
                    repeated = vec![Type::named("i64"); names];
                    &repeated
                }
                [t] if t.is_numeric() || matches!(t.name.as_str(), "char" | "string" | "bool") => {
                    repeated = vec![t.clone(); names];
                    &repeated
                }
                other => other,
            };
            base_type(types, 0, None, record).map(SplitShape::Single)
        }
        _ => {
            for ty in explicit {
                if !readable_with_records(ty, &mut record)? {
                    return Err(shape(BAD_BASE));
                }
            }
            Ok(SplitShape::Columns(explicit))
        }
    }
}

pub(crate) fn lower_split(
    scope: &mut Scope,
    filename: &str,
    site: Location,
    names: &[&str],
    shape: SplitShape<'_>,
    dims: &[Value],
) -> Result<String, Diagnostic> {
    match (shape, dims) {
        (SplitShape::Single(base), []) => {
            input_with_base(scope, filename, site, base, dims)?.declare(scope, names, None, false)
        }
        (SplitShape::Columns(explicit), [count]) => {
            let root = scope.standard_root();
            let mut elements = Vec::with_capacity(names.len());
            for ty in explicit {
                elements.push(
                    scope
                        .storage_type(ty)
                        .ok_or_else(|| unsupported(&ty.to_string()).at(site))?,
                );
            }
            if !count.ty.is_integer() {
                return Err(Diagnostic::new(BAD_DIM).at(site));
            }
            let count_ty = count
                .ty
                .cpp()
                .ok_or_else(|| unsupported("input count type").at(site))?;
            let n = scope.fresh("input_count");
            let mut stmt = format!("{count_ty} {n} = {}; ", count.code);
            let mut bindings = Vec::new();
            let mut vectors = Vec::new();
            for ((name, ty), elem) in names.iter().zip(explicit).zip(&elements) {
                let bound = scope
                    .bind(name, Type::new("vec", vec![ty.clone()]))?
                    .code
                    .clone();
                let vector = format!("{root}::vector<{elem}>");
                write!(stmt, "{vector} {bound}; ").unwrap();
                bindings.push(bound);
                vectors.push(vector);
            }
            let mut body = format!(
                "[&]() -> {root}::tuple<{}> {{ const int kuma_gen_limit = kuma_rt::checked_input_dimension({n}); ",
                vectors.join(", ")
            );
            let mut columns = Vec::new();
            for (i, vector) in vectors.iter().enumerate() {
                let col = scope.fresh(&format!("input_col_{i}"));
                write!(body, "{vector} {col}; {col}.reserve(kuma_gen_limit); ").unwrap();
                columns.push(col);
            }
            body.push_str("for (int kuma_gen_i = 0; kuma_gen_i < kuma_gen_limit; ++kuma_gen_i) { ");
            for (col, elem) in columns.iter().zip(elements) {
                write!(body, "{col}.push_back(kuma_rt::read<{elem}>()); ").unwrap();
            }
            let moves = columns
                .iter()
                .map(|col| format!("{root}::move({col})"))
                .collect::<Vec<_>>()
                .join(", ");
            write!(body, "}} return {root}::make_tuple({moves}); }}()").unwrap();
            write!(
                stmt,
                "{root}::tie({}) = {};",
                bindings.join(", "),
                guarded(root, filename, site, &body)
            )
            .unwrap();
            Ok(stmt)
        }
        _ => Err(unsupported("split input rank").at(site)),
    }
}
