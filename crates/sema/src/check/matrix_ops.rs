//! Checked matrix arithmetic and elimination. Arithmetic snapshots both
//! operands; elimination borrows its inputs and materializes other row views.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::{ordered_keys, source_type},
    graph::{cpp, vector},
    utility::{declared_type, empty_array},
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const LINEAR: &str = "linear_system_result";
const GAUSS: &str = "gauss_jordan_result";
const SHAPED: &str = "shaped_gauss_jordan_result";

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = node.kind
    else {
        return false;
    };
    if !method {
        return scope.find(name).is_none()
            && matches!(
                name,
                "matrix_rank"
                    | "matrix_determinant"
                    | "matrix_inverse"
                    | "gauss_jordan"
                    | "solve_linear_system"
            );
    }
    matches!(name, "has_solution" | "unique")
        && node.args.first().is_some_and(|owner| {
            declared_type(scope, owner).is_some_and(|ty| ty.name == LINEAR)
                || matches!(
                    owner.kind,
                    E::Call {
                        name: "solve_linear_system",
                        method: false,
                        ..
                    } | E::KeywordCall {
                        name: "solve_linear_system",
                        method: false,
                        ..
                    }
                )
        })
}

pub(super) fn result(ty: &Type) -> bool {
    matches!(ty.name.as_str(), LINEAR | GAUSS | SHAPED)
}

pub(super) fn field(owner: Value, name: &str) -> Result<Value> {
    let item = &owner.ty.args[0];
    let ty = match (owner.ty.name.as_str(), name) {
        (LINEAR | GAUSS | SHAPED, "rank") => Type::named("i32"),
        (GAUSS | SHAPED, "pivot_columns") => vector(Type::named("i32")),
        (SHAPED, "reduced") => Type::new("matrix", vec![item.clone()]),
        (GAUSS, "reduced") | (LINEAR, "nullspace_basis") => vector(vector(item.clone())),
        (LINEAR, "consistent") => Type::named("bool"),
        (LINEAR, "particular") => vector(item.clone()),
        _ => {
            return Err(Diagnostic::new(format!(
                "{} のフィールドがありません: {name}",
                owner.ty
            )));
        }
    };
    Ok(Value::new(
        format!("static_cast<{}>(({}).{name})", cpp(&ty)?, owner.code),
        ty,
    ))
}

fn checked(values: &[Value], names: &[String], call: String) -> String {
    fn dynamic(ty: &Type) -> bool {
        ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
    }
    let checks = values
        .iter()
        .zip(names)
        .filter(|(v, _)| dynamic(&v.ty))
        .map(|(_, name)| format!("::kuma_rt::validate_current_modints({name}); "))
        .collect::<String>();
    if checks.is_empty() {
        call
    } else {
        format!("([&]() {{ {checks}return {call}; }}())")
    }
}

pub(crate) fn negate(scope: &mut Scope, value: Value) -> Result<Value> {
    let item = &value.ty.args[0];
    let ty = cpp(item)?;
    if matches!(item.name.as_str(), "u32" | "u64" | "u128") {
        scope.effects.header_features.insert(HeaderFeature::Matrix);
        let result = value.ty.clone();
        return ordered_with_borrow(scope, &[value], result, true, |names| {
            let a = &names[0];
            format!(
                "::ac_detail::matrix::kuma_shaped_matrix_add<true>(::ac_detail::matrix::make_kuma_matrix<{ty}>({a}.rows, {a}.cols), {a})"
            )
        });
    }
    let minus_one = Value::new(format!("static_cast<{ty}>(-1)"), item.clone());
    binary(scope, "*", value, minus_one)
}

pub(crate) fn binary(scope: &mut Scope, op: &str, left: Value, right: Value) -> Result<Value> {
    let first = left.ty.name == "matrix";
    let (matrix, other) = if first { (left, right) } else { (right, left) };
    let element = matrix.ty.args[0].clone();
    if !element.is_numeric() && !element.is_modint() {
        return Err(Diagnostic::new(
            "行列の演算には数値またはmodintを使ってください",
        ));
    }
    if other.ty.name == "matrix" && matches!(op, "+" | "-" | "*") {
        return super::dispatch_library::matrix_binary(scope, op, matrix, other);
    }
    let column = op == "*" && first && source_type(&other.ty);
    let (result, routine, other) = if column {
        if other.ty.loop_element()? != element {
            return Err(Diagnostic::new("行列とベクトルの要素型を揃えてください"));
        }
        (vector(element.clone()), "matrix_vector_product", other)
    } else if op == "*" || op == "/" && first && other.ty.name != "matrix" {
        (
            matrix.ty.clone(),
            if op == "/" {
                "matrix_scale<true>"
            } else {
                "matrix_scale<false>"
            },
            other.convert(&element, Context::Implicit)?,
        )
    } else {
        let (a, b) = if first {
            (&matrix.ty, &other.ty)
        } else {
            (&other.ty, &matrix.ty)
        };
        return Err(Diagnostic::new(format!(
            "演算 {op} に {a} と {b} は使えません"
        )));
    };
    let copy = column && result != other.ty;
    let operands = if first {
        [matrix, other]
    } else {
        [other, matrix]
    };
    let ty = cpp(&element)?;
    scope.effects.header_features.insert(HeaderFeature::Matrix);
    ordered_keys(scope, &operands, result, false, |scope, names| {
        let a = &names[usize::from(!first)];
        let mut b = names[usize::from(first)].clone();
        let mut prepare = String::new();
        if copy {
            let count = scope.fresh("column_size");
            let column = scope.fresh("column");
            prepare = format!(
                "const auto {count} = ::kuma_rt::bounded_sequence_length({b}, static_cast<::i128>({a}.cols) + 1); if ({count} != {a}.cols) throw std::invalid_argument(\"matrix: incompatible vector size\"); const auto& {column} = ::kuma_rt::sequence_as_vector<{ty}>({b}, {count}); "
            );
            b = column;
        }
        let mut call = format!("::ac_detail::matrix::kuma_shaped_{routine}({a}, {b})");
        if op == "/" && element.is_modint() {
            let guard = super::modint::unit_check(&element, &b, "division by zero");
            if !guard.is_empty() {
                call = format!("([&]() {{ {guard} return {call}; }}())");
            }
        }
        if copy {
            let call = checked(&operands, &[a.clone(), b], call);
            format!("([&]() {{ {prepare}return {call}; }}())")
        } else {
            checked(&operands, names, call)
        }
    })
}

// Materialization follows evaluation of the input arguments and therefore
// allocates its own local names only inside the ordered expression.
fn copy_rows(
    scope: &mut Scope,
    source: &str,
    sorted_outer: bool,
    sorted_row: bool,
    item: &str,
) -> String {
    let owner = scope.fresh("tmp");
    let rows = scope.fresh("rows");
    let row = scope.fresh("row");
    let height = scope.fresh("height");
    let width = scope.fresh("width");
    let outer = if sorted_outer {
        format!("{owner}.values_view()")
    } else {
        owner.clone()
    };
    let cells = if sorted_row {
        format!("{row}.values_view()")
    } else {
        row.clone()
    };
    format!(
        "([&]() {{ auto&& {owner} = {source}; return ([&]() {{ std::vector<std::vector<{item}>> {rows}; \
        const auto {height} = ::kuma_rt::acl_sequence_length({owner}); \
        if ({height} > std::numeric_limits<int>::max()) throw std::length_error(\"matrix: dimensions exceed INT_MAX\"); \
        {rows}.reserve(static_cast<std::size_t>({height})); \
        for (const auto& {row} : {outer}) {{ const auto {width} = ::kuma_rt::acl_sequence_length({row}); \
        if ({width} > std::numeric_limits<int>::max()) throw std::length_error(\"matrix: dimensions exceed INT_MAX\"); \
        if (!{rows}.empty() && {width} != {rows}.front().size()) throw std::invalid_argument(\"Matrix: rows must have the same length\"); \
        {rows}.emplace_back(::kuma_rt::sequence_as_vector<{item}>({cells}, {width})); }} return {rows}; }}()); }}())"
    )
}

impl Checker<'_> {
    pub(super) fn matrix_ops(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, typed, kwargs) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty(), &[][..]),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (*name, *method, false, keywords.as_slice()),
            E::TypedOptions { name, method, .. } => (*name, *method, true, &[][..]),
            _ => return Err(unsupported("matrix elimination")),
        };
        let args = &node.args;
        if method {
            let owner = self.receiver_with_probes(
                scope,
                node,
                &args[0],
                protected,
                u64::from(name == "unique"),
            )?;
            if owner.ty.name != LINEAR {
                return Err(unsupported(name));
            }
            if args.len() != 1 || typed || !kwargs.is_empty() {
                return Err(Diagnostic::new(format!("{name}() は引数を取りません")));
            }
            return Ok(Value::new(
                format!("({}).{name}()", owner.code),
                Type::named("bool"),
            ));
        }
        let gaussian = name == "gauss_jordan";
        let solve = name == "solve_linear_system";
        let needed = if solve { 2 } else { 1 };
        let keys: &[&str] = if gaussian {
            &["coefficient_columns", "eps"]
        } else {
            &["eps"]
        };
        let invalid = || Diagnostic::new(format!("{name} の配列とオプションを確認してください"));
        if typed || !(needed..=needed + keys.len()).contains(&args.len()) {
            return Err(invalid());
        }
        let mut options = keys
            .iter()
            .copied()
            .zip(&args[needed..])
            .collect::<Vec<_>>();
        for (key, arg) in kwargs {
            if !keys.contains(key) || options.iter().any(|(k, _)| k == key) {
                return Err(invalid());
            }
            options.push((*key, arg));
        }
        let field_only = !matches!(name, "matrix_rank" | "matrix_determinant");
        let input = &args[0];
        let empty = matches!(input.kind, E::Array) && input.args.iter().all(empty_array);
        let default = vector(vector(Type::named(if field_only { "f64" } else { "i64" })));
        let matrix = self.expr(scope, input, empty.then_some(&default), protected)?;
        let shaped = matrix.ty.name == "matrix";
        let bad_item = || {
            Diagnostic::new(format!(
                "{name} には対応する数値型の行の列または matrix を渡してください"
            ))
            .at(input.site)
        };
        let mut sorted_row = false;
        let element = if shaped {
            matrix.ty.args[0].clone()
        } else {
            if !source_type(&matrix.ty) {
                return Err(bad_item());
            }
            let row = matrix.ty.loop_element()?;
            if !source_type(&row) {
                return Err(bad_item());
            }
            sorted_row = row.name == "SortedList";
            row.loop_element()?
        };
        if !(matches!(element.name.as_str(), "f64" | "ld")
            || element.is_modint()
            || !field_only && element.is_integer())
        {
            return Err(bad_item());
        }
        if element
            .modulus()
            .is_some_and(|m| !crate::annotation::prime(m))
        {
            return Err(
                Diagnostic::new(format!("{name} のmodintには素数法を使ってください"))
                    .at(input.site),
            );
        }
        let row = vector(element.clone());
        let canonical = vector(row.clone());
        let copy = !shaped && matrix.ty != canonical;
        let sorted_outer = matrix.ty.name == "SortedList";
        let result = match name {
            "gauss_jordan" => Type::new(if shaped { SHAPED } else { GAUSS }, vec![element.clone()]),
            "solve_linear_system" => Type::new(LINEAR, vec![element.clone()]),
            "matrix_inverse" => Type::new(
                "pair",
                vec![
                    Type::named("bool"),
                    if shaped { matrix.ty.clone() } else { canonical },
                ],
            ),
            "matrix_rank" => Type::named("i32"),
            _ => element.clone(),
        };
        let mut guarded = protected.clone();
        guarded.extend(matrix.origins.iter().cloned());
        let mut values = vec![matrix];
        if solve {
            let rhs = self.expr(scope, &args[1], Some(&row), &guarded)?;
            if !source_type(&rhs.ty) || rhs.ty.loop_element()? != element {
                return Err(
                    Diagnostic::new("右辺は行列と同じ要素型の列にしてください").at(args[1].site)
                );
            }
            guarded.extend(rhs.origins.iter().cloned());
            values.push(rhs);
        }
        for &(key, arg) in &options {
            let item = self.expr(scope, arg, None, &guarded)?;
            let cols = key == "coefficient_columns";
            if !item.ty.is_integer() && (cols || !item.ty.is_numeric()) {
                return Err(Diagnostic::new(format!("{key} の型を確認してください")).at(arg.site));
            }
            let target = if cols { item.ty } else { Type::named("ld") };
            values.push(Value::new(
                format!("static_cast<{}>({})", cpp(&target)?, item.code),
                target,
            ));
        }
        let unsigned = matches!(element.name.as_str(), "u32" | "u64" | "u128");
        let ty = cpp(&element)?;
        let prefix = if unsigned { "kuma_unsigned_" } else { "kuma_" };
        scope
            .effects
            .header_features
            .insert(HeaderFeature::MatrixElimination);
        if unsigned {
            scope
                .effects
                .header_features
                .insert(HeaderFeature::UnsignedElimination);
        }
        ordered_keys(scope, &values, result, true, |scope, names| {
            let mut call_args = names[..needed].to_vec();
            let mut prepare = String::new();
            if copy {
                let copied = scope.fresh("coefficient_matrix");
                let rows = copy_rows(scope, &names[0], sorted_outer, sorted_row, &ty);
                prepare.push_str(&format!("const auto {copied} = {rows}; "));
                call_args[0] = copied;
            }
            if solve && values[1].ty != row {
                let rhs = scope.fresh("rhs");
                let count = scope.fresh("rhs_count");
                let source = &names[1];
                let matrix = &call_args[0];
                prepare.push_str(&format!("const auto {count} = ::kuma_rt::bounded_sequence_length({source}, static_cast<::i128>({matrix}.size()) + 1); \
                    if ({count} != {matrix}.size()) throw std::invalid_argument(\"solve_linear_system: rhs size must equal row count\"); \
                    const auto& {rhs} = ::kuma_rt::sequence_as_vector<{ty}>({source}, {count}); "));
                call_args[1] = rhs;
            }
            let option = |key: &str, default: &str| {
                options
                    .iter()
                    .position(|(k, _)| *k == key)
                    .map_or_else(|| default.to_owned(), |i| names[needed + i].clone())
            };
            if gaussian {
                call_args.push(option("coefficient_columns", "-1LL"));
            }
            call_args.push(option("eps", "::EPS"));
            let mut call = format!(
                "::ac_detail::matrix::{prefix}{name}<{ty}>({})",
                call_args.join(", ")
            );
            if element.name == "dynamic_modint" {
                call = format!(
                    "([&]() {{ if (!::atcoder::internal::is_prime_constexpr({ty}{{}}.mod())) throw std::domain_error(\"{name}: current modulus must be prime\"); return {call}; }}())"
                );
            }
            if prepare.is_empty() {
                checked(&values, names, call)
            } else {
                let call = checked(&values[..needed], &call_args, call);
                format!("([&]() {{ {prepare}return {call}; }}())")
            }
        })
    }
}
