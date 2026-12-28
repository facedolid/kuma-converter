//! Dimension-based matrix construction and methods on shaped matrices.
//! The integration dispatch owns numeric row conversion, get and binary operations.
use super::{Checker, HeaderFeature, Result, dictionary::ordered_keys, utility::snapshot};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

pub(super) fn matrix_receiver(scope: &Scope, node: &Expr<'_>) -> bool {
    match node.kind {
        E::Name(_) | E::Resolved(_) | E::Index => {
            super::utility::declared_type(scope, node).is_some_and(|ty| ty.name == "matrix")
        }
        E::Call {
            name: "value" | "value_or",
            method: true,
            ..
        } => node
            .args
            .first()
            .and_then(|o| super::utility::declared_type(scope, o))
            .is_some_and(|ty| {
                ty.name == "optional" && ty.args.first().is_some_and(|inner| inner.name == "matrix")
            }),
        E::Call {
            name: name @ ("matrix" | "matrix_identity"),
            method: false,
            ..
        } => scope.find(name).is_none(),
        E::Call {
            name: name @ ("matrix_product" | "matrix_power" | "matrix_power_sum" | "transpose"),
            method: false,
            ..
        } => {
            scope.find(name).is_none()
                && node
                    .args
                    .first()
                    .is_some_and(|arg| matrix_receiver(scope, arg))
        }
        E::Call {
            name: "transposed" | "pow",
            method: true,
            ..
        }
        | E::Unary("-")
        | E::Binary("+" | "-" | "/") => node
            .args
            .first()
            .is_some_and(|arg| matrix_receiver(scope, arg)),
        E::Binary("*") => {
            let [left, right] = node.args.as_slice() else {
                return false;
            };
            // Scalar multiplication preserves shape in either order. A
            // matrix-vector product instead goes through the sequence APIs.
            matrix_receiver(scope, right)
                || (matrix_receiver(scope, left)
                    && !matches!(right.kind, E::Array)
                    && !super::utility::declared_type(scope, right)
                        .is_some_and(super::dictionary::source_type))
        }
        _ => false,
    }
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method, invalid) = match &node.kind {
        E::Call {
            name,
            method,
            types,
        } => (*name, *method, types.len() > 1),
        E::KeywordCall { name, method, .. } => (*name, *method, true),
        _ => return false,
    };
    if method {
        return matches!(
            name,
            "at" | "set"
                | "size"
                | "empty"
                | "values"
                | "row_count"
                | "column_count"
                | "diagonal_sum"
                | "transposed"
        ) && node
            .args
            .first()
            .is_some_and(|arg| matrix_receiver(scope, arg));
    }
    if let Some(symbol) = scope.find(name) {
        return symbol.ty.name == "matrix";
    }
    name == "matrix"
        && (invalid
            || node.args.len() >= 2
            || node
                .args
                .first()
                .is_some_and(|arg| matrix_receiver(scope, arg)))
}

impl Checker<'_> {
    pub(super) fn matrix(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, Some(types.as_slice())),
            E::KeywordCall { name, method, .. } => (*name, *method, None),
            _ => return Err(unsupported("matrix call")),
        };
        if !method && name == "matrix" && scope.find(name).is_none() {
            let Some(types) = types.filter(|t| t.len() <= 1 && node.args.len() <= 3) else {
                return Err(Diagnostic::new(
                    "matrix<T>([配列 または 行数, 列数[, 初期値]]) と書いてください",
                ));
            };
            let explicit = types
                .first()
                .map(|raw| parse_type_with_records(raw, self.records.names()))
                .transpose()?;
            if let Some(ty) = &explicit {
                scope.effects.annotation(ty);
            }
            let element =
                explicit.or_else(|| hint.filter(|t| t.name == "matrix")?.args.first().cloned());
            scope.effects.uses_matrix_value = true;
            return self.matrix_init(scope, &node.args, element, protected);
        }
        let (name, owner, args) = if method {
            let Some((source, args)) = node.args.split_first() else {
                return Err(unsupported("matrix receiver"));
            };
            // Earlier collection candidates probe these receivers once.
            let probes = u64::from(matches!(name, "size" | "empty" | "at"));
            let value = self.receiver_with_probes(scope, node, source, protected, probes)?;
            (name, value, args)
        } else {
            // A named matrix m(i,j) is the same read as m.at(i,j).
            scope.record_use(name, node.site);
            ("at", Value::name(scope, name)?, node.args.as_slice())
        };
        let [element] = owner.ty.args.as_slice() else {
            return Err(unsupported("matrix receiver"));
        };
        if owner.ty.name != "matrix" {
            return Err(unsupported(name));
        }
        let element = element.clone();
        let arity = match name {
            "set" => 3,
            "at" => 2,
            _ => 0,
        };
        if args.len() != arity || !types.is_some_and(|t| t.is_empty()) {
            return Err(Diagnostic::new(format!(
                "matrix の {name} の引数を確認してください"
            )));
        }
        if arity != 0 {
            return self.matrix_cell_call(scope, owner, args, &element, protected);
        }
        let ty = match name {
            "values" => Type::new("vec", vec![Type::new("vec", vec![element])]),
            "empty" => Type::named("bool"),
            "size" => Type::named("i64"),
            "row_count" | "column_count" => Type::named("i32"),
            "transposed" => owner.ty.clone(),
            "diagonal_sum" => {
                if !element.is_numeric() && !element.is_modint() {
                    return Err(Diagnostic::new(
                        "diagonal_sum の要素には数値またはmodintを使ってください",
                    ));
                }
                scope.effects.header_features.insert(HeaderFeature::Matrix);
                element
            }
            _ => return Err(unsupported(name)),
        };
        let target = cpp(&ty)?;
        let dynamic = ty.name == "dynamic_modint";
        ordered_with_borrow(scope, &[owner], ty, true, |names| {
            let m = &names[0];
            match name {
                "values" => format!("{m}.values"),
                "transposed" => format!("::ac_detail::matrix::kuma_shaped_transpose({m})"),
                "diagonal_sum" => checked(
                    dynamic,
                    m,
                    format!("::ac_detail::matrix::kuma_shaped_matrix_trace({m})"),
                ),
                _ => format!("static_cast<{target}>({m}.{name}())"),
            }
        })
    }

    pub(super) fn direct_matrix(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        braced: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        scope.effects.uses_matrix_value = true;
        let item = Some(ty.args[0].clone());
        if !braced {
            if node.args.len() > 3 {
                return Err(Diagnostic::new(
                    "matrix<T>([配列 または 行数, 列数[, 初期値]]) と書いてください",
                ));
            }
            return self.matrix_init(scope, &node.args, item, protected);
        }
        let row = Type::new("vec", ty.args.clone());
        let copy = (node.args.len() == 1).then_some(ty);
        let mut values = Vec::new();
        for arg in &node.args {
            let value = self.expr_with_copy(scope, arg, Some(&row), copy, protected)?;
            if copy == Some(&value.ty) {
                return self.matrix_init(
                    scope,
                    &[super::reference::resolved(arg.site, value)],
                    item,
                    protected,
                );
            }
            values.push(value);
        }
        let rows = Value::array(scope, values, Some(&Type::new("vec", vec![row])))?;
        self.matrix_rows(
            scope,
            Some(&super::reference::resolved(node.site, rows)),
            item,
            false,
            protected,
        )
    }

    pub(super) fn matrix_init(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        mut element: Option<Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let [arg] = args {
            let copy = element
                .as_ref()
                .map(|t| Type::new("matrix", vec![t.clone()]));
            let rows = element
                .as_ref()
                .map(|t| Type::new("vec", vec![Type::new("vec", vec![t.clone()])]));
            let value = self.expr_with_copy(scope, arg, rows.as_ref(), copy.as_ref(), protected)?;
            if value.ty.name != "matrix" {
                return self.matrix_rows(
                    scope,
                    Some(&super::reference::resolved(arg.site, value)),
                    element,
                    false,
                    protected,
                );
            }
            let item = &value.ty.args[0];
            if element.as_ref().is_some_and(|e| e != item) {
                return Err(Diagnostic::new("matrix の型引数と要素型を揃えてください").at(arg.site));
            }
            let dynamic = self.matrix_element(item)?;
            let ty = value.ty.clone();
            let target = cpp(&ty)?;
            return ordered_with_borrow(scope, &[value], ty, true, |names| {
                let m = &names[0];
                checked(
                    dynamic,
                    m,
                    format!("{target}(std::forward<decltype({m})>({m}))"),
                )
            });
        }
        let [rows, cols, rest @ ..] = args else {
            return Err(unsupported("matrix dimensions"));
        };
        let mut args = vec![
            self.expr(scope, rows, None, protected)?,
            self.expr(scope, cols, None, protected)?,
        ];
        if args.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(
                "matrix の行数と列数には整数を使ってください",
            ));
        }
        if let [fill] = rest {
            let value = self.expr(scope, fill, element.as_ref(), protected)?;
            let ty = element.get_or_insert_with(|| value.ty.clone());
            args.push(
                value
                    .convert(ty, Context::Implicit)
                    .map_err(|e| e.at(fill.site))?,
            );
        }
        let element = element.unwrap_or_else(|| Type::named("i64"));
        let dynamic = self.matrix_element(&element)?;
        let item = cpp(&element)?;
        let ty = Type::new("matrix", vec![element]);
        snapshots(scope, &args, ty, |ns| {
            let call = format!(
                "::ac_detail::matrix::make_kuma_matrix<{item}>({})",
                ns.join(", ")
            );
            match ns.get(2) {
                Some(fill) => checked(dynamic, fill, call),
                None => call,
            }
        })
    }

    // Validate nested owned values and find dynamic moduli behind record fields.
    pub(super) fn matrix_element(&self, element: &Type) -> Result<bool> {
        let invalid = || Diagnostic::new("matrix の要素型には対応する所有値を使ってください");
        let mut pending = vec![element];
        let mut seen = BTreeSet::new();
        let mut dynamic = false;
        while let Some(ty) = pending.pop() {
            match ty.name.as_str() {
                "dynamic_modint" => dynamic = true,
                "bool" | "char" | "string" => {}
                _ if ty.is_numeric() || ty.is_modint() => {}
                "array" => pending.push(&ty.args[0]),
                "pair" | "tuple" | "optional" | "vec" | "deque" | "list" | "set" | "dict"
                | "multiset" | "multimap" | "unordered_set" | "unordered_multiset"
                | "unordered_map" | "unordered_multimap" => pending.extend(&ty.args),
                name if name.starts_with("record:") => {
                    if seen.insert(name) {
                        let fields = &self.records.get(&name[7..])?.fields;
                        if fields.is_empty() {
                            return Err(invalid());
                        }
                        pending.extend(fields.iter().map(|field| &field.ty));
                    }
                }
                _ => return Err(invalid()),
            }
        }
        Ok(dynamic)
    }

    // For a write the enclosing assignment owns the resulting lvalue. A
    // reference also preserves the matrix's live iterator lineage.
    pub(super) fn matrix_cell(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        owner: Value,
        protected: &BTreeSet<String>,
        reference: bool,
    ) -> Result<Value> {
        let ("matrix", [element]) = (owner.ty.name.as_str(), owner.ty.args.as_slice()) else {
            return Err(unsupported("matrix cell"));
        };
        if reference && element.name == "bool" {
            return Err(Diagnostic::new("matrix<bool> のセルは参照に束縛できません")
                .with_code("KUMA_BORROW")
                .at(node.site));
        }
        let args = match &node.kind {
            E::Invoke { named: false } => node.args.get(1..).unwrap_or_default(),
            E::Call { method, types, .. } if types.is_empty() => {
                node.args.get(usize::from(*method)..).unwrap_or_default()
            }
            _ => &[],
        };
        let [row, col] = args else {
            return Err(Diagnostic::new("matrix の at の引数を確認してください").at(node.site));
        };
        if !reference {
            owner
                .writable_in(scope, protected)
                .map_err(|e| e.at(node.site))?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let row_value = self.matrix_index(scope, row, &guarded)?;
        let col_value = self.matrix_index(scope, col, &guarded)?;
        scope.effects.add("STOCK_VECTOR_INDEX");
        let m = scope.fresh("matrix");
        let r = scope.fresh("row");
        let c = scope.fresh("column");
        let (bounds, access) = cell_access(scope, &m, &r, &c);
        let code = format!(
            "([&]() -> decltype(auto) {{ auto& {m} = {}; const auto {r} = {}; const auto {c} = {}; {bounds}return {access}; }}())",
            owner.code, row_value.code, col_value.code
        );
        Ok(Value {
            lvalue: true,
            readonly: owner.readonly,
            iterator_owner: reference.then(|| owner.iterator_origin()),
            origins: owner.origins,
            ..Value::new(code, element.clone())
        })
    }

    fn matrix_index(
        &mut self,
        scope: &mut Scope,
        index: &Expr<'_>,
        guarded: &BTreeSet<String>,
    ) -> Result<Value> {
        let value = self.expr(scope, index, None, guarded)?;
        if !value.ty.is_integer() {
            return Err(Diagnostic::new("matrix の添字には整数を使ってください").at(index.site));
        }
        snapshot(value)
    }

    pub(super) fn matrix_cell_call(
        &mut self,
        scope: &mut Scope,
        owner: Value,
        args: &[Expr<'_>],
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let write = args.len() == 3;
        if write {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        let mut values = vec![owner];
        for index in &args[..2] {
            values.push(self.matrix_index(scope, index, &guarded)?);
        }
        let dynamic = if let Some(arg) = args.get(2) {
            let value = self.expr(scope, arg, Some(element), &guarded)?;
            values.push(
                value
                    .convert(element, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?,
            );
            self.matrix_element(element)?
        } else {
            false
        };
        let ty = if write {
            Type::named("void")
        } else {
            element.clone()
        };
        let item = cpp(element)?;
        scope.effects.add("STOCK_VECTOR_INDEX");
        ordered_keys(scope, &values, ty, true, |scope, ns| {
            let (bounds, access) = cell_access(scope, &ns[0], &ns[1], &ns[2]);
            let action = if write {
                let update = checked(
                    dynamic,
                    &ns[3],
                    format!("static_cast<void>({access} = {})", ns[3]),
                );
                format!("{update};")
            } else {
                format!("return static_cast<{item}>({access});")
            };
            format!("([&]() {{ {bounds}{action} }}())")
        })
    }
}

fn cell_access(scope: &mut Scope, matrix: &str, row: &str, col: &str) -> (String, String) {
    let r = scope.fresh("matrix_row");
    let c = scope.fresh("matrix_column");
    let bounds = format!(
        "const auto {r} = ::kuma_rt::checked_vector_index({row}, {matrix}.rows, false, \"matrix: invalid index\"); const auto {c} = ::kuma_rt::checked_vector_index({col}, {matrix}.cols, false, \"matrix: invalid index\"); "
    );
    let access = format!("{matrix}.at(static_cast<int>({r}), static_cast<int>({c}))");
    (bounds, access)
}

pub(super) fn checked(dynamic: bool, value: &str, call: String) -> String {
    if dynamic {
        format!("([&]() {{ ::kuma_rt::validate_current_modints({value}); return {call}; }}())")
    } else {
        call
    }
}
