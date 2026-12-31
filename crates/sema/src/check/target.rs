//! Element and field lifetimes. Borrow the destination once, before the RHS.
use super::{Checker, Result, reference::Projection};
use crate::{
    Diagnostic, Location, Type, assignment,
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    sequence::{self, IndexRead},
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    fn projection_owner(
        &mut self,
        scope: &mut Scope,
        owner: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let E::Name(key) = owner.kind
            && let Some(sym) = scope.find(key).filter(|s| s.dictionary_entry)
        {
            let entry = Value {
                lvalue: true,
                readonly: sym.readonly,
                origins: sym.origins.clone(),
                iterator_owner: sym.iterator_owner.clone(),
                ..Value::new(&sym.code, sym.ty.clone())
            };
            scope.record_use(key, owner.site);
            self.record(owner, &entry);
            Ok(entry)
        } else {
            self.expr(scope, owner, None, protected)
        }
    }

    pub(super) fn subscript(
        &mut self,
        scope: &mut Scope,
        owner: &Expr<'_>,
        subscript: &Expr<'_>,
        protected: &BTreeSet<String>,
        site: Location,
        access: Projection,
    ) -> Result<IndexRead> {
        let a = if matches!(owner.kind, E::Name(key) if scope.find(key).is_some_and(|s| s.dictionary_entry))
        {
            self.projection_owner(scope, owner, protected)?
        } else {
            self.iterator_operand(scope, owner, protected)?
        };
        if a.ty.name == "coordinate_compressor" {
            let value = self.compressor_access(scope, a, "value", Some(subscript), protected)?;
            return Ok(IndexRead {
                value,
                stock_index: false,
                vector_slot: false,
            });
        }
        if a.ty.is_iterator() {
            let value = self.position_subscript(scope, site, a, subscript, protected, access)?;
            return Ok(IndexRead {
                value,
                stock_index: false,
                vector_slot: false,
            });
        }
        let mut guarded = protected.clone();
        guarded.extend(a.origins.iter().cloned());
        let index = self.expr(scope, subscript, None, &guarded)?;
        if a.ty.name == "graph" {
            let value = super::graph_queries::adjacent(scope, a, index)
                .map_err(|e| e.at(subscript.site))?;
            return Ok(IndexRead {
                value,
                stock_index: false,
                vector_slot: false,
            });
        }
        if matches!(a.ty.name.as_str(), "dict" | "unordered_map") {
            return super::dictionary::index(
                &self.records,
                scope,
                a,
                index,
                protected,
                access == Projection::Read,
            );
        }
        let read = if let Some(read) = self.sorted_subscript(scope, owner, &a, subscript, &index) {
            read
        } else if !a.lvalue
            && a.ty.name == "vec"
            && index.ty.is_integer()
            && let Some(field) = super::graph::index_field(&self.facts, scope, owner)
        {
            field.read(scope, a, index)?
        } else {
            sequence::index(scope, a, index)?
        };
        if read.stock_index {
            scope.effects.add("STOCK_INDEX");
        }
        Ok(read)
    }

    pub(super) fn member_at(
        &mut self,
        scope: &mut Scope,
        owner: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
        site: Location,
    ) -> Result<Value> {
        let value = self.projection_owner(scope, owner, protected)?;
        self.member_value(scope, owner, value, name, protected, site)
    }

    fn member_value(
        &mut self,
        scope: &mut Scope,
        owner: &Expr<'_>,
        value: Value,
        name: &str,
        protected: &BTreeSet<String>,
        site: Location,
    ) -> Result<Value> {
        // A unique-key set insert is checked and already returns the
        // second member of C++'s pair. Keep both spellings and evaluate
        // the mutation once. A plain bool never acquires pair members.
        if name == "second"
            && value.ty.name == "bool"
            && matches!(&owner.kind, E::Call { name: "insert", method: true, types } if types.is_empty())
            && owner.args.len() == 2
        {
            return Ok(value);
        }
        if value.ty.name == "dp_options" {
            let field = format!("({}).{name}", value.code);
            return match name {
                "method" => Ok(Value::new(
                    format!("::ac_detail::dp::kuma_method_name({field})"),
                    Type::named("string"),
                )),
                "memory_limit_bytes" | "work_limit" => {
                    let ty = value
                        .ty
                        .args
                        .first()
                        .cloned()
                        .unwrap_or_else(|| Type::named("i64"));
                    let cpp = super::graph::cpp(&ty)?;
                    Ok(Value::new(format!("static_cast<{cpp}>({field})"), ty))
                }
                _ => Err(Diagnostic::new(format!(
                    "dp_options のフィールドがありません: {name}"
                ))),
            };
        }
        if value.ty.name == "matrix" {
            if !matches!(name, "rows" | "cols") {
                return Err(Diagnostic::new(format!(
                    "{} のフィールドがありません: {name}",
                    value.ty
                )));
            }
            return Ok(Value::new(
                format!("static_cast<int>(({}).{name})", value.code),
                Type::named("i32"),
            ));
        }
        if value.ty.name.starts_with("geo:") {
            return super::geometry::field(value, name);
        }
        if value.ty.name == "Point" {
            return super::coordinates::coordinate(value, name);
        }
        if value.ty.name.starts_with("record:") {
            return self.record_member(scope, site, value, name);
        }
        if super::matrix_ops::result(&value.ty) {
            return super::matrix_ops::field(value, name);
        }
        if value.ty.name == "comb" {
            return super::math_call::field(value, name);
        }
        // A rectangle view exposes i64 offsets. grid_bounds_result below
        // uses i32 coordinates and has a different set of fields.
        if value.ty.name == "rectangle" {
            if !matches!(name, "top" | "bottom" | "left" | "right") {
                return Err(Diagnostic::new(format!(
                    "rectangle の境界がありません: {name}"
                )));
            }
            return Ok(Value::new(
                format!("static_cast<long long>(({}).{name})", value.code),
                Type::named("i64"),
            ));
        }
        if value.ty.name == "grid_bounds_result" {
            return super::grid_rect::field(value, name);
        }
        if super::dispatch_graph::has_fields(&value.ty) {
            return super::dispatch_graph::field(value, name);
        }
        if matches!(
            value.ty.name.as_str(),
            "graph"
                | "shortest_path_result"
                | "strongly_connected_components_result"
                | "connected_components_result"
        ) {
            return super::graph::field(value, name);
        }
        if matches!(
            value.ty.name.as_str(),
            "vec"
                | "string"
                | "deque"
                | "array"
                | "list"
                | "dict"
                | "set"
                | "multiset"
                | "multimap"
                | "unordered_map"
                | "unordered_multimap"
                | "unordered_set"
                | "unordered_multiset"
        ) {
            if matches!(value.ty.name.as_str(), "vec" | "string" | "set" | "dict")
                && matches!(name, "size" | "len")
            {
                return crate::builtin::reduction(scope, "size", &[value]);
            }
            if matches!(value.ty.name.as_str(), "vec" | "string")
                && matches!(name, "capacity" | "shrink_to_fit")
                || value.ty.name == "deque" && name == "shrink_to_fit"
                || matches!(value.ty.name.as_str(), "set" | "dict")
                    && matches!(name, "clear" | "empty")
                || matches!(value.ty.name.as_str(), "vec" | "string")
                    && matches!(name, "empty" | "clear" | "pop_back")
                || value.ty.name == "vec"
                    && matches!(
                        name,
                        "sort" | "sorted" | "reverse" | "reversed" | "to_str" | "sum"
                    )
            {
                // Reuse the checked method without resolving the owner twice.
                let call = Expr {
                    site,
                    kind: E::Call {
                        name,
                        method: true,
                        types: Vec::new(),
                    },
                    args: vec![Expr {
                        site: owner.site,
                        kind: E::Resolved(crate::program::Resolved(Box::new(value))),
                        args: vec![],
                    }],
                };
                if name == "sum" {
                    return self.expr(scope, &call, None, protected);
                }
                if name == "to_str" {
                    return self.collect_values(scope, &call, protected);
                }
                return self.vec_method(scope, &call, name, protected);
            }
            if matches!(
                name,
                "pop_back"
                    | "pop_front"
                    | "max_size"
                    | "capacity"
                    | "shrink_to_fit"
                    | "empty"
                    | "clear"
                    | "size"
                    | "front"
                    | "back"
            ) {
                return Err(Diagnostic::new(format!(
                    "構造体のフィールドがありません: {name}"
                )));
            }
        }
        if value.ty.name == "string" && name == "length" {
            return crate::builtin::reduction(scope, "size", &[value]);
        }
        if value.ty.is_numeric()
            || (value.ty.name == "optional" && matches!(name, "reset" | "emplace"))
            || matches!(
                value.ty.name.as_str(),
                "bool" | "char" | "string" | "bitset"
            )
            || matches!(value.ty.name.as_str(), "vec" | "set" | "dict" | "deque")
        {
            return Err(Diagnostic::new(format!(
                "構造体のフィールドがありません: {name}"
            )));
        }
        if !matches!(value.ty.name.as_str(), "pair" | "tuple") {
            return Err(unsupported(name));
        }
        if value.ty.args.len() != 2 || !matches!(name, "first" | "second") {
            return Err(Diagnostic::new(format!(
                "構造体のフィールドがありません: {name}"
            )));
        }
        let i = usize::from(name == "second");
        let ty = value.ty.args[i].clone();
        let access = format!("std::get<{i}>({})", value.code);
        let code = if value.lvalue {
            access
        } else {
            format!(
                "static_cast<{}>({access})",
                ty.cpp().ok_or_else(|| unsupported(&ty.name))?
            )
        };
        let mut field = Value::new(code, ty);
        field.readonly = value.readonly
            || (i == 0
                && matches!(owner.kind,E::Name(n) if scope.find(n).is_some_and(|s|s.dictionary_entry)));
        field.lvalue = value.lvalue;
        if value.lvalue {
            field.origins = value.origins;
            field.iterator_owner = value.iterator_owner;
        }
        Ok(field)
    }

    pub(super) fn assign_target(
        &mut self,
        scope: &mut Scope,
        lhs: &Expr<'_>,
        op: &str,
        operator: Location,
        rhs: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        use assignment::Destination;
        let mut matrix_cell = false;
        let (left, slot) = match (&lhs.kind, lhs.args.as_slice()) {
            (E::Slice(_), _) => return self.assign_slice(scope, lhs, op, rhs, protected),
            (E::Unary("*"), [_]) => (self.update_operand(scope, lhs, protected)?, false),
            (E::Member(_), [base]) if matches!(base.kind, E::Unary("*")) => {
                (self.update_operand(scope, lhs, protected)?, false)
            }
            (
                E::Call {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_some_and(|s| s.ty.name == "matrix") => {
                scope.record_use(name, lhs.site);
                let owner = Value::name(scope, name)?;
                matrix_cell = true;
                let left = self.matrix_cell(scope, lhs, owner, protected, false)?;
                self.record(lhs, &left);
                (left, false)
            }
            (E::Index, [owner, index]) => {
                let read = self
                    .subscript(scope, owner, index, protected, lhs.site, Projection::Update)
                    .map_err(|err| err.at(lhs.site))?;
                self.record(lhs, &read.value);
                (read.value, read.vector_slot)
            }
            (
                E::Invoke { .. }
                | E::Call {
                    name: "at",
                    method: true,
                    ..
                },
                [owner, ..],
            ) => {
                let receiver = self.expr(scope, owner, None, protected)?;
                if matches!(lhs.kind, E::Invoke { .. }) && receiver.ty.name != "matrix" {
                    return Err(
                        Diagnostic::new("代入先は変数または配列要素である必要があります")
                            .with_code("KUMA_SYNTAX")
                            .at(lhs.site),
                    );
                }
                matrix_cell = receiver.ty.name == "matrix";
                let left = if matrix_cell {
                    self.matrix_cell(scope, lhs, receiver, protected, false)?
                } else if !matches!(
                    receiver.ty.name.as_str(),
                    "vec" | "string" | "deque" | "array" | "dict" | "unordered_map"
                ) {
                    // The accessor was not assignable. Resolve the ordinary
                    // read as well, including overload probes and diagnostics.
                    self.expr(scope, lhs, None, protected)?
                } else {
                    self.dictionary_at(scope, lhs, receiver, true, protected)
                        .map_err(|e| e.at(lhs.site))?
                };
                self.record(lhs, &left);
                (left, false)
            }
            (
                E::Call {
                    name: "front" | "back" | "top",
                    method: true,
                    ..
                }
                | E::KeywordCall {
                    name: "front" | "back" | "top",
                    method: true,
                    ..
                },
                [_, ..],
            ) => {
                let left = self
                    .assignable_end(scope, lhs, protected)
                    .map_err(|e| e.at(lhs.site))?;
                self.record(lhs, &left);
                (left, false)
            }
            (E::Member(name @ ("method" | "work_limit" | "memory_limit_bytes")), [base]) => {
                let owner = self.projection_owner(scope, base, protected)?;
                let field =
                    self.member_value(scope, base, owner.clone(), name, protected, lhs.site)?;
                self.record(lhs, &field);
                if owner.ty.name == "dp_options" {
                    // These projections convert storage to a string or a checked
                    // integer. Borrow the owner, never the converted read value.
                    owner.writable_in(scope, protected)?;
                    let guard = super::dispatch_graph::guarded(protected, &owner);
                    let right = self.expr(scope, rhs, Some(&field.ty), &guard)?;
                    return super::sequence_dp::assign_option(
                        scope, owner, name, op, &field.ty, right,
                    )
                    .map_err(|e| e.at(operator));
                }
                (field, false)
            }
            (E::Member(_), _) => (self.expr(scope, lhs, None, protected)?, false),
            _ => return Err(unsupported("assignment target")),
        };
        let mut guarded = protected.clone();
        guarded.extend(left.origins.iter().cloned());
        if op == "**=" {
            left.writable_in(scope, protected)?;
            if !matches!(lhs.kind, E::Index) || !matches!(lhs.args[0].kind, E::Name(_)) {
                return Err(Diagnostic::new("**= の左辺は単純な変数に限定しています").at(operator));
            }
            if !left.ty.is_integer() && left.ty.name != "f64" {
                return Err(Diagnostic::new("この型の複合代入には対応していません"));
            }
            if !matches!(
                rhs.kind,
                E::Literal {
                    ty: "i32" | "i64" | "f64",
                    ..
                }
            ) {
                return Err(Diagnostic::new("配列要素への **= の指数は数値リテラルに限定しています").at(operator)
                    .with_hint("指数に変数や式を使う場合、添字と指数が配列や添字を変更しないなら、a[i] = a[i] ** e と書けます。副作用のある添字は先に変数に保存してください。"));
            }
            let right = self.expr(scope, rhs, None, &guarded)?;
            return indexed_power(scope, left, right);
        }
        let destination = if matrix_cell {
            Destination::MatrixCell {
                dynamic: self.matrix_element(&left.ty)?,
            }
        } else if slot && matches!(left.ty.name.as_str(), "i32" | "i64" | "bool") {
            Destination::Scalar
        } else {
            Destination::Subobject
        };
        assignment::assign_value(scope, left, op, destination, protected, |scope, hint| {
            if slot {
                self.vector_element(scope, rhs, hint, &guarded)
            } else {
                self.expr(scope, rhs, hint, &guarded)
            }
        })
    }
}

fn indexed_power(scope: &mut Scope, left: Value, right: Value) -> Result<String> {
    if left.ty.is_integer()
        && right.ty.is_integer()
        && (!left.ty.is_number() || !right.ty.is_number())
    {
        let dest = scope.fresh("power_target");
        let power = Value::binary(scope, "**", Value::new(&dest, left.ty.clone()), right)?
            .convert(&left.ty, Context::Implicit)?;
        return Ok(format!(
            "{{ auto&& {dest} = {}; {dest} = {}; }}",
            left.code, power.code
        ));
    }
    if !left.ty.is_number() || !right.ty.is_number() {
        return Err(Diagnostic::new("** の両辺は数値にしてください"));
    }
    scope.effects.add("POWER");
    scope.uses_power = true;
    let ty = Type::named(if left.ty.name == "f64" || right.ty.name == "f64" {
        "f64"
    } else {
        "i64"
    });
    let cpp = ty.cpp().ok_or_else(|| unsupported("power"))?;
    let dest = scope.fresh("tmp");
    let base = scope.fresh("tmp");
    let power = Value::new(format!("kuma_rt::power_m8({base}, {})", right.code), ty)
        .convert(&left.ty, Context::Implicit)?;
    Ok(format!(
        "{{ auto&& {dest} = {}; {cpp} {base} = {dest}; {dest} = {}; }}",
        left.code, power.code
    ))
}
