//! Explicit iterators are non-escaping checked positions. Only iterator-aware
//! operands may yield one. A dereference reads a value and releases the borrow.
use super::{Checker, Result, standard::ordered_element};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

fn borrow(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_BORROW")
}

pub(super) fn read_position(pos: Value, site: crate::Location) -> Result<Value> {
    let owner = container(&pos.ty)
        .ok_or_else(|| Diagnostic::new("* の逆参照にはイテレータを指定してください"))?;
    let item = owner.loop_element().map_err(|e| e.at(site))?;
    item.owned(false)?;
    Ok(Value::new(
        format!("({}).template read<{}>()", pos.code, cpp(&item)?),
        item,
    ))
}

fn iterator_type(owner: &Type, readonly: bool, reverse: bool) -> Type {
    let readonly = readonly
        || matches!(
            owner.name.as_str(),
            "set" | "multiset" | "unordered_set" | "unordered_multiset" | "matrix"
        );
    let kind = match (readonly, reverse) {
        (false, false) => "iterator",
        (true, false) => "const_iterator",
        (false, true) => "reverse_iterator",
        (true, true) => "const_reverse_iterator",
    };
    Type::new(kind, vec![owner.clone()])
}

fn container(ty: &Type) -> Option<&Type> {
    match (ty.name.as_str(), ty.args.as_slice()) {
        (
            "iterator" | "const_iterator" | "reverse_iterator" | "const_reverse_iterator",
            [owner],
        ) => Some(owner),
        _ => None,
    }
}

fn random_access(owner: &Type) -> bool {
    matches!(
        owner.name.as_str(),
        "vec" | "array" | "deque" | "string" | "matrix" | "Point"
    )
}

fn storage(code: &str, owner: &Type) -> String {
    match owner.name.as_str() {
        "matrix" => format!("({code}).values"),
        "Point" => format!("({code}).coordinates"),
        _ => code.to_owned(),
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn endpoint(name: &str) -> bool {
    matches!(
        name,
        "begin" | "end" | "cbegin" | "cend" | "rbegin" | "rend" | "crbegin" | "crend"
    )
}

fn reverse(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "reverse_iterator" | "const_reverse_iterator"
    )
}

fn binding_only(name: &str) -> Diagnostic {
    borrow(format!(
        "{name}() はローカル変数への束縛・比較・逆参照に使ってください"
    ))
}

impl Checker<'_> {
    /// The only contexts accepting iterator-valued expressions are local
    /// inference, iterator operations, and adjacent comparisons.
    pub(super) fn iterator_operand(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let result = match &node.kind {
            E::Name(name) if scope.find(name).is_some_and(|s| container(&s.ty).is_some()) => {
                scope.record_use(name, node.site);
                let sym = scope.lookup(name)?;
                Ok(Value {
                    lvalue: true,
                    readonly: sym.readonly,
                    origins: sym.origins.clone(),
                    iterator_owner: sym.iterator_owner.clone(),
                    ..Value::new(&sym.code, sym.ty.clone())
                })
            }
            E::ScalarUpdate { .. } => self.scalar_update(scope, node, protected, true),
            E::Standard("find") => self.find_iterator(scope, node, protected, true),
            E::Call {
                name: "idx_iter",
                method: false,
                ..
            } if scope.find("idx_iter").is_none() && !self.functions.contains_key("idx_iter") => {
                self.iterator_index(scope, node, "idx_iter", protected, true)
            }
            E::Call {
                name, method: true, ..
            } if endpoint(name) || *name == "base" => {
                self.iterator_edge(scope, node, name, protected, true)
            }
            E::Binary("==" | "!=" | "<" | "<=" | ">" | ">=" | "+" | "-") => {
                self.iterator_binary(scope, node, protected, true)
            }
            _ => return self.expr(scope, node, None, protected),
        };
        let value = result.map_err(|err| err.at(node.site))?;
        self.record(node, &value);
        Ok(value)
    }

    pub(super) fn iterator(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        match name {
            "find" => self.find_iterator(scope, node, protected, false),
            "iter_idx" | "idx_iter" => self.iterator_index(scope, node, name, protected, false),
            "*" => {
                let [arg] = node.args.as_slice() else {
                    return Err(unsupported("unary *"));
                };
                let pos = self.iterator_operand(scope, arg, protected)?;
                read_position(pos, arg.site)
            }
            _ if endpoint(name) || name == "base" => {
                self.iterator_edge(scope, node, name, protected, false)
            }
            _ => Err(unsupported(name)),
        }
    }

    fn find_iterator(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow: bool,
    ) -> Result<Value> {
        let range = self.standard_range(scope, node, "find", protected)?;
        let mut guarded = protected.clone();
        guarded.extend(range.owner.origins.iter().cloned());
        let key = self.expr(scope, &node.args[2], None, &guarded)?;
        if !allow {
            return Err(borrow(
                "std::find の結果は変数への束縛・比較・逆参照に使ってください",
            ));
        }
        // std::find compares directly, including an i64 key outside i32 range.
        let compatible = key.ty == range.element
            || matches!(
                (range.element.name.as_str(), key.ty.name.as_str()),
                ("i32", "i64") | ("i64", "i32")
            );
        if !compatible || !ordered_element(&range.element) {
            return Err(Diagnostic::new(
                "std::find は同じ型の値、または i32 と i64 の間で比較できます",
            )
            .at(node.args[2].site));
        }
        scope.effects.add("ITERATOR_FROM_INDEX");
        scope.effects.add("STOCK_VECTOR_INDEX");
        let ty = iterator_type(&range.owner.ty, range.readonly, false);
        let ctor = cpp(&ty)?;
        let origins = range.owner.origins.clone();
        let borrow = range.owner.iterator_origin();
        let mut value = ordered_with_borrow(scope, &[range.owner, key], ty, true, |ns| {
            let first = format!("{}.{}()", ns[0], range.begin);
            let last = format!("{}.{}()", ns[0], range.end);
            format!(
                "{ctor}::from_index({}, ::std::find({first}, {last}, {}) - {first})",
                ns[0], ns[1]
            )
        })?;
        value.origins = origins;
        value.iterator_owner = Some(borrow);
        Ok(value)
    }

    fn iterator_source(
        &mut self,
        scope: &mut Scope,
        source: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        // A temporary can have the correct container type without stable storage.
        let mut root = source;
        while matches!(root.kind, E::Member(_) | E::Index) {
            root = root
                .args
                .first()
                .ok_or_else(|| unsupported("iterator owner"))?;
        }
        if !matches!(root.kind, E::Name(_)) {
            return Err(borrow(
                "ref の参照元には宣言済み変数か、そこからたどる要素・フィールドを指定してください",
            )
            .at(root.site));
        }
        let owner = self.expr(scope, source, None, protected)?;
        if !owner.lvalue {
            return Err(borrow(
                "ref の参照元には実体のある変数・要素・フィールドを指定してください",
            )
            .at(source.site));
        }
        Ok(owner)
    }

    fn iterator_edge(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
        allow: bool,
    ) -> Result<Value> {
        if !allow && name != "base" {
            return Err(binding_only(name));
        }
        if node.args.len() != 1 || matches!(&node.kind, E::Call{types,..} if !types.is_empty()) {
            return Err(Diagnostic::new(format!("{name}() には引数を指定しません")));
        }
        if name == "base" {
            let it = self.iterator_operand(scope, &node.args[0], protected)?;
            if !reverse(&it.ty) {
                return Err(Diagnostic::new("base() には逆順イテレータを使ってください"));
            }
            if !allow {
                return Err(binding_only(name));
            }
            let ty = iterator_type(&it.ty.args[0], it.ty.name.starts_with("const_"), false);
            scope.effects.add("ITERATOR_BASE");
            return Ok(Value {
                origins: it.origins,
                iterator_owner: it.iterator_owner,
                ..Value::new(format!("({}).base()", it.code), ty)
            });
        }
        let owner = self.iterator_source(scope, &node.args[0], protected)?;
        let kind = owner.ty.name.as_str();
        let hashed = matches!(
            kind,
            "unordered_set" | "unordered_multiset" | "unordered_map" | "unordered_multimap"
        );
        if !(random_access(&owner.ty)
            || hashed
            || matches!(kind, "list" | "set" | "multiset" | "dict" | "multimap"))
        {
            return Err(Diagnostic::new(format!(
                "{name}() は対応する所有コンテナに使ってください"
            )));
        }
        let backwards = name.contains('r');
        if backwards && hashed {
            return Err(Diagnostic::new(format!(
                "{name}() には双方向に走査できるコンテナを使ってください"
            )));
        }
        scope.effects.add("CHECKED_ITERATOR");
        let ty = iterator_type(
            &owner.ty,
            owner.readonly || name.starts_with('c'),
            backwards,
        );
        let code = format!(
            "{}({}, {})",
            cpp(&ty)?,
            storage(&owner.code, &owner.ty),
            name.ends_with("end")
        );
        Ok(Value {
            iterator_owner: Some(owner.iterator_origin()),
            origins: owner.origins,
            ..Value::new(code, ty)
        })
    }

    fn iterator_index(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
        allow: bool,
    ) -> Result<Value> {
        let from = name == "idx_iter";
        if node.args.len() != 2 || matches!(&node.kind, E::Call{types,..} if !types.is_empty()) {
            let arg = if from { "添字" } else { "イテレータ" };
            return Err(Diagnostic::new(format!(
                "{name}(列, {arg}) と書いてください"
            )));
        }
        if from && !allow {
            return Err(binding_only(name));
        }
        let args = &node.args;
        let owner = self.iterator_source(scope, &args[0], protected)?;
        if !random_access(&owner.ty) {
            return Err(Diagnostic::new(format!(
                "{name} の列には配列・固定長配列・deque・文字列・行列・Pointを使ってください"
            ))
            .at(args[0].site));
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins.iter().cloned());
        if from {
            let offset = self.expr(scope, &args[1], None, &guarded)?;
            if !offset.ty.is_integer() {
                return Err(
                    Diagnostic::new("idx_iter の添字には整数を使ってください").at(args[1].site)
                );
            }
            scope.effects.add("ITERATOR_FROM_INDEX");
            scope.effects.add("STOCK_VECTOR_INDEX");
            let ty = iterator_type(&owner.ty, owner.readonly, false);
            let ctor = cpp(&ty)?;
            let origins = owner.origins.clone();
            let borrow = owner.iterator_origin();
            let mut value = ordered_with_borrow(scope, &[owner, offset], ty.clone(), true, |ns| {
                format!(
                    "{ctor}::from_index({}, {})",
                    storage(&ns[0], &ty.args[0]),
                    ns[1]
                )
            })?;
            value.origins = origins;
            value.iterator_owner = Some(borrow);
            return Ok(value);
        }
        let position = self.iterator_operand(scope, &args[1], &guarded)?;
        if container(&position.ty) != Some(&owner.ty) {
            return Err(Diagnostic::new(
                "iter_idx には同じコンテナ型のイテレータを指定してください",
            )
            .at(args[1].site));
        }
        if reverse(&position.ty) {
            return Err(
                Diagnostic::new("iter_idx には順方向のイテレータを指定してください")
                    .at(args[1].site),
            );
        }
        scope.effects.add("ITERATOR_TO_INDEX");
        let values = [owner, position];
        ordered_with_borrow(scope, &values, Type::named("i32"), true, |ns| {
            format!("{}.index_in({})", ns[1], storage(&ns[0], &values[0].ty))
        })
    }

    pub(super) fn iterator_binary(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow: bool,
    ) -> Result<Value> {
        let (E::Binary(op), [lhs, rhs]) = (&node.kind, node.args.as_slice()) else {
            return Err(unsupported("iterator operation"));
        };
        let left = self.iterator_operand(scope, lhs, protected)?;
        let right = if left.ty.is_iterator() {
            let mut guarded = protected.clone();
            guarded.extend(left.origins.iter().cloned());
            self.iterator_operand(scope, rhs, &guarded)?
        } else {
            self.iterator_operand(scope, rhs, protected)?
        };
        let op = *op;
        // Iterator-aware operators reach this path before ordinary arithmetic.
        // Like matrix products, equality snapshots both operands, including
        // inside an observing callback. Check moduli before comparing shapes.
        if left.ty.name == "matrix" && right.ty.name == "matrix" {
            if matches!(op, "+" | "-") {
                return super::dispatch_library::matrix_binary(scope, op, left, right);
            }
            if matches!(op, "==" | "!=") {
                if left.ty != right.ty {
                    return Err(Diagnostic::new(format!(
                        "演算 {op} に {} と {} は使えません",
                        left.ty, right.ty
                    )));
                }
                let dynamic = self.matrix_element(&left.ty.args[0])?;
                return crate::value::snapshots(scope, &[left, right], Type::named("bool"), |ns| {
                    let a = &ns[0];
                    let b = &ns[1];
                    let compare = format!("({a} {op} {b})");
                    if dynamic {
                        format!(
                            "([&]() {{ ::kuma_rt::validate_current_modints({a}); ::kuma_rt::validate_current_modints({b}); return {compare}; }}())"
                        )
                    } else {
                        compare
                    }
                });
            }
        }
        let (owner, pos) = match (container(&left.ty), container(&right.ty)) {
            (None, None) if left.ty.is_modint() || right.ty.is_modint() => {
                return super::modint::binary(scope, op, left, right);
            }
            (None, None)
                if matches!(op, "==" | "!=")
                    && left.ty == right.ty
                    && super::graph_analysis::snapshot_type(&left.ty) =>
            {
                return ordered(scope, &[left, right], Type::named("bool"), |ns| {
                    format!("({} {op} {})", ns[0], ns[1])
                });
            }
            (None, None) => {
                return Value::binary_operand(scope, op, left, right, lhs.is_print_call());
            }
            (Some(a), Some(b)) => {
                if a != b {
                    return Err(Diagnostic::new(
                        "イテレータの比較や距離には同じコンテナ型を使ってください",
                    ));
                }
                if reverse(&left.ty) != reverse(&right.ty) {
                    return Err(Diagnostic::new("イテレータの走査方向を揃えてください"));
                }
                if !matches!(op, "==" | "!=") && !random_access(a) {
                    return Err(Diagnostic::new(
                        "イテレータの順序比較と差にはランダムアクセスできる同じ走査元の位置を使ってください",
                    ));
                }
                match op {
                    "==" | "!=" => {}
                    "<" | "<=" | ">" | ">=" => scope.effects.add("ITERATOR_ORDER"),
                    "-" => {
                        scope.effects.add("ITERATOR_DISTANCE");
                        return ordered(scope, &[left, right], Type::named("i64"), |ns| {
                            format!("{}.distance_from({})", ns[0], ns[1])
                        });
                    }
                    _ => {
                        return Err(Diagnostic::new(
                            "2つのイテレータには比較または差を使ってください",
                        ));
                    }
                }
                return ordered(scope, &[left, right], Type::named("bool"), |ns| {
                    format!("{} {op} {}", ns[0], ns[1])
                });
            }
            (Some(owner), None) => (owner, 0),
            (None, Some(owner)) => (owner, 1),
        };
        let movable = random_access(owner);
        let values = [left, right];
        let offset = 1 - pos;
        if !matches!(op, "+" | "-")
            || op == "-" && pos != 0
            || !values[offset].ty.is_integer()
            || !movable
        {
            return Err(Diagnostic::new(
                "イテレータの位置移動にはランダムアクセスできる列と整数を使ってください",
            ));
        }
        if !allow {
            return Err(borrow(
                "移動後のイテレータはローカル変数への束縛・比較・逆参照に使ってください",
            ));
        }
        scope.effects.add("ITERATOR_SHIFT");
        let mut value = ordered(scope, &values, values[pos].ty.clone(), |ns| {
            format!(
                "{}.template shifted<{}>({})",
                ns[pos],
                op == "-",
                ns[offset]
            )
        })?;
        value.origins = values[pos].origins.clone();
        value.iterator_owner = values[pos].iterator_owner.clone();
        Ok(value)
    }
}
