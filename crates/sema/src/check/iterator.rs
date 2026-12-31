//! Explicit iterators are non-escaping checked positions. Only iterator-aware
//! operands may yield one. A dereference reads a value and releases the borrow.
use super::{Checker, Result, map_entries, standard};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, snapshots, unsupported},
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

pub(super) fn iterator_type(owner: &Type, readonly: bool, reverse: bool) -> Type {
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

fn matching_positions<'a>(first: &'a Value, last: &Value, operation: &str) -> Result<&'a Type> {
    if last.ty != first.ty
        || !first.origins.is_empty()
            && !last.origins.is_empty()
            && first.origins.is_disjoint(&last.origins)
    {
        return Err(borrow(format!(
            "{operation}の両端は同じ列の同じ型のイテレータにしてください"
        )));
    }
    container(&first.ty).ok_or_else(|| borrow(format!("{operation}にはイテレータが必要です")))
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

pub(super) fn binding_only(name: &str) -> Diagnostic {
    borrow(format!(
        "{name}() はローカル変数への束縛・比較・逆参照に使ってください"
    ))
}

fn position(scope: &Scope, name: &str) -> Result<Value> {
    let sym = scope.lookup(name)?;
    Ok(Value {
        lvalue: true,
        readonly: sym.readonly,
        origins: sym.origins.clone(),
        iterator_owner: sym.iterator_owner.clone(),
        ..Value::new(&sym.code, sym.ty.clone())
    })
}

impl Checker<'_> {
    pub(super) fn assign_iterator(
        &mut self,
        scope: &mut Scope,
        name: &str,
        op: &str,
        rhs: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let left = position(scope, name)?;
        if left.readonly || !matches!(op, "=" | "+=" | "-=") {
            return Err(borrow(
                "イテレータの再代入には変更可能なローカル変数と =・+=・-= を使ってください",
            ));
        }
        let mut guarded = protected.clone();
        guarded.extend(left.origins.iter().cloned());
        let right = if op == "=" {
            self.iterator_operand(scope, rhs, &guarded)?
        } else {
            let amount = self.expr(scope, rhs, None, &guarded)?;
            shift(scope, &op[..1], [left.clone(), amount], 0, true)?
        };
        if right.ty != left.ty
            && !(left.ty.name.strip_prefix("const_") == Some(right.ty.name.as_str())
                && left.ty.args == right.ty.args)
        {
            return Err(borrow(
                "イテレータの再代入では列の型・走査方向・読み取り専用の型を確認してください",
            )
            .at(rhs.site));
        }
        // Type checking cannot establish that both positions refer to the
        // same object. The runtime rejects mismatched owners before storing.
        scope.effects.add("ITERATOR_ASSIGN");
        Ok(format!("({}).assign_position({});", left.code, right.code))
    }

    // Preserve the integer-position string overload and key-based insert.
    pub(super) fn is_iterator_insert(&self, scope: &Scope, node: &Expr<'_>) -> bool {
        matches!((&node.kind, node.args.as_slice()),
            (E::Call { name: "insert", method: true, types }, [_, pos, ..])
                if types.is_empty() && self.position_expression(scope, pos))
    }

    fn iterator_insert(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [source, pos, args @ ..] = node.args.as_slice() else {
            return Err(unsupported("insert"));
        };
        let receiver = self.iterator_source(scope, source, protected)?;
        if !matches!(
            receiver.ty.name.as_str(),
            "vec" | "deque" | "list" | "string"
        ) {
            return Err(unsupported(&format!("{}.insert", receiver.ty)));
        }
        receiver.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let position = self.iterator_operand(scope, pos, &guarded)?;
        if container(&position.ty) != Some(&receiver.ty)
            || reverse(&position.ty)
            || receiver.origins.is_disjoint(&position.origins)
        {
            return Err(
                borrow("insert の位置には同じ列の順方向イテレータを指定してください").at(pos.site),
            );
        }
        let element = receiver.ty.loop_element()?;
        // Hold the owner once. Materialize even a proxy (e.g. vector<bool>)
        // before insertion can invalidate the original element.
        let owner = scope.fresh("tmp");
        let ty = iterator_type(&receiver.ty, false, false);
        let call = match args {
            [list] if matches!(list.kind, E::DirectInit { braced: true }) => {
                let items = self.insert_list(scope, list, &element, &guarded)?;
                scope.effects.add("ITERATOR_INSERT_LIST");
                snapshots(scope, &[position], ty, |ns| {
                    format!("{}.insert_list({owner}, {items})", ns[0])
                })
            }
            [first, last] if self.position_expression(scope, first) => {
                let first = self.iterator_operand(scope, first, &guarded)?;
                guarded.extend(first.origins.iter().cloned());
                let last = self.iterator_operand(scope, last, &guarded)?;
                let source = matching_positions(&first, &last, "挿入範囲")?;
                if source.loop_element()? != element {
                    return Err(Diagnostic::new(format!(
                        "挿入範囲の要素型を {element} に揃えてください"
                    )));
                }
                scope.effects.add("ITERATOR_INSERT_RANGE");
                snapshots(scope, &[position, first, last], ty, |ns| {
                    format!("{}.insert_from({owner}, {}, {})", ns[0], ns[1], ns[2])
                })
            }
            [item] | [_, item] => {
                let mut operands = vec![position];
                if let [count, _] = args {
                    let n = self.expr(scope, count, None, &guarded)?;
                    if !n.ty.is_integer() {
                        return Err(
                            Diagnostic::new("insert の個数は整数にしてください").at(count.site)
                        );
                    }
                    operands.push(n);
                    scope.effects.add("STOCK_VECTOR_INDEX");
                }
                let value = self.expr(scope, item, Some(&element), &guarded)?;
                operands.push(
                    super::vector::element_cast(scope, value, &element)
                        .map_err(|e| e.at(item.site))?,
                );
                snapshots(scope, &operands, ty, |ns| {
                    let values = if let [_, n, item] = ns {
                        format!(
                            "::kuma_rt::checked_vector_index({n}, {owner}.max_size() - {owner}.size(), true, \"insert: count out of range\"), {item}"
                        )
                    } else {
                        format!("std::move({})", ns[1])
                    };
                    format!("{}.insert_into({owner}, {values})", ns[0])
                })
            }
            _ => {
                return Err(Diagnostic::new(
                    "insert の位置の後に値、個数と値、または範囲の両端を指定してください",
                ));
            }
        }?;
        scope.effects.add("ITERATOR_INSERT");
        Ok(Value {
            iterator_owner: Some(receiver.iterator_origin()),
            origins: receiver.origins,
            ..Value::new(
                format!(
                    "([&]() {{ auto&& {owner} = {}; return {}; }}())",
                    receiver.code, call.code
                ),
                call.ty,
            )
        })
    }

    // A list may initialize a single aggregate or several elements. Keep
    // nested braces for the target overloads, including an empty list.
    fn insert_list(
        &mut self,
        scope: &mut Scope,
        list: &Expr<'_>,
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let scalar = element.is_numeric() || matches!(element.name.as_str(), "char" | "bool");
        let mut entries = Vec::new();
        for arg in &list.args {
            if !scalar && matches!(arg.kind, E::DirectInit { braced: true }) {
                entries.push(self.insert_list(scope, arg, element, protected)?);
                continue;
            }
            let v = self.vector_element(scope, arg, Some(element), protected)?;
            v.ty.owned(false).map_err(|e| e.at(arg.site))?;
            let v = if element.name == "char" && v.ty.is_integer() {
                Self::braced_character(v).map_err(|e| e.at(arg.site))?
            } else if scalar {
                v.convert(element, crate::infer::Context::Implicit)
                    .map_err(|e| e.at(arg.site))?
            } else {
                v
            };
            entries.push(v.code);
        }
        Ok(format!("{{{}}}", entries.join(", ")))
    }

    // A pair of positions may initialize a container. Determine the shape
    // before resolving either argument so a scalar count or fill is never
    // re-evaluated, e.g. v(a.end() - a.begin(), 0).
    fn position_expression(&self, scope: &Scope, node: &Expr<'_>) -> bool {
        let arg = |n| self.position_expression(scope, n);
        match (&node.kind, node.args.as_slice()) {
            (E::Name(name), _) => scope.find(name).is_some_and(|s| s.ty.is_iterator()),
            (
                E::Call {
                    name: "idx_iter",
                    method: false,
                    ..
                },
                _,
            ) => scope.find("idx_iter").is_none() && !self.functions.contains_key("idx_iter"),
            (
                E::Call {
                    name, method: true, ..
                },
                _,
            ) => endpoint(name) || *name == "base" || self.is_iterator_insert(scope, node),
            (E::Standard(name), _) => standard::returns_iterator(name),
            (E::ScalarUpdate { .. }, [x]) => arg(x),
            (E::Binary("+"), [x, y]) => arg(x) || arg(y),
            (E::Binary("-"), [x, y]) => arg(x) && !arg(y),
            _ => false,
        }
    }

    pub(super) fn iterator_constructor(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        ty: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<Option<Value>> {
        let [a, b] = node.args.as_slice() else {
            return Ok(None);
        };
        let adaptor = matches!(ty.name.as_str(), "queue" | "stack");
        if !(matches!(ty.name.as_str(), "string" | "vec" | "deque" | "list")
            || map_entries::associative(&ty.name)
            || adaptor)
            || !self.position_expression(scope, a)
            || !self.position_expression(scope, b)
        {
            return Ok(None);
        }
        let first = self.iterator_operand(scope, a, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(first.origins.iter().cloned());
        let last = self.iterator_operand(scope, b, &guarded)?;
        let source_item = matching_positions(&first, &last, "範囲の初期化")?.loop_element()?;
        // Adaptors take an input range in C++23 but do not themselves
        // expose begin/end. Do not make them iterable for this constructor.
        let target_item = if adaptor {
            ty.args
                .first()
                .cloned()
                .ok_or_else(|| unsupported("adaptor element"))?
        } else {
            ty.loop_element()?
        };
        let scalar = |t: &Type| t.is_numeric() || matches!(t.name.as_str(), "char" | "bool");
        if source_item.name == "string" && scalar(&target_item)
            || target_item.name == "string" && scalar(&source_item)
            || target_item.name == "pair" && (scalar(&source_item) || source_item.name == "string")
        {
            return Err(Diagnostic::new(format!(
                "範囲の要素 {source_item} から {target_item} を構築できません"
            ))
            .at(a.site));
        }
        let target = cpp(ty)?;
        scope.effects.add("ITERATOR_COLLECT");
        crate::value::snapshots(scope, &[first, last], ty.clone(), |n| {
            format!("{}.template copy_until<{target}>({})", n[0], n[1])
        })
        .map(Some)
    }

    /// Keep checked positions local. Do not pass the implementation's
    /// iterator object to an unchecked standard library algorithm.
    pub(super) fn iterator_navigation(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (arg, delta) = match node.args.as_slice() {
            [arg] if matches!(name, "next" | "prev") => (arg, None),
            [arg, delta] => (arg, Some(delta)),
            _ => {
                return Err(borrow(format!(
                    "std::{name} の引数の個数を確認してください"
                )));
            }
        };
        let first = self.iterator_operand(scope, arg, protected)?;
        let owner = container(&first.ty)
            .ok_or_else(|| borrow(format!("std::{name} にはイテレータが必要です")))?;
        let mut guarded = protected.clone();
        guarded.extend(first.origins.iter().cloned());
        if let ("distance", Some(last)) = (name, delta) {
            let last = self.iterator_operand(scope, last, &guarded)?;
            matching_positions(&first, &last, "std::distance")?;
            if random_access(owner) {
                scope.effects.add("ITERATOR_DISTANCE");
                return ordered(scope, &[first, last], Type::named("i64"), |n| {
                    format!("{}.distance_from({})", n[1], n[0])
                });
            }
            // Comparing checks the owner. A last position which is not
            // reachable is diagnosed by advance() when it would pass end().
            return crate::value::snapshots(scope, &[first, last], Type::named("i64"), |n| {
                format!(
                    "([&]() {{ long long count = 0; while ({} != {}) {{ {}.advance(); ++count; }} return count; }}())",
                    n[0], n[1], n[0]
                )
            });
        }
        if name == "advance" && (!matches!(arg.kind, E::Name(_)) || first.readonly) {
            return Err(borrow(
                "std::advance には変更できるイテレータ変数を指定してください",
            ));
        }
        let offset = match delta {
            None => Value::new("1LL", Type::named("i64")),
            Some(n) => self.expr(scope, n, None, &guarded)?,
        };
        if !offset.ty.is_integer() {
            return Err(borrow("イテレータの移動量には整数を指定してください"));
        }
        let backwards = name == "prev";
        let result = if random_access(owner) {
            shift(
                scope,
                if backwards { "-" } else { "+" },
                [first.clone(), offset],
                0,
                true,
            )?
        } else {
            let forward_only = owner.name.starts_with("unordered_");
            if backwards && forward_only {
                return Err(borrow(
                    "std::prev には双方向に走査できる列を指定してください",
                ));
            }
            // Preserve signed minima: walk the counter towards zero without
            // negating it. All steps check the corresponding endpoint.
            let forward = "advance()";
            let reverse = "retreat()";
            let (plus, minus) = if backwards {
                (reverse, forward)
            } else {
                (forward, reverse)
            };
            if !forward_only {
                scope.effects.add("ITERATOR_RETREAT");
            }
            let mut value = crate::value::snapshots(
                scope,
                &[first.clone(), offset],
                first.ty.clone(),
                |n| {
                    let (it, d) = (&n[0], &n[1]);
                    let negative = if forward_only {
                        format!(
                            "if ({d} < 0) throw ::std::out_of_range(\"iterator: forward only\");"
                        )
                    } else {
                        format!("while ({d} < 0) {{ {it}.{minus}; ++{d}; }}")
                    };
                    format!(
                        "([&]() {{ {negative} while ({d} > 0) {{ {it}.{plus}; --{d}; }} return {it}; }}())"
                    )
                },
            )?;
            value.origins.clone_from(&first.origins);
            value.iterator_owner.clone_from(&first.iterator_owner);
            value
        };
        if name == "advance" {
            scope.effects.add("ITERATOR_ASSIGN");
            Ok(Value::new(
                format!("({}).assign_position({})", first.code, result.code),
                Type::named("void"),
            ))
        } else {
            Ok(result)
        }
    }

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
                position(scope, name)
            }
            E::Call { .. } if self.is_iterator_insert(scope, node) => {
                self.iterator_insert(scope, node, protected)
            }
            E::ScalarUpdate { .. } => self.scalar_update(scope, node, protected, true),
            E::Standard(name) if standard::returns_iterator(name) => {
                self.standard_algorithm(scope, node, name, protected, true)
            }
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
            name if matches!(node.kind, E::Standard(_)) && standard::search_iterator(name) => {
                Err(borrow(format!(
                    "std::{name} の結果は変数への束縛・比較・逆参照に使ってください"
                )))
            }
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
        let pos = match (container(&left.ty), container(&right.ty)) {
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
            (Some(_), None) => 0,
            (None, Some(_)) => 1,
        };
        shift(scope, op, [left, right], pos, allow)
    }
}

fn shift(
    scope: &mut Scope,
    op: &str,
    values: [Value; 2],
    pos: usize,
    allow: bool,
) -> Result<Value> {
    let movable = container(&values[pos].ty).is_some_and(random_access);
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
