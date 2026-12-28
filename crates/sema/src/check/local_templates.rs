//! Typed selection of the standalone templates emitted before user definitions.
use super::{Checker, Result, dictionary, utility};
use crate::{
    Diagnostic, Type,
    functions::Mode,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str, method: bool) -> bool {
    match name {
        "abs" | "grid_bfs_dist_if" | "grid_bfs_if" => true,
        "transpose" | "rotate90" | "rotate90_left" | "rotate180" | "diagonal" | "anti_diagonal" => {
            true
        }
        "find_subgrid" | "expand_at" => method,
        "swap_key_value" => !method,
        _ => false,
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}
fn vec_of(ty: Type) -> Type {
    Type::new("vec", vec![ty])
}

impl Checker<'_> {
    pub(super) fn local_template(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, false, keywords.as_slice()),
            _ => return Err(unsupported("local template")),
        };
        // These calls are reached after the common keyword check.
        if !kwargs.is_empty() && matches!(name, "grid_bfs_dist_if" | "grid_bfs_if" | "find_subgrid")
        {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        }
        let plain = !typed && kwargs.is_empty();
        let args = node.args.as_slice();
        match name {
            "abs" => {
                if !plain || args.len() != 1 {
                    return Err(Diagnostic::new("abs(x) または x.abs() と書いてください"));
                }
                let value = self.expr(scope, &args[0], None, protected)?;
                let code = match value.ty.name.as_str() {
                    "f64" | "ld" => format!("std::fabs({})", value.code),
                    "u32" | "u64" | "u128" => {
                        format!("static_cast<{}>({})", cpp(&value.ty)?, value.code)
                    }
                    "i32" | "i64" | "i128" => {
                        scope.effects.add("CHECKED_ABS");
                        format!("::kuma_gen_abs<{}>({})", cpp(&value.ty)?, value.code)
                    }
                    _ => {
                        return Err(Diagnostic::new("abs の引数は整数か実数にしてください")
                            .at(args[0].site));
                    }
                };
                Ok(Value::new(code, value.ty))
            }
            "transpose" | "rotate90" | "rotate90_left" | "rotate180" | "diagonal"
            | "anti_diagonal" => {
                if !kwargs.is_empty() {
                    return Err(Diagnostic::new(
                        "この組み込み関数は名前付き引数に対応していません",
                    ));
                }
                self.copy_grid(scope, node, name, typed, protected)
            }
            "find_subgrid" => {
                if !plain || args.len() != 2 {
                    return Err(Diagnostic::new(
                        "grid.find_subgrid(pattern) と書いてください",
                    ));
                }
                self.find_subgrid(scope, &args[0], &args[1], protected)
            }
            "expand_at" => {
                if !plain || args.len() != 3 {
                    return Err(Diagnostic::new(
                        "対象.expand_at(i, (左, 右) => 条件) と書いてください",
                    ));
                }
                self.expand_at(scope, args, protected)
            }
            "grid_bfs_dist_if" | "grid_bfs_if" => {
                if !plain || !(3..=5).contains(&args.len()) {
                    return Err(Diagnostic::new(format!(
                        "{name}(盤面, 行, 列, 移動条件[, 方向]) または (盤面, 座標か始点の列, 移動条件[, 方向]) と書いてください"
                    )));
                }
                self.conditional_grid_bfs(scope, name, args, protected)
            }
            "swap_key_value" => {
                if typed || args.len() != 1 || kwargs.iter().any(|(name, _)| *name != "fields") {
                    return Err(Diagnostic::new(
                        "swap_key_value(a[, fields=true]) と書いてください",
                    ));
                }
                let fields = if let Some((_, option)) = kwargs.first() {
                    let E::Literal { ty: "bool", raw } = option.kind else {
                        return Err(Diagnostic::new(
                            "fields には true または false を直接指定してください",
                        )
                        .at(option.site));
                    };
                    raw == "true"
                } else {
                    false
                };
                self.reverse_index(scope, &args[0], hint, fields, protected)
            }
            _ => Err(unsupported(name)),
        }
    }

    fn copy_grid(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let diagonal = matches!(name, "diagonal" | "anti_diagonal");
        let args = &node.args;
        if typed || !(args.len() == 1 || !diagonal && args.len() == 2) {
            let signature = if diagonal { "grid" } else { "grid[, fill]" };
            return Err(Diagnostic::new(format!(
                "{name}({signature}) と書いてください"
            )));
        }
        // Only [] needs the fill value to infer its element type. Do not
        // evaluate it twice. The ordered call always emits the grid first.
        let empty = utility::empty_array(&args[0]);
        let fill = if empty && args.len() == 2 {
            Some(self.expr(scope, &args[1], None, protected)?)
        } else {
            None
        };
        let expected = empty.then(|| {
            let item = fill
                .as_ref()
                .map_or_else(|| Type::named("i64"), |v| v.ty.clone());
            vec_of(if item.name == "char" {
                Type::named("string")
            } else {
                vec_of(item)
            })
        });
        let grid = self.expr(scope, &args[0], expected.as_ref(), protected)?;
        if grid.ty.name == "matrix" && name == "transpose" && args.len() == 1 {
            scope.effects.uses_math = true;
            return Ok(Value::new(
                format!("::ac_detail::matrix::kuma_shaped_transpose({})", grid.code),
                grid.ty,
            ));
        }
        let bad_grid = || {
            Diagnostic::new(format!(
                "{name} には文字列の配列かコピーできる要素の二次元配列を渡してください"
            ))
            .at(args[0].site)
        };
        let row = grid
            .ty
            .args
            .first()
            .filter(|_| grid.ty.name == "vec")
            .ok_or_else(bad_grid)?;
        let cell = match (row.name.as_str(), row.args.as_slice()) {
            ("string", []) => Type::named("char"),
            ("vec", [item]) if self.supports_comparison(item, Comparison::Equality) => item.clone(),
            _ => return Err(bad_grid()),
        };
        let result = if diagonal {
            row.clone()
        } else {
            grid.ty.clone()
        };
        let mut values = vec![grid];
        if let Some(arg) = args.get(1) {
            let fill = if let Some(value) = fill {
                value
            } else {
                let mut guarded = protected.clone();
                guarded.extend(values[0].origins.iter().cloned());
                self.expr(scope, arg, Some(&cell), &guarded)?
            };
            values.push(
                fill.convert(&cell, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?,
            );
        }
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let call = format!("::{name}({})", ns.join(", "));
            if diagonal || name == "transpose" || ns.len() == 2 {
                call
            } else {
                format!(
                    "([&]() {{ if (!::ac_detail::grid::rectangular({})) throw std::invalid_argument(\"{name}: rows must have equal length\"); return {call}; }}())",
                    ns[0]
                )
            }
        })
    }

    fn find_subgrid(
        &mut self,
        scope: &mut Scope,
        board: &Expr<'_>,
        pattern: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (grid, pattern) = if utility::empty_array(board) {
            // A nonempty pattern supplies the row type of an empty grid.
            let default = vec_of(vec_of(Type::named("i64")));
            let pattern = self.expr(
                scope,
                pattern,
                utility::empty_array(pattern).then_some(&default),
                protected,
            )?;
            let expected = if pattern.ty.name == "vec" {
                &pattern.ty
            } else {
                &default
            };
            (self.expr(scope, board, Some(expected), protected)?, pattern)
        } else {
            let grid = self.expr(scope, board, None, protected)?;
            let mut guarded = protected.clone();
            guarded.extend(grid.origins.iter().cloned());
            let pattern = self.expr(
                scope,
                pattern,
                matches!(pattern.kind, E::Array).then_some(&grid.ty),
                &guarded,
            )?;
            (grid, pattern)
        };
        let cell = match (grid.ty.name.as_str(), grid.ty.args.as_slice()) {
            ("vec", [row]) if row.name == "string" => Some(Type::named("char")),
            ("vec", [row]) if row.name == "vec" => row.args.first().cloned(),
            _ => None,
        };
        if pattern.ty != grid.ty
            || !cell
                .as_ref()
                .is_some_and(|t| self.supports_comparison(t, Comparison::Equality))
        {
            return Err(Diagnostic::new(
                "find_subgrid には同じ型の文字列配列か二次元配列を使ってください",
            ));
        }
        let dynamic = !self.supports_comparison(&grid.ty, Comparison::NoDynamicModulus);
        scope.effects.add("FIND_SUBGRID");
        let result = Type::new("pair", vec![Type::named("i32"); 2]);
        ordered_with_borrow(scope, &[grid, pattern], result, true, |ns| {
            let call = format!("::kuma_rt::checked_find_subgrid({}, {})", ns[0], ns[1]);
            if dynamic {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({}); ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                    ns[0], ns[1]
                )
            } else {
                call
            }
        })
    }

    fn expand_at(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = vec_of(Type::named("i64"));
        let sequence = self.expr(
            scope,
            &args[0],
            utility::empty_array(&args[0]).then_some(&default),
            protected,
        )?;
        let element = match (sequence.ty.name.as_str(), sequence.ty.args.as_slice()) {
            ("string", _) => Type::named("char"),
            ("vec" | "array", [item, ..])
                if self.supports_comparison(item, Comparison::Ordered) =>
            {
                item.clone()
            }
            _ => {
                return Err(Diagnostic::new(
                    "expand_at は配列・固定長配列・文字列に使ってください",
                )
                .at(args[0].site));
            }
        };
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let center = self.expr(scope, &args[1], None, &guarded)?;
        if !center.ty.is_integer() {
            return Err(Diagnostic::new("expand_at の中心は整数にしてください").at(args[1].site));
        }
        let pred = self.local_predicate(scope, &args[2], Predicate::Expand(&element), &guarded)?;
        scope.effects.add("EXPAND_AT");
        ordered_with_borrow(scope, &[sequence, center], Type::named("i64"), true, |ns| {
            format!("::kuma_rt::checked_expand_at({}, {}, {pred})", ns[0], ns[1])
        })
    }

    fn conditional_grid_bfs(
        &mut self,
        scope: &mut Scope,
        name: &str,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let raw = self.expr(scope, &args[0], None, protected)?;
        let board = utility::grid_board(scope, raw, name).map_err(|e| e.at(args[0].site))?;
        let mut guarded = protected.clone();
        guarded.extend(board.origins.iter().cloned());
        let points = vec_of(Type::new("tuple", vec![Type::named("i64"); 2]));
        let start = self.expr(
            scope,
            &args[1],
            utility::empty_array(&args[1]).then_some(&points),
            &guarded,
        )?;
        let mut values = vec![board];
        let origins = start.origins.clone();
        if start.ty.is_integer() && args.len() >= 4 {
            let col = self.expr(scope, &args[2], None, &guarded)?;
            if !col.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の始点の座標は整数にしてください"))
                        .at(args[2].site),
                );
            }
            values.extend([utility::snapshot(start)?, utility::snapshot(col)?]);
        } else if utility::point(&start.ty) {
            values.push(utility::snapshot(start)?);
        } else {
            if !utility::item(&start.ty)
                .is_some_and(|item| item.is_integer() || utility::point(&item))
            {
                return Err(Diagnostic::new(format!(
                    "{name} の始点は行と列、座標の列、または頂点番号の列にしてください"
                ))
                .at(args[1].site));
            }
            values.push(start);
        }
        let tail = &args[values.len()..];
        if !(1..=2).contains(&tail.len()) {
            return Err(Diagnostic::new(format!(
                "{name} の移動条件と方向を確認してください"
            )));
        }
        guarded.extend(origins);
        let pred = self.local_predicate(scope, &tail[0], Predicate::Grid, &guarded)?;
        values.push(Value::new(pred, Type::named("function")));
        if let Some(arg) = tail.get(1) {
            let directions = self.expr(
                scope,
                arg,
                utility::empty_array(arg).then_some(&points),
                &guarded,
            )?;
            if !utility::item(&directions.ty).is_some_and(|t| utility::point(&t)) {
                return Err(
                    Diagnostic::new("移動方向には整数の組の列を指定してください").at(arg.site),
                );
            }
            values.push(directions);
        }
        if name == "grid_bfs_dist_if" {
            scope.effects.add("GRID_DISTANCE");
        } else {
            scope.effects.uses_graph_grid = true;
        }
        utility::grid_call(scope, &values, tail.len() == 2, name)
    }

    fn reverse_index(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        fields: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = if let Some(Type { name, args, .. }) = hint
            && name == "dict"
            && let [key, mapped] = args.as_slice()
        {
            vec_of(Type::new("pair", vec![mapped.clone(), key.clone()]))
        } else {
            vec_of(Type::named("i64"))
        };
        let source = self.expr(
            scope,
            node,
            utility::empty_array(node).then_some(&default),
            protected,
        )?;
        let kind = source.ty.name.as_str();
        let item = if matches!(kind, "deque" | "SortedList" | "Point") {
            source
                .ty
                .args
                .first()
                .cloned()
                .ok_or_else(|| unsupported(kind))?
        } else if dictionary::source_type(&source.ty) {
            source.ty.loop_element().map_err(|e| e.at(node.site))?
        } else {
            return Err(
                Diagnostic::new("swap_key_value には対応する列または辞書を渡してください")
                    .at(node.site),
            );
        };
        let (mapped, key, flip) = if fields {
            let record = item
                .name
                .strip_prefix("record:")
                .and_then(|name| self.records.info.iter().find(|r| r.name == name));
            let member = |name: &str| {
                record
                    .and_then(|record| record.fields.iter().find(|f| f.name == name))
                    .map(|f| f.ty.clone())
            };
            let (Some(first), Some(second)) = (member("first"), member("second")) else {
                return Err(Diagnostic::new(
                    "fields=true には first と second を持つ構造体の列を使ってください",
                )
                .at(node.site));
            };
            first.owned(false).map_err(|e| e.at(node.site))?;
            (first, second, true)
        } else if matches!(item.name.as_str(), "pair" | "tuple")
            && let [a, b] = item.args.as_slice()
        {
            (a.clone(), b.clone(), true)
        } else {
            (Type::named("i32"), item.clone(), false)
        };
        let key_record = key
            .name
            .strip_prefix("record:")
            .and_then(|name| self.records.info.iter().find(|r| r.name == name));
        if let Some(record) = key_record {
            // A deeper record requires its own nested key validation.
            if record.fields.iter().any(|f| has_record(&f.ty))
                || !self.supports_comparison(&key, Comparison::Ordered)
            {
                return Err(unsupported("compound record reverse-index key"));
            }
        } else if !dictionary::key_supported(&key) {
            if has_record(&key) {
                return Err(unsupported("nested record reverse-index key"));
            }
            return Err(Diagnostic::new(
                "swap_key_value の逆引きキーには対応する順序付き所有値を使ってください",
            )
            .at(node.site));
        }
        let result = Type::new("dict", vec![key.clone(), mapped]);
        let materialize = matches!(
            kind,
            "range" | "enumerate_view" | "zip_view" | "product_view"
        );
        let sorted = kind == "SortedList";
        let storage = cpp(&result)?;
        let item = cpp(&item)?;
        scope.effects.add("REVERSE_INDEX");
        dictionary::ordered_keys(scope, &[source], result, true, |scope, names| {
            let value = &names[0];
            let mut actual = if sorted {
                format!("{value}.values_view()")
            } else {
                value.clone()
            };
            if fields {
                actual = format!(
                    "std::views::transform({actual}, [](const {item}& item) {{ return std::tie(item.kuma_field_first, item.kuma_field_second); }})"
                );
            }
            let check = if let Some(record) = key_record {
                record
                    .fields
                    .iter()
                    .map(|f| dictionary::nested_check(scope, &f.ty, &format!("(key).{}", f.cpp)))
                    .collect::<String>()
            } else {
                dictionary::nested_check(scope, &key, "key")
            };
            if !check.is_empty() {
                actual.push_str(&format!(", [](const auto& key) {{ {check} }}"));
            }
            let call = format!(
                "::kuma_gen_reverse_index<{storage}, {item}, {flip}, {materialize}>({actual})"
            );
            if !materialize {
                return call;
            }
            scope.effects.add("VIEW_LENGTH");
            let capacity = scope.fresh("reverse_capacity");
            let (limit, reason) = if flip {
                (
                    format!("{storage}{{}}.max_size()"),
                    "dictionary capacity exceeded",
                )
            } else {
                (
                    "std::numeric_limits<int>::max()".to_owned(),
                    "input too large for i32 indices",
                )
            };
            format!(
                "([&]() {{ const ::i128 {capacity} = {limit}; if (::kuma_rt::bounded_sequence_length({value}, {capacity} + 1) > {capacity}) throw std::length_error(\"swap_key_value: {reason}\"); return {call}; }}())"
            )
        })
    }
    fn local_predicate(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        mode: Predicate<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let (count, element, observe, bad_shape, bad_result) = match mode {
            Predicate::Expand(t) => (
                2,
                t.clone(),
                true,
                "expand_at の条件は左右の要素を受け取る2引数の関数にしてください",
                "expand_at の条件は bool を返す必要があります",
            ),
            Predicate::Grid => (
                4,
                Type::named("i64"),
                false,
                "移動条件には4つの座標を受け取り bool を返す関数を指定してください",
                "移動条件は bool を返してください",
            ),
        };
        let arity_error = |actual| {
            if observe {
                Diagnostic::new(bad_shape)
            } else {
                Diagnostic::new(format!("引数は {actual} 個必要です（指定は {count} 個）"))
            }
        };
        let check = |target: &Type, mode: Mode| -> Result<()> {
            if mode != Mode::Value && target != &element {
                return Err(Diagnostic::new("参照引数の型は完全に一致させてください"));
            }
            if mode == Mode::Ref {
                return Err(Diagnostic::new(
                    "コールバックには値またはconst参照引数を使ってください",
                ));
            }
            infer::coerce(&element, target, None, Context::Implicit)?;
            Ok(())
        };
        let (code, result) = if self.is_local_arrow(scope, callback) {
            // expand_at checks arity before lowering and blames the use site.
            if observe {
                let arity = match callback.kind {
                    E::Name(name) => scope
                        .find(name)
                        .and_then(|s| self.closures.get(&s.code))
                        .and_then(|f| f.node.arrow()),
                    _ => callback.arrow(),
                };
                if arity.is_some_and(|params| params.len() != count) {
                    self.expr(scope, callback, None, protected)?;
                    return Err(Diagnostic::new(bad_shape).at(callback.site));
                }
            }
            self.arrow_callback(
                scope,
                callback,
                &vec![element.clone(); count],
                protected,
                observe,
            )?
        } else {
            self.expr(scope, callback, None, protected)?;
            let E::Name(name) = callback.kind else {
                return Err(Diagnostic::new(bad_shape).at(callback.site));
            };
            let Some(f) = self.functions.get(name) else {
                return Err(Diagnostic::new(bad_shape).at(callback.site));
            };
            let params = &f.signature.params;
            if params.len() != count {
                return Err(arity_error(params.len()).at(if observe {
                    callback.site
                } else {
                    f.site
                }));
            }
            for param in params {
                check(&param.ty, param.mode).map_err(|e| e.at(f.site))?;
            }
            self.resolve(scope, name)?;
            let sig = &self.functions[name].signature;
            (
                sig.code.clone(),
                sig.result.clone().ok_or_else(|| unsupported(name))?,
            )
        };
        if result.name != "bool" {
            return Err(Diagnostic::new(bad_result).at(callback.site));
        }
        Ok(code)
    }
}

enum Predicate<'a> {
    Expand(&'a Type),
    Grid,
}
fn has_record(ty: &Type) -> bool {
    ty.name.starts_with("record:") || ty.args.iter().any(has_record)
}

#[derive(Clone, Copy, PartialEq)]
enum Comparison {
    Ordered,
    Equality,
    Key,
    NoDynamicModulus,
}

impl Checker<'_> {
    // Records can refer to completed declarations only. Fold in that order so
    // repeated fields cannot cause exponential traversal of the record graph.
    fn supports_comparison(&self, ty: &Type, test: Comparison) -> bool {
        use Comparison::*;
        fn accepts(
            ty: &Type,
            test: Comparison,
            valid: &BTreeSet<&str>,
            keys: &BTreeSet<&str>,
        ) -> bool {
            if let Some(name) = ty.name.strip_prefix("record:") {
                return if test == Key {
                    keys.contains(name)
                } else {
                    valid.contains(name)
                };
            }
            let child = |t: &Type| accepts(t, test, valid, keys);
            if test == NoDynamicModulus {
                return ty.name != "dynamic_modint" && ty.args.iter().all(child);
            }
            ty.is_numeric()
                || (test == Equality && ty.is_modint())
                || match ty.name.as_str() {
                    "bool" | "char" | "string" => true,
                    "Point" | "descending_integral_key" if test == Ordered => {
                        ty.args.first().is_some_and(Type::is_integer)
                    }
                    "tuple" | "pair" => ty.args.iter().all(child),
                    "vec" if test != Ordered => ty.args.iter().all(child),
                    "array" | "deque" | "list" if test == Equality => {
                        ty.args.first().is_some_and(child)
                    }
                    "set" | "dict" if test == Equality => {
                        ty.args.iter().enumerate().all(|(i, t)| {
                            accepts(t, if i == 0 { Key } else { Equality }, valid, keys)
                        })
                    }
                    _ => false,
                }
        }
        let mut valid = BTreeSet::new();
        let mut keys = BTreeSet::new();
        if has_record(ty) {
            for record in &self.records.info {
                if record
                    .fields
                    .iter()
                    .all(|f| accepts(&f.ty, test, &valid, &keys))
                {
                    valid.insert(record.name.as_str());
                }
                if test == Equality
                    && record
                        .fields
                        .iter()
                        .all(|f| accepts(&f.ty, Key, &valid, &keys))
                {
                    keys.insert(record.name.as_str());
                }
            }
        }
        accepts(ty, test, &valid, &keys)
    }
}
