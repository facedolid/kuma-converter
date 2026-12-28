//! Checked sliding windows and their immutable row projections.
use super::{Checker, Result};
use crate::{
    Diagnostic, Location, Type,
    binding::Pattern,
    infer::Context,
    program::{Expr, ExprKind as E, Resolved, Statement, StatementKind as S},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn direct_width<'n, 'a>(source: &'n Expr<'a>) -> Option<&'n Expr<'a>> {
    match (&source.kind, source.args.as_slice()) {
        (
            E::Call {
                name: "windows",
                types,
                ..
            },
            [_, width],
        ) if types.is_empty() => Some(width),
        _ => None,
    }
}

pub(super) fn direct(scope: &Scope, node: &Expr<'_>) -> bool {
    let Some(width) = direct_width(node) else {
        return false;
    };
    let E::Name(name) = node.args[0].kind else {
        return false;
    };
    let Some(owner) = scope.independent(name) else {
        return false;
    };
    let eligible = match (owner.ty.name.as_str(), owner.ty.args.as_slice()) {
        ("string", []) => true,
        ("vec", [element]) => element.is_integer(),
        _ => false,
    };
    eligible
        && scope.find("windows").is_none()
        && match width.kind {
            E::Literal { .. } => true,
            E::Name(n) => scope
                .find(n)
                .is_none_or(|s| s.ty.is_integer() || s.ty.name == "bool"),
            _ => false,
        }
}

// Only one direct read of the complete row can use rolling state. A
// variable count key must be independent and invariant across iterations.
fn row_reduction(
    scope: &Scope,
    row: &str,
    site: &Expr<'_>,
    extended: bool,
    target: Option<&str>,
) -> bool {
    let E::Call { name, .. } = site.kind else {
        return false;
    };
    if name == row || !builtin(scope, site, name) {
        return false;
    }
    let owner = match (name, site.args.as_slice()) {
        ("count", [owner, key]) => {
            match key.kind {
                E::Literal {
                    ty: "i64" | "char", ..
                } => {}
                E::Name(name)
                    if extended
                        && target != Some(name)
                        && name != row
                        && scope.independent(name).is_some() => {}
                _ => return false,
            }
            owner
        }
        ("sum_all", [owner]) => owner,
        ("sum", [copy]) if builtin(scope, copy, "to_vec") && copy.args.len() == 1 => &copy.args[0],
        _ => return false,
    };
    matches!(owner.kind, E::Name(name) if name == row)
}

fn map_reduction<'n, 'a>(
    scope: &Scope,
    node: &'n Expr<'a>,
    extended: bool,
) -> Option<&'n Expr<'a>> {
    let [source, callback] = node.args.as_slice() else {
        return None;
    };
    if !matches!(node.kind, E::Call { method: true, .. })
        || !builtin(scope, node, "map")
        || !direct(scope, source)
    {
        return None;
    }
    let (E::Lambda { params }, [site]) = (&callback.kind, callback.args.as_slice()) else {
        return None;
    };
    let [row] = params.as_slice() else {
        return None;
    };
    row_reduction(scope, row, site, extended, None).then_some(site)
}

pub(super) fn observes_map(scope: &Scope, node: &Expr<'_>, extended: bool) -> bool {
    map_reduction(scope, node, extended).is_some()
}

pub(super) fn bind_row(
    scope: &mut Scope,
    source: &Expr<'_>,
    pattern: &Pattern<'_>,
    ty: &Type,
    item: &str,
) -> Result<bool> {
    let Pattern::Tuple(fields, site) = pattern else {
        return Ok(false);
    };
    if ty.name != "window_row" {
        return Ok(false);
    }
    let width = direct_width(source).ok_or_else(|| {
        Diagnostic::new("windows の分割束縛は ... in a.windows(k) と直接書いてください").at(*site)
    })?;
    if let E::Literal { ty: "i64", raw } = width.kind
        && let Some(value) = Value::integer_literal(raw, false)?.integer
        && value > 0
        && value != fields.len() as i128
    {
        return Err(
            Diagnostic::new("windows の幅と分割束縛の名前の数を一致させてください").at(*site),
        );
    }
    let element = ty.iter_element()?;
    for (i, part) in fields.iter().enumerate() {
        scope.bind_pattern(
            part,
            &element,
            &format!("{item}[{i}]"),
            true,
            &BTreeSet::new(),
        )?;
    }
    Ok(true)
}

impl Checker<'_> {
    pub(super) fn windows(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        arity: Option<usize>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let chunks = matches!(
            n.kind,
            E::Call { name: "chunks", .. } | E::KeywordCall { name: "chunks", .. }
        );
        let name = if chunks { "chunks" } else { "windows" };
        let invalid =
            || Diagnostic::new(format!("{name}(a, k) または a.{name}(k) と書いてください"));
        let [source, width] = n.args.as_slice() else {
            return Err(invalid());
        };
        if matches!(n.kind, E::KeywordCall { .. }) {
            return Err(invalid());
        }
        let empty = (matches!(source.kind, E::Array) && source.args.is_empty())
            .then(|| Type::new("vec", vec![Type::named("i64")]));
        let source = self.expr(scope, source, empty.as_ref(), protected)?;
        let supported = match (source.ty.name.as_str(), source.ty.args.as_slice()) {
            ("string", []) => true,
            ("vec", [element]) => {
                super::projections::check_key_work(&self.records, element)?;
                element.is_modint()
                    || super::projections::accepts_key(
                        &self.records,
                        element,
                        super::projections::KeyOrder::Optional,
                    )
            }
            _ => false,
        };
        if !supported {
            return Err(Diagnostic::new(format!(
                "{name} は対応する所有値の配列か文字列に使ってください"
            )));
        }
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let width = self.expr(scope, width, None, &guarded)?;
        if !width.ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} の幅は正の整数にしてください"
            )));
        }
        if chunks {
            let result = Type::new("vec", vec![source.ty.clone()]);
            let dynamic = super::projections::has_dynamic(&source.ty);
            return ordered_with_borrow(scope, &[source, width], result, true, |ns| {
                let call = format!("::kuma_rt::chunks_copy({}, {})", ns[0], ns[1]);
                if dynamic {
                    format!(
                        "([&]() {{ ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                        ns[0]
                    )
                } else {
                    call
                }
            });
        }
        scope.effects.add("WINDOWS_VIEW");
        let result = Type::new("windows_view", vec![source.ty.clone()]);
        let cpp = result
            .cpp()
            .ok_or_else(|| unsupported(&result.to_string()))?;
        let lvalue = source.lvalue;
        ordered_with_borrow(scope, &[source, width], result, true, |ns| {
            let receiver = if lvalue {
                ns[0].clone()
            } else {
                format!("std::move({})", ns[0])
            };
            let width = arity.map_or_else(
                || ns[1].clone(),
                |n| format!("::kuma_rt::checked_window_binding_width<{n}>({})", ns[1]),
            );
            format!("{cpp}({receiver}, {width})")
        })
    }

    pub(super) fn window_source(
        &mut self,
        scope: &mut Scope,
        source: &Expr<'_>,
        pattern: &Pattern<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let Pattern::Tuple(parts, _) = pattern
            && let Some(width) = direct_width(source)
            && !matches!(width.kind, E::Literal { ty: "i64", .. })
        {
            let result = self
                .windows(scope, source, Some(parts.len()), protected)
                .map_err(|e| e.at(source.site))?;
            self.record(source, &result);
            return Ok(result);
        }
        self.expr(scope, source, None, protected)
    }

    /// A rolling loop can update an independent numeric extremum in place.
    /// Keep normal target checks for the eager and optimized paths alike.
    pub(super) fn window_extremum(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [target, rhs] = n.args.as_slice() else {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        };
        let first = self.expr(scope, target, None, protected)?;
        first.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(first.origins.iter().cloned());
        let value = self.expr(scope, rhs, None, &guarded)?;
        if !(first.ty == value.ty && super::standard::ordered_element(&first.ty)
            || first.ty.is_numeric() && value.ty.is_numeric())
        {
            return Err(Diagnostic::new(format!(
                "{name} の候補は同じ順序付き型か数値にしてください"
            ))
            .at(rhs.site));
        }
        let maximum = name == "chmax";
        let routine = if first.ty.is_integer() && value.ty.is_integer() {
            format!("::kuma_rt::checked_integer_extreme_update<{maximum}>")
        } else {
            let cpp = first.ty.cpp().ok_or_else(|| unsupported(&first.ty.name))?;
            format!("::ac_detail::kuma_extreme_update<{maximum}, {cpp}>")
        };
        ordered_with_borrow(scope, &[first, value], Type::named("bool"), true, |ns| {
            format!("{routine}({}, {})", ns[0], ns[1])
        })
    }

    pub(super) fn row_method(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (arg, key) = match (name, n.args.as_slice()) {
            ("count_all", [arg, key]) => (arg, Some(key)),
            ("sum_all" | "to_vec", [arg]) => (arg, None),
            ("to_vec", _) => {
                return Err(Diagnostic::new("to_vec の列と関数の引数を確認してください"));
            }
            _ => {
                return Err(Diagnostic::new(format!(
                    "{name} の集約元と引数を確認してください"
                )));
            }
        };
        let method = matches!(n.kind, E::Call { method: true, .. });
        let empty = super::utility::empty_array(arg);
        let early = if empty && let Some(key) = key {
            Some(self.expr(scope, key, None, protected)?)
        } else {
            None
        };
        let hint = empty.then(|| {
            Type::new(
                "vec",
                vec![
                    early
                        .as_ref()
                        .map_or_else(|| Type::named("i64"), |item| item.ty.clone()),
                ],
            )
        });
        let value = self.expr(scope, arg, hint.as_ref(), protected)?;
        if name == "to_vec" && value.ty.name != "window_row" && value.ty.name != "Point" {
            if !super::dictionary::source_type(&value.ty) {
                return Err(Diagnostic::new("to_vec には対応する所有コレクション、整数範囲、または列を表すビューを使ってください").at(arg.site));
            }
            let element = match (value.ty.name.as_str(), value.ty.args.as_slice()) {
                ("SortedList" | "deque", [e, ..]) => e.clone(),
                _ => value.ty.iter_element().map_err(|e| e.at(arg.site))?,
            };
            element.owned(false)?;
            let result = Type::new("vec", vec![element]);
            let cpp = result.cpp().ok_or_else(|| unsupported("to_vec element"))?;
            let sorted = value.ty.name == "SortedList";
            return ordered_with_borrow(scope, &[value], result, true, |ns| {
                let owner = if sorted {
                    format!("{}.snapshot()", ns[0])
                } else {
                    ns[0].clone()
                };
                format!(
                    "([&]() {{ {cpp} output; for (const auto& item : {owner}) {{ output.emplace_back(item); }} return output; }}())"
                )
            });
        }
        if name == "to_vec" {
            let element = if value.ty.name == "Point" {
                value.ty.args[0].clone()
            } else {
                value.ty.iter_element()?
            };
            if value.ty.name != "Point"
                && (!method
                    || value.ty.name != "window_row"
                    || !(element.is_numeric()
                        || matches!(element.name.as_str(), "bool" | "char" | "string")))
            {
                return Err(Diagnostic::new("to_vec には対応する所有コレクション、整数範囲、または列を表すビューを使ってください").at(arg.site));
            }
            let result = Type::new("vec", vec![element]);
            let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
            return ordered_with_borrow(scope, &[value], result, true, |ns| {
                format!("{cpp}({0}.begin(), {0}.end())", ns[0])
            });
        }
        if method {
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        }
        if value.ty.name != "range" {
            value.ty.owned(false).map_err(|e| e.at(arg.site))?;
        }
        let (leaf, adapted) =
            super::projections::leaf_type(&value.ty).map_err(|e| e.at(arg.site))?;
        if let Some(key) = key {
            let target = if let Some(early) = early {
                early
            } else {
                let mut guarded = protected.clone();
                guarded.extend(value.origins.iter().cloned());
                self.expr(scope, key, None, &guarded)?
            };
            return self.count_nested(scope, n, value, leaf, target, adapted);
        }
        if !leaf.is_numeric() && !leaf.is_modint() && leaf.name != "string" {
            return Err(Diagnostic::new(
                "sum_all には数値・modint・文字列の葉や射影結果を使ってください",
            ));
        }
        if leaf.is_modint() {
            scope.effects.acl_modints.insert(leaf.name.clone());
        }
        let cpp = leaf.cpp().ok_or_else(|| unsupported(&leaf.name))?;
        let tmp = scope.fresh("tmp");
        let checked = |row: &str| {
            format!(
                "::ac_detail::nested_sum::kuma_reduce<false, {cpp}>({row}, std::identity{{}}, \"sum_all\")"
            )
        };
        let call = if self.facts.active() && direct(scope, arg) && leaf.is_integer() {
            let sum = self.rolling_helper(scope, n.site, false);
            let total = self.window_total(scope, n.site);
            format!(
                "{total}<{cpp}>({tmp}, {sum}<{cpp}>([](const auto& row) {{ return {}; }}))",
                checked("row")
            )
        } else if super::projections::has_dynamic(&value.ty) {
            format!(
                "([&]() {{ ::kuma_rt::validate_current_modints({tmp}); return {}; }}())",
                checked(&tmp)
            )
        } else {
            checked(&tmp)
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {tmp} = {}; return {call}; }}())",
                value.code
            ),
            leaf,
        ))
    }

    fn count_nested(
        &mut self,
        scope: &mut Scope,
        call: &Expr<'_>,
        value: Value,
        mut leaf: Type,
        key_value: Value,
        adapted: bool,
    ) -> Result<Value> {
        let key = &call.args[1];
        if leaf.name == "string" && key_value.ty.name == "char" {
            leaf = Type::named("char");
        }
        if !super::spread::equality(&self.records, &leaf, false) {
            return Err(Diagnostic::new(
                "count_all の葉と検索値は等価比較できる型にしてください",
            ));
        }
        let target = key_value
            .convert(&leaf, Context::Implicit)
            .map_err(|e| e.at(key.site))?;
        let source = scope.fresh("tmp");
        let needle = scope.fresh("tmp");
        let body = if self.facts.active()
            && direct(scope, &call.args[0])
            && (leaf.is_integer() || leaf.name == "char")
        {
            let count = self.rolling_helper(scope, call.site, true);
            let total = self.window_total(scope, call.site);
            // Preserve the checked fallback if rows * width may exceed i64.
            format!(
                "({source}.size() && {source}.size() > std::numeric_limits<long long>::max() / {source}[0].size() ? ::count_all({source}, {needle}) : {total}<long long>({source}, {count}({needle})))"
            )
        } else {
            let count = if adapted {
                let cpp = leaf.cpp().ok_or_else(|| unsupported(&leaf.name))?;
                format!("::ac_detail::nested_count::count_impl<{cpp}>({source}, {needle})")
            } else {
                format!("::count_all({source}, {needle})")
            };
            if super::projections::has_dynamic(&leaf) {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({source}); ::kuma_rt::validate_current_modints({needle}); return {count}; }}())"
                )
            } else {
                count
            }
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {source} = {}; auto&& {needle} = {}; return {body}; }}())",
                value.code, target.code
            ),
            Type::named("i64"),
        ))
    }

    fn window_total(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(scope, site, "window_total", "window_total", |name| {
            TOTAL.replace("HELPER", name)
        })
    }

    pub(super) fn window_callback(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        sequence: Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (E::Call { name, method, .. }, [source, callback]) = (&node.kind, node.args.as_slice())
        else {
            return Err(unsupported("windows callback"));
        };
        if !method {
            return Err(Diagnostic::new(format!(
                "{name} は配列・文字列に対応しています（辞書・整数範囲・windowsにはメンバ記法を使ってください）"
            )));
        }
        let split_error = || {
            Diagnostic::new(format!(
                "windows.{name} の分割引数は型なしのアロー関数を直接指定してください"
            ))
            .at(callback.site)
        };
        let row = sequence.ty.iter_element()?;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let mut arity = 0;
        let (mut code, result) = if self.is_local_arrow(scope, callback) {
            let closure = if callback.is_arrow() {
                let c = self.validate_arrow(scope, callback)?;
                self.record(callback, &Value::new("", Type::named("function")));
                c
            } else {
                let value = self.expr(scope, callback, None, protected)?;
                self.local_value(scope, callback, &value)?
            };
            let params = closure
                .node
                .arrow()
                .ok_or_else(|| unsupported("windows arrow"))?;
            if matches!(closure.node.kind, E::PatternLambda { .. }) {
                return Err(Diagnostic::new(format!(
                    "windows.{name} の分割引数は (x, y, ...) => ... と書いてください"
                ))
                .at(callback.site));
            }
            let types = if params.len() > 1 {
                if !callback.is_arrow() || params.iter().any(|(_, ty)| ty.is_some()) {
                    return Err(split_error());
                }
                arity = params.len();
                if let Some(Expr {
                    kind: E::Literal { ty: "i64", raw },
                    ..
                }) = direct_width(source)
                    && let Some(n) = Value::integer_literal(raw, false)?.integer
                    && n > 0
                    && n != arity as i128
                {
                    return Err(Diagnostic::new(
                        "windows の幅とアロー関数の引数の数を一致させてください",
                    )
                    .at(callback.site));
                }
                vec![row.iter_element()?; arity]
            } else {
                vec![row.clone()]
            };
            self.apply_callback(scope, &closure, &types, &guarded, Some(0))?
        } else {
            let function = self.expr(scope, callback, None, protected)?;
            if function.ty.name != "function" {
                return Err(Diagnostic::new(format!(
                    "{name} の第2引数はアロー関数にしてください"
                )));
            }
            if let E::Name(param) = callback.kind {
                let declared = self
                    .closures
                    .named
                    .get(&function.code)
                    .copied()
                    .unwrap_or(param);
                if self
                    .functions
                    .get(declared)
                    .is_some_and(|f| f.signature.params.len() > 1)
                {
                    return Err(split_error());
                }
            }
            self.search_callback(scope, callback, &row)?
        };
        let filter = *name == "filter";
        let ty = if filter {
            crate::infer::condition(&result)?;
            sequence.ty
        } else {
            result.owned(false)?;
            Type::new("vec", vec![result.clone()])
        };
        let source_name = scope.fresh("source");
        if self.facts.active()
            && scope.trace.is_none()
            && let Some(site) = map_reduction(scope, node, self.facts.extended())
            && let Some(rolling) =
                self.rolling_callback(scope, site, &row, &result, &code, protected)?
        {
            code = rolling;
        }
        let operation = if arity == 0 {
            (*name).to_owned()
        } else {
            format!("row_fields<{arity}, {filter}>")
        };
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {source_name} = {}; return {source_name}.{operation}({code}); }}())",
                sequence.code
            ),
            ty,
        ))
    }

    fn rolling_callback(
        &mut self,
        scope: &mut Scope,
        site: &Expr<'_>,
        ty: &Type,
        result: &Type,
        checked: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Option<String>> {
        let key = site.args.get(1);
        let element = ty.iter_element()?;
        if !result.is_integer() || key.is_none() && !element.is_integer() {
            return Ok(None);
        }
        let callback = if let Some(key) = key {
            // A named key of a different type must keep its checked
            // conversion inside the loop, including for zero-row views.
            if let E::Name(name) = key.kind
                && scope.find(name).is_none_or(|s| s.ty != element)
            {
                return Ok(None);
            }
            // Reuse the normal conversion without a second IR occurrence
            // for the key already checked as part of the count call.
            let nested = std::mem::replace(&mut self.probing, true);
            let operand = self.expr(scope, key, None, protected);
            self.probing = nested;
            let needle = operand?
                .convert(&element, Context::Implicit)
                .map_err(|e| e.at(site.site))?;
            let helper = self.rolling_helper(scope, site.site, true);
            format!("{helper}({})", needle.code)
        } else {
            let cpp = result.cpp().ok_or_else(|| unsupported(&result.name))?;
            let helper = self.rolling_helper(scope, site.site, false);
            let E::Call { name, .. } = site.kind else {
                return Ok(None);
            };
            let signature = format!("window_sum:{name}:{ty}:{}", result);
            let factory = self.helper(scope, site.site, signature, "window_sum", |factory| {
                format!("auto {factory}() {{ return {helper}<{cpp}>({checked}); }}")
            });
            format!("{factory}()")
        };
        Ok(Some(callback))
    }

    pub(super) fn rolling_helper(
        &mut self,
        scope: &mut Scope,
        site: Location,
        count: bool,
    ) -> String {
        scope.effects.rolling_windows = true;
        let (kind, body) = if count {
            ("rolling_count", COUNT)
        } else {
            ("rolling_sum", SUM)
        };
        self.helper(scope, site, kind, kind, |name| body.replace("HELPER", name))
    }

    /// Only one unconditional operation may be replaced by a moving state.
    /// Lower the original call first to retain all checks, temporaries and uses.
    pub(super) fn rolling_loop<'a>(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'a>,
        ty: &Type,
        item: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Option<(String, String, Statement<'a>)>> {
        // QueryCompiler visits the original assignment target before its
        // RHS and resolves a named count key only once.
        if ty.name != "window_row" || !self.facts.active() || scope.trace.is_some() {
            return Ok(None);
        }
        let S::For {
            pattern: Pattern::Name(row, _),
            structured: false,
            readonly: false,
            annotation: None,
            source,
            body,
        } = &n.kind
        else {
            return Ok(None);
        };
        let [stmt] = body.as_slice() else {
            return Ok(None);
        };
        if !direct(scope, source) {
            return Ok(None);
        }
        let (site, target) = match &stmt.kind {
            S::Assign {
                name,
                op: "=" | "+=" | "-=",
                rhs,
            } => (rhs, Some(*name)),
            S::Expression(expr) if builtin(scope, expr, "print") && expr.args.len() == 1 => {
                (&expr.args[0], None)
            }
            S::Expression(expr)
                if builtin(scope, expr, "chmax") || builtin(scope, expr, "chmin") =>
            {
                let [
                    Expr {
                        kind: E::Name(name),
                        ..
                    },
                    rhs,
                ] = expr.args.as_slice()
                else {
                    return Ok(None);
                };
                (rhs, Some(*name))
            }
            _ => return Ok(None),
        };
        if let Some(name) = target
            && !scope
                .independent(name)
                .is_some_and(|s| !s.readonly && s.ty.is_integer())
        {
            return Ok(None);
        }
        if !row_reduction(scope, row, site, self.facts.extended(), target) {
            return Ok(None);
        }
        let value = self.expr(scope, site, None, protected)?;
        let checked = format!("[&](const auto& {item}) {{ return {}; }}", value.code);
        let Some(callback) =
            self.rolling_callback(scope, site, ty, &value.ty, &checked, protected)?
        else {
            return Ok(None);
        };
        let state = scope.fresh("rolling");
        let total = scope.fresh("total");
        let reduced = Expr {
            site: site.site,
            kind: E::Resolved(Resolved(Box::new(Value::new(&total, value.ty)))),
            args: vec![],
        };
        let kind = match &stmt.kind {
            S::Assign { name, op, .. } => S::Assign {
                name,
                op,
                rhs: reduced,
            },
            S::Expression(expr) => {
                let E::Call { name, method, .. } = expr.kind else {
                    return Ok(None);
                };
                let mut args = Vec::new();
                if let Some(name) = target {
                    args.push(Expr {
                        site: expr.args[0].site,
                        kind: E::Name(name),
                        args: vec![],
                    });
                }
                args.push(reduced);
                S::Expression(Expr {
                    site: expr.site,
                    kind: E::Call {
                        name,
                        method,
                        types: vec![],
                    },
                    args,
                })
            }
            _ => unreachable!(),
        };
        Ok(Some((
            format!("auto {state} = {callback};\n"),
            format!("const auto {total} = {state}({item});\n"),
            Statement {
                site: stmt.site,
                kind,
            },
        )))
    }
}

fn builtin(scope: &Scope, expr: &Expr<'_>, name: &str) -> bool {
    matches!(&expr.kind, E::Call { name: n, types, .. }
        if *n == name && types.is_empty() && scope.find(n).is_none())
}

// These templates match the pure v2 runtime. The integer sum keeps separate
// positive and negative subtotals. If either overflows it rechecks this row
// in source order and uses the checked implementation for all later rows.
pub(super) const TOTAL: &str = r#"template<class T> T HELPER(const auto& rows, auto step) {
    T total{};
    for (const auto& row : rows) {
        const T next = step(row);
        if (__builtin_add_overflow(total, next, &total))
            throw std::overflow_error("sum_all: result does not fit the element type");
    }
    return total;
}"#;
const COUNT: &str = r#"auto HELPER(auto key) {
    return [key, ready=false, previous=false, matches=std::size_t{}](const auto& row) mutable -> long long {
        if (!ready) {
            for (auto x : row) matches += x == key;
            ready = true;
        } else {
            matches -= previous;
            matches += row[row.size()-1] == key;
        }
        previous = row[0] == key;
        if (matches > std::numeric_limits<long long>::max()) throw std::runtime_error("count overflows i64");
        return static_cast<long long>(matches);
    };
}"#;
const SUM: &str = r#"template<class T> auto HELPER(auto checked) {
    return [checked, ready=false, unsafe=false, previous=T{}, pos=T{}, neg=T{}](const auto& row) mutable -> T {
        if (unsafe) return checked(row);
        auto add = [&](T x) {
            T& part = x < 0 ? neg : pos;
            return __builtin_add_overflow(part, x, &part);
        };
        if (!ready) {
            for (auto x : row) if (add(x)) { unsafe = true; break; }
            ready = true;
        } else {
            (previous < 0 ? neg : pos) -= previous;
            unsafe = add(row[row.size()-1]);
        }
        if (unsafe) return checked(row);
        previous = row[0];
        return pos + neg;
    };
}"#;
