//! Checked segment-tree operations. An empty source may infer its element
//! type from a parameter annotation, an expected tree, or the identity.
use super::{Checker, Result, vector::element_cast};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    functions::{Mode, Parameter, Signature},
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::{BTreeMap, BTreeSet};

// The operator whitelist is intentionally narrower than ordinary expression
// checking. Field access is safe only along an already known value projection.
pub(super) struct Operator<'a, 'r> {
    pub(super) records: &'r super::records::Records<'a>,
    pub(super) locals: BTreeMap<String, Type>,
}

impl Operator<'_, '_> {
    fn projection(&self, expr: &Expr<'_>) -> Option<&Type> {
        match (&expr.kind, expr.args.as_slice()) {
            (E::Name(n), []) => self.locals.get(*n),
            (E::Member(name), [owner]) => {
                let ty = self.projection(owner)?;
                if matches!(ty.name.as_str(), "pair" | "tuple") && ty.args.len() == 2 {
                    return match *name {
                        "first" => ty.args.first(),
                        "second" => ty.args.get(1),
                        _ => None,
                    };
                }
                let record = self.records.get(ty.name.strip_prefix("record:")?).ok()?;
                Some(&record.fields.iter().find(|field| field.name == *name)?.ty)
            }
            (E::Index, [owner, index]) => {
                let ty = self.projection(owner)?;
                let E::Literal { ty: "i64", raw } = index.kind else {
                    return None;
                };
                if !matches!(ty.name.as_str(), "pair" | "tuple")
                    || !raw.bytes().all(|b| b.is_ascii_digit())
                {
                    return None;
                }
                ty.args.get(raw.parse::<usize>().ok()?)
            }
            _ => None,
        }
    }

    fn safe(&self, expr: &Expr<'_>) -> bool {
        if self.projection(expr).is_some() {
            return true;
        }
        let allowed = match &expr.kind {
            E::Literal { ty, .. } => {
                matches!(*ty, "i32" | "i64" | "f64" | "bool" | "string" | "char")
            }
            E::Binary(op) => matches!(
                *op,
                "+" | "-"
                    | "*"
                    | "%"
                    | "&"
                    | "|"
                    | "^"
                    | "=="
                    | "!="
                    | "<"
                    | "<="
                    | ">"
                    | ">="
                    | "&&"
                    | "||"
            ),
            E::Unary(op) => matches!(*op, "+" | "-" | "!" | "~"),
            E::Conditional => expr.args.len() == 3,
            E::Tuple => expr.args.len() >= 2,
            E::Call {
                name,
                method: false,
                types,
            } => match *name {
                "min" | "max" | "pair" => types.is_empty() && expr.args.len() == 2,
                "modint" => types.len() == 1 && expr.args.len() <= 1,
                "mint998244353" | "mint1000000007" => types.is_empty() && expr.args.len() == 1,
                _ => {
                    types.is_empty()
                        && self
                            .records
                            .get(name)
                            .is_ok_and(|r| r.fields.len() == expr.args.len())
                }
            },
            _ => false,
        };
        allowed && expr.args.iter().all(|e| self.safe(e))
    }

    // Only numeric expressions are permitted beyond a simple projection.
    // Use an isolated scope so inference cannot consume real temporary names.
    fn numeric(&self, expr: &Expr<'_>, scope: &mut Scope) -> Result<Value> {
        let invalid = || {
            Diagnostic::new("segment_tree のローカル変数には検査可能な値や数値式を使ってください")
        };
        if let Some(ty) = self
            .projection(expr)
            .filter(|t| t.is_number() || t.is_modint())
        {
            return Ok(Value::new("", ty.clone()));
        }
        match (&expr.kind, expr.args.as_slice()) {
            (
                E::Literal {
                    ty: ty @ ("i32" | "i64" | "f64"),
                    ..
                },
                [],
            ) => Ok(Value::new("", Type::named(*ty))),
            (E::Unary("+" | "-"), [x]) => self.numeric(x, scope),
            (E::Binary(op @ ("+" | "-" | "*" | "/" | "%")), [left, right]) => {
                let a = self.numeric(left, scope)?;
                let b = self.numeric(right, scope)?;
                if a.ty.is_modint() || b.ty.is_modint() {
                    return super::modint::binary(scope, op, a, b);
                }
                Value::binary(scope, op, a, b)
            }
            _ => Err(invalid()),
        }
    }

    pub(super) fn validate(
        &mut self,
        checker: &Checker<'_>,
        body: &[Statement<'_>],
        expression: Option<&Expr<'_>>,
    ) -> Result<()> {
        let (locals, value) = if let Some(value) = expression {
            (body, value)
        } else {
            let Some((
                Statement {
                    kind:
                        S::Return {
                            value: Some(value), ..
                        },
                    ..
                },
                locals,
            )) = body.split_last()
            else {
                return Err(Diagnostic::new(
                    "segment_tree の演算関数は最後にreturn式が必要です",
                ));
            };
            (locals, value)
        };
        for stmt in locals {
            let invalid = || {
                Diagnostic::new("segment_tree の演算関数では検査可能な値のローカル宣言だけ使えます")
            };
            let S::Declare {
                names,
                annotation: None | Some("auto"),
                init,
                ..
            } = &stmt.kind
            else {
                return Err(invalid());
            };
            let [name] = names.as_slice() else {
                return Err(invalid());
            };
            if self.locals.contains_key(*name)
                || super::capture::builtin_name(name)
                || self.records.contains(name)
                || checker.functions.contains_key(name)
            {
                return Err(Diagnostic::new(
                    "segment_tree の演算関数で名前の重複は使えません",
                ));
            }
            let ty = if let Some(ty) = self.projection(init) {
                ty.clone()
            } else {
                let ty = self.numeric(init, &mut Scope::new(true, false))?.ty;
                if !ty.is_number() && !ty.is_modint() {
                    return Err(Diagnostic::new("segment_tree の数値式の型を確認できません"));
                }
                ty
            };
            self.locals.insert((*name).to_owned(), ty);
        }
        if !self.safe(value) {
            return Err(Diagnostic::new(
                "segment_tree の演算関数は引数と検査可能な演算だけを使ってください",
            ));
        }
        Ok(())
    }
}

pub(super) fn supported(records: &super::records::Records<'_>, ty: &Type) -> Result<bool> {
    use super::projections::{KeyOrder, accepts_key, check_key_work};
    check_key_work(records, ty)?;
    Ok(ty.is_modint()
        || accepts_key(records, ty, KeyOrder::Plain)
        || accepts_key(records, ty, KeyOrder::Collection))
}

impl Checker<'_> {
    pub(super) fn tree_source(
        &mut self,
        scope: &mut Scope,
        data: &Expr<'_>,
        declared: Option<&Type>,
        fallback: &Type,
        force_hint: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let Some(explicit) = declared.filter(|t| t.is_integer() && matches!(data.kind, E::Array))
        {
            let mut items = Vec::new();
            for item in &data.args {
                let value = self.expr(scope, item, Some(explicit), protected)?;
                items.push(element_cast(scope, value, explicit).map_err(|e| e.at(item.site))?);
            }
            let ty = Type::new("vec", vec![explicit.clone()]);
            let cpp = ty.cpp().ok_or_else(|| unsupported("segment_tree source"))?;
            let result = snapshots(scope, &items, ty, |ns| {
                format!("{cpp}{{{}}}", ns.join(", "))
            })?;
            self.record(data, &result);
            Ok(result)
        } else {
            let hint = (force_hint || matches!(data.kind, E::Array) && data.args.is_empty())
                .then(|| Type::new("vec", vec![fallback.clone()]));
            self.expr(scope, data, hint.as_ref(), protected)
        }
    }

    pub(super) fn additive_tree(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if types.len() > 1 {
            return Err(Diagnostic::new(
                "segment_tree の型指定と引数を確認してください",
            ));
        }
        let mut element = types
            .first()
            .map(|t| parse_type_with_records(t, self.records.names()))
            .transpose()?
            .or_else(|| {
                hint.filter(|t| t.name == "segment_tree")?
                    .args
                    .first()
                    .cloned()
            });
        let default = Type::named("i64");
        let mut source = if let Some(data) = node.args.first() {
            self.table_source(
                scope,
                data,
                element.as_ref(),
                element.as_ref().unwrap_or(&default),
                element.is_some(),
                protected,
            )?
        } else {
            Value::new("0LL", default.clone())
        };
        if matches!(node.kind, E::DirectInit { .. })
            && node.args.len() == 1
            && Some(&source.ty) == hint
        {
            source
                .ty
                .owned(false)
                .map_err(|e| e.at(node.args[0].site))?;
            return Ok(source);
        }
        let length = source.ty.is_integer();
        let mut guard = protected.clone();
        if !length {
            let [item] = source.ty.args.as_slice() else {
                if matches!(node.kind, E::DirectInit { .. }) && source.ty.loop_element().is_err() {
                    return Err(Diagnostic::new(
                        "segment_tree には要素数、初期値の配列、または同じ型の木を指定してください",
                    )
                    .at(node.args[0].site));
                }
                return Err(unsupported("segment_tree collection"));
            };
            if source.ty.name != "vec" || element.as_ref().is_some_and(|ty| ty != item) {
                return Err(unsupported("segment_tree source conversion"));
            }
            element = Some(item.clone());
            guard.extend(source.origins.iter().cloned());
        }
        let supplied = if let Some(id) = node.args.get(1) {
            let target = element.as_ref();
            if let E::Name(key) = id.kind
                && target.is_none()
                && scope.find(key).is_some_and(|v| v.ty.name == "function")
            {
                scope.record_use(key, id.site);
                return Err(Diagnostic::new(
                    "segment_tree の既定演算には数値・文字列・固定法modintを使ってください",
                ));
            }
            let value = self.expr(scope, id, target, &guard)?;
            let ty = element.get_or_insert_with(|| value.ty.clone());
            Some(element_cast(scope, value, ty).map_err(|e| e.at(id.site))?)
        } else {
            None
        };
        let element = element.unwrap_or(default);
        if !element.is_numeric() && !element.is_modint() && element.name != "string" {
            return Err(Diagnostic::new(
                "segment_tree の既定演算には数値・文字列・固定法modintを使ってください",
            ));
        }
        let t = element
            .cpp()
            .ok_or_else(|| unsupported("segment_tree type"))?;
        let id = supplied.unwrap_or_else(|| {
            Value::new(format!("std::type_identity_t<{t}>{{}}"), element.clone())
        });
        let combine = if element.is_integer() {
            format!("&::ac_detail::algorithm::checked_segment_sum<{t}>")
        } else {
            format!("+[]({t} a, {t} b) -> {t} {{ return a + b; }}")
        };
        if length {
            source = super::utility::snapshot(source)?;
        }
        let result = Type::new("segment_tree", vec![element]);
        let cpp = result.cpp().ok_or_else(|| unsupported("segment_tree"))?;
        scope.effects.annotation(&result);
        ordered_with_borrow(scope, &[source, id], result, true, |ns| {
            construct(&cpp, &ns[0], &ns[1], &combine, length)
        })
    }

    pub(super) fn segment_access(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let [receiver, args @ ..] = node.args.as_slice() else {
            return Err(unsupported("segment_tree receiver"));
        };
        let (name, plain) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.is_empty()),
            E::KeywordCall { name, .. } => (*name, false),
            _ => return Err(unsupported("segment_tree access")),
        };
        // Collection overload probes before the segment tree candidate.
        let (arity, probes) = match name {
            "get" => (1, 4),
            "set" => (2, 5),
            "prod" => (2, 2),
            _ => return Err(unsupported(name)),
        };
        let owner = self.receiver_with_probes(scope, node, receiver, protected, probes)?;
        let ("segment_tree", [element]) = (owner.ty.name.as_str(), owner.ty.args.as_slice()) else {
            return Err(unsupported(name));
        };
        if !plain || args.len() != arity {
            return Err(Diagnostic::new(format!(
                "segment_tree の {name} の引数を確認してください"
            )));
        }
        if super::projections::has_dynamic(element) {
            return Err(unsupported("segment_tree dynamic modulus"));
        }
        let update = name == "set";
        if update {
            owner.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(owner.origins);
        let mut values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if !values[0].ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} の添字は整数にしてください"
            )));
        }
        if name == "prod" && !values[1].ty.is_integer() {
            return Err(Diagnostic::new("prod の端点は整数にしてください"));
        }
        let result = if update {
            let supplied = values
                .pop()
                .ok_or_else(|| unsupported("segment_tree value"))?;
            values.push(element_cast(scope, supplied, element).map_err(|e| e.at(args[1].site))?);
            Type::named("void")
        } else {
            element.clone()
        };
        let tree = scope.fresh("segment_tree");
        let storage = format!("{tree}.checked_range()");
        let ret = if update { "" } else { "return " };
        let call = snapshots(scope, &values, result, |ns| {
            let start = &ns[0];
            let (check, operation) = if name == "prod" {
                let end = &ns[1];
                (
                    format!(
                        "if ({start} < 0 || {end} < 0 || {start} > {storage}.size() || {end} > {storage}.size() || static_cast<int>({start}) > static_cast<int>({end})) throw std::out_of_range(\"segment_tree: invalid interval\"); "
                    ),
                    format!("prod(static_cast<int>({start}), static_cast<int>({end}))"),
                )
            } else {
                let op = if update {
                    format!("set_checked(static_cast<int>({start}), {})", ns[1])
                } else {
                    format!("get(static_cast<int>({start}))")
                };
                (
                    format!(
                        "if ({start} < 0 || {start} >= {storage}.size()) throw std::out_of_range(\"segment_tree: invalid index\"); "
                    ),
                    op,
                )
            };
            format!("([&]() {{ {check}{ret}{storage}.{operation}; }}())")
        })?;
        Ok(Value::new(
            format!(
                "([&]() {{ auto&& {tree} = {}; {ret}{}; }}())",
                owner.code, call.code
            ),
            call.ty,
        ))
    }

    // A tree stores its binary operator beyond the creating expression.
    // Capture each approved value by copy, in order of first use.
    pub(super) fn segment_arrow(
        &mut self,
        scope: &mut Scope,
        closure: &super::closures::Closure<'_>,
        params: Vec<Parameter>,
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let arrow = closure.node;
        let (body, expression) = match (&arrow.kind, arrow.args.as_slice()) {
            (E::BlockLambda { body, .. }, []) => (body.as_slice(), None),
            (_, [value]) => (&[][..], Some(value)),
            _ => return Err(unsupported("segment_tree callback")),
        };
        let mut locals = closure
            .captures
            .iter()
            .map(|(name, sym)| (name.clone(), sym.ty.clone()))
            .collect::<BTreeMap<_, _>>();
        locals.extend(params.iter().map(|p| (p.name.clone(), p.ty.clone())));
        Operator {
            records: &self.records,
            locals,
        }
        .validate(self, body, expression)?;
        let mut snapshots = closure.captures.clone();
        let mut capture = Vec::new();
        let mut seen = BTreeSet::new();
        let values = body
            .iter()
            .filter_map(|s| match &s.kind {
                S::Declare { init, .. }
                | S::Return {
                    value: Some(init), ..
                } => Some(init),
                _ => None,
            })
            .chain(expression);
        for value in values {
            let mut walk = vec![value];
            while let Some(e) = walk.pop() {
                if let E::Name(name) = e.kind
                    && let Some(symbol) = snapshots.get_mut(name)
                    && seen.insert(name)
                {
                    let local = scope.fresh("aggregate_capture");
                    capture.push(format!("{local} = {}", symbol.code));
                    symbol.origins = BTreeSet::from([local.clone()]);
                    symbol.code = local;
                    symbol.readonly = true;
                    // The editor sees a new internal snapshot, not a second
                    // reference to the original variable's declaration.
                    symbol.definition = None;
                }
                walk.extend(e.args.iter().rev());
            }
        }
        if snapshots.len() != capture.len() {
            return Err(unsupported("segment_tree capture"));
        }
        let signature = Signature {
            code: "[]".into(),
            params,
            result: Some(element.clone()),
        };
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported("segment_tree arrow element"))?;
        scope.at_site(arrow.site, |scope| {
            scope.with_captures(&snapshots, |scope| {
                for p in &signature.params {
                    scope.bind(&p.name, p.ty.clone())?.readonly = p.mode == Mode::Const;
                }
                let args = super::parameters(&signature, Some(scope))?;
                let code = if let Some(expr) = expression {
                    let value = self.expr(scope, expr, Some(element), protected)?;
                    value.ty.owned(true).map_err(|e| e.at(arrow.site))?;
                    let value = value
                        .convert(element, crate::infer::Context::Implicit)
                        .map_err(|e| e.at(arrow.site))?;
                    format!("return {};", value.code)
                } else {
                    let mut ctx = super::Context {
                        function: Some(signature),
                        protected: protected.clone(),
                        ..Default::default()
                    };
                    let (code, _) = self.block(scope, body, &mut ctx, false)?;
                    if ctx.returns.as_slice() != std::slice::from_ref(element) {
                        return Err(Diagnostic::new(format!(
                            "再帰関数は {element} を返してください"
                        ))
                        .at(arrow.site));
                    }
                    self.inline.insert(code)
                };
                let code = format!("[{}]({args}) -> {cpp} {{\n{code}\n}}", capture.join(", "));
                Ok(if capture.is_empty() {
                    format!("+({code})")
                } else {
                    code
                })
            })
        })
    }

    pub(super) fn named_segment_tree(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let invalid =
            || Diagnostic::new("segment_tree(列または長さ, 演算関数, 単位元) と書いてください");
        let [data, op, unit] = node.args.as_slice() else {
            return Err(invalid());
        };
        if types.len() > 1 {
            return Err(invalid());
        }
        let invalid_op = || {
            Diagnostic::new("segment_tree の演算には通常関数かアロー関数を指定してください")
                .at(op.site)
        };
        let arity =
            || Diagnostic::new("segment_tree の演算関数は同型の引数2個が必要です").at(op.site);
        let mut named = None;
        let arrow = if op.is_arrow() {
            let closure = self.validate_arrow(scope, op)?;
            self.record(op, &Value::new("", Type::named("function")));
            Some(closure)
        } else {
            let E::Name(name) = op.kind else {
                return Err(invalid_op());
            };
            let binding = scope.lookup(name).map_err(|e| e.at(op.site))?.code.clone();
            scope.record_use(name, op.site);
            if let Some(closure) = self.closures.get(&binding) {
                Some(closure)
            } else {
                if !scope.with_globals(|s| s.find(name).is_some_and(|sym| sym.code == binding)) {
                    return Err(invalid_op());
                }
                named = Some(name);
                None
            }
        };
        let annotations = if let Some(closure) = &arrow {
            for symbol in closure.captures.values() {
                if super::projections::has_dynamic(&symbol.ty) {
                    return Err(unsupported("segment_tree dynamic capture"));
                }
                if !supported(&self.records, &symbol.ty)? {
                    return Err(Diagnostic::new(format!(
                        "segment_tree のアロー演算で捕捉できない型です: {}",
                        symbol.ty
                    ))
                    .at(op.site));
                }
            }
            let params = closure.node.arrow().ok_or_else(arity)?;
            if params.len() != 2 || matches!(closure.node.kind, E::PatternLambda { .. }) {
                return Err(arity());
            }
            params
                .into_iter()
                .map(|(name, ty)| {
                    let p = ty
                        .map(|t| Parameter::parse_with_records(name, t, self.records.names()))
                        .transpose()?;
                    Ok((name.to_owned(), p))
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let params = &self
                .functions
                .get(named.ok_or_else(invalid_op)?)
                .ok_or_else(invalid_op)?
                .signature
                .params;
            if params.len() != 2 {
                return Err(arity());
            }
            params
                .iter()
                .map(|p| (p.name.clone(), Some(p.clone())))
                .collect::<Vec<_>>()
        };
        let declared = types
            .first()
            .map(|t| parse_type_with_records(t, self.records.names()))
            .transpose()?;
        let target = hint
            .filter(|t| arrow.is_some() && t.name == "segment_tree")
            .and_then(|t| t.args.first());
        let requested = declared.as_ref().or(target);
        let op_type = annotations
            .iter()
            .find_map(|(_, p)| p.as_ref().map(|p| p.ty.clone()));
        let mut inferred = if arrow.is_some() {
            requested.cloned().or(op_type)
        } else {
            op_type
        };
        let mut identity = None;
        if inferred.is_none() && super::utility::empty_array(data) {
            let value = self.expr(scope, unit, None, protected)?;
            inferred = Some(value.ty.clone());
            identity = Some(value);
        }
        let force_hint = arrow.is_some() && inferred.is_some() && matches!(data.kind, E::Array);
        let mut source = self.table_source(
            scope,
            data,
            requested,
            inferred.as_ref().unwrap_or(&Type::named("i64")),
            force_hint,
            protected,
        )?;
        let length = source.ty.is_integer();
        let element = if length {
            if let Some(ty) = inferred {
                ty
            } else {
                let value = self.expr(scope, unit, None, protected)?;
                let ty = value.ty.clone();
                identity = Some(value);
                ty
            }
        } else {
            source.ty.loop_element().map_err(|_| {
                Diagnostic::new("segment_tree には走査できる列を渡してください").at(data.site)
            })?
        };
        if requested.is_some_and(|ty| ty != &element) {
            if !length {
                return Err(unsupported("segment_tree element conversion"));
            }
            return Err(Diagnostic::new(
                "segment_tree の明示要素型を配列・演算関数と揃えてください",
            ));
        }
        if super::projections::has_dynamic(&element) {
            return Err(unsupported("segment_tree dynamic modulus"));
        }
        if !supported(&self.records, &element)? {
            return Err(Diagnostic::new(
                "segment_tree の要素型は対応する所有値または固定法modintにしてください",
            ));
        }
        let incompatible = || {
            Diagnostic::new(format!(
                "segment_tree の関数は要素型を2つ受け取り、{element} を返してください"
            ))
            .at(op.site)
        };
        let params = annotations
            .into_iter()
            .map(|(name, p)| {
                p.unwrap_or_else(|| Parameter {
                    name,
                    ty: element.clone(),
                    mode: Mode::Value,
                })
            })
            .collect::<Vec<_>>();
        if params
            .iter()
            .any(|p| p.ty != element || p.mode == Mode::Ref)
        {
            return Err(incompatible());
        }
        if !length && source.ty.name != "vec" {
            return Err(unsupported("segment_tree non-vector source"));
        }
        let (callback, materialize) = if let Some(closure) = &arrow {
            let code = self
                .segment_arrow(scope, closure, params, &element, protected)
                .map_err(|e| e.at(op.site))?;
            (code, !closure.captures.is_empty())
        } else {
            let name = named.ok_or_else(invalid_op)?;
            self.resolve(scope, name)?;
            let function = &self.functions[name];
            if function.signature.result.as_ref() != Some(&element) {
                return Err(incompatible());
            }
            Operator {
                records: &self.records,
                locals: params.into_iter().map(|p| (p.name, p.ty)).collect(),
            }
            .validate(self, function.body, None)
            .map_err(|e| e.at(op.site))?;
            (format!("&{}", function.signature.code), true)
        };
        let mut guarded = protected.clone();
        if !length {
            guarded.extend(source.origins.iter().cloned());
        }
        let id = if let Some(value) = identity {
            value
        } else {
            self.expr(scope, unit, arrow.is_some().then_some(&element), &guarded)?
        };
        let id = element_cast(scope, id, &element)?;
        let result = Type::new("segment_tree", vec![element]);
        scope.effects.annotation(&result);
        let cpp = result.cpp().ok_or_else(|| unsupported("segment_tree"))?;
        if length {
            if source.ty.name == "i32" {
                source.ty = Type::named("i64");
            }
            let scalar = source
                .ty
                .cpp()
                .ok_or_else(|| unsupported("segment_tree length"))?;
            source.code = format!("static_cast<{scalar}>({})", source.code);
        }
        if !materialize {
            return ordered_with_borrow(scope, &[source, id], result, true, |ns| {
                construct(&cpp, &ns[0], &ns[1], &callback, length)
            });
        }
        let callback = Value::new(callback, Type::named("function"));
        ordered_with_borrow(scope, &[source, callback, id], result, true, |ns| {
            let [data, op, unit] = [&ns[0], &ns[1], &ns[2]];
            construct(&cpp, data, unit, op, length)
        })
    }
}

fn construct(cpp: &str, data: &str, unit: &str, op: &str, length: bool) -> String {
    if length {
        format!(
            "([&]() {{ if ({data} < 0 || {data} > std::numeric_limits<int>::max()) throw std::out_of_range(\"segment_tree: invalid length\"); return {cpp}(static_cast<int>({data}), {unit}, {op}); }}())"
        )
    } else {
        format!("{cpp}({data}, {unit}, {op})")
    }
}
