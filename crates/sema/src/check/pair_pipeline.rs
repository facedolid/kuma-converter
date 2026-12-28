//! Immediate lazy pipelines. Source views only live through the terminal,
//! and adjacent pairs stay borrowed until the first map materializes a value.
use super::{
    Checker, Result,
    dictionary::nested_check_with,
    projections::{self, KeyOrder},
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn terminal(name: &str) -> bool {
    matches!(
        name,
        "sum" | "count" | "any" | "all" | "collect" | "fold" | "min_by" | "max_by"
    )
}

fn method<'a>(node: &Expr<'a>) -> Option<&'a str> {
    match node.kind {
        E::Call {
            name, method: true, ..
        }
        | E::KeywordCall {
            name, method: true, ..
        } => Some(name),
        _ => None,
    }
}

fn lazy(node: &Expr<'_>) -> bool {
    matches!(
        node.kind,
        E::Call { name: "lazy", .. } | E::KeywordCall { name: "lazy", .. }
    )
}

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    let mut current = node;
    while !lazy(current) {
        let Some(base) = current.args.first() else {
            return false;
        };
        // A method outside an existing terminal acts on the completed value.
        if method(current).is_none() || method(base).is_some_and(terminal) {
            return false;
        }
        current = base;
    }
    true
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn scalar(ty: &Type) -> bool {
    ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char" | "string")
}

fn selection_key(ty: &Type) -> bool {
    match ty.name.as_str() {
        "optional" | "vec" | "array" | "deque" | "list" => {
            ty.args.first().is_some_and(selection_key)
        }
        "pair" | "tuple" => ty.args.iter().all(selection_key),
        _ => scalar(ty),
    }
}

fn projected(ty: &Type) -> bool {
    match ty.name.as_str() {
        "array" => ty.args.first().is_some_and(projected),
        "pair" | "tuple" | "optional" | "vec" | "deque" | "list" | "set" | "multiset" | "dict"
        | "multimap" | "unordered_set" | "unordered_multiset" | "unordered_map"
        | "unordered_multimap" | "queue" | "stack" => ty.args.iter().all(projected),
        _ => scalar(ty) || ty.is_modint() || ty.name.starts_with("record:"),
    }
}

// Validate the root and terminal before visiting the source. Stage callbacks
// are then checked in evaluation order, under source protection.
fn stages<'n, 'a>(node: &'n Expr<'a>) -> Result<(&'n Expr<'a>, Vec<&'n Expr<'a>>)> {
    let mut cursor = node;
    let mut stages = Vec::new();
    while !lazy(cursor) {
        if matches!(cursor.kind, E::KeywordCall { .. }) {
            return Err(
                Diagnostic::new("lazyチェーンは位置引数だけに対応しています").at(cursor.site),
            );
        }
        stages.push(cursor);
        cursor = &cursor.args[0];
    }
    if !matches!(&cursor.kind, E::Call { types, .. } if types.is_empty()) || cursor.args.len() != 1
    {
        return Err(Diagnostic::new(
            "lazy(a).map(f).sum() など、終端操作まで1つの式で書いてください",
        ));
    }
    let E::Call { name, types, .. } = &node.kind else {
        return Err(unsupported("lazy terminal"));
    };
    if !terminal(name) {
        return Err(Diagnostic::new(
            "lazyはcollect/sum/count/any/all/fold/min_by/max_byまで1つの式で使ってください。保存・返却はできません",
        ));
    }
    match *name {
        "fold" if node.args.len() != 3 || !types.is_empty() => {
            return Err(Diagnostic::new(
                "lazy(...).fold(初期値, 2引数の関数) と書いてください",
            ));
        }
        "min_by" | "max_by" if node.args.len() != 2 || !types.is_empty() => {
            return Err(Diagnostic::new(format!(
                "lazy(...).{name}(1引数の関数) と書いてください"
            )));
        }
        "fold" | "min_by" | "max_by" => (),
        _ if node.args.len() != 1 => {
            return Err(Diagnostic::new(
                "lazyの終端操作に引数はありません。条件はfilter/mapへ指定してください",
            ));
        }
        _ => (),
    }
    Ok((cursor, stages))
}

// The first map switches the item from a borrowed row to an owned value.
// Filtering alone never changes the representation or callback convention.
struct Item {
    value: Value,
    borrowed: bool,
    fast: bool,
}

impl Item {
    fn owned_code(&self) -> Result<String> {
        let name = &self.value.code;
        Ok(if self.borrowed {
            format!("{}({name})", cpp(&self.value.ty)?)
        } else {
            format!("std::move({name})")
        })
    }
}

impl Checker<'_> {
    fn pipeline_callback(
        &mut self,
        scope: &mut Scope,
        stage: &Expr<'_>,
        item: &Item,
        seed: Option<(&Type, &str)>,
        guarded: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { name, .. } = stage.kind else {
            return Err(unsupported("lazy callback"));
        };
        let callback = &stage.args[if seed.is_some() { 2 } else { 1 }];
        let function = self.expr(scope, callback, None, guarded)?;
        let extrema = matches!(name, "min_by" | "max_by");
        if function.ty.name != "function" || extrema && item.borrowed && !callback.is_arrow() {
            let message = match name {
                "fold" => "lazy.foldの第2引数は2引数の関数にしてください".into(),
                "min_by" | "max_by" => {
                    format!("lazy.{name} のキーにはアロー関数を直接指定してください")
                }
                _ => "lazyの処理には関数を指定してください".into(),
            };
            return Err(Diagnostic::new(message).at(stage.site));
        }
        let mut types = Vec::new();
        let mut args = Vec::new();
        if let Some((ty, var)) = seed {
            types.push(ty.clone());
            args.push(var.to_owned());
        }
        let flat = item.borrowed
            && !matches!(callback.kind, E::PatternLambda { .. })
            && callback.arrow().is_some_and(|p| {
                p.len() == 2 + types.len() && p.iter().all(|(_, ty)| ty.is_none())
            });
        let value = &item.value;
        if flat {
            types.extend(value.ty.args.iter().cloned());
            args.extend((0..2).map(|i| format!("std::get<{i}>({})", value.code)));
        } else {
            types.push(value.ty.clone());
            args.push(value.code.clone());
        }
        let (code, result) = if self.is_local_arrow(scope, callback) {
            let closure = self.local_value(scope, callback, &function)?;
            // A reducer can write its own accumulator even for borrowed input.
            let observe =
                (extrema || item.borrowed || item.fast).then_some(usize::from(seed.is_some()));
            self.apply_callback(scope, &closure, &types, guarded, observe)?
        } else {
            self.named_callback(scope, callback, &types)?
        };
        Ok(Value::new(format!("({code})({})", args.join(", ")), result))
    }

    // Reuse the read-only proof for eager fusion. Inspect every stage before
    // lowering the first callback so one effectful stage disables all borrowing.
    fn lazy_readonly(&self, scope: &Scope, stages: &[&Expr<'_>], element: &Type) -> Result<bool> {
        let mut inferred = element.clone();
        for stage in stages.iter().rev() {
            let Some(op @ ("map" | "filter")) = method(stage).filter(|_| stage.args.len() == 2)
            else {
                return Ok(false);
            };
            let Some(result) = self.arrow_result(scope, &stage.args[1], &inferred)? else {
                return Ok(false);
            };
            if op == "map" {
                inferred = result
            }
        }
        Ok(true)
    }

    // Adapter temporaries declared in this setup outlive the entire loop.
    // Eager adapters must still diagnose iteration errors before any/all.
    pub(super) fn borrow_iteration_source(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        short_circuit: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Option<(Value, String)>> {
        let (name, keywords) = match &node.kind {
            E::Call { name, types, .. } if types.is_empty() => (*name, &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, keywords.as_slice()),
            _ => return Ok(None),
        };
        let view = name.ends_with("_view");
        if short_circuit && !view {
            return Ok(None);
        }
        if matches!(name, "zip" | "zip_view") {
            return self.borrow_zip_for_sum(scope, node, protected);
        }
        if !matches!(name, "enumerate" | "enumerate_view") {
            return Ok(None);
        }
        let (owner, start) = match (node.args.as_slice(), keywords) {
            ([arg], []) => (arg, None),
            ([arg, n], []) | ([arg], [("start", n)]) => (arg, Some(n)),
            _ => return Ok(None),
        };
        if !owner.pure() || !start.is_none_or(Expr::pure) {
            return Ok(None);
        }
        let source = self.expr(scope, owner, None, protected)?;
        if source.ty.name == "deque" {
            return Ok(None);
        }
        let element = source.ty.iter_element()?;
        let start = if let Some(arg) = start {
            let value = self.expr(scope, arg, None, protected)?;
            match value.ty.name.as_str() {
                "i32" | "i64" => value.convert(&Type::named("i64"), Context::Implicit)?,
                _ if value.ty.is_integer() => {
                    scope.effects.add("ENUMERATE_START");
                    Value::new(
                        format!("::kuma_rt::checked_enumerate_start({})", value.code),
                        Type::named("i64"),
                    )
                }
                _ => return Ok(None),
            }
        } else {
            Value::new("0LL", Type::named("i64"))
        };
        if !view && source.ty.name.ends_with("_view") {
            return Ok(None);
        }
        let a = scope.fresh("borrow_input");
        let b = scope.fresh("borrow_input");
        let mut setup = format!(
            "const auto& {a} = {}; const auto& {b} = {};",
            source.code, start.code
        );
        let code = format!("kuma_rt::borrow_enumerate<{}>({a}, {b})", cpp(&element)?);
        let result = if view {
            Type::new("enumerate_view", vec![source.ty, element])
        } else {
            setup.push_str(&format!(" kuma_rt::check_eager_enumerate({a}, {b});"));
            Type::new(
                "vec",
                vec![Type::new("tuple", vec![Type::named("i64"), element])],
            )
        };
        let mut value = Value::new(code, result);
        value.origins = source.origins;
        value.origins.extend(start.origins);
        self.record(node, &value);
        Ok(Some((value, setup)))
    }

    pub(super) fn pair_pipeline(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (root, chain) = stages(node)?;
        let E::Call { name, .. } = node.kind else {
            return Err(unsupported("lazy terminal"));
        };
        let operand = &root.args[0];
        let pairwise = matches!(&operand.kind,E::Call{name:"pairwise_view",method:true,types} if types.is_empty() && operand.args.len()==1);
        if method(operand) == Some("pairwise_view") && !pairwise {
            return Err(Diagnostic::new(
                "pairwise_view は for または lazy(...) の入力に直接使ってください",
            )
            .at(operand.site));
        }
        let mut setup = String::new();
        let mut range = None;
        let (mut source, element) = if pairwise {
            let inner = &operand.args[0];
            let hint = (matches!(inner.kind, E::Array) && inner.args.is_empty())
                .then(|| Type::new("vec", vec![Type::named("i64")]));
            let mut source = self.expr(scope, inner, hint.as_ref(), protected)?;
            projections::check_key_work(&self.records, &source.ty)?;
            let field = match (source.ty.name.as_str(), source.ty.args.as_slice()) {
                ("string", []) => Type::named("char"),
                ("vec", [field])
                    if projections::accepts_key(&self.records, field, KeyOrder::Optional) =>
                {
                    field.clone()
                }
                _ => {
                    return Err(Diagnostic::new(
                        "pairwise_view は対応する所有値の配列か文字列に使ってください",
                    )
                    .at(inner.site));
                }
            };
            let owner = scope.fresh("adjacent_owner");
            setup = format!("auto&& {owner} = {};", source.code);
            source.code = format!("::kuma_rt::BorrowedPairwiseView{{{owner}}}");
            (source, Type::new("tuple", vec![field; 2]))
        } else {
            range = self.compact_loop_with_snapshot(scope, operand, protected, true)?;
            let source = if range.is_some() {
                let value = Value::new("", Type::named("range"));
                self.record(operand, &value);
                value
            } else {
                self.expr(scope, operand, None, protected)?
            };
            let element = match (source.ty.name.as_str(), source.ty.args.as_slice()) {
                ("SortedList" | "deque", [item]) => item.clone(),
                _ => source.ty.iter_element().map_err(|e| e.at(root.site))?,
            };
            (source, element)
        };

        let fast = self.options.optimize
            && !pairwise
            && !matches!(name, "fold" | "min_by" | "max_by")
            && self.lazy_readonly(scope, &chain[1..], &element)?;
        if fast && range.is_none() {
            // Revisit even a plain operand. Python records both visits, with
            // distinct temporary IDs, but emits only the final owning value.
            (source, setup) = match self.borrow_iteration_source(
                scope,
                operand,
                matches!(name, "any" | "all"),
                protected,
            )? {
                Some(plan) => plan,
                None => (self.expr(scope, operand, None, protected)?, String::new()),
            }
        }
        if source.ty.name == "SortedList" && !pairwise {
            let owner = scope.fresh("lazy_sorted_list");
            setup.push_str(&format!("const auto& {owner} = {}; ", source.code));
            source.code = format!("{owner}.values_view()");
        }
        let mut guarded = protected.clone();
        guarded.extend(source.origins);
        let row = scope.fresh("lazy_item");
        let mut item = Item {
            value: Value::new(&row, element.clone()),
            borrowed: pairwise,
            fast,
        };
        let mut body = Vec::new();
        for stage in chain.iter().skip(1).rev() {
            let Some(op @ ("map" | "filter")) = method(stage).filter(|_| stage.args.len() == 2)
            else {
                return Err(Diagnostic::new(
                    "lazyの途中にはmap(f)またはfilter(p)を指定してください",
                )
                .at(stage.site));
            };
            let observing = scope.observing;
            scope.observing |= fast;
            let call = self.pipeline_callback(scope, stage, &item, None, &guarded);
            scope.observing = observing;
            let call = call.map_err(|e| e.at(stage.site))?;
            if op == "filter" {
                infer::condition(&call.ty).map_err(|e| e.at(stage.site))?;
                body.push(format!("if (!{}) continue;", call.code));
            } else {
                call.ty.owned(false).map_err(|e| e.at(stage.site))?;
                let target = scope.fresh("lazy_mapped");
                body.push(format!("{} {target} = {};", cpp(&call.ty)?, call.code));
                item = Item {
                    value: Value::new(target, call.ty),
                    borrowed: false,
                    fast,
                };
            }
        }
        let output = scope.fresh("lazy_result");
        let mut initial = if name == "all" { "true" } else { "{}" }.to_owned();
        let mut state = None;
        let mut before = String::new();
        let mut finish = format!("return {output};");
        let ty = &item.value.ty;
        let current = &item.value.code;
        let result = match name {
            "fold" => {
                let seed = self.expr(scope, &node.args[1], None, &guarded)?;
                seed.ty.owned(false)?;
                let call = self.pipeline_callback(
                    scope,
                    node,
                    &item,
                    Some((&seed.ty, &output)),
                    &guarded,
                )?;
                let update = call.convert(&seed.ty, Context::Implicit)?;
                body.push(format!("{output} = {};", update.code));
                initial = seed.code;
                seed.ty
            }
            "min_by" | "max_by" => {
                if !projected(ty) {
                    return Err(Diagnostic::new(format!(
                        "lazy.{name} の要素には対応する所有値を使ってください"
                    )));
                }
                let key = self.pipeline_callback(scope, node, &item, None, &guarded)?;
                if !selection_key(&key.ty) {
                    return Err(Diagnostic::new(format!(
                        "lazy.{name} のキーには比較できるスカラー・組・列・optional を使ってください"
                    )));
                }
                let key_type = cpp(&key.ty)?;
                state = Some(format!(
                    "std::optional<std::pair<{key_type}, {}>>",
                    cpp(ty)?
                ));
                let candidate = scope.fresh("lazy_key");
                body.push(format!("{key_type} {candidate} = {};", key.code));
                let reject = scope.fresh("reject_nan");
                let check =
                    nested_check_with(Some(&self.records), scope, &key.ty, &candidate, &reject);
                if !check.is_empty() {
                    body.push(format!("{{ const auto {reject} = [&](auto value) {{ if (std::isnan(value)) throw std::domain_error(\"lazy.{name}: key must not be NaN\"); }}; {check}}} "));
                }
                let better = if name == "max_by" {
                    format!("{output}->first < {candidate}")
                } else {
                    format!("{candidate} < {output}->first")
                };
                body.push(format!(
                    "if (!{output} || {better}) {output}.emplace(std::move({candidate}), {});",
                    if !pairwise && current == &row {
                        current.clone()
                    } else {
                        item.owned_code()?
                    }
                ));
                finish = format!(
                    "if (!{output}) throw std::out_of_range(\"lazy.{name}: no surviving element\"); return std::move({output}->second);"
                );
                ty.clone()
            }
            "collect" => {
                // Optional rows are allowed; ordinary borrowed pairs must be scalar.
                if item.borrowed
                    && projections::accepts_key(&self.records, ty, KeyOrder::Plain)
                    && !ty.args.iter().all(scalar)
                {
                    return Err(Diagnostic::new(
                        "lazy(pairwise_view()).collect() には、対応するスカラー2要素の組か optional を含む比較可能な組を使ってください",
                    ));
                }
                let kept = if pairwise {
                    item.owned_code()?
                } else {
                    current.clone()
                };
                body.push(format!("{output}.push_back({kept});"));
                Type::new("vec", vec![ty.clone()])
            }
            "sum" => {
                let sum = ty.scalar_sum_type().ok_or_else(|| {
                    Diagnostic::new("lazy.sumは数値・modintの要素に使ってください")
                })?;
                let target = cpp(&sum)?;
                if sum.is_modint() {
                    let mut moduli =
                        super::group_values::partition_moduli(&self.records, &element)?;
                    if !moduli.is_empty() {
                        body.insert(0, format!("::kuma_rt::validate_current_modints({row});"));
                    }
                    if sum.name == "dynamic_modint" && !moduli.contains(&target) {
                        moduli.push(target.clone());
                    }
                    for mint in moduli {
                        before.push_str(&format!(
                            "{mint}::ModulusLock {}(\"lazy.sum\"); ",
                            scope.fresh("sum_modulus")
                        ));
                    }
                }
                body.push(format!("::ac_detail::nested_sum::kuma_accumulate<false>({output}, static_cast<{target}>({current}), \"lazy.sum\");"));
                sum
            }
            "count" => {
                body.push(format!("if ({output} == std::numeric_limits<long long>::max()) throw ::std::runtime_error(\"count overflows i64\"); ++{output};"));
                Type::named("i64")
            }
            "any" | "all" => {
                infer::condition(ty)?;
                if name == "any" {
                    body.push(format!("if ({current}) return true;"));
                } else {
                    body.push(format!("if (!({current})) return false;"));
                }
                Type::named("bool")
            }
            _ => return Err(unsupported(name)),
        };
        let head = if let Some(range) = range {
            setup = range.setup;
            body.insert(0, format!("const long long {row} = {};", range.item));
            range.head
        } else {
            let view = scope.fresh("lazy_source");
            setup.push_str(&format!(" auto&& {view} = {};", source.code));
            let field = if fast || pairwise {
                "auto".into()
            } else {
                cpp(&element)?
            };
            format!("for (const {field}& {row} : {view})")
        };
        let state = state.unwrap_or(cpp(&result)?);
        let code = format!(
            "([&]() {{ {setup} {before}{state} {output} = {initial};\n{head} {{\n{}\n}} {finish} }}())",
            body.join("\n")
        );
        Ok(Value::new(code, result))
    }
}
