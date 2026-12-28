use super::ir::Chunk;
use super::{Checker, Context, Result};
use crate::{
    Diagnostic, Type, assignment,
    flow::{Case, Flow},
    functions::Signature,
    infer::{self, Context as Coercion},
    input,
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    range,
    scope::Scope,
    switch,
    value::{Value, unsupported},
};

impl Checker<'_> {
    pub(super) fn block(
        &mut self,
        scope: &mut Scope,
        nodes: &[Statement<'_>],
        ctx: &mut Context,
        top: bool,
    ) -> Result<(Chunk, Flow)> {
        let mut code = Vec::with_capacity(nodes.len());
        let mut flow = Flow::Next;
        for n in nodes {
            let (line, step) = scope
                .at_site(n.site, |scope| self.statement(scope, n, ctx, top))
                .map_err(|e| e.at(n.site))?;
            code.push(line);
            flow = flow.then(step);
        }
        Ok((Chunk::join(code), flow))
    }

    pub(super) fn child(
        &mut self,
        scope: &mut Scope,
        nodes: &[Statement<'_>],
        ctx: &mut Context,
    ) -> Result<(Chunk, Flow)> {
        let (body, flow) = scope.with_block(|scope| self.block(scope, nodes, ctx, false))?;
        Ok((body.wrap("{\n", "\n}"), flow))
    }

    fn statement(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &mut Context,
        top: bool,
    ) -> Result<(Chunk, Flow)> {
        let enabled = self.options.optimize
            && !self.options.compact_names
            && ctx.function.as_ref().is_none_or(|sig| sig.code.is_empty());
        let step = self.facts.enter(scope, &n.kind, enabled);
        let parent = std::mem::take(&mut scope.effects);
        let (mut code, flow) = self.emit_statement(scope, n, ctx, top)?;
        self.facts.finish(scope, step);
        let effects = std::mem::replace(&mut scope.effects, parent);
        scope.effects.merge(&effects);
        code.expand_inlines(&self.inline)?;
        // A group is a barrier for sequence facts. Only its individual
        // declarators carry line directives, source anchors and effects.
        if !matches!(n.kind, S::DeclareGroup(_) | S::ControlInitializers(_)) {
            code.mark(n.site, &n.kind, effects);
        }
        Ok((code, flow))
    }

    fn emit_statement(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &mut Context,
        top: bool,
    ) -> Result<(Chunk, Flow)> {
        let code = match &n.kind {
            S::Function { .. } | S::Record { .. } if top => String::new(),
            S::Function { .. } | S::Record { .. } => {
                return Err(Diagnostic::new(
                    "関数・構造体の定義はトップレベルに置いてください",
                ));
            }
            S::Main(_) if !top => {
                return Err(Diagnostic::new("main: はトップレベルにだけ置けます"));
            }
            S::Main(body) => {
                let sig = Signature {
                    code: String::new(),
                    params: vec![],
                    result: Some(Type::named("i32")),
                };
                let mut main = Context {
                    function: Some(sig),
                    ..Context::default()
                };
                return self.child(scope, body, &mut main);
            }
            S::Reference { .. } => self.reference(scope, n, &ctx.protected)?,
            S::ControlInitializers(items) => return self.block(scope, items, ctx, false),
            S::DeclareGroup(items) => {
                let mut declarations = Vec::with_capacity(items.len());
                let mut inferred = None;
                for child in items {
                    let S::Declare {
                        names, annotation, ..
                    } = &child.kind
                    else {
                        return Err(unsupported("declaration group").at(child.site));
                    };
                    let [name] = names.as_slice() else {
                        return Err(unsupported("group binding").at(child.site));
                    };
                    let (code, _) = scope
                        .at_site(child.site, |scope| self.statement(scope, child, ctx, top))
                        .map_err(|e| e.at(child.site))?;
                    if annotation.is_none() {
                        let ty = &scope
                            .find(name)
                            .ok_or_else(|| unsupported("group auto binding").at(child.site))?
                            .ty;
                        if ty.name == "function" || inferred.as_ref().is_some_and(|prev| prev != ty)
                        {
                            return Err(Diagnostic::new(
                                "同じ文の auto 宣言は値の型を揃えてください",
                            )
                            .at(child.site));
                        }
                        inferred = Some(ty.clone());
                    }
                    declarations.push(code);
                }
                return Ok((Chunk::join(declarations), Flow::Next));
            }
            S::Declare {
                names,
                annotation,
                readonly,
                init,
            } => {
                let expected = annotation
                    .map(|s| {
                        if s.starts_with("lazy_segment_tree<") {
                            self.lazy_annotation(scope, s, n.site)
                        } else {
                            crate::annotation::parse_type_with_records(s, self.records.names())
                        }
                    })
                    .transpose()?;
                if let Some(ty) = &expected {
                    scope.effects.annotation(ty);
                }
                if names.len() > 1
                    && let E::InputOptions { keywords, .. } = &init.kind
                {
                    if expected.is_some() {
                        return Err(Diagnostic::new("分割宣言は n, m := ... と書いてください"));
                    }
                    return Err(super::reads::split_failure(&init.args, keywords).at(init.site));
                }
                if names.len() > 1
                    && let E::Call {
                        name: "input",
                        method: false,
                        types,
                    } = &init.kind
                {
                    let rank = init.args.len();
                    input::split_arity(names.len(), types.len(), rank)
                        .map_err(|e| e.at(init.site))?;
                    let types = types
                        .iter()
                        .map(|s| {
                            crate::annotation::parse_type_with_records(s, self.records.names())
                                .map_err(|e| e.at(init.site))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let shape = input::split_shape(names.len(), &types, rank, |record| {
                        self.fixed_record(scope, record)
                    })
                    .map_err(|e| e.at(init.site))?;
                    let dims = init
                        .args
                        .iter()
                        .map(|e| self.expr(scope, e, None, &ctx.protected))
                        .collect::<Result<Vec<_>>>()?;
                    scope.effects.split_input(&types, &dims, names.len());
                    input::lower_split(
                        scope,
                        self.options.filename,
                        init.site,
                        names,
                        shape,
                        &dims,
                    )?
                } else {
                    let value = if names.len() == 1 && expected.is_none() {
                        self.iterator_operand(scope, init, &ctx.protected)?
                    } else {
                        self.expr(scope, init, expected.as_ref(), &ctx.protected)?
                    };
                    let value = if annotation.is_some_and(|s| s.starts_with("atcoder::"))
                        && let Some(mint) = expected.as_ref().filter(|t| t.is_modint())
                        && value.ty.is_integer()
                    {
                        let cpp = mint
                            .cpp()
                            .ok_or_else(|| Diagnostic::new("ACLの型を確認してください"))?;
                        crate::value::Value::new(format!("{cpp}({})", value.code), mint.clone())
                    } else {
                        value
                    };
                    if value.ty.name == "function" {
                        if names.len() != 1 || expected.is_some() {
                            return Err(Diagnostic::new(
                                "アロー関数は1つのローカル名へ型推論で束縛してください",
                            ));
                        }
                        let code = self.bind_arrow(scope, names[0], init, &value)?;
                        return Ok((code.into(), Flow::Next));
                    }
                    // Only constants accepted by the switch folder can be used in
                    // case expressions. Failure to fold is legal for a const binding.
                    let folded = if *readonly
                        && names.len() == 1
                        && switch::is_selector(expected.as_ref().unwrap_or(&value.ty))
                    {
                        match (&init.kind, init.args.as_slice()) {
                            (E::DefaultInit, []) => Some(0.into()),
                            _ => {
                                let expr = match (&init.kind, init.args.as_slice()) {
                                    (E::DirectInit { .. }, [arg]) => arg,
                                    _ => init,
                                };
                                switch::declaration_constant(scope, expr)
                                    .ok()
                                    .flatten()
                                    .map(|(_, n)| n)
                            }
                        }
                    } else {
                        None
                    };
                    let line = value.declare(scope, names, expected.as_ref(), *readonly)?;
                    if *readonly
                        && let [name] = &names[..]
                        && let Some(symbol) = scope.local_mut(name)
                    {
                        symbol.case_constant = folded;
                    }
                    line
                }
            }
            S::AssignTarget {
                lhs,
                op,
                operator,
                rhs,
            } => self.assign_target(scope, lhs, op, *operator, rhs, &ctx.protected)?,
            S::Assign { name, op, rhs } if scope.find(name).is_some_and(|s| s.ty.is_iterator()) => {
                scope.record_use(name, n.site);
                self.assign_iterator(scope, name, op, rhs, &ctx.protected)
                    .map_err(|e| e.at(n.site))?
            }
            S::Assign { name, op, rhs } => {
                scope.record_use(name, n.site);
                assignment::assign_name(scope, name, op, n.site, &ctx.protected, |scope, hint| {
                    if *op == "=" && scope.find(name).is_none() {
                        self.iterator_operand(scope, rhs, &ctx.protected)
                    } else {
                        self.expr(scope, rhs, hint, &ctx.protected)
                    }
                })?
            }
            S::Read { targets, index1 } => {
                self.read_targets(scope, n.site, targets, *index1, &ctx.protected)?
            }
            S::Write(args) => {
                let values = args
                    .iter()
                    .map(|arg| self.expr(scope, arg, None, &ctx.protected))
                    .collect::<Result<Vec<_>>>()?;
                let (code, full_io) =
                    crate::literal::write_stream(&values, &mut scope.effects.print_kinds)?;
                scope.effects.full_io |= full_io;
                code
            }
            S::Expression(e) if matches!(e.kind, E::Native(None)) => {
                self.expr(scope, e, None, &ctx.protected)?.code
            }
            S::Expression(e) => {
                if let E::Name(name) = e.kind
                    && !name.starts_with("kuma_gen_")
                    && scope.find(name).is_none()
                    && crate::scope::RESERVED.binary_search(&name).is_err()
                {
                    let sym = scope.bind(name, Type::named("i64"))?;
                    return Ok((format!("long long {} = 0LL;", sym.code).into(), Flow::Next));
                }
                let value = self.expr(scope, e, None, &ctx.protected)?;
                value.ty.owned(true)?;
                value.code + ";"
            }
            S::EntryReturn(value) => {
                let Some(expr) = value else {
                    return Ok(("return 0;".into(), Flow::Next));
                };
                let val = self.expr(scope, expr, None, &ctx.protected)?;
                if !val.ty.is_integer() {
                    return Err(Diagnostic::new(
                        "プログラムの終了コードには整数を指定してください",
                    )
                    .at(expr.site));
                }
                if matches!(val.ty.name.as_str(), "u128" | "u32" | "u64" | "i128")
                    || val.ty.name == "i64" && val.integer.is_none()
                {
                    scope.effects.add("INTEGRAL_CAST");
                }
                let code = match val.ty.name.as_str() {
                    "u128" => format!("::kuma_rt::checked_integral_cast<int>({})", val.code),
                    "u32" | "u64" | "i128" => format!(
                        "::kuma_rt::checked_integral_cast<int>(::ac_detail::checked_ll({}, \"i32\"))",
                        val.code
                    ),
                    "i64" if val.integer.is_none() => {
                        format!("::kuma_rt::checked_integral_cast<int>({})", val.code)
                    }
                    _ => {
                        val.convert(&Type::named("i32"), Coercion::Implicit)
                            .map_err(|e| e.at(expr.site))?
                            .code
                    }
                };
                format!("return {code};")
            }
            S::Return {
                value,
                direct_input,
            } => {
                let sig = ctx
                    .function
                    .as_ref()
                    .ok_or_else(|| Diagnostic::new("return はアロー関数の本体内だけで使えます"))?;
                let v = if let Some(expr) = value {
                    let expected = if *direct_input
                        && ctx.infer_input
                        && expr.args.is_empty()
                        && matches!(&expr.kind,E::Call{name:"input",method:false,types} if types.is_empty())
                    {
                        sig.result.as_ref()
                    } else {
                        None
                    };
                    self.expr(scope, expr, expected, &ctx.protected)?
                } else {
                    Value::new("", Type::named("void"))
                };
                let plan = sig.check_return(&v.ty, v.integer)?;
                let text = plan.cpp(&v.code);
                ctx.returns.push(sig.result.clone().unwrap_or(v.ty));
                return Ok((
                    if text.is_empty() {
                        "return;".into()
                    } else {
                        format!("return {text};").into()
                    },
                    Flow::Exit,
                ));
            }
            S::CountedFor {
                initializers,
                test,
                updates,
                body,
            } => {
                return scope.with_block(|scope| {
                    let (init, _) = self.block(scope, initializers, ctx, false)?;
                    let condition = self.expr(scope, test, None, &ctx.protected)?;
                    infer::condition(&condition.ty).map_err(|e| e.at(test.site))?;

                    // Keep updates in the header so continue runs them and break does not.
                    let mut code = Chunk::from(format!("for (; {}; ", condition.code));
                    for (index, update) in updates.iter().enumerate() {
                        let step = match &update.kind {
                            S::Expression(expr) => {
                                let value = self.expr(scope, expr, None, &ctx.protected)?;
                                value.ty.owned(true).map_err(|e| e.at(update.site))?;
                                Chunk::from(value.code)
                            }
                            S::Assign { .. } | S::AssignTarget { .. } => {
                                // An update cannot introduce a name via implicit assignment.
                                if let S::Assign { name, .. } = &update.kind {
                                    scope.lookup(name).map_err(|e| e.at(update.site))?;
                                    scope.record_use(name, update.site);
                                }
                                let (line, _) = scope
                                    .at_site(update.site, |scope| {
                                        self.statement(scope, update, ctx, false)
                                    })
                                    .map_err(|e| e.at(update.site))?;
                                line.wrap("([&]() {\n", "\n}())")
                            }
                            _ => return Err(unsupported("counted_for update").at(update.site)),
                        };
                        if index != 0 {
                            code.push(", ");
                        }
                        // Discard both operands to force the built-in sequencing comma.
                        code.push(if updates.len() > 1 {
                            step.wrap("static_cast<void>(", ")")
                        } else {
                            step
                        });
                    }
                    code.push(") ");
                    ctx.loop_depth += 1;
                    let checked = self.child(scope, body, ctx);
                    ctx.loop_depth -= 1;
                    code.push(checked?.0);
                    if !init.code.is_empty() {
                        let mut block = init.wrap("{\n", "\n");
                        block.push(code);
                        block.push("\n}");
                        code = block;
                    }
                    Ok((code, Flow::Next))
                });
            }
            S::If {
                initializer,
                test,
                body,
                ..
            }
            | S::While {
                initializer,
                test,
                body,
            } => {
                let is_loop = matches!(n.kind, S::While { .. });
                let mut lower = |scope: &mut Scope| -> Result<(Chunk, Flow)> {
                    let initial = initializer
                        .as_deref()
                        .map(|init| {
                            scope
                                .at_site(init.site, |scope| self.statement(scope, init, ctx, false))
                                .map(|pair| pair.0)
                                .map_err(|e| e.at(init.site))
                        })
                        .transpose()?;
                    let cond = self.expr(scope, test, None, &ctx.protected)?;
                    infer::condition(&cond.ty)?;
                    ctx.loop_depth += usize::from(is_loop);
                    let (body, flow) = self.child(scope, body, ctx)?;
                    ctx.loop_depth -= usize::from(is_loop);
                    if is_loop {
                        let text = if let Some(init) = initial {
                            let mut loop_code = init.wrap(
                                "while (true) {\n",
                                format!("\nif (!({})) break;\n", cond.code),
                            );
                            loop_code.push(body);
                            loop_code.push("\n}");
                            loop_code
                        } else {
                            body.wrap(format!("while ({}) ", cond.code), "")
                        };
                        return Ok((text, Flow::Next));
                    }
                    let mut text = body.wrap(format!("if ({}) ", cond.code), "");
                    let mut other = Flow::Next;
                    if let S::If { otherwise, .. } = &n.kind
                        && !otherwise.is_empty()
                    {
                        let (block, branch) = self.child(scope, otherwise, ctx)?;
                        text.push(" else ");
                        text.push(block);
                        other = branch;
                    }
                    if let Some(init) = initial {
                        text = text.initialized(init);
                    }
                    Ok((text, flow.branch(other)))
                };
                return if initializer.is_some() {
                    scope.with_block(lower)
                } else {
                    lower(scope)
                };
            }
            S::Throw(value) => return self.throw_statement(scope, value.as_ref(), ctx),
            S::Try {
                body,
                handlers,
                cleanup,
            } => return self.try_statement(scope, body, handlers, cleanup.as_ref(), ctx),
            S::CaseBlock(body) => return self.child(scope, body, ctx),
            S::Switch {
                initializer,
                subject,
                labels,
            } => {
                let mut lower = |scope: &mut Scope| -> Result<(Chunk, Flow)> {
                    let initial = initializer
                        .as_deref()
                        .map(|s| {
                            scope
                                .at_site(s.site, |scope| self.statement(scope, s, ctx, false))
                                .map(|pair| pair.0)
                                .map_err(|e| e.at(s.site))
                        })
                        .transpose()?;
                    let value = self.expr(scope, subject, None, &ctx.protected)?;
                    if !switch::is_selector(&value.ty) {
                        return Err(Diagnostic::new(
                            "switch の判定式には整数または char を使ってください",
                        )
                        .at(subject.site));
                    }
                    let selector = if value.ty.name == "char" {
                        format!("static_cast<unsigned char>({})", value.code)
                    } else {
                        value.code
                    };
                    let mut seen = std::collections::BTreeSet::new();
                    let mut arms = Vec::new();
                    let mut flows = Vec::new();
                    ctx.switch_depth += 1;
                    for label in labels {
                        let tag = match &label.operand {
                            Some(expr) => {
                                let key = switch::checked_label(scope, expr, &value.ty, &seen)?;
                                seen.insert(Some(key));
                                format!("case {}:", key.cpp())
                            }
                            None if seen.insert(None) => "default:".into(),
                            None => {
                                return Err(
                                    Diagnostic::new("default は1つだけ書けます").at(label.site)
                                );
                            }
                        };
                        let (block, flow) = self.child(scope, &label.body, ctx)?;
                        arms.push(block.wrap(format!("{tag} "), ""));
                        flows.push(Case {
                            is_default: label.operand.is_none(),
                            body: flow,
                        });
                    }
                    ctx.switch_depth -= 1;
                    let mut code =
                        Chunk::join(arms).wrap(format!("switch ({selector}) {{\n"), "\n}");
                    if let Some(init) = initial {
                        code = code.initialized(init);
                    }
                    Ok((code, Flow::switch(&flows)))
                };
                return if initializer.is_some() {
                    scope.with_block(lower)
                } else {
                    lower(scope)
                };
            }
            S::Break | S::Continue => {
                if ctx.loop_depth == 0 && !(matches!(n.kind, S::Break) && ctx.switch_depth > 0) {
                    if ctx.in_finally {
                        let jump = if matches!(n.kind, S::Break) {
                            "break"
                        } else {
                            "continue"
                        };
                        return Err(Diagnostic::new(format!(
                            "finally の外へ {jump} で抜けることはできません"
                        )));
                    }
                    return Err(Diagnostic::new(if matches!(n.kind, S::Break) {
                        "break はループまたは switch の中で使ってください"
                    } else {
                        "continue はループ内だけで使えます"
                    }));
                }
                return Ok((
                    if matches!(n.kind, S::Break) {
                        "break;"
                    } else {
                        "continue;"
                    }
                    .into(),
                    Flow::Jump,
                ));
            }
            S::Rep { name, count, body } => {
                let value = self.expr(scope, count, None, &ctx.protected)?;
                if !matches!(value.ty.name.as_str(), "i32" | "i64") {
                    return Err(Diagnostic::new("rep の回数は整数にしてください"));
                }
                let chunk=scope.with_block(|scope| -> Result<Chunk> {
                    let sym = scope.bind(name, Type::named("i64"))?.code.clone();
                    let limit = scope.fresh("limit");
                    ctx.loop_depth += 1;
                    let (body, _) = self.block(scope, body, ctx, false)?;
                    ctx.loop_depth -= 1;
                    Ok(body.wrap(format!("for (long long {sym} = 0, {limit} = kuma_rt::count({}); {sym} < {limit}; ++{sym}) {{\n", value.code),"\n}"))
                })?;
                return Ok((chunk, Flow::Next));
            }
            S::ReferenceFor { .. } => return Ok((self.reference_loop(scope, n, ctx)?, Flow::Next)),
            S::For {
                pattern,
                structured,
                readonly,
                annotation,
                source,
                body,
            } => {
                let compact = self.compact_loop(scope, source, &ctx.protected)?;
                let pairwise = if annotation.is_none() {
                    self.pairwise_loop(scope, source, pattern, *structured, &ctx.protected)?
                } else {
                    None
                };
                let mut incoming = if let Some((value, ..)) = &pairwise {
                    value.clone()
                } else if compact.is_some() {
                    let value = Value::new("", Type::named("range"));
                    self.record(source, &value);
                    value
                } else {
                    self.window_source(scope, source, pattern, &ctx.protected)?
                };
                // SortedList iteration walks a value snapshot, so mutations
                // of the original list are legal inside this loop.
                if incoming.ty.name == "SortedList" {
                    incoming.code = format!("({}).snapshot()", incoming.code);
                    incoming.origins.clear();
                }
                let element = incoming.ty.loop_element()?;
                let ty = match annotation {
                    Some(name) if *name != "auto" => {
                        crate::annotation::parse_type_with_records(name, self.records.names())?
                    }
                    _ => element.clone(),
                };
                if annotation.is_some() {
                    scope.effects.annotation(&ty);
                }
                if self.facts.active()
                    && self.facts.refined()
                    && ty.is_integer()
                    && !matches!(ty.name.as_str(), "i32" | "i64")
                {
                    self.facts.used_refinements = true;
                }
                infer::coerce(&element, &ty, None, Coercion::Implicit)?;
                let cpp = ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))?;
                let chunk = scope.with_block(|scope| -> Result<Chunk> {
                    let item = pairwise
                        .as_ref()
                        .map(|p| p.1.clone())
                        .unwrap_or_else(|| scope.fresh("item"));
                    let mut initial = if matches!(pattern, crate::binding::Pattern::Unpack(..)) {
                        scope.unpack(pattern, &ty, &item, *readonly)?
                    } else if *structured {
                        self.copied_loop_bindings(scope, pattern, &ty, &item, *readonly)?
                    } else {
                        if !super::windows::bind_row(scope, source, pattern, &ty, &item)? {
                            scope.bind_pattern(
                                pattern,
                                &ty,
                                &item,
                                *readonly || pairwise.is_some(),
                                &Default::default(),
                            )?;
                        }
                        if matches!(pattern, crate::binding::Pattern::Name(..)) {
                            self.facts.bind_loop(&item, &ty);
                        }
                        String::new()
                    };
                    let (mut setup, head) = if let Some((_, _, head)) = pairwise {
                        (String::new(), head)
                    } else if let Some(r) = compact {
                        initial = format!("{cpp} {item} = {};\n{initial}", r.item);
                        (r.setup, r.head)
                    } else {
                        (
                            String::new(),
                            format!("for ({cpp} {item} : {})", incoming.code),
                        )
                    };
                    if !initial.is_empty() {
                        initial.push('\n');
                    }
                    let saved = ctx.protected.clone();
                    ctx.protected.extend(incoming.origins);
                    ctx.loop_depth += 1;
                    let rolling = self.rolling_loop(scope, n, &ty, &item, &ctx.protected)?;
                    let body = if let Some((pre, step, ref rewritten)) = rolling {
                        setup.push_str(&pre);
                        initial.push_str(&step);
                        std::slice::from_ref(rewritten)
                    } else {
                        body.as_slice()
                    };
                    let (body, _) = self.block(scope, body, ctx, false)?;
                    ctx.loop_depth -= 1;
                    ctx.protected = saved;
                    let code = body.wrap(format!("{head} {{\n{initial}"), "\n}");
                    Ok(if setup.is_empty() {
                        code
                    } else {
                        code.wrap(format!("{{\n{setup}"), "\n}")
                    })
                })?;
                return Ok((chunk, Flow::Next));
            }
            S::Unsupported(what) => return Err(unsupported(what)),
        };
        Ok((code.into(), Flow::Next))
    }

    pub(super) fn compact_loop(
        &mut self,
        scope: &mut Scope,
        source: &Expr<'_>,
        protected: &std::collections::BTreeSet<String>,
    ) -> Result<Option<range::RangeLoop>> {
        self.compact_loop_with_snapshot(scope, source, protected, false)
    }

    pub(super) fn compact_loop_with_snapshot(
        &mut self,
        scope: &mut Scope,
        source: &Expr<'_>,
        protected: &std::collections::BTreeSet<String>,
        snapshot: bool,
    ) -> Result<Option<range::RangeLoop>> {
        if !scope.compact_names() {
            return Ok(None);
        }
        let name = match &source.kind {
            E::Binary("..") if source.args.len() == 2 => "..",
            E::Call {
                name,
                method: false,
                types,
            } if matches!(*name, "range" | "irange")
                && types.is_empty()
                && (1..=3).contains(&source.args.len())
                && scope.find(name).is_none() =>
            {
                name
            }
            _ => return Ok(None),
        };
        let args = source
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        range::compact_range_loop(scope, name, &args, snapshot).map_err(|e| e.at(source.site))
    }
}
