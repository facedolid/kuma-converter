//! Explicit update loops keep updates in the C++ header. Sequence loops
//! retain the source snapshot and the protected origins through the body.
use crate::{
    Diagnostic, Type,
    check::{self, Checker, Context, Result, ir::Chunk},
    flow::Flow,
    infer::{self, Context as Coercion},
    program::{Expr, Statement, StatementKind as S},
    scope::Scope,
    value::{Value, unsupported},
};

impl Checker<'_> {
    pub(super) fn counted_loop(
        &mut self,
        scope: &mut Scope,
        ctx: &mut Context,
        initializers: &[Statement<'_>],
        condition: Option<(Option<&Statement<'_>>, &Expr<'_>)>,
        updates: &[Statement<'_>],
        body: &[Statement<'_>],
    ) -> Result<(Chunk, Flow)> {
        scope.with_block(|scope| {
            let (init, _) = self.block(scope, initializers, ctx, false)?;
            // The binding is recreated on every test and is visible to the
            // update even after continue. Keep the updates in the C++ header.
            let mut code = if let Some((declaration, test)) = condition {
                let binding = declaration
                    .map(|decl| self.statement(scope, decl, ctx, false))
                    .transpose()?;
                let value = self.expr(scope, test, None, &ctx.protected)?;
                infer::condition(&value.ty).map_err(|e| e.at(test.site))?;
                if let Some((declaration, _)) = binding {
                    // The declaration includes the second semicolon. Leave room for #line.
                    declaration.wrap("for (;\n", "\n")
                } else {
                    Chunk::from(format!("for (; {}; ", value.code))
                }
            } else {
                Chunk::from("for (;; ")
            };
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
                        let (line, _) = self.statement(scope, update, ctx, false)?;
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
        })
    }

    pub(super) fn repeat_loop(
        &mut self,
        scope: &mut Scope,
        ctx: &mut Context,
        name: &str,
        count: &Expr<'_>,
        body: &[Statement<'_>],
    ) -> Result<(Chunk, Flow)> {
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
        let head=format!("for (long long {sym} = 0, {limit} = kuma_rt::count({}); {sym} < {limit}; ++{sym}) {{\n", value.code);
        Ok(body.wrap(head,"\n}"))
        })?;
        Ok((chunk, Flow::Next))
    }

    fn loop_item_type(
        &mut self,
        scope: &mut Scope,
        incoming: &Type,
        annotation: Option<&str>,
    ) -> Result<Type> {
        let element = incoming.loop_element()?;
        let ty = match annotation {
            Some(name) if name != "auto" => {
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
        Ok(ty)
    }

    pub(super) fn sequence_loop(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &mut Context,
    ) -> Result<(Chunk, Flow)> {
        let S::For {
            pattern,
            structured,
            readonly,
            annotation,
            source,
            body,
        } = &n.kind
        else {
            return Err(unsupported("sequence loop"));
        };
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
        let ty = self.loop_item_type(scope, &incoming.ty, *annotation)?;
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
                if !check::windows::bind_row(scope, source, pattern, &ty, &item)? {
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
        Ok((chunk, Flow::Next))
    }
}
