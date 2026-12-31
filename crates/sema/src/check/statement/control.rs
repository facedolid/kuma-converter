//! Initializer bindings belong to the control statement. A while initializer
//! is checked once, then emitted inside the loop before every condition.
use crate::{
    Diagnostic,
    check::{Checker, Context, Result, ir::Chunk},
    flow::{Case, Flow},
    infer,
    program::{Expr, Statement, StatementKind as S, SwitchLabel},
    scope::Scope,
    switch,
};

impl Checker<'_> {
    fn with_initializer(
        &mut self,
        scope: &mut Scope,
        ctx: &mut Context,
        initializer: Option<&Statement<'_>>,
        lower: impl FnOnce(&mut Self, &mut Scope, &mut Context, Option<Chunk>) -> Result<(Chunk, Flow)>,
    ) -> Result<(Chunk, Flow)> {
        let Some(init) = initializer else {
            return lower(self, scope, ctx, None);
        };
        scope.with_block(|scope| {
            let (initial, _) = self.statement(scope, init, ctx, false)?;
            lower(self, scope, ctx, Some(initial))
        })
    }

    pub(super) fn branch_statement(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &mut Context,
        initializer: Option<&Statement<'_>>,
        test: &Expr<'_>,
        body: &[Statement<'_>],
    ) -> Result<(Chunk, Flow)> {
        let is_loop = matches!(n.kind, S::While { .. });
        self.with_initializer(scope, ctx, initializer, |checker, scope, ctx, initial| {
            let cond = checker.expr(scope, test, None, &ctx.protected)?;
            infer::condition(&cond.ty)?;
            ctx.loop_depth += usize::from(is_loop);
            let (body, flow) = checker.child(scope, body, ctx)?;
            ctx.loop_depth -= usize::from(is_loop);
            if matches!(
                n.kind,
                S::While {
                    post_test: true,
                    ..
                }
            ) {
                // A continue must reach the condition even on the first iteration.
                return Ok((
                    body.wrap("do ", format!(" while ({});", cond.code)),
                    Flow::Next,
                ));
            }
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
                let (block, branch) = checker.child(scope, otherwise, ctx)?;
                text.push(" else ");
                text.push(block);
                other = branch;
            }
            if let Some(init) = initial {
                text = text.initialized(init);
            }
            Ok((text, flow.branch(other)))
        })
    }

    pub(super) fn switch_statement(
        &mut self,
        scope: &mut Scope,
        ctx: &mut Context,
        initializer: Option<&Statement<'_>>,
        subject: &Expr<'_>,
        labels: &[SwitchLabel<'_>],
    ) -> Result<(Chunk, Flow)> {
        self.with_initializer(scope, ctx, initializer, |checker, scope, ctx, initial| {
            let value = checker.expr(scope, subject, None, &ctx.protected)?;
            if !switch::is_selector(&value.ty) {
                return Err(
                    Diagnostic::new("switch の判定式には整数または char を使ってください")
                        .at(subject.site),
                );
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
                        return Err(Diagnostic::new("default は1つだけ書けます").at(label.site));
                    }
                };
                let (block, flow) = checker.child(scope, &label.body, ctx)?;
                arms.push(block.wrap(format!("{tag} "), ""));
                flows.push(Case {
                    is_default: label.operand.is_none(),
                    body: flow,
                });
            }
            ctx.switch_depth -= 1;
            let mut code = Chunk::join(arms).wrap(format!("switch ({selector}) {{\n"), "\n}");
            if let Some(init) = initial {
                code = code.initialized(init);
            }
            Ok((code, Flow::switch(&flows)))
        })
    }
}

pub(super) fn jump(ctx: &Context, is_break: bool) -> Result<(Chunk, Flow)> {
    // This also covers break_if, whose fallthrough still has Flow::Next.
    // A jump confined to a loop or switch inside the allocation is fine.
    if let Some((loops, switches)) = ctx.pending_delete
        && ctx.loop_depth == loops
        && (!is_break || ctx.switch_depth == switches)
        && (loops > 0 || is_break && switches > 0)
    {
        return Err(
            Diagnostic::new("この分岐は同じブロックの delete を通りません")
                .with_code("KUMA_V2_CPP"),
        );
    }
    if ctx.loop_depth == 0 && !(is_break && ctx.switch_depth > 0) {
        if ctx.in_finally {
            let jump = if is_break { "break" } else { "continue" };
            return Err(Diagnostic::new(format!(
                "finally の外へ {jump} で抜けることはできません"
            )));
        }
        return Err(Diagnostic::new(if is_break {
            "break はループまたは switch の中で使ってください"
        } else {
            "continue はループ内だけで使えます"
        }));
    }
    Ok((
        if is_break { "break;" } else { "continue;" }.into(),
        Flow::Jump,
    ))
}
