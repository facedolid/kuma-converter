//! All statements, including initializers, updates and grouped declarations,
//! enter the same source-site and effect tracking before kind-specific lowering.
mod control;
mod declarations;
mod loops;

use super::ir::Chunk;
use super::{Checker, Context, Result};
use crate::{
    Diagnostic, Type, assignment,
    flow::Flow,
    functions::Signature,
    infer::Context as Coercion,
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    range,
    scope::Scope,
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
        use kuma_syntax::cpp23::Allocation;
        let mut code = Vec::with_capacity(nodes.len());
        let mut flow = Flow::Next;
        let mut owners = std::collections::BTreeMap::new();
        let missing = |name: &str, array: bool| {
            Diagnostic::new(format!(
                "{name} の new に対応する delete{} を同じブロックに書いてください",
                if array { "[]" } else { "" }
            ))
            .with_code("KUMA_V2_CPP")
        };
        for n in nodes {
            if let S::Cpp23 { part, .. } = &n.kind
                && let Some(op) = part.allocation()
            {
                match op {
                    Allocation::New { name, array } => {
                        owners.insert(name.as_str(), (*array, n.site));
                    }
                    Allocation::Delete { name, array } => {
                        if owners
                            .remove(name.as_str())
                            .is_none_or(|(a, _)| a != *array)
                        {
                            return Err(Diagnostic::new(
                                "delete は同じブロックで new した変数と配列の形に合わせてください",
                            )
                            .with_code("KUMA_V2_CPP")
                            .at(n.site));
                        }
                    }
                }
            }
            // An early return in an indented branch can skip the delete
            // in its parent even when the branch may also fall through.
            let inherited = ctx.pending_delete;
            if !owners.is_empty() {
                ctx.pending_delete = Some((ctx.loop_depth, ctx.switch_depth));
            }
            let result = self.statement(scope, n, ctx, top);
            ctx.pending_delete = inherited;
            let (line, step) = result?;
            if inherited.is_some()
                && (matches!(n.kind, S::EntryReturn(_) | S::Return { .. })
                    || matches!(&n.kind, S::Cpp23 { part, .. } if part.form() == kuma_syntax::cpp23::Form::Return))
            {
                return Err(
                    Diagnostic::new("この return は外側のブロックの delete を通りません")
                        .with_code("KUMA_V2_CPP")
                        .at(n.site),
                );
            }
            if (step != Flow::Next || matches!(n.kind, S::EntryReturn(_)))
                && let Some((name, (array, site))) = owners.first_key_value()
            {
                return Err(missing(name, *array).at(*site));
            }
            code.push(line);
            flow = flow.then(step);
        }
        if let Some((name, (array, site))) = owners.first_key_value() {
            return Err(missing(name, *array).at(*site));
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
        scope
            .at_site(n.site, |scope| self.checked_statement(scope, n, ctx, top))
            .map_err(|e| e.at(n.site))
    }

    fn checked_statement(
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
            S::Cpp23 {
                part,
                args,
                body,
                otherwise,
            } => {
                if part.form().is_header() {
                    return scope.with_block(|scope| {
                        let head = self.cpp23(scope, part, args, ctx, false)?;
                        let is_loop = part.form() == kuma_syntax::cpp23::Form::Loop;
                        ctx.loop_depth += usize::from(is_loop);
                        let (code, flow) =
                            scope.with_block(|scope| self.block(scope, body, ctx, false))?;
                        ctx.loop_depth -= usize::from(is_loop);
                        let mut code =
                            code.wrap(format!("{head} {{\n{}\n", part.array_checks()), "\n}");
                        let mut other = Flow::Next;
                        if !otherwise.is_empty() {
                            let (branch, step) = self.child(scope, otherwise, ctx)?;
                            code.push(" else ");
                            code.push(branch);
                            other = step;
                        }
                        Ok((
                            code,
                            if is_loop {
                                Flow::Next
                            } else {
                                flow.branch(other)
                            },
                        ))
                    });
                }
                let code = self.cpp23(scope, part, args, ctx, top)?;
                if part.form() == kuma_syntax::cpp23::Form::Return {
                    if let Some(ty) = ctx.function.as_ref().and_then(|sig| sig.result.clone()) {
                        ctx.returns.push(ty);
                    }
                    return Ok((code.into(), Flow::Exit));
                }
                code
            }
            S::Function { .. } | S::Record { .. } if top => String::new(),
            S::Function { .. } | S::Record { .. } => {
                return Err(Diagnostic::new(
                    "関数・構造体の定義はトップレベルに置いてください",
                ));
            }
            S::Main(body) => return self.main_statement(scope, body, top),
            S::Reference { .. } => self.reference(scope, n, &ctx.protected)?,
            S::ControlInitializers(items) => return self.block(scope, items, ctx, false),
            S::DeclareGroup(items) => return self.declaration_group(scope, items, ctx, top),
            S::Declare { .. } => self.declaration(scope, n, ctx)?,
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
                let values = self.expression_values(scope, args, &ctx.protected)?;
                crate::literal::write_stream(&values, &mut scope.effects)?
            }
            S::Expression(expr) => self.expression_statement(scope, ctx, expr)?,
            S::EntryReturn(value) => self.entry_return(scope, ctx, value.as_ref())?,
            S::Return {
                value,
                direct_input,
            } => return self.function_return(scope, ctx, value.as_ref(), *direct_input),
            S::CountedFor {
                initializers,
                condition_declaration,
                test,
                updates,
                body,
            } => {
                let condition = test
                    .as_ref()
                    .map(|test| (condition_declaration.as_deref(), test));
                return self.counted_loop(scope, ctx, initializers, condition, updates, body);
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
                ..
            } => {
                return self.branch_statement(scope, n, ctx, initializer.as_deref(), test, body);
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
            } => return self.switch_statement(scope, ctx, initializer.as_deref(), subject, labels),
            S::Break | S::Continue => return control::jump(ctx, matches!(n.kind, S::Break)),
            S::Rep { name, count, body } => return self.repeat_loop(scope, ctx, name, count, body),
            S::ReferenceFor { .. } => return Ok((self.reference_loop(scope, n, ctx)?, Flow::Next)),
            S::For { .. } => return self.sequence_loop(scope, n, ctx),
            S::Unsupported(what) => return Err(unsupported(what)),
        };
        Ok((code.into(), Flow::Next))
    }

    fn main_statement(
        &mut self,
        scope: &mut Scope,
        body: &[Statement<'_>],
        top: bool,
    ) -> Result<(Chunk, Flow)> {
        if !top {
            return Err(Diagnostic::new("main: はトップレベルにだけ置けます"));
        }
        let sig = Signature {
            code: String::new(),
            params: vec![],
            result: Some(Type::named("i32")),
        };
        let mut main = Context {
            function: Some(sig),
            ..Context::default()
        };
        self.child(scope, body, &mut main)
    }

    fn expression_statement(
        &mut self,
        scope: &mut Scope,
        ctx: &Context,
        e: &Expr<'_>,
    ) -> Result<String> {
        // These two ac macros are statements. Resolve existing bindings
        // first and reuse the normal input, scope, condition and jump checks.
        if let E::Call {
            name: name @ ("Str" | "break_if"),
            method: false,
            ref types,
        } = e.kind
            && scope.ac_header
            && types.is_empty()
            && scope.find(name).is_none()
            && !self.functions.contains_key(name)
            && !self.records.contains(name)
        {
            if name == "break_if" {
                let [test] = e.args.as_slice() else {
                    return Err(Diagnostic::new("break_if には条件を1つ指定してください"));
                };
                control::jump(ctx, true)?;
                let value = self.expr(scope, test, None, &ctx.protected)?;
                crate::infer::condition(&value.ty)?;
                return Ok(format!("if ({}) {{ break; }}", value.code));
            }
            if self.standard_headers.contains("ac_io.hpp") {
                let invalid = || Diagnostic::new("Str には宣言する変数名を1つ以上指定してください");
                if e.args.is_empty() {
                    return Err(invalid());
                }
                let names = e
                    .args
                    .iter()
                    .map(|arg| match arg.kind {
                        E::Name(n) => Ok(n),
                        _ => Err(invalid().at(arg.site)),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let init = Expr {
                    site: e.site,
                    kind: E::Call {
                        name: "input",
                        method: false,
                        types: vec!["str"; names.len()],
                    },
                    args: Vec::new(),
                };
                let decl = Statement {
                    site: e.site,
                    kind: S::Declare {
                        names,
                        annotation: None,
                        readonly: false,
                        init,
                    },
                };
                return self.declaration(scope, &decl, ctx);
            }
        }
        if let E::ContextualPrintln {
            bound,
            parenthesized,
        } = &e.kind
            && let [call] = e.args.as_slice()
        {
            // A local callable owns its parentheses. For instance, in
            // println (x) + 1 it receives x, not x + 1.
            let local = scope
                .find("println")
                .is_some_and(|s| *parenthesized || s.ty.name != "function");
            return self.expression_statement(scope, ctx, if local { bound } else { call });
        }
        if matches!(e.kind, E::Native(None)) {
            return Ok(self.expr(scope, e, None, &ctx.protected)?.code);
        }
        if let E::Name(name) = e.kind
            && !name.starts_with("kuma_gen_")
            && scope.find(name).is_none()
            && crate::scope::RESERVED.binary_search(&name).is_err()
        {
            let sym = scope.bind(name, Type::named("i64"))?;
            return Ok(format!("long long {} = 0LL;", sym.code));
        }
        let value = if self.is_iterator_insert(scope, e) {
            self.iterator_operand(scope, e, &ctx.protected)?
        } else {
            self.expr(scope, e, None, &ctx.protected)?
        };
        value.ty.owned(true)?;
        Ok(value.code + ";")
    }

    fn entry_return(
        &mut self,
        scope: &mut Scope,
        ctx: &Context,
        value: Option<&Expr<'_>>,
    ) -> Result<String> {
        let Some(expr) = value else {
            return Ok("return 0;".into());
        };
        let val = self.expr(scope, expr, None, &ctx.protected)?;
        if !val.ty.is_integer() {
            return Err(
                Diagnostic::new("プログラムの終了コードには整数を指定してください").at(expr.site),
            );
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
        Ok(format!("return {code};"))
    }

    fn function_return(
        &mut self,
        scope: &mut Scope,
        ctx: &mut Context,
        value: Option<&Expr<'_>>,
        direct_input: bool,
    ) -> Result<(Chunk, Flow)> {
        let sig = ctx
            .function
            .as_ref()
            .ok_or_else(|| Diagnostic::new("return はアロー関数の本体内だけで使えます"))?;
        let v = if let Some(expr) = value {
            let expected = if direct_input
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
        Ok((
            if text.is_empty() {
                "return;".into()
            } else {
                format!("return {text};").into()
            },
            Flow::Exit,
        ))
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
        let args = self.expression_values(scope, &source.args, protected)?;
        range::compact_range_loop(scope, name, &args, snapshot).map_err(|e| e.at(source.site))
    }
}
