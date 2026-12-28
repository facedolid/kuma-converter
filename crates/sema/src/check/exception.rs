//! Checked exception statements for pure v2. The parser checks handler order,
//! bare rethrows and returns escaping a cleanup at the current function depth.
use super::ir::Chunk;
use super::{Checker, Context, Result};
use crate::{
    Diagnostic, Location, Type,
    flow::Flow,
    parse_type,
    program::{Expr, ExprKind as E, Handler, Statement},
    scope::Scope,
    value::{Value, quote, unsupported},
};
use std::collections::BTreeSet;

/// Only these standard exceptions have what(). A thrown std::string is
/// constructed with a message but caught as an ordinary Kuma string.
fn standard_exception(name: &str) -> Option<bool> {
    match name {
        "std::logic_error"
        | "std::invalid_argument"
        | "std::domain_error"
        | "std::length_error"
        | "std::out_of_range"
        | "std::runtime_error"
        | "std::range_error"
        | "std::overflow_error"
        | "std::underflow_error" => Some(true),
        "std::exception"
        | "std::bad_alloc"
        | "std::bad_array_new_length"
        | "std::bad_exception"
        | "std::bad_cast"
        | "std::bad_typeid" => Some(false),
        _ => None,
    }
}

fn signed_literal(expr: &Expr<'_>) -> bool {
    let literal = match (&expr.kind, expr.args.as_slice()) {
        (E::Unary("+" | "-"), [operand]) => operand,
        _ => expr,
    };
    matches!(literal.kind, E::Literal { ty: "i64", .. })
}

impl Checker<'_> {
    pub(super) fn exception_what(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if typed || args.len() != 1 {
            return Err(Diagnostic::new("what() は引数を取りません"));
        }
        let value = self.expr(scope, &args[0], None, protected)?;
        if standard_exception(&value.ty.name).is_none() {
            return Err(Diagnostic::new("what() は標準例外に使ってください"));
        }
        Ok(Value::new(
            format!("::std::string(({}).what())", value.code),
            Type::named("string"),
        ))
    }

    pub(super) fn throw_statement(
        &mut self,
        scope: &mut Scope,
        operand: Option<&Expr<'_>>,
        ctx: &Context,
    ) -> Result<(Chunk, Flow)> {
        self.uses_exceptions = true;
        let Some(expr) = operand else {
            return Ok(("throw;".into(), Flow::Exit));
        };
        let code = if let E::ExceptionValue(name) = expr.kind {
            let takes_message = match name {
                "std::string" => true,
                _ => standard_exception(name).ok_or_else(|| unsupported(name).at(expr.site))?,
            };
            let message = match (takes_message, expr.args.as_slice()) {
                (false, []) => String::new(),
                (true, [arg]) => {
                    let string = Type::named("string");
                    let value = self.expr(scope, arg, Some(&string), &ctx.protected)?;
                    if value.ty != string {
                        return Err(
                            Diagnostic::new("例外のメッセージは文字列にしてください").at(arg.site)
                        );
                    }
                    value.code
                }
                (true, _) => {
                    return Err(
                        Diagnostic::new(format!("{name} には文字列を一つ渡してください"))
                            .at(expr.site),
                    );
                }
                (false, _) => {
                    return Err(Diagnostic::new(format!("{name} は引数を取りません")).at(expr.site));
                }
            };
            format!("::{name}({message})")
        } else {
            let value = self.expr(scope, expr, None, &ctx.protected)?;
            value.ty.owned(false).map_err(|e| e.at(expr.site))?;
            // A source integer literal can match catch(int). Constant-folded
            // expressions must still be thrown with their original Kuma type.
            if signed_literal(expr) && value.integer.is_some_and(|n| i32::try_from(n).is_ok()) {
                format!("static_cast<int>({})", value.code)
            } else {
                value.code
            }
        };
        Ok((format!("throw {code};").into(), Flow::Exit))
    }

    fn catch_block(
        &mut self,
        scope: &mut Scope,
        handler: &Handler<'_>,
        ctx: &mut Context,
    ) -> Result<(Chunk, Flow)> {
        let Some((spelling, site)) = handler.ty else {
            let (body, flow) = self.child(scope, &handler.body, ctx)?;
            return Ok((body.wrap(" catch (...) ", ""), flow));
        };
        let (ty, cpp) = if standard_exception(spelling).is_some() {
            (Type::named(spelling), format!("::{spelling}"))
        } else {
            let name = if spelling == "std::string" {
                "string"
            } else {
                spelling
            };
            let ty = parse_type(name).map_err(|e| e.at(site))?;
            if ty.name == "void" {
                return Err(Diagnostic::new("catch に void は使えません").at(site));
            }
            let cpp = ty.cpp().ok_or_else(|| unsupported(name).at(site))?;
            (ty, cpp)
        };
        let qualifier = if handler.readonly { "const " } else { "" };
        let reference = if handler.reference { "&" } else { "" };
        let mut declaration = format!("{qualifier}{cpp}{reference}");
        scope.with_block(|scope| {
            if let Some((name, site)) = handler.name {
                scope.at_site(site, |scope| -> Result<()> {
                    let symbol = scope.bind(name, ty).map_err(|e| e.at(site))?;
                    symbol.readonly = handler.readonly;
                    declaration.push(' ');
                    declaration.push_str(&symbol.code);
                    Ok(())
                })?;
            }
            let (body, flow) = self.block(scope, &handler.body, ctx, false)?;
            Ok((
                body.wrap(format!(" catch ({declaration}) {{\n"), "\n}"),
                flow,
            ))
        })
    }

    pub(super) fn try_statement(
        &mut self,
        scope: &mut Scope,
        body: &[Statement<'_>],
        handlers: &[Handler<'_>],
        cleanup: Option<&(Location, Vec<Statement<'_>>)>,
        ctx: &mut Context,
    ) -> Result<(Chunk, Flow)> {
        self.uses_exceptions = true;
        let (mut code, mut flow) = self.child(scope, body, ctx)?;
        if !handlers.is_empty() {
            code = code.wrap("try ", "");
            for handler in handlers {
                let (catch, branch) = self.catch_block(scope, handler, ctx)?;
                code.push(catch);
                flow = flow.branch(branch);
            }
        }
        let Some((site, cleanup)) = cleanup else {
            return Ok((code, flow));
        };
        self.uses_finally = true;
        let saved = (ctx.loop_depth, ctx.switch_depth, ctx.in_finally);
        (ctx.loop_depth, ctx.switch_depth, ctx.in_finally) = (0, 0, true);
        let cleanup = self.child(scope, cleanup, ctx);
        (ctx.loop_depth, ctx.switch_depth, ctx.in_finally) = saved;
        let (cleanup, cleanup_flow) = cleanup?;
        let action = scope.fresh("cleanup");
        let guard = scope.fresh("guard");
        let location = quote(&format!(
            "{}:{}:{}",
            self.options.filename, site.line, site.column
        ));
        // The guard must outlive the C++ try block. An exceptional exit
        // disarms it and runs cleanup before rethrowing the original error.
        let mut wrapped = cleanup.wrap(format!("{{\nauto {action} = [&]() -> void "), ";\n");
        wrapped.push(format!(
            "kuma_gen_finally<decltype({action})> {guard}{{{action}}};\n"
        ));
        wrapped.push(code.wrap(
            "try {\n",
            format!("\n}} catch (...) {{ {guard}.unwind({location}); throw; }}\n}}"),
        ));
        Ok((wrapped, flow.then(cleanup_flow)))
    }
}
