//! Declaration groups retain a shared inferred type but mark each child at
//! its own source site. Split input must determine its shape before operands.
use crate::{
    Diagnostic,
    check::{self, Checker, Context, Result, ir::Chunk},
    flow::Flow,
    input,
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    scope::Scope,
    switch,
    value::{Value, unsupported},
};

impl Checker<'_> {
    pub(super) fn declaration_group(
        &mut self,
        scope: &mut Scope,
        items: &[Statement<'_>],
        ctx: &mut Context,
        top: bool,
    ) -> Result<(Chunk, Flow)> {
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
            let (code, _) = self.statement(scope, child, ctx, top)?;
            if annotation.is_none() {
                let ty = &scope
                    .find(name)
                    .ok_or_else(|| unsupported("group auto binding").at(child.site))?
                    .ty;
                if ty.name == "function" || inferred.as_ref().is_some_and(|prev| prev != ty) {
                    return Err(
                        Diagnostic::new("同じ文の auto 宣言は値の型を揃えてください")
                            .at(child.site),
                    );
                }
                inferred = Some(ty.clone());
            }
            declarations.push(code);
        }
        Ok((Chunk::join(declarations), Flow::Next))
    }

    pub(super) fn declaration(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &Context,
    ) -> Result<String> {
        let S::Declare {
            names,
            annotation,
            readonly,
            init,
        } = &n.kind
        else {
            return Err(unsupported("declaration"));
        };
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
            return Err(check::reads::split_failure(&init.args, keywords).at(init.site));
        }
        if names.len() > 1
            && let E::Call {
                name: "input",
                method: false,
                types,
            } = &init.kind
        {
            return self.declare_input(scope, ctx, names, types, init);
        }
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
            Value::new(format!("{cpp}({})", value.code), mint.clone())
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
            return Ok(code);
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
        let line =
            value.declare_spelled(scope, names, expected.as_ref(), *readonly, *annotation)?;
        if *readonly
            && let [name] = &names[..]
            && let Some(symbol) = scope.local_mut(name)
        {
            symbol.case_constant = folded;
        }
        Ok(line)
    }

    fn declare_input(
        &mut self,
        scope: &mut Scope,
        ctx: &Context,
        names: &[&str],
        types: &[&str],
        init: &Expr<'_>,
    ) -> Result<String> {
        let rank = init.args.len();
        input::split_arity(names.len(), types.len(), rank).map_err(|e| e.at(init.site))?;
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
        let dims = self.expression_values(scope, &init.args, &ctx.protected)?;
        scope.effects.split_input(&types, &dims, names.len());
        input::lower_split(scope, self.options.filename, init.site, names, shape, &dims)
    }
}
