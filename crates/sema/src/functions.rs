//! Named Kuma functions. Register the signatures in source order before
//! checking any bodies, so later declarations are visible to earlier ones.
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    flow::Flow,
    infer::{Coercion, Context, coerce},
    scope::{RESERVED, Scope},
};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Value,
    Ref,
    Const,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parameter {
    pub name: String,
    pub ty: Type,
    pub mode: Mode,
}

impl Parameter {
    /// The parser has checked that a named function has an explicit parameter type.
    pub fn parse(name: &str, annotation: &str) -> Result<Self, Diagnostic> {
        Self::parse_with_records(name, annotation, &[])
    }
    pub(crate) fn parse_with_records(
        name: &str,
        annotation: &str,
        records: &[&str],
    ) -> Result<Self, Diagnostic> {
        let (ty, mode) = match annotation.strip_suffix('&') {
            Some(reference) => match reference.strip_prefix("const ") {
                Some(ty) => (ty.trim(), Mode::Const),
                None => (reference.trim(), Mode::Ref),
            },
            None => (annotation, Mode::Value),
        };
        let ty = parse_type_with_records(ty, records)?;
        if ty.name == "void" {
            return Err(Diagnostic::new("引数にvoidは使えません"));
        }
        Ok(Self {
            name: name.to_owned(),
            ty,
            mode,
        })
    }
}

#[derive(Debug, Clone)]
pub struct Signature {
    pub code: String,
    pub params: Vec<Parameter>,
    pub result: Option<Type>,
}

impl Signature {
    /// Declaration diagnostics refer to the function's identifier. Delay
    /// binding until all annotations pass. Kuma disallows overloading by type.
    pub fn declare(
        scope: &mut Scope,
        records: &[&str],
        name: &str,
        params: &[(&str, &str)],
        result: Option<&str>,
    ) -> Result<Self, Diagnostic> {
        if records.contains(&name) {
            return Err(Diagnostic::new("関数名と構造体名は分けてください"));
        }
        let result = result
            .map(|s| parse_type_with_records(s, records))
            .transpose()?;
        let mut names = BTreeSet::new();
        if params.iter().any(|(param, _)| !names.insert(param)) {
            return Err(Diagnostic::new("関数の引数名が重複しています"));
        }
        let mut checked = Vec::with_capacity(params.len());
        for &(param, ty) in params {
            if param.starts_with("kuma_gen_") || RESERVED.binary_search(&param).is_ok() {
                return Err(Diagnostic::new(format!(
                    "引数名が予約されています: {param}"
                )));
            }
            checked.push(Parameter::parse_with_records(param, ty, records)?);
        }
        scope.bind(name, Type::named("function"))?;
        Ok(Self {
            code: scope.fresh(&format!("fn_{name}")),
            params: checked,
            result,
        })
    }

    /// Pass the scope containing only the top-level named functions. Main's
    /// executable statements go in a separate block after this pass.
    pub fn with_parameters<R>(
        &self,
        functions: &mut Scope,
        body: impl FnOnce(&mut Scope) -> Result<R, Diagnostic>,
    ) -> Result<R, Diagnostic> {
        functions.with_block(|scope| {
            for param in &self.params {
                let symbol = scope.bind(&param.name, param.ty.clone())?;
                symbol.readonly = param.mode == Mode::Const;
            }
            body(scope)
        })
    }

    /// Called when a callee is already on the return-inference stack.
    pub fn recursive_result(&self) -> Result<&Type, Diagnostic> {
        self.result
            .as_ref()
            .ok_or_else(|| Diagnostic::new("再帰する通常関数の戻り値型は -> 型 で明示してください"))
    }

    /// Check each return at its statement location before checking fallthrough.
    /// An empty return has type void. Return coercion always uses implicit rules.
    pub fn check_return(
        &self,
        source: &Type,
        constant: Option<i128>,
    ) -> Result<Coercion, Diagnostic> {
        // A range may be returned at statement level but not inferred as
        // an owning result. Only an explicit tree result permits a tree.
        let explicit_tree = source.name == "lazy_segment_tree"
            && self
                .result
                .as_ref()
                .is_some_and(|t| t.name == "lazy_segment_tree");
        if source.name != "range" && !explicit_tree {
            source.owned(true)?;
        }
        match &self.result {
            Some(target) => coerce(source, target, constant, Context::Implicit),
            None => Ok(Coercion::Identity),
        }
    }

    /// Supply the types of all previously checked returns, including unreachable
    /// statements. Inference requires exact equality, even for numeric types.
    pub fn finish(&self, returns: &[Type], body: Flow) -> Result<Type, Diagnostic> {
        let result = if let Some(result) = &self.result {
            result.clone()
        } else if let Some(first) = returns.first() {
            if returns.iter().any(|ty| ty != first) {
                return Err(Diagnostic::new(
                    "return の型が揃っていません。戻り値型を -> 型 で明示してください",
                ));
            }
            first.owned(true)?;
            first.clone()
        } else {
            Type::named("void")
        };
        if result.name != "void" && !body.definitely_returns(false) {
            return Err(Diagnostic::new(
                "値を返す通常関数は全ての分岐でreturnしてください",
            ));
        }
        Ok(result)
    }
}
