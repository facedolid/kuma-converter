//! Checked v2 random sequences. Only the engine owns random state. Keep the
//! source, optional output and engine borrowed while snapshotting integer
//! arguments, so each expression is evaluated exactly once in source order.
use super::{
    Checker, Result,
    dictionary::source_type,
    graph::{cpp, vector},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::{Context, coerce},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::collections::BTreeSet;

const ENGINE: &str = "random_engine";

pub(super) fn handles(scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = n.kind
    else {
        return false;
    };
    if method {
        matches!(name, "sample" | "shuffle")
    } else {
        matches!(name, ENGINE | "sample" | "shuffle") && scope.find(name).is_none()
    }
}

fn output_element(destination: &Value, arg: &Expr<'_>) -> Result<Type> {
    match destination.ty.name.as_str() {
        "vec" | "array" | "deque" | "list" | "matrix" | "string" => {
            destination.ty.loop_element().map_err(|e| e.at(arg.site))
        }
        _ => Err(
            Diagnostic::new("sample の書き込み先には変更可能な列を指定してください").at(arg.site),
        ),
    }
}

fn position(value: Value, arg: &Expr<'_>, role: &str) -> Result<Value> {
    if !value.ty.is_integer() {
        return Err(Diagnostic::new(format!("sample の{role}は整数にしてください")).at(arg.site));
    }
    snapshot(value)
}

impl Checker<'_> {
    pub(super) fn random_ops(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { .. } | E::TypedOptions { .. } => {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            _ => return Err(unsupported("random sequence")),
        };
        let args = node.args.as_slice();
        let writing = name == "sample" && args.len() == 5;
        let arity = match name {
            ENGINE => 1,
            "shuffle" => 2,
            "sample" if writing => 5,
            "sample" => 3,
            _ => return Err(unsupported(name)),
        };
        if typed || args.len() != arity {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        }
        if name == ENGINE {
            let seed = self.expr(scope, &args[0], None, protected)?;
            if !seed.ty.is_integer() {
                return Err(
                    Diagnostic::new("random_engine のシードは整数にしてください").at(args[0].site),
                );
            }
            return Ok(Value::new(
                format!("std::mt19937_64(static_cast<std::uint64_t>({}))", seed.code),
                Type::named(ENGINE),
            ));
        }

        // [] borrows its element type from the destination. Analyze that
        // expression early only in this case, without emitting it twice.
        let empty = empty_array(&args[0]);
        let destination = if writing && empty {
            Some(self.expr(scope, &args[1], None, protected)?)
        } else {
            None
        };
        let hint = if empty {
            let item = match &destination {
                Some(dst) => output_element(dst, &args[1])?,
                None => Type::named("i64"),
            };
            Some(vector(item))
        } else {
            None
        };
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        if name == "shuffle" {
            if !matches!(
                source.ty.name.as_str(),
                "vec" | "array" | "deque" | "string" | "matrix"
            ) {
                return Err(Diagnostic::new(
                    "shuffle は添字で移動できる変更可能な列に使ってください",
                )
                .at(args[0].site));
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
        } else if !source_type(&source.ty) {
            return Err(Diagnostic::new("sample には対応する列を渡してください").at(args[0].site));
        }

        let mut guard = protected.clone();
        guard.extend(source.origins.iter().cloned());
        let mut values = vec![source];
        if writing {
            let dst = match destination {
                Some(dst) => dst,
                None => self.expr(scope, &args[1], None, &guard)?,
            };
            // Overlapping input and output are permitted by sequence_sample_to.
            dst.writable_in(scope, protected)
                .map_err(|e| e.at(args[1].site))?;
            guard.extend(dst.origins.iter().cloned());
            values.push(dst);
            let start = self.expr(scope, &args[2], None, &guard)?;
            values.push(position(start, &args[2], "書き込み位置")?);
        }
        if name == "sample" {
            let arg = &args[arity - 2];
            let count = self.expr(scope, arg, None, &guard)?;
            values.push(position(count, arg, "個数")?);
        }
        let arg = &args[arity - 1];
        let engine = self.expr(scope, arg, None, &guard)?;
        if engine.ty != Type::named(ENGINE) {
            return Err(
                Diagnostic::new(format!("{name} には random_engine を渡してください")).at(arg.site),
            );
        }
        engine
            .writable_in(scope, protected)
            .map_err(|e| e.at(arg.site))?;
        if values
            .iter()
            .any(|v| !v.origins.is_disjoint(&engine.origins))
        {
            return Err(Diagnostic::new(
                "列と乱数生成器は独立した変数にしてください",
            ));
        }
        values.push(engine);
        if name == "shuffle" {
            return ordered_with_borrow(scope, &values, Type::named("void"), true, |ns| {
                format!("::shuffle({}, {})", ns[0], ns[1])
            });
        }
        let source = &values[0].ty;
        let item = source.loop_element().map_err(|e| e.at(args[0].site))?;
        let element = cpp(&item)?;
        let (routine, result) = if writing {
            let target = output_element(&values[1], &args[1])?;
            coerce(&item, &target, None, Context::Implicit).map_err(|e| e.at(args[0].site))?;
            ("sequence_sample_to", Type::named("i64"))
        } else {
            ("sequence_sample", vector(item))
        };
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let actual = match source.name.as_str() {
                "SortedList" => format!("{}.snapshot()", ns[0]),
                "enumerate_view" | "zip_view" | "product_view" | "dict" | "multimap"
                | "unordered_map" | "unordered_multimap" => {
                    format!("::kuma_rt::forward_values<{element}>({})", ns[0])
                }
                _ => ns[0].clone(),
            };
            format!(
                "::kuma_rt::{routine}<{element}>({actual}, {})",
                ns[1..].join(", ")
            )
        })
    }
}
