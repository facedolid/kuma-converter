//! Text splitting. Evaluate source, separator and trimming option exactly
//! once, taking snapshots even inside a predicate that borrows its input.
use super::{Checker, Result, dictionary::ordered_keys};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn split_text(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = match node.kind {
            E::Call { name, .. } | E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => {
                name
            }
            _ => return Err(unsupported("text split")),
        };
        let into = name.ends_with("_into");
        let line = name.starts_with("getline_");
        // Free calls with keywords resolve a visible binding before
        // validating the builtin signature or evaluating its arguments.
        if matches!(
            node.kind,
            E::KeywordCall { method: false, .. } | E::TypedOptions { method: false, .. }
        ) && let Some(symbol) = scope.find(name)
        {
            let callable = symbol.ty.name == "function";
            // Named functions (including aliases) are linked on invocation.
            // Local arrows and scalars are linked even on a failed lookup.
            if !self.closures.named.contains_key(&symbol.code) {
                scope.record_use(name, node.site);
            }
            return Err(Diagnostic::new(if callable {
                "アロー関数は位置引数だけに対応しています".to_owned()
            } else {
                format!("{name} は関数として呼び出せません")
            }));
        }
        let invalid = |method| {
            let t = if into { "C" } else { "T" };
            let args = if line {
                "[区切り文字]"
            } else {
                "s[, 区切り文字, trim_empty=true]"
            };
            if method && name == "split" {
                Diagnostic::new("s.split([区切り文字[, trim_empty=true]]) と書いてください")
            } else {
                Diagnostic::new(format!("{name}<{t}>({args}) と書いてください"))
            }
        };
        let (method, types, positional, trim) = match &node.kind {
            E::Call { method, types, .. } => {
                (*method, types.as_slice(), node.args.as_slice(), None)
            }
            E::KeywordCall {
                method, keywords, ..
            } => {
                let [("trim_empty", value)] = keywords.as_slice() else {
                    return Err(invalid(*method));
                };
                (*method, &[][..], node.args.as_slice(), Some(value))
            }
            E::TypedOptions {
                method,
                types,
                keywords,
                ..
            } => {
                let (["trim_empty"], Some((value, args))) =
                    (keywords.as_slice(), node.args.split_last())
                else {
                    return Err(invalid(*method));
                };
                (*method, types.as_slice(), args, Some(value))
            }
            _ => unreachable!(),
        };
        let arity = usize::from(!line);
        if types.len() > usize::from(!method)
            || (into && types.is_empty())
            || (method && name != "split")
            || !(arity..=arity + 1).contains(&positional.len())
            || trim.is_some() && (line || positional.len() != 2)
        {
            return Err(invalid(method));
        }
        let specified = types
            .first()
            .map(|s| parse_type_with_records(s, self.records.names()))
            .transpose()?
            .unwrap_or_else(|| Type::named("string"));
        let result = if into {
            specified
        } else {
            Type::new("vec", vec![specified])
        };
        let element = match result.name.as_str() {
            "string" => Type::named("char"),
            "vec" | "deque" | "list" | "set" | "multiset" | "min_heap" | "max_heap" | "setpq"
            | "unordered_set" | "unordered_multiset" | "queue" | "stack" => result.args[0].clone(),
            _ => {
                return Err(Diagnostic::new(format!(
                    "{name} の出力型には文字列・配列・deque・list・集合・キュー・スタック・ヒープを使ってください"
                )));
            }
        };
        if !element.is_number()
            && !element.is_modint()
            && !matches!(element.name.as_str(), "bool" | "char" | "string")
        {
            return Err(Diagnostic::new(format!(
                "{name} の要素型にはスカラーまたはmodintを使ってください"
            )));
        }
        if element.is_modint()
            && !matches!(
                result.name.as_str(),
                "vec" | "list" | "deque" | "queue" | "stack"
            )
        {
            return Err(Diagnostic::new(format!(
                "{name} でmodintを受け取る出力型には配列・list・deque・キュー・スタックを使ってください"
            )));
        }
        let args: Vec<_> = positional.iter().chain(trim).collect();
        let values = args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let expected = if line {
            &["char"][..]
        } else {
            &["string", "char", "bool"][..]
        };
        for ((arg, value), &expected) in args.iter().zip(&values).zip(expected) {
            if value.ty.name != expected {
                return Err(Diagnostic::new(format!(
                    "{name} のこの引数には {expected} を指定してください"
                ))
                .at(arg.site));
            }
        }
        scope.effects.annotation(&result);
        let cpp = super::graph::cpp(&result)?;
        let elem = super::graph::cpp(&element)?;
        let queue = matches!(result.name.as_str(), "queue" | "stack");
        let kind = result.name.clone();
        ordered_keys(scope, &values, result, false, |_, names| {
            let mut parts = Vec::new();
            if line {
                parts.push(crate::input::guard(
                    self.options.filename,
                    node.site,
                    "::kuma_rt::read_line_after_whitespace()",
                ));
            }
            parts.extend_from_slice(&names[..positional.len()]);
            if let [_, _, trim] = names {
                parts.push(format!(
                    "({trim} ? ::split_edges::trim_empty : ::split_edges::keep)"
                ));
            }
            let args = parts.join(", ");
            if element.is_modint() {
                let converted = if queue {
                    format!("{cpp}(std::deque<{elem}>(integers.begin(), integers.end()))")
                } else {
                    format!("{cpp}(integers.begin(), integers.end())")
                };
                return format!(
                    "([&]() {{ auto integers = ::split<long long>({args}); return {converted}; }}())"
                );
            }
            if element.name == "f64" {
                match kind.as_str() {
                    "min_heap" | "max_heap" => {
                        return format!(
                            "::kuma_rt::make_checked_heap<{cpp}>(::split<double>({args}))"
                        );
                    }
                    "setpq" => {
                        return format!(
                            "::kuma_rt::make_setpq<double>(::split<double>({args}), {{}})"
                        );
                    }
                    "set" | "multiset" | "unordered_set" | "unordered_multiset" => {
                        return format!(
                            "([&]() {{ auto values = ::split<double>({args}); for (const double value : values) ::ac_detail::validate_ordered_finite(value); return {cpp}(values.begin(), values.end()); }}())"
                        );
                    }
                    _ => {}
                }
            }
            format!("::split_into<{cpp}>({args})")
        })
    }
}
