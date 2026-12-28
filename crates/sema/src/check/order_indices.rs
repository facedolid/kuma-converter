//! Index ordering validates the projected type before resolving the comparator.
//! Views and maps need an adapter so indices refer to the original order.
use super::{
    Checker, Result,
    dictionary::{source_type, try_ordered_keys},
    distinct::floating,
    group_values::{partition_moduli, projectable},
    projections::{KeyOrder, accepts_key, check_key_work, map_or_index_view, projection_guard},
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;
use std::fmt::Write;

impl Checker<'_> {
    pub(super) fn argsort(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let options = match &node.kind {
            E::Call { types, .. } if types.is_empty() => &[][..],
            E::KeywordCall { keywords, .. } => keywords.as_slice(),
            _ => return Err(unsupported("typed argsort")),
        };
        let keyword = |key: &str| options.iter().find_map(|(k, v)| (*k == key).then_some(v));
        if !(1..=3).contains(&args.len())
            || options
                .iter()
                .any(|(k, _)| !matches!(*k, "key" | "compare"))
            || args.len() >= 2 && keyword("compare").is_some()
            || args.len() == 3 && keyword("key").is_some()
        {
            return Err(Diagnostic::new(
                "argsort(a[, compare, key]) または argsort(a[, compare], key=...) と書いてください",
            ));
        }
        let hint = empty_array(&args[0]).then(|| Type::new("vec", vec![Type::named("i64")]));
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let kind = source.ty.name.as_str();
        if !source_type(&source.ty) {
            return Err(Diagnostic::new("argsort は対応する列に使ってください"));
        }
        let element = match (kind, source.ty.args.as_slice()) {
            ("SortedList" | "deque", [t, ..]) => t.clone(),
            _ => source.ty.iter_element().map_err(|e| e.at(args[0].site))?,
        };
        let cpp = element
            .cpp()
            .ok_or_else(|| unsupported(&element.to_string()))?;
        let cmp = args.get(1).or_else(|| keyword("compare"));
        let project = args.get(2).or_else(|| keyword("key"));
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let (projection, ty) = if let Some(arg) = project {
            let (code, ty) = self.order_callback(
                scope,
                arg,
                std::slice::from_ref(&element),
                &guarded,
                false,
                Diagnostic::new("argsort のキーには1引数の関数を指定してください"),
            )?;
            (Some(code), ty)
        } else {
            (None, element.clone())
        };
        check_key_work(&self.records, &ty)?;
        if !(self.can_order(&ty) || cmp.is_some() && projectable(&ty)) {
            return Err(Diagnostic::new(
                "argsort の比較対象には対応する順序付き所有値を使ってください",
            ));
        }
        let compare = if let Some(arg) = cmp {
            let (code, ret) = self.order_callback(
                scope,
                arg,
                &[ty.clone(), ty.clone()],
                &guarded,
                false,
                Diagnostic::new("argsort の比較関数は2引数の関数にしてください"),
            )?;
            if ret.name != "bool" {
                return Err(Diagnostic::new(
                    "argsort の比較関数は bool を返してください",
                ));
            }
            code
        } else {
            "std::ranges::less{}".into()
        };
        let mut locks = String::new();
        for mint in partition_moduli(&self.records, &ty)? {
            let lock = scope.fresh("argsort_modulus");
            write!(locks, "{mint}::ModulusLock {lock}(\"argsort\"); ").unwrap();
        }
        let adapted = map_or_index_view(&source.ty)
            || matches!(kind, "range" | "product_view" | "matrix" | "window_row");
        let plain = accepts_key(&self.records, &ty, KeyOrder::Plain);
        let result = Type::new("vec", vec![Type::named("i32")]);
        try_ordered_keys(
            scope,
            std::slice::from_ref(&source),
            result,
            true,
            |scope, ns| {
                let input = &ns[0];
                let owner = scope.fresh("argsort_source");
                let project_code = |scope: &mut Scope,
                                    mut code: String,
                                    finite: bool|
                 -> Result<String> {
                    if finite && !plain {
                        let guard = projection_guard(&self.records, scope, &ty, "projected")?;
                        if !guard.is_empty() {
                            code = format!(
                                "[project = {code}](auto&& value) mutable {{ auto projected = project(std::forward<decltype(value)>(value)); {guard}return projected; }}"
                            );
                        }
                    }
                    if !locks.is_empty() {
                        code = format!(
                            "[project = {code}](const auto& item) mutable {{ auto key = project(item); ::kuma_rt::validate_current_modints(key); return key; }}"
                        );
                    }
                    Ok(code)
                };
                let limit = "std::numeric_limits<int>::max()";
                if adapted {
                    let finite = projection.is_some() || cmp.is_none();
                    let code = projection
                        .unwrap_or_else(|| format!("[](const {cpp}& item) {{ return item; }}"));
                    let project = project_code(scope, code, finite)?;
                    return Ok(format!(
                        "([&]() {{ if (::kuma_rt::bounded_sequence_length({input}, ::i128{{{limit}}} + 1) > {limit}) throw std::length_error(\"argsort: input too large\"); {locks}return ::kuma_rt::argsort_by<{finite}>(::kuma_rt::forward_values<{cpp}>({input}), {project}, {compare}); }}())"
                    ));
                }
                let mut setup = format!(
                    "if ({input}.size() > static_cast<std::size_t>({limit})) throw std::length_error(\"argsort: input too large\"); {locks}"
                );
                match kind {
                    "SortedList" => write!(setup, "const auto {owner} = {input}.snapshot(); "),
                    "list" | "set" | "multiset" | "unordered_set" | "unordered_multiset"
                        if projection.is_none() =>
                    {
                        write!(
                            setup,
                            "const std::vector<{cpp}> {owner}({input}.begin(), {input}.end()); "
                        )
                    }
                    _ => write!(setup, "const auto& {owner} = {input}; "),
                }
                .unwrap();
                let operation = if let Some(code) = projection {
                    let key = project_code(scope, code, true)?;
                    format!("::kuma_rt::argsort_by({owner}, {key}, {compare})")
                } else {
                    if !locks.is_empty() {
                        write!(setup,"for (const auto& item : {owner}) ::kuma_rt::validate_current_modints(item); ").unwrap();
                    }
                    if cmp.is_none() && floating(&self.records, &ty) {
                        let item = scope.fresh("argsort_item");
                        let guard = projection_guard(&self.records, scope, &ty, &item)?;
                        write!(setup, "for (const auto& {item} : {owner}) {{ {guard} }} ").unwrap();
                    }
                    format!("::argsort({owner}, {compare})")
                };
                Ok(format!("([&]() {{ {setup}return {operation}; }}())"))
            },
        )
    }
}
