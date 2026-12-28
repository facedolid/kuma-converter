//! Endpoint operations preserve the difference between a read, a void
//! removal and a removal that returns an owned element.
use super::{
    Checker, Result, adaptors,
    facts::{Fact, comparator_order},
    projections::has_dynamic,
    sort_keys::bound_names,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method, named) = match node.kind {
        E::Call { name, method, .. } => (name, method, false),
        E::KeywordCall { name, method, .. } => (name, method, true),
        _ => return false,
    };
    if !method && scope.find(name).is_some() {
        return false;
    }
    matches!(name, "popb" | "popv" | "reverse" | "reversed")
        || method
            && (matches!(name, "front" | "back" | "pop_front" | "push_range")
                || named && matches!(name, "push_front" | "push_back" | "clear" | "pop_back"))
}

fn api(name: &str) -> Diagnostic {
    Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}")).with_code("KUMA_API")
}

impl Checker<'_> {
    pub(super) fn deque_end(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, named) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty()),
            E::KeywordCall { name, method, .. } => (*name, *method, true),
            _ => return Err(unsupported("endpoint")),
        };
        let args = node.args.as_slice();
        let reverse = matches!(name, "reverse" | "reversed");
        let invalid_bounds = matches!(&node.kind, E::KeywordCall {keywords,..}
            if keywords.iter().any(|(key,_)| !matches!(*key,"start"|"end")));
        if reverse && (args.len() != 1 || invalid_bounds) {
            // The graph overload checks a method receiver before the sequence
            // overload rejects an invalid range or argument list.
            if method
                && name == "reversed"
                && let Some(owner) = args.first()
            {
                self.expr(scope, owner, None, protected)?;
            }
            return Err(Diagnostic::new(format!(
                "{name} の列・添字範囲・関数の引数を確認してください"
            )));
        }
        if !method && !reverse && (args.len() != 1 || named) {
            return Err(Diagnostic::new(format!(
                "{name}(変更可能なコンテナ) と書いてください"
            )));
        }
        let source = args.first().ok_or_else(|| unsupported(name))?;
        // Preserve receiver probes before selecting a concrete overload.
        let extra = match name {
            "front" | "back" | "popv" | "reversed" => 1,
            "clear" => 3,
            _ => 0,
        };
        let receiver = if method {
            self.receiver_with_probes(scope, node, source, protected, extra)?
        } else {
            self.expr(scope, source, None, protected)?
        };
        let kind = receiver.ty.name.as_str();
        if reverse {
            return self.deque_method(scope, node, &receiver, protected);
        }
        if !method {
            let supported = if name == "popb" {
                matches!(kind, "list" | "deque" | "vec" | "string")
            } else {
                matches!(kind, "list" | "deque" | "setpq") || adaptors::handles(kind)
            };
            if !supported {
                let kinds = if name == "popb" {
                    "deque・list・string・vec"
                } else {
                    "deque・list・max_heap・min_heap・queue・setpq・stack"
                };
                return Err(
                    Diagnostic::new(format!("{name} は {kinds} に使ってください")).at(source.site),
                );
            }
            return self.list_end(scope, node, &receiver, protected);
        }
        if adaptors::handles(kind) && matches!(name, "push_range" | "popv" | "front" | "back") {
            return self.adaptor_method(scope, node, &receiver, protected);
        }
        if matches!(kind, "list" | "deque") && name != "push_range" {
            return self.deque_method(scope, node, &receiver, protected);
        }
        if name == "popb" && matches!(kind, "vec" | "string") {
            return self.list_end(scope, node, &receiver, protected);
        }
        if matches!(name, "front" | "back")
            && matches!(kind, "vec" | "array" | "string" | "set" | "multiset")
        {
            if named || args.len() != 1 {
                return Err(Diagnostic::new(format!(
                    "{kind} の {name} は引数を取りません"
                )));
            }
            let element = receiver.ty.loop_element()?;
            let cpp = element
                .cpp()
                .ok_or_else(|| unsupported(&element.to_string()))?;
            if kind == "vec"
                && element.is_integer()
                && let Some(body) = self.sorted_endpoint(scope, source, &receiver, name == "back")
            {
                return Ok(Value::new(
                    format!("([&]() -> {cpp} {{ {body} }}())"),
                    element,
                ));
            }
            let owner = scope.fresh(kind);
            let endpoint = match (kind, name) {
                ("set" | "multiset", "front") => format!("*{owner}.begin()"),
                ("set" | "multiset", _) => format!("*{owner}.rbegin()"),
                _ => format!("{owner}.{name}()"),
            };
            return Ok(Value::new(
                format!(
                    r#"([&]() -> {cpp} {{ const auto& {owner} = {}; if ({owner}.empty()) throw std::out_of_range("{kind}: empty"); return {endpoint}; }}())"#,
                    receiver.code
                ),
                element,
            ));
        }
        if named {
            if matches!(name, "clear" | "push_back") {
                self.expr(scope, source, None, protected)?;
            }
            return Err(Diagnostic::new(
                if matches!(name, "clear" | "push_back" | "pop_back") {
                    "この操作には位置引数を指定してください"
                } else {
                    "この組み込み関数は名前付き引数に対応していません"
                },
            ));
        }
        if !matches!(
            kind,
            "vec"
                | "array"
                | "deque"
                | "list"
                | "string"
                | "set"
                | "multiset"
                | "dict"
                | "bool"
                | "char"
        ) && !receiver.ty.is_numeric()
            && !adaptors::handles(kind)
        {
            return Err(unsupported(name));
        }
        // A failed candidate still contributes occurrences before the generic
        // API diagnostic. The receiver is never evaluated again at runtime.
        let further = u64::from(matches!(name, "front" | "back" | "pop_front"));
        self.receiver_with_probes(scope, node, source, protected, further)?;
        for arg in &args[1..] {
            self.expr(scope, arg, None, protected)?.ty.owned(false)?;
        }
        Err(api(name))
    }

    fn sorted_endpoint(
        &mut self,
        scope: &Scope,
        source: &Expr<'_>,
        receiver: &Value,
        back: bool,
    ) -> Option<String> {
        if !self.facts.active() || scope.find("sorted").is_some() || self.records.contains("sorted")
        {
            return None;
        }
        let order = match &source.kind {
            E::Call {
                name: "sorted",
                types,
                ..
            } if types.is_empty() && source.args.len() == 1 => Fact::Ascending,
            E::Call { name: "sorted", .. } | E::KeywordCall { name: "sorted", .. } => {
                comparator_order(source)?.2
            }
            _ => return None,
        };
        let E::Name(name) = source.args.first()?.kind else {
            return None;
        };
        let symbol = scope.independent(name)?;
        if symbol.ty != receiver.ty || symbol.iterator_owner.is_some() {
            return None;
        }
        let owner = &symbol.code;
        let result = if self.facts.refined()
            && let Some(known @ (Fact::Ascending | Fact::Descending)) =
                self.facts.known(scope, name)
        {
            self.facts.used_refinements = true;
            let edge = if back != (known != order) {
                "back"
            } else {
                "front"
            };
            format!("{owner}.{edge}()")
        } else {
            let op = if back != (order == Fact::Descending) {
                "max_element"
            } else {
                "min_element"
            };
            format!("*std::ranges::{op}({owner})")
        };
        Some(format!(
            r#"if ({owner}.empty()) throw std::out_of_range("vec: empty"); return {result};"#
        ))
    }

    pub(super) fn deque_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        receiver: &Value,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, kwargs) = match &node.kind {
            E::Call { name, .. } => (*name, &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, keywords.as_slice()),
            _ => return Err(unsupported("deque member")),
        };
        let kind = receiver.ty.name.as_str();
        if !matches!(name, "reverse" | "reversed") {
            if matches!(name, "push_back" | "push_front") {
                return Err(Diagnostic::new(format!(
                    "{kind} の {name} の引数を確認してください"
                )));
            }
            return self.list_end(scope, node, receiver, protected);
        }
        let inplace = name == "reverse";
        let materialize = !matches!(
            kind,
            "vec" | "string" | "array" | "deque" | "list" | "matrix"
        );
        if materialize && (inplace || !super::dictionary::source_type(&receiver.ty)) {
            return Err(Diagnostic::new("この操作には対応する列を指定してください"));
        }
        if inplace {
            receiver.writable_in(scope, protected)?;
        }
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        // The syntax map is keyed by spelling. Bounds may have side effects.
        let mut ordered: Vec<_> = kwargs.iter().collect();
        ordered.sort_by_key(|(_, expr)| (expr.site.line, expr.site.column));
        let mut bounds = Vec::new();
        for (key, expr) in ordered {
            let bound = self.expr(scope, expr, None, &guarded)?;
            if !bound.ty.is_integer() {
                return Err(Diagnostic::new("start/endは整数の添字にしてください"));
            }
            bounds.push((*key, bound));
        }
        let owner = scope.fresh("sort_source");
        let (qualifier, ty, initial) = if inplace {
            (
                "auto&".to_owned(),
                Type::named("void"),
                receiver.code.clone(),
            )
        } else if materialize {
            let element = receiver.ty.loop_element()?;
            let cpp = element.cpp().ok_or_else(|| unsupported(kind))?;
            let initial = if kind == "SortedList" {
                format!("({}).snapshot()", receiver.code)
            } else {
                format!("::kuma_rt::sequence_copy<{cpp}>({})", receiver.code)
            };
            (
                format!("std::vector<{cpp}>"),
                Type::new("vec", vec![element]),
                initial,
            )
        } else {
            (
                receiver.ty.cpp().ok_or_else(|| unsupported(kind))?,
                receiver.ty.clone(),
                receiver.code.clone(),
            )
        };
        let mut body = format!("{qualifier} {owner} = {initial}; ");
        let (start, end) = bound_names(scope, &mut body, &bounds)?;
        if !bounds.is_empty() {
            body.push_str(&format!("kuma_rt::reverse_range({owner}, {start}, {end});"));
        } else if kind == "list" {
            if has_dynamic(&receiver.ty) {
                body.push_str(&format!("([&]() {{ ::kuma_rt::validate_current_modints({owner}); return {owner}.reverse(); }}());"));
            } else {
                body.push_str(&format!("{owner}.reverse();"));
            }
        } else {
            let op = if kind == "vec" {
                "reverse"
            } else {
                "cpp_reverse"
            };
            body.push_str(&format!("kuma_rt::{op}({owner});"));
        }
        if !inplace {
            body.push_str(&format!(" return {owner};"));
        }
        Ok(Value::new(format!("([&]() {{ {body} }}())"), ty))
    }
}

impl Checker<'_> {
    /// Preserve vector<bool>'s proxy and the endpoint reference until the
    /// assignment finishes. Reads in expression position always copy instead.
    pub(super) fn assignable_end(
        &mut self,
        scope: &mut Scope,
        lhs: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, invalid) = match &lhs.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty()),
            E::KeywordCall { name, .. } => (*name, true),
            _ => return Err(unsupported("endpoint assignment")),
        };
        let base = lhs.args.first().ok_or_else(|| unsupported(name))?;
        let receiver = self.expr(scope, base, None, protected)?;
        let kind = receiver.ty.name.as_str();
        let mutable = match name {
            "front" | "back" => matches!(
                kind,
                "vec" | "array" | "deque" | "list" | "string" | "queue"
            ),
            "top" => kind == "stack",
            _ => false,
        };
        if !mutable {
            return self.expr(scope, lhs, None, protected);
        }
        if invalid || lhs.args.len() != 1 {
            return Err(
                Diagnostic::new(format!("{kind} の {name} の引数を確認してください")).at(lhs.site),
            );
        }
        receiver
            .writable_in(scope, protected)
            .map_err(|err| err.at(lhs.site))?;
        let element = if kind == "string" {
            Type::named("char")
        } else {
            receiver
                .ty
                .args
                .first()
                .ok_or_else(|| unsupported(name))?
                .clone()
        };
        let owner = scope.fresh(kind);
        let code = format!(
            r#"([&]() -> decltype(auto) {{ auto& {owner} = {}; if ({owner}.empty()) throw std::out_of_range("{kind}: empty"); return {owner}.{name}(); }}())"#,
            receiver.code
        );
        Ok(Value {
            lvalue: true,
            origins: receiver.origins,
            ..Value::new(code, element)
        })
    }
}
