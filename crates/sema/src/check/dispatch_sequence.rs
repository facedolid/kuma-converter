//! Checked sequence algorithms. Bind operands once in source order,
//! including named bounds. Interval temporaries follow the operand bindings.
use super::{
    Checker, Result,
    dictionary::{key_supported, nested_check, source_type},
    projections::{KeyOrder, accepts_key, check_key_work, projection_guard},
    utility::{empty_array as empty, snapshot as cast},
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn set_op(name: &str) -> Option<&'static str> {
    Some(match name {
        "set_union" => "Union",
        "set_intersection" => "Intersection",
        "set_difference" => "Difference",
        "set_symmetric_difference" => "SymmetricDifference",
        _ => return None,
    })
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. } | E::KeywordCall { name, method, .. }) = node.kind else {
        return false;
    };
    if !method && scope.find(name).is_some() {
        return false;
    }
    match name {
        // ACL containers have their own merge method.
        "merge" | "partial_sort_copy" => !method,
        // Comparator and projection calls must use sort_call, even on list.
        "sort"
            if node.args.len() > 1
                || matches!(&node.kind, E::KeywordCall { keywords, .. }
            if keywords.iter().any(|(key, _)| matches!(*key, "compare" | "projection"))) =>
        {
            false
        }
        "sort" | "reverse" => matches!(node.kind, E::KeywordCall { .. })
            || node.args.first().is_some_and(
                |v| matches!(v.kind,E::Name(n) if scope.find(n).is_some_and(|s|s.ty.name=="list")),
            ),
        _ if bound_query(name) => true,
        "starts_with" | "ends_with" | "contains_subrange" | "includes" | "is_sorted"
        | "search_n_idx" | "copy" | "copy_backward" | "move" | "move_backward" | "rotate"
        | "rotate_copy" | "reverse_copy" => true,
        _ => set_op(name).is_some(),
    }
}

fn vector(element: Type) -> Type {
    Type::new("vec", vec![element])
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn mutable(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "vec" | "array" | "deque" | "list" | "matrix" | "string"
    )
}

fn item(name: &str, value: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !source_type(&value.ty) {
        return Err(Diagnostic::new(format!("{name} には対応する列を渡してください")).at(arg.site));
    }
    value.ty.loop_element().map_err(|e| e.at(arg.site))
}

fn is_view(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "enumerate_view" | "zip_view" | "product_view"
    )
}

fn forward(ty: &Type) -> bool {
    is_view(ty)
        || matches!(
            ty.name.as_str(),
            "dict" | "multimap" | "unordered_map" | "unordered_multimap"
        )
}

fn floating(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "f64" | "ld") || ty.args.iter().any(floating)
}

fn less(scope: &mut Scope, ty: &Type) -> String {
    if !floating(ty) {
        return "std::less<>{}".into();
    }
    let left = nested_check(scope, ty, "a");
    let right = nested_check(scope, ty, "b");
    format!("[](const auto& a, const auto& b) {{ {left}{right}return a < b; }}")
}

fn equality(ty: &Type, key: bool) -> bool {
    match ty.name.as_str() {
        "array" | "deque" | "list" if !key => equality(&ty.args[0], false),
        "tuple" | "pair" | "vec" | "optional" => ty.args.iter().all(|t| equality(t, key)),
        "set" if !key => equality(&ty.args[0], true),
        "dict" if !key => equality(&ty.args[0], true) && equality(&ty.args[1], false),
        _ => {
            ty.is_numeric()
                || (!key && ty.is_modint())
                || matches!(ty.name.as_str(), "bool" | "char" | "string")
        }
    }
}

fn integer(v: Value, arg: &Expr<'_>, message: impl Into<String>) -> Result<Value> {
    if !v.ty.is_integer() {
        return Err(Diagnostic::new(message).at(arg.site));
    }
    cast(v)
}

// A bounded input is not necessarily sized. Keep an absent end distinct
// from .size() for routines that support a sentinel.
#[derive(Default, Copy, Clone)]
struct Bounds {
    start: Option<usize>,
    end: Option<usize>,
}
impl Bounds {
    fn any(self) -> bool {
        self.start.is_some() || self.end.is_some()
    }

    fn start(self, ns: &[String]) -> &str {
        self.start.map_or("0", |i| &ns[i])
    }
    fn end(self, ns: &[String]) -> &str {
        self.end.map_or("std::nullopt", |i| &ns[i])
    }
    fn limit(self, ns: &[String]) -> String {
        self.end
            .map_or_else(|| format!("{}.size()", ns[0]), |i| ns[i].clone())
    }
    fn length(self, ns: &[String], index: usize) -> String {
        let end = self.end.map_or_else(
            || format!("::kuma_rt::sequence_length({})", ns[index]),
            |i| format!("static_cast<::i128>({})", ns[i]),
        );
        format!("({end} - static_cast<::i128>({}))", self.start(ns))
    }
}

struct Operands {
    values: Vec<Value>,
    protected: BTreeSet<String>,
    bounds: [Bounds; 2],
}

impl Operands {
    fn new(source: Value, protected: &BTreeSet<String>) -> Self {
        let mut result = Self {
            values: vec![],
            protected: protected.clone(),
            bounds: Default::default(),
        };
        result.push(source);
        result
    }
    fn push(&mut self, v: Value) {
        self.protected.extend(v.origins.iter().cloned());
        self.values.push(v);
    }

    fn bounds(
        &mut self,
        checker: &mut Checker<'_>,
        scope: &mut Scope,
        name: &str,
        kwargs: &[(&str, Expr<'_>)],
    ) -> Result<()> {
        for (key, arg) in kwargs {
            let bound = checker.expr(scope, arg, None, &self.protected)?;
            let pair = &mut self.bounds[usize::from(key.starts_with("other_"))];
            let slot = if key.ends_with("start") {
                &mut pair.start
            } else {
                &mut pair.end
            };
            *slot = Some(self.values.len());
            self.values.push(integer(
                bound,
                arg,
                format!("{name} の端点は整数にしてください"),
            )?);
        }
        Ok(())
    }

    // Unlike ordered_with_borrow, these callbacks allocate more local names
    // after all the argument names have been allocated.
    fn emit(
        &self,
        scope: &mut Scope,
        ty: Type,
        expression: impl FnOnce(&mut Scope, &[String]) -> String,
    ) -> Result<Value> {
        let mut code = String::from("([&]() { ");
        let mut names = Vec::with_capacity(self.values.len());
        for value in &self.values {
            let name = scope.fresh("tmp");
            write!(code, "auto&& {name} = {}; ", value.code).unwrap();
            names.push(name)
        }
        write!(code, "return {}; }}())", expression(scope, &names)).unwrap();
        Ok(Value::new(code, ty))
    }
}

impl Checker<'_> {
    pub(super) fn dispatch_sequence(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        expected: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, typed, kwargs) = match &node.kind {
            E::Call { name, types, .. } => (*name, !types.is_empty(), &[][..]),
            E::KeywordCall { name, keywords, .. } => (*name, false, keywords.as_slice()),
            _ => return Err(unsupported("sequence")),
        };
        let args = node.args.as_slice();
        let n = args.len();
        let edge = matches!(name, "starts_with" | "ends_with" | "contains_subrange");
        let outputs = set_op(name).is_some() || name == "merge";
        let pair = edge || outputs || name == "includes";
        let invalid = typed
            || kwargs.iter().any(|(k, _)| {
                !matches!(*k, "start" | "end")
                    && !(pair && matches!(*k, "other_start" | "other_end"))
            });
        if matches!(name, "sort" | "reverse") {
            return self.sequence_sort_range(scope, node, name, kwargs, protected);
        }
        if bound_query(name) {
            return self.sequence_bound(scope, node, name, invalid, kwargs, protected);
        }
        let transfer = matches!(name, "copy" | "copy_backward" | "move" | "move_backward");
        let rotation = matches!(name, "rotate" | "rotate_copy" | "reverse_copy");
        let required = if name == "reverse_copy" { 1 } else { 2 };
        let within = transfer && n == 4;
        let mut destination = if transfer {
            if invalid || !(n == 3 || n == 4 || (name == "copy" && n == 1)) {
                return Err(Diagnostic::new(format!(
                    "{name} の列、位置、述語の引数を確認してください"
                )));
            }
            if within && !kwargs.is_empty() {
                return Err(Diagnostic::new(format!(
                    "{name} の入力区間は位置引数か start=・end= のどちらかで指定してください"
                )));
            }
            (n == 3).then_some(1)
        } else if rotation {
            let writing = name != "rotate" && n == required + 2;
            if invalid || (!writing && n != required) {
                return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
            }
            writing.then_some(required)
        } else if name == "partial_sort_copy" {
            if typed
                || !(2..=5).contains(&n)
                || kwargs
                    .iter()
                    .any(|(k, _)| !matches!(*k, "compare" | "projection" | "projection_out"))
            {
                return Err(Diagnostic::new(
                    "partial_sort_copy の引数を確認してください",
                ));
            }
            if n != 2 || !kwargs.is_empty() {
                return Err(unsupported("partial_sort_copy callback"));
            }
            None
        } else if name == "is_sorted" {
            if invalid || !(1..=3).contains(&n) {
                return Err(Diagnostic::new(
                    "is_sorted の列、比較、射影の引数を確認してください",
                ));
            }
            None
        } else {
            if invalid {
                return Err(Diagnostic::new(format!(
                    "{name} には位置引数を指定してください"
                )));
            }
            let min = if pair { 2 } else { 3 };
            if !(min..=if outputs { 7 } else { 5 }).contains(&n) {
                return Err(Diagnostic::new(format!(
                    "{name} の列と比較条件の引数を確認してください"
                )));
            }
            None
        };

        // An empty literal has no element type of its own. The other sequence
        // or the output buffer can determine its type before checking the input.
        let mut hint = Type::named("i64");
        let mut other = None;
        let mut out = None;
        let mut predicate = None;
        if empty(&args[0]) {
            if name == "search_n_idx" && !empty(&args[2]) {
                let value = self.expr(scope, &args[2], None, protected)?;
                hint = value.ty.clone();
                other = Some(value);
            } else if outputs && n >= 4 && empty(&args[1]) {
                // Empty inputs can inherit the destination's element type.
                // In the comparator overload no destination exists.
                let first = self.expr(scope, &args[2], None, protected)?;
                if first.ty.name != "function" {
                    hint = item(name, &first, &args[2])?;
                } else if matches!(name, "set_difference" | "set_intersection")
                    && let Some(ty) = expected.filter(|ty| ty.name == "vec")
                {
                    hint = ty.args[0].clone();
                }
                predicate = Some(first);
            } else if matches!(name, "set_difference" | "set_intersection")
                && let Some(ty) = expected.filter(|ty| ty.name == "vec")
            {
                hint = ty.args[0].clone();
            } else if pair && !empty(&args[1]) {
                let value = self.expr(scope, &args[1], None, protected)?;
                hint = item(name, &value, &args[1])?;
                other = Some(value);
            } else if let Some(i) = destination {
                let value = self.expr(scope, &args[i], None, protected)?;
                if rotation && !mutable(&value.ty) {
                    return Err(Diagnostic::new(format!(
                        "{name} の書き込み先には変更可能な列を指定してください"
                    ))
                    .at(args[i].site));
                }
                hint = item(name, &value, &args[i])?;
                out = Some(value)
            } else if !within
                && matches!(name, "copy" | "reverse_copy" | "rotate_copy")
                && let Some(ty) = expected.filter(|ty| ty.name == "vec")
            {
                // Only a returned copy can take its empty input's element type
                // from the result. Writes use their destination above.
                hint = ty.args[0].clone();
            }
        }
        let hint = empty(&args[0]).then(|| vector(hint));
        let source = if name == "starts_with"
            && hint.is_none()
            && matches!(node.kind, E::Call { method: true, .. })
        {
            // A method first attempts the trie overload.
            self.receiver_with_probes(scope, node, &args[0], protected, 1)?
        } else {
            self.expr(scope, &args[0], hint.as_ref(), protected)?
        };
        if name == "is_sorted" && n != 1 {
            return Err(unsupported("is_sorted callback"));
        }
        let moving = matches!(name, "move" | "move_backward");
        if name == "rotate" && !mutable(&source.ty) {
            return Err(Diagnostic::new("rotate は変更可能な列に使ってください").at(args[0].site));
        }
        let element = item(name, &source, &args[0])?;
        if moving {
            if !mutable(&source.ty) || !equality(&element, false) {
                return Err(Diagnostic::new(format!(
                    "{name} には移動できる所有値の列を指定してください"
                ))
                .at(args[0].site));
            }
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?;
        }
        if name == "rotate" {
            source
                .writable_in(scope, protected)
                .map_err(|e| e.at(args[0].site))?
        }
        if within {
            source.writable_in(scope, protected)?
        }
        let mut ops = Operands::new(source, protected);
        if name == "partial_sort_copy" {
            let middle = self.expr(scope, &args[1], None, &ops.protected)?;
            return partial(scope, &mut ops, element, middle, &args[1], protected);
        }
        let mut right = None;
        if rotation && name != "reverse_copy" {
            let middle = self.expr(scope, &args[1], None, &ops.protected)?;
            ops.push(integer(
                middle,
                &args[1],
                "回転位置には整数を指定してください",
            )?);
        } else if pair || name == "search_n_idx" {
            if !pair {
                let count = self.expr(scope, &args[1], None, &ops.protected)?;
                ops.push(integer(
                    count,
                    &args[1],
                    "search_n_idx の個数は整数にしてください",
                )?);
            }
            let arg = &args[if pair { 1 } else { 2 }];
            let mut value = match other {
                Some(value) => value,
                None => {
                    let hint = empty(arg).then(|| {
                        if pair {
                            vector(element.clone())
                        } else {
                            element.clone()
                        }
                    });
                    self.expr(scope, arg, hint.as_ref(), &ops.protected)?
                }
            };
            right = Some(if pair {
                item(name, &value, arg)?
            } else {
                value.ty.owned(false).map_err(|e| e.at(arg.site))?;
                if !kwargs.is_empty()
                    || value.ty.is_number()
                    || matches!(value.ty.name.as_str(), "bool" | "char")
                {
                    value = cast(value)?;
                }
                value.ty.clone()
            });
            ops.push(value);
        }
        let mut comparator_index = if pair { 2 } else { 3 };
        if pair || name == "search_n_idx" {
            if predicate.is_none()
                && let Some(arg) = args.get(comparator_index)
            {
                predicate = Some(self.expr(scope, arg, None, &ops.protected)?);
            }
            if outputs && n >= 4 && predicate.as_ref().is_some_and(|p| p.ty.name != "function") {
                destination = Some(2);
                out = predicate.take();
                comparator_index = 4;
            } else if n > 5 {
                return Err(Diagnostic::new(format!(
                    "{name} の列と比較条件の引数を確認してください"
                )));
            }
        }
        let mut output = None;
        if let Some(i) = destination {
            let arg = &args[i];
            let value = match out {
                Some(value) => value,
                None => self.expr(scope, arg, None, &ops.protected)?,
            };
            let site = if transfer { node.site } else { arg.site };
            if rotation {
                value
                    .writable_in(scope, protected)
                    .map_err(|e| e.at(site))?
            }
            if !mutable(&value.ty) {
                return Err(Diagnostic::new(format!(
                    "{name} の書き込み先には変更可能な列を指定してください"
                ))
                .at(site));
            }
            if !rotation {
                value
                    .writable_in(scope, protected)
                    .map_err(|e| e.at(site))?
            }
            let ty = item(name, &value, arg)?;
            infer::coerce(&element, &ty, None, Context::Implicit)
                .map_err(|e| e.at(args[0].site))?;
            if let Some(right) = &right
                && !matches!(name, "set_difference" | "set_intersection")
            {
                infer::coerce(right, &ty, None, Context::Implicit)
                    .map_err(|e| e.at(args[1].site))?;
            }
            output = Some(ty);
            ops.push(value);
        }
        if destination.is_some() || within {
            let from = destination.map_or(1, |i| i + 1);
            let end = if pair { comparator_index } else { n };
            for arg in &args[from..end] {
                let v = self.expr(scope, arg, None, &ops.protected)?;
                if pair && let Some(cmp) = args.get(comparator_index) {
                    predicate = Some(self.expr(scope, cmp, None, &ops.protected)?);
                }
                let message = if transfer {
                    format!("{name} の位置には整数を指定してください")
                } else {
                    format!("{name} の書き込み位置は整数にしてください")
                };
                ops.push(integer(v, arg, message)?);
            }
        }
        ops.bounds(self, scope, name, kwargs)?;
        if transfer {
            return copy(scope, &ops, name, element, within, n == 1);
        }
        if rotation {
            scope.effects.uses_sequence_reorder = true;
            return rotate(scope, &ops, name, element, required, destination.is_some());
        }
        if name == "is_sorted" {
            let order = self.facts.order(scope, &args[0], &ops.values[0]);
            return sorted(scope, &ops, element, order);
        }
        let right = right.ok_or_else(|| unsupported(name))?;
        let callbacks = self.sequence_comparison(
            scope,
            &ops,
            name,
            [element.clone(), right.clone()],
            predicate.map(|v| (&args[comparator_index..], v)),
            output.is_some(),
        )?;
        if pair {
            paired(scope, &ops, name, element, right, output, &callbacks)
        } else {
            repeated(scope, &ops, element, &callbacks)
        }
    }

    // The comparator expression is evaluated once before the bounds, but
    // the callable is specialized only once both projected types are known.
    fn sequence_callable(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        value: &Value,
        params: &[Type],
        protected: &BTreeSet<String>,
        invalid: &str,
    ) -> Result<(String, Type)> {
        if value.ty.name != "function" {
            return Err(Diagnostic::new(invalid).at(arg.site));
        }
        if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, value)?;
            self.apply_callback(scope, &closure, params, protected, Some(0))
        } else {
            self.named_callback(scope, arg, params)
        }
    }

    fn sequence_comparison(
        &mut self,
        scope: &mut Scope,
        ops: &Operands,
        name: &str,
        mut keys: [Type; 2],
        comparator: Option<(&[Expr<'_>], Value)>,
        writing: bool,
    ) -> Result<String> {
        let ordered = name == "includes" || name == "merge" || set_op(name).is_some();
        let args = comparator.as_ref().map_or(&[][..], |(args, _)| *args);
        let mut projections = String::new();
        for (key, arg) in keys.iter_mut().zip(args.iter().skip(1)) {
            let projection = self.expr(scope, arg, None, &ops.protected)?;
            let (code, result) = self.sequence_callable(
                scope,
                arg,
                &projection,
                std::slice::from_ref(key),
                &ops.protected,
                "射影には1引数の関数を指定してください",
            )?;
            result.owned(false).map_err(|e| e.at(arg.site))?;
            *key = result;
            write!(projections, ", {code}").unwrap();
        }
        let widened = ordered && keys[0] != keys[1];
        if widened {
            if !keys.iter().all(if writing {
                Type::is_number
            } else {
                narrow_integer
            }) {
                return Err(Diagnostic::new(format!(
                    "{name} は同じ型へ射影してから比較してください"
                )));
            }
            let common = if keys.iter().any(|key| key.name == "f64") {
                "f64"
            } else {
                "i64"
            };
            keys = [Type::named(common), Type::named(common)];
        }
        if let Some((_, predicate)) = comparator {
            let (mut code, result) = self.sequence_callable(
                scope,
                &args[0],
                &predicate,
                &keys,
                &ops.protected,
                "比較には bool を返す2引数の関数を指定してください",
            )?;
            if result.name != "bool" {
                return Err(Diagnostic::new("比較述語は bool を返してください").at(args[0].site));
            }
            if widened {
                let t = cpp(&keys[0])?;
                code = format!(
                    "[compare = {code}](const auto& a, const auto& b) {{ return std::invoke(compare, static_cast<{t}>(a), static_cast<{t}>(b)); }}"
                );
            }
            return Ok(format!(", {code}{projections}"));
        }
        let key = &keys[0];
        check_key_work(&self.records, key)?;
        if ordered {
            if !accepts_key(&self.records, key, KeyOrder::Optional)
                && !accepts_key(&self.records, key, KeyOrder::Collection)
            {
                return Err(Diagnostic::new(format!(
                    "{name} には順序のある値か比較関数を使ってください"
                )));
            }
            if super::distinct::floating(&self.records, key) {
                let a = projection_guard(&self.records, scope, key, "a")?;
                let b = projection_guard(&self.records, scope, key, "b")?;
                return Ok(format!(
                    ", [](const auto& a, const auto& b) {{ {a}{b}return a < b; }}"
                ));
            }
            return Ok(", std::less<>{}".into());
        }
        if !(keys[0] == keys[1] && super::spread::equality(&self.records, key, false)
            || keys.iter().all(narrow_integer))
        {
            return Err(Diagnostic::new(
                "要素型を揃えるか、2引数の比較述語を指定してください",
            ));
        }
        Ok(String::new())
    }
}

fn copy(
    scope: &mut Scope,
    ops: &Operands,
    name: &str,
    element: Type,
    within: bool,
    owned: bool,
) -> Result<Value> {
    let input = &ops.values[0].ty;
    let bounds = ops.bounds[0];
    let moving = name.starts_with("move");
    let backward = name.ends_with("_backward");
    let item = cpp(&element)?;
    let result = if owned {
        vector(element)
    } else {
        Type::named("i64")
    };
    ops.emit(scope, result, |scope, ns| {
        let src = &ns[0];
        if within {
            let op = if moving { "move" } else { "copy" };
            return format!("::kuma_rt::sequence_{op}_within<{backward}>({})", ns.join(", "));
        }
        if moving {
            if bounds.any() {
                return format!("::kuma_rt::sequence_move_interval<{backward}>({src}, {}, {}, {}, {})", bounds.start(ns), bounds.limit(ns), ns[1], ns[2]);
            }
            return format!("::kuma_rt::sequence_move_to<{backward}>({})", ns.join(", "));
        }
        let mut actual = if input.name == "SortedList" {
            if bounds.any() { format!("{src}.values_view()") } else { format!("{src}.snapshot()") }
        } else if forward(input) {
            format!("::kuma_rt::forward_values<{item}>({src})")
        } else {
            src.clone()
        };
        let mut prepare = String::new();
        if bounds.any() {
            let start = bounds.start(ns);
            if !owned && input == &ops.values[1].ty {
                let out = &ns[1];
                write!(prepare, "if (std::addressof({src}) == std::addressof({out})) return ::kuma_rt::sequence_copy_within<{backward}>({out}, {start}, {}, {}); ", bounds.limit(ns), ns[2]).unwrap();
            }
            scope.effects.uses_sequence_reorder = true;
            let interval = scope.fresh("copy_interval");
            write!(prepare, "const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {start}, {}); ", bounds.end(ns)).unwrap();
            actual = interval;
        }
        let call = if owned { format!("::kuma_rt::sequence_copy<{item}>({actual})") } else { format!("::kuma_rt::sequence_copy_to<{backward}>({actual}, {}, {})", ns[1], ns[2]) };
        prepared(prepare, call)
    })
}

fn prepared(prefix: String, call: String) -> String {
    if prefix.is_empty() {
        call
    } else {
        format!("([&]() {{ {prefix}return {call}; }}())")
    }
}

fn rotate(
    scope: &mut Scope,
    ops: &Operands,
    name: &str,
    element: Type,
    required: usize,
    writing: bool,
) -> Result<Value> {
    let input = &ops.values[0].ty;
    let bounds = ops.bounds[0];
    let item = cpp(&element)?;
    let result = if name == "rotate" || writing {
        Type::named("i64")
    } else {
        vector(element)
    };
    ops.emit(scope, result, |scope, ns| {
        let src = &ns[0];
        let mut args = ns[..required].to_vec();
        if bounds.any() {
            args.push(bounds.start(ns).into());
            args.push(if name == "rotate" { bounds.limit(ns) } else { bounds.end(ns).into() });
        }
        if name == "rotate" {
            return format!("::kuma_rt::sequence_rotate({})", args.join(", "));
        }
        if input.name == "SortedList" {
            args[0] = format!("{src}.snapshot()")
        } else if (name != "reverse_copy" || bounds.any()) && forward(input) {
            args[0] = format!("::kuma_rt::forward_values<{item}>({src})")
        }
        let mut prepare = String::new();
        if writing {
            let out = &ns[required];
            let index = &ns[required + 1];
            if bounds.any() {
                let pos = scope.fresh("output_position");
                prepare = format!("const auto {pos} = ::kuma_rt::checked_vector_index({index}, {out}.size(), true, \"copy: destination out of range\"); ");
                args.push(format!("{out}.size() - {pos}"));
            } else {
                prepare = format!("::kuma_rt::validate_sized_copy_capacity({out}, {index}, {src}); ");
            }
        }
        let mut call = format!("::kuma_rt::sequence_{name}<{item}>({})", args.join(", "));
        if writing {
            call = format!("::kuma_rt::sequence_copy_to<false>({call}, {}, {})", ns[required], ns[required + 1]);
        }
        prepared(prepare, call)
    })
}

fn partial(
    scope: &mut Scope,
    ops: &mut Operands,
    element: Type,
    middle: Value,
    arg: &Expr<'_>,
    protected: &BTreeSet<String>,
) -> Result<Value> {
    let writing = mutable(&middle.ty) && middle.ty.name != "list";
    let output = if writing {
        middle
            .writable_in(scope, protected)
            .map_err(|e| e.at(arg.site))?;
        let out = middle.ty.loop_element()?;
        infer::coerce(&element, &out, None, Context::Implicit).map_err(|e| e.at(arg.site))?;
        ops.push(middle);
        out
    } else {
        ops.push(integer(
            middle,
            arg,
            "partial_sort_copy の第2引数を確認してください",
        )?);
        element.clone()
    };
    let widen = output != element;
    if widen && !(output.is_number() && element.is_number()) {
        return Err(Diagnostic::new(
            "partial_sort_copy の射影は同じ型か数値型を返してください",
        ));
    }
    if !key_supported(&element) {
        return Err(Diagnostic::new(
            "順序のない値には比較関数または射影を指定してください",
        ));
    }
    let item = cpp(&element)?;
    let out = cpp(&output)?;
    let result = if writing {
        Type::named("i64")
    } else {
        vector(element.clone())
    };
    ops.emit(scope, result, |scope, ns| {
        let mut comparison = String::from("std::less<>{}");
        let mut check = String::from("nullptr");
        if floating(&element) || floating(&output) {
            let local = scope.fresh("ordered_value");
            let validate = nested_check(scope, &element, &local);
            if !validate.is_empty() {
                check = format!("[](const auto& {local}) {{ {validate}}}")
            }
            if widen {
                comparison = less(scope, &Type::named("f64"))
            }
        }
        if widen {
            comparison.push_str(", std::identity{}, std::identity{}")
        }
        let source = if forward(&ops.values[0].ty) {
            format!("::kuma_rt::forward_values<{item}>({})", ns[0])
        } else {
            ns[0].clone()
        };
        let count = if writing {
            format!("::kuma_rt::sequence_length({})", ns[1])
        } else {
            ns[1].clone()
        };
        let call = format!(
            "::kuma_rt::sequence_partial_sort_copy<{out}>({source}, {count}, {check}, {comparison})"
        );
        if writing {
            format!("::kuma_rt::sequence_copy_to<false>({call}, {}, 0LL)", ns[1])
        } else {
            call
        }
    })
}

fn sorted(scope: &mut Scope, ops: &Operands, element: Type, order: Option<&str>) -> Result<Value> {
    if !key_supported(&element) {
        return Err(Diagnostic::new(
            "要素型に順序がない場合は2引数の比較関数を指定してください",
        ));
    }
    let item = cpp(&element)?;
    let cmp = less(scope, &element);
    let ty = &ops.values[0].ty;
    let bounds = ops.bounds[0];
    ops.emit(scope, Type::named("bool"), |scope, ns| {
        let src = &ns[0];
        let mut actual = src.clone();
        let mut prepare = String::new();
        if bounds.any() {
            let range = if ty.name == "SortedList" {
                format!("{src}.values_view()")
            } else if forward(ty) {
                format!("::kuma_rt::forward_values<{item}>({src})")
            } else {
                src.clone()
            };
            scope.effects.uses_sequence_reorder = true;
            actual = scope.fresh("search_interval");
            prepare = format!(
                "const auto {actual} = ::kuma_rt::checked_search_interval({range}, {}, {}); ",
                bounds.start(ns),
                bounds.end(ns)
            );
        }
        let call = if ty.name == "range" {
            format!("({actual}.step > 0 || ::kuma_rt::sequence_length({actual}) <= 1)")
        } else if let Some(order) = order {
            if order == "less" {
                "true".into()
            } else {
                format!("({actual}.empty() || {actual}.front() == {actual}.back())")
            }
        } else {
            let range = if bounds.any() {
                format!("::kuma_rt::sequence_algorithm_range({actual})")
            } else if ty.name == "SortedList" {
                format!("{src}.snapshot()")
            } else if forward(ty) {
                format!("::kuma_rt::forward_values<{item}>({src})")
            } else {
                format!("std::as_const({src})")
            };
            format!("::is_sorted({range}, {cmp})")
        };
        prepared(prepare, call)
    })
}

fn narrow_integer(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

fn search_operand(
    scope: &mut Scope,
    ops: &Operands,
    ns: &[String],
    i: usize,
    item: &str,
    operation: &str,
    prepare: &mut String,
) -> String {
    let ty = &ops.values[i].ty;
    let name = &ns[i];
    let bounds = ops.bounds[i];
    let algorithm_range = matches!(operation, "starts_with" | "contains_subrange");
    let actual = if ty.name == "range" && (bounds.any() || operation == "search_n_idx") {
        name.clone()
    } else if forward(ty) || (algorithm_range && ty.name == "range") {
        format!("::kuma_rt::forward_values<{item}>({name})")
    } else if ty.name == "SortedList" {
        if bounds.any() {
            format!("{name}.values_view()")
        } else {
            format!("{name}.snapshot()")
        }
    } else {
        format!("std::as_const({name})")
    };
    if !bounds.any() {
        return actual;
    }
    scope.effects.uses_sequence_reorder = true;
    let interval = scope.fresh("search_interval");
    write!(
        prepare,
        "const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {}, {}); ",
        bounds.start(ns),
        bounds.end(ns)
    )
    .unwrap();
    if algorithm_range {
        format!("::kuma_rt::sequence_algorithm_range({interval})")
    } else {
        interval
    }
}

fn repeated(scope: &mut Scope, ops: &Operands, element: Type, callbacks: &str) -> Result<Value> {
    let item = cpp(&element)?;
    ops.emit(scope, Type::named("i32"), |scope, ns| {
        let mut prepare = String::new();
        let actual = search_operand(scope, ops, ns, 0, &item, "search_n_idx", &mut prepare);
        let mut call = format!(
            "::kuma_rt::sequence_search_n_idx({actual}, {}, {}{callbacks})",
            ns[1], ns[2]
        );
        if ops.bounds[0].any() {
            call = format!(
                "::ac_detail::checked_range_index(static_cast<::i128>({}) + {call})",
                ops.bounds[0].start(ns)
            )
        }
        prepared(prepare, call)
    })
}

fn dynamic(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(dynamic)
}

fn paired(
    scope: &mut Scope,
    ops: &Operands,
    name: &str,
    element: Type,
    other: Type,
    output: Option<Type>,
    callbacks: &str,
) -> Result<Value> {
    let left = cpp(&element)?;
    let right = cpp(&other)?;
    if matches!(
        name,
        "starts_with" | "ends_with" | "contains_subrange" | "includes"
    ) {
        return ops.emit(scope, Type::named("bool"), |scope, ns| {
            let mut prepare = String::new();
            let a = search_operand(scope, ops, ns, 0, &left, name, &mut prepare);
            let b = search_operand(scope, ops, ns, 1, &right, name, &mut prepare);
            prepared(
                prepare,
                format!("::kuma_rt::sequence_{name}({a}, {b}{callbacks})"),
            )
        });
    }
    let writing = output.is_some();
    // A projection changes only comparison keys. The resulting collection
    // still contains the original elements (only the left for these two ops).
    let out = if let Some(output) = output {
        output
    } else if matches!(name, "set_difference" | "set_intersection") || element == other {
        element
    } else if narrow_integer(&element) && narrow_integer(&other) {
        Type::named("i64")
    } else {
        return Err(Diagnostic::new(format!(
            "{name} には同じ要素型の列か i32・i64 の列を渡してください"
        )));
    };
    let item = cpp(&out)?;
    let result = if writing {
        Type::named("i64")
    } else {
        vector(out)
    };
    let routine = match set_op(name) {
        Some(op) => format!(
            "::kuma_rt::sequence_set_operation<::kuma_rt::SequenceSetOperation::{op}, {item}>"
        ),
        None => format!("::kuma_rt::sequence_merge<{item}>"),
    };
    let result_cpp = cpp(&result)?;
    ops.emit(scope, result, |scope, ns| {
        let mut prepare = String::new();
        let a = search_operand(scope, ops, ns, 0, &left, name, &mut prepare);
        let b = search_operand(scope, ops, ns, 1, &right, name, &mut prepare);
        if name == "merge" {
            let sized = (0..2).all(|i| ops.bounds[i].end.is_some() || !is_view(&ops.values[i].ty));
            if !prepare.is_empty() && sized {
                let size = format!("{} + {}", ops.bounds[0].length(ns, 0), ops.bounds[1].length(ns, 1));
                if writing {
                    let offset = scope.fresh("output_offset");
                    let out = &ns[2];
                    write!(
                        prepare,
                        "const auto {offset} = ::kuma_rt::checked_vector_index({}, {out}.size(), true, \"copy: destination out of range\"); if ({size} > {out}.size() - {offset}) throw std::out_of_range(\"copy: destination interval is too small\"); ",
                        ns[3]
                    )
                    .unwrap();
                } else {
                    write!(prepare, "if ({size} > {result_cpp}{{}}.max_size()) throw std::length_error(\"merge: result exceeds max_size\"); ").unwrap();
                }
            } else if writing {
                let (first, second) = if prepare.is_empty() { (&ns[0], &ns[1]) } else { (&a, &b) };
                write!(prepare, "::kuma_rt::validate_sized_copy_capacity({}, {}, {first}, {second}); ", ns[2], ns[3]).unwrap();
            }
        }
        let mut call = format!("{routine}({a}, {b}{callbacks})");
        let mut checks = String::new();
        let bounded = ops.bounds.iter().any(|b| b.any());
        for (i, operand) in [a,b].iter().enumerate() {
            if dynamic(&ops.values[i].ty) {
                let value = if bounded { operand } else { &ns[i] };
                write!(checks, "::kuma_rt::validate_current_modints({value}); ").unwrap();
            }
        }
        call = prepared(checks, call);
        if writing {
            call = format!("::kuma_rt::sequence_copy_to<false>({call}, {}, {})", ns[2], ns[3])
        }
        prepared(prepare, call)
    })
}

pub(super) fn bound_query(name: &str) -> bool {
    matches!(
        name,
        "binary_search" | "lower_bound_idx" | "upper_bound_idx" | "equal_range_idx"
    )
}

impl Checker<'_> {
    fn sequence_sort_range(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        kwargs: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let sort = name == "sort";
        if kwargs.iter().any(|(k, _)| {
            !matches!(*k, "start" | "end") && !(sort && matches!(*k, "compare" | "projection"))
        }) || !(1..=if sort { 3 } else { 1 }).contains(&node.args.len())
        {
            return Err(Diagnostic::new(format!(
                "{name} の列・添字範囲・関数の引数を確認してください"
            )));
        }
        if node.args.len() != 1 || kwargs.iter().any(|(k, _)| *k == "projection") {
            return Err(unsupported("range sort callback"));
        }
        let source = self.expr(scope, &node.args[0], None, protected)?;
        if !mutable(&source.ty) {
            return Err(Diagnostic::new("この操作には対応する列を指定してください"));
        }
        source.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(source.origins.iter().cloned());
        let element = source.ty.loop_element()?;
        let linked = source.ty.name == "list";
        let mut values = Vec::with_capacity(kwargs.len());
        let mut compare = None;
        for (key, arg) in kwargs {
            if *key == "compare" {
                if source.ty.name != "vec" || !element.is_integer() {
                    return Err(unsupported("sort comparator type"));
                }
                let (code, result) =
                    self.numeric_step(scope, arg, [(&element, false); 2], &guarded)?;
                if result.name != "bool" {
                    return Err(unsupported("sort comparator result"));
                }
                compare = Some(code);
                continue;
            }
            let value = self.expr(scope, arg, None, &guarded)?;
            if !value.ty.is_integer() {
                return Err(Diagnostic::new("start/endは整数の添字にしてください"));
            }
            values.push((*key, value));
        }
        let mut extended = sort
            && ((linked && !kwargs.is_empty())
                || matches!(source.ty.name.as_str(), "array" | "deque" | "matrix"));
        if sort && !extended {
            fn modint(ty: &Type) -> bool {
                ty.is_modint() || ty.args.iter().any(modint)
            }
            if modint(&element) {
                return Err(Diagnostic::new(
                    "modint を含む列の整列には比較関数か .val() を使う射影を指定してください",
                ));
            }
            extended = !super::standard::ordered_element(&element) && key_supported(&element);
        }
        let owner = scope.fresh("sort_source");
        let mut body = format!("auto& {owner} = {}; ", source.code);
        let mut bounds = ["0LL".to_owned(), "std::nullopt".to_owned()];
        for (key, value) in &values {
            let bound = scope.fresh(key);
            write!(body, "{} {bound} = {}; ", cpp(&value.ty)?, value.code).unwrap();
            bounds[usize::from(*key == "end")] = bound;
        }
        for (key, value) in &values {
            if !narrow_integer(&value.ty) {
                let checked = scope.fresh("checked_bound");
                let bound = &mut bounds[usize::from(*key == "end")];
                write!(
                    body,
                    "long long {checked} = ::kuma_rt::checked_algorithm_index({bound}); "
                )
                .unwrap();
                *bound = checked;
            }
        }
        let [start, end] = bounds;
        if extended {
            if !key_supported(&element) {
                return Err(Diagnostic::new(
                    "順序のない値には比較関数または射影を指定してください",
                ));
            }
            let validate = nested_check(scope, &element, "item");
            let check = if validate.is_empty() {
                "nullptr".into()
            } else {
                format!("[](const auto& item) {{ {validate}}}")
            };
            write!(body, "::kuma_rt::sequence_sort<false>({owner}, {start}, {end}, {check}, std::less<>{{}}, std::identity{{}});").unwrap();
        } else if linked && kwargs.is_empty() {
            if sort && !super::standard::ordered_element(&element) {
                return Err(Diagnostic::new(
                    "list.sort には要素の比較関数を指定してください",
                ));
            }
            if sort && floating(&element) {
                write!(
                    body,
                    "for (const auto& x : {owner}) ::ac_detail::validate_ordered_finite(x); "
                )
                .unwrap()
            }
            write!(body, "{owner}.{name}();").unwrap();
        } else {
            if sort && matches!(element.name.as_str(), "f64" | "ld") {
                let first = scope.fresh("sort_first");
                let last = scope.fresh("sort_last");
                let item = scope.fresh("sort_item");
                write!(
                    body,
                    "auto [{first}, {last}] = kuma_rt::algorithm_bounds({owner}, {start}, {end}); \
                    for (auto {item} = {first}; {item} != {last}; ++{item}) "
                )
                .unwrap();
                if element.name == "f64" {
                    write!(body, "if (std::isnan(*{item})) throw std::invalid_argument(\"sort: NaN in range\"); ").unwrap()
                } else {
                    write!(body, "::ac_detail::validate_ordered_finite(*{item}); ").unwrap()
                }
            }
            let comparator = compare.map_or_else(String::new, |code| format!(", {code}"));
            write!(
                body,
                "kuma_rt::{name}_range({owner}, {start}, {end}{comparator});"
            )
            .unwrap();
        }
        Ok(Value::new(
            format!("([&]() {{ {body} }}())"),
            Type::named("void"),
        ))
    }

    fn sequence_bound(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        invalid: bool,
        kwargs: &[(&str, Expr<'_>)],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        if invalid || !(2..=4).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "{name}(列, 値[, 比較[, 射影]]) と書いてください"
            )));
        }
        let prechecked = if empty(&args[0]) {
            Some(self.expr(scope, &args[1], None, protected)?)
        } else {
            None
        };
        let hint = prechecked.as_ref().map(|v| vector(v.ty.clone()));
        let source = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        if args.len() != 2 {
            return Err(unsupported("sequence bound callback"));
        }
        if !source_type(&source.ty) {
            return Err(Diagnostic::new(format!(
                "{name} には対応する整列済みの列を渡してください"
            ))
            .at(args[0].site));
        }
        let key = source.ty.loop_element()?;
        let mut ops = Operands::new(source, protected);
        let mut target = match prechecked {
            Some(value) => value,
            None => self.expr(scope, &args[1], None, &ops.protected)?,
        };
        if target.ty.is_number() || matches!(target.ty.name.as_str(), "bool" | "char") {
            let constant = target.integer;
            target = cast(target)?;
            target.integer = constant;
        }
        ops.push(target);
        ops.bounds(self, scope, name, kwargs)?;
        if !key_supported(&key) {
            return Err(Diagnostic::new(format!(
                "{name} には要素を順序づける比較関数を指定してください"
            )));
        }
        let membership = name == "binary_search";
        let both = membership && narrow_integer(&key) && narrow_integer(&ops.values[1].ty);
        if !both {
            ops.values[1] = ops.values[1].clone().convert(&key, Context::Implicit)?;
        }
        let pair = name == "equal_range_idx";
        let result = if membership {
            Type::named("bool")
        } else if pair {
            Type::new("pair", vec![Type::named("i32"); 2])
        } else {
            Type::named("i32")
        };
        let bounds = ops.bounds[0];
        let ty = &ops.values[0].ty;
        let check = floating(&key) && !super::standard::ordered_element(&key);
        let mut operation = if membership || check {
            format!(", {}", less(scope, &key))
        } else {
            String::new()
        };
        let item = cpp(&key)?;
        let routine = if forward(ty) || ty.name == "range" {
            if operation.is_empty() {
                operation = ", std::less<>{}".into();
            }
            write!(
                operation,
                ", [](const auto& value) {{ return static_cast<{item}>(value); }}"
            )
            .unwrap();
            if membership {
                String::from("::kuma_rt::checked_view_contains")
            } else {
                let mode = match name {
                    "upper_bound_idx" => "Upper",
                    "lower_bound_idx" => "Lower",
                    _ => "Equal",
                };
                format!("::kuma_rt::checked_view_bound<::kuma_rt::BoundKind::{mode}>")
            }
        } else {
            format!("::{name}")
        };
        ops.emit(scope, result, |scope, ns| {
            let src = &ns[0];
            let needle = &ns[1];
            if !bounds.any()
                && let Some(query) = self.facts.sorted_query(name, ty, &ops.values[1].ty, src, needle)
            {
                return query;
            }
            let mut actual = if ty.name == "SortedList" { format!("{src}.snapshot()") } else { format!("std::as_const({src})") };
            let mut prepare = String::new();
            if bounds.any() {
                if ty.name == "SortedList" {
                    actual = format!("{src}.values_view()")
                } else if forward(ty) {
                    actual = format!("::kuma_rt::forward_values<{item}>({src})")
                }
                scope.effects.uses_sequence_reorder = true;
                let interval = scope.fresh("search_interval");
                prepare = format!("const auto {interval} = ::kuma_rt::checked_search_interval({actual}, {}, {}); ", bounds.start(ns), bounds.end(ns));
                actual = interval;
            }
            let mut call = format!("{routine}({actual}, {needle}{operation})");
            if bounds.any() && !membership {
                let relative = scope.fresh("relative_index");
                write!(prepare, "const auto {relative} = {call}; ").unwrap();
                let offset = bounds.start(ns);
                let shift = |member: &str| format!("::ac_detail::checked_range_index(static_cast<::i128>({offset}) + {relative}{member})");
                call = if pair { format!("std::pair{{{}, {}}}", shift(".first"), shift(".second")) } else { shift("") };
            }
            call = prepared(prepare, call);
            if check {
                call = prepared(nested_check(scope, &key, needle), call)
            }
            call
        })
    }
}
