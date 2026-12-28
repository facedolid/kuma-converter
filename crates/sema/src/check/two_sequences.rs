//! Binary comparisons and set operations. The inputs are evaluated once,
//! and a borrow of the first protects it while checking the second.
use super::{
    Checker, Result,
    dictionary::source_type,
    distinct::floating,
    projections::{check_key_work, has_dynamic, map_or_index_view, projection_guard},
    spread,
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn handles(name: &str) -> bool {
    comparison(name)
        || matches!(
            name,
            "has_common"
                | "set_union_of"
                | "set_intersection_of"
                | "set_difference_of"
                | "set_symmetric_difference_of"
                | "set_complement_of"
                | "set_cartesian_product_of"
        )
}

fn comparison(name: &str) -> bool {
    matches!(name, "equal" | "is_permutation" | "lexicographical_compare")
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn forward(ty: &Type) -> bool {
    map_or_index_view(ty) || matches!(ty.name.as_str(), "range" | "product_view")
}

fn item(name: &str, value: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !source_type(&value.ty) {
        let msg = if comparison(name) {
            format!("{name} には対応する列を渡してください")
        } else {
            format!("{name} は対応する列に使ってください")
        };
        return Err(Diagnostic::new(msg).at(arg.site));
    }
    value.ty.loop_element().map_err(|e| e.at(arg.site))
}

// Generated validation loops and helper declarations allocate names only
// after every source and endpoint has its own temporary.
fn borrow(
    scope: &mut Scope,
    values: &[Value],
    ty: Type,
    op: impl FnOnce(&mut Scope, &[String]) -> Result<String>,
) -> Result<Value> {
    let mut code = String::from("([&]() { ");
    let mut names = Vec::with_capacity(values.len());
    for v in values {
        let name = scope.fresh("tmp");
        write!(code, "auto&& {name} = {}; ", v.code).unwrap();
        names.push(name);
    }
    let expr = op(scope, &names)?;
    write!(code, "return {expr}; }}())").unwrap();
    Ok(Value::new(code, ty))
}

const SORTED_COMMON: &str = r#"bool HELPER(const auto& a, const auto& b) {
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i < *j) ++i;
        else if (*j < *i) ++j;
        else return true;
    }
    return false;
}"#;

struct Inputs {
    values: Vec<Value>,
    elements: [Type; 2],
    guarded: BTreeSet<String>,
}

impl Inputs {
    fn orders(
        &self,
        checker: &Checker<'_>,
        scope: &Scope,
        node: &Expr<'_>,
    ) -> Option<[&'static str; 2]> {
        if self.elements[0] != self.elements[1] {
            return None;
        }
        Some([
            checker.facts.order(scope, &node.args[0], &self.values[0])?,
            checker.facts.order(scope, &node.args[1], &self.values[1])?,
        ])
    }
}

fn narrow_integers(keys: &[Type; 2]) -> bool {
    keys.iter()
        .all(|k| matches!(k.name.as_str(), "i32" | "i64"))
}

fn expected_items(name: &str, hint: Option<&Type>) -> [Type; 2] {
    let fallback = [Type::named("i64"), Type::named("i64")];
    let Some(t) = hint
        .filter(|t| t.name == "set" && !comparison(name))
        .and_then(|t| t.args.first())
    else {
        return fallback;
    };
    if name != "set_cartesian_product_of" {
        return [t.clone(), t.clone()];
    }
    match (t.name.as_str(), t.args.as_slice()) {
        ("pair", [a, b]) => [a.clone(), b.clone()],
        _ => fallback,
    }
}

impl Checker<'_> {
    pub(super) fn two_sequences(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, typed, options) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, !types.is_empty(), &[][..]),
            E::KeywordCall {
                name,
                method,
                keywords,
            } => (*name, *method, false, keywords.as_slice()),
            _ => return Err(unsupported("two sequences")),
        };
        if !method && scope.find(name).is_some_and(|s| s.ty.name != "function") {
            scope.record_use(name, node.site);
            return Err(Diagnostic::new(format!(
                "{name} は関数として呼び出せません"
            )));
        }
        let args = &node.args;
        let invalid = typed
            || options
                .iter()
                .any(|(key, _)| !matches!(*key, "start" | "end" | "other_start" | "other_end"));
        // A failed rolling-hash overload is probed before method arity is checked.
        let receiver = if method && name == "equal" && !args.is_empty() {
            let valid = !invalid && (2..=5).contains(&args.len());
            Some(self.receiver_with_probes(scope, node, &args[0], protected, u64::from(valid))?)
        } else {
            None
        };
        if comparison(name) {
            if invalid {
                return Err(Diagnostic::new(format!(
                    "{name} には位置引数を指定してください"
                )));
            }
            if !(2..=5).contains(&args.len()) {
                return Err(Diagnostic::new(format!(
                    "{name} の列と比較条件の引数を確認してください"
                )));
            }
        } else if !options.is_empty() {
            return Err(Diagnostic::new(
                "この組み込み関数は名前付き引数に対応していません",
            ));
        } else if method {
            for arg in args {
                self.expr(scope, arg, None, protected)?;
            }
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        } else if typed || args.len() != 2 {
            return Err(Diagnostic::new(format!("{name}(a, b) と書いてください")));
        }

        let mut guarded = protected.clone();
        let mut expected = expected_items(name, hint);
        let left_empty = empty_array(&args[0]);
        let right_empty = empty_array(&args[1]);
        // Only comparisons infer an empty left side by checking the right
        // first. The set API substitutes a typed empty vector after lookup.
        let mut right = None;
        if comparison(name) && left_empty && !right_empty {
            let value = self.expr(scope, &args[1], None, protected)?;
            expected[0] = item(name, &value, &args[1])?;
            right = Some(value);
        }
        let left_hint = left_empty.then(|| Type::new("vec", vec![expected[0].clone()]));
        let mut left = if let Some(v) = receiver {
            v
        } else {
            self.expr(scope, &args[0], left_hint.as_ref(), protected)?
        };
        let mut first = item(name, &left, &args[0])?;
        guarded.extend(left.origins.iter().cloned());
        let product = name == "set_cartesian_product_of";
        let right = if let Some(v) = right {
            v
        } else {
            let hint = right_empty.then(|| {
                Type::new(
                    "vec",
                    vec![if product {
                        expected[1].clone()
                    } else {
                        first.clone()
                    }],
                )
            });
            self.expr(scope, &args[1], hint.as_ref(), &guarded)?
        };
        let second = item(name, &right, &args[1])?;
        guarded.extend(right.origins.iter().cloned());
        if left_empty && !right_empty && !comparison(name) && !product {
            first = second.clone();
            left = Value::new(
                format!("std::vector<{}>{{}}", cpp(&first)?),
                Type::new("vec", vec![first.clone()]),
            );
        }
        let inputs = Inputs {
            values: vec![left, right],
            elements: [first, second],
            guarded,
        };
        if comparison(name) {
            self.compare_sequences(scope, node, name, inputs, options)
        } else {
            self.set_operation(scope, node, name, inputs)
        }
    }

    fn set_operation(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        inputs: Inputs,
    ) -> Result<Value> {
        let keys = &inputs.elements;
        let values = &inputs.values;
        let overlap = name == "has_common";
        let product = name == "set_cartesian_product_of";
        for key in keys {
            check_key_work(&self.records, key)?;
            if !self.can_order(key) {
                return Err(Diagnostic::new(format!(
                    "{name} の要素は対応する順序付き所有値にしてください"
                )));
            }
        }
        let key = if product {
            Type::new("pair", keys.to_vec())
        } else if keys[0] == keys[1] {
            keys[0].clone()
        } else if narrow_integers(keys) {
            Type::named("i64")
        } else {
            return Err(Diagnostic::new(format!(
                "{name} の要素型は同じ型か i32・i64 にしてください"
            )));
        };
        let same = values[0].ty == values[1].ty
            && matches!(
                values[0].ty.name.as_str(),
                "set" | "multiset" | "unordered_set" | "unordered_multiset"
            );
        let result = if overlap {
            Type::named("bool")
        } else if same && !product {
            values[0].ty.clone()
        } else {
            Type::new("set", vec![key.clone()])
        };
        scope.effects.uses_set |= !overlap;
        borrow(scope, values, result, |scope, names| {
            if overlap && let Some(orders) = inputs.orders(self, scope, node) {
                let helper = self.helper(scope, node.site, "sorted_common", "sorted_common", |s| {
                    SORTED_COMMON.replace("HELPER", s)
                });
                let ascending = |i: usize| {
                    if orders[i] == "less" {
                        names[i].clone()
                    } else {
                        format!("std::views::reverse({})", names[i])
                    }
                };
                return Ok(format!("{helper}({}, {})", ascending(0), ascending(1)));
            }
            let mut setup = String::new();
            let mut operands = Vec::new();
            for i in 0..2 {
                let ty = &values[i].ty;
                let mut source = names[i].clone();
                if ty.name == "SortedList" {
                    let snapshot = scope.fresh("set_source");
                    write!(setup, "const auto {snapshot} = {source}.snapshot(); ").unwrap();
                    source = snapshot;
                }
                if !overlap && floating(&self.records, &keys[i]) {
                    let item = scope.fresh("set_value");
                    let check = projection_guard(&self.records, scope, &keys[i], &item)?;
                    write!(setup, "for (const auto& {item} : {source}) {{ {check} }} ").unwrap();
                }
                if forward(ty) {
                    source = format!("::kuma_rt::forward_values<{}>({source})", cpp(&keys[i])?);
                }
                operands.push(source);
            }
            let routine = if overlap && floating(&self.records, &key) {
                let local = scope.fresh("common_key");
                let check = projection_guard(&self.records, scope, &key, &local)?;
                operands.push(format!("[](const auto& {local}) {{ {check}}}"));
                "::ac_detail::has_common_impl".to_owned()
            } else if overlap {
                "::has_common".to_owned()
            } else {
                format!("::ac_detail::set_algebra::{name}")
            };
            let call = format!("{routine}({})", operands.join(", "));
            Ok(if setup.is_empty() {
                call
            } else {
                format!("([&]() {{ {setup}return {call}; }}())")
            })
        })
    }

    fn compare_sequences(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        mut inputs: Inputs,
        options: &[(&str, Expr<'_>)],
    ) -> Result<Value> {
        let args = &node.args;
        let guarded = &inputs.guarded;
        // Lookup is eager, but parameter specialization waits for both
        // projections. An invalid endpoint must precede a predicate body error.
        let predicate = args
            .get(2)
            .map(|p| self.expr(scope, p, None, guarded))
            .transpose()?;
        let mut bounds = [Bounds::default(); 2];
        let mut keywords = options.iter().collect::<Vec<_>>();
        keywords.sort_by_key(|(_, v)| (v.site.line, v.site.column));
        for (key, expr) in keywords {
            let value = self.expr(scope, expr, None, guarded)?;
            if !value.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(expr.site),
                );
            }
            let range = &mut bounds[usize::from(key.starts_with("other_"))];
            let slot = if key.ends_with("start") {
                &mut range.start
            } else {
                &mut range.end
            };
            *slot = Some(inputs.values.len());
            let value = Value::new(
                format!("static_cast<{}>({})", cpp(&value.ty)?, value.code),
                value.ty,
            );
            inputs.values.push(value);
        }
        let mut keys = inputs.elements.clone();
        let mut callbacks = Vec::new();
        for (arg, key) in args.iter().skip(3).zip(&mut keys) {
            let (code, ty) = self.order_callback(
                scope,
                arg,
                std::slice::from_ref(key),
                guarded,
                true,
                Diagnostic::new("射影には1引数の関数を指定してください").at(arg.site),
            )?;
            ty.owned(false).map_err(|e| e.at(arg.site))?;
            *key = ty;
            callbacks.push(code);
        }
        let widened = name != "equal" && keys[0] != keys[1];
        if widened {
            if !narrow_integers(&keys) {
                return Err(Diagnostic::new(format!(
                    "{name} は同じ型へ射影してから比較してください"
                )));
            }
            keys = [Type::named("i64"), Type::named("i64")];
        }
        if let Some(predicate) = predicate {
            let arg = &args[2];
            if predicate.ty.name != "function" {
                return Err(
                    Diagnostic::new("比較には bool を返す2引数の関数を指定してください")
                        .at(arg.site),
                );
            }
            let (mut code, returned) = if self.is_local_arrow(scope, arg) {
                let closure = self.local_value(scope, arg, &predicate)?;
                self.apply_callback(scope, &closure, &keys, guarded, Some(0))?
            } else {
                self.named_callback(scope, arg, &keys)?
            };
            if returned.name != "bool" {
                return Err(Diagnostic::new("比較述語は bool を返してください").at(arg.site));
            }
            if widened {
                let ty = cpp(&keys[0])?;
                code = format!(
                    "[compare = {code}](const auto& a, const auto& b) {{ return std::invoke(compare, static_cast<{ty}>(a), static_cast<{ty}>(b)); }}"
                );
            }
            callbacks.insert(0, code);
        } else {
            let ordered = name == "lexicographical_compare";
            check_key_work(&self.records, &keys[0])?;
            if ordered {
                if !self.can_order(&keys[0]) {
                    return Err(Diagnostic::new(format!(
                        "{name} には順序のある値か比較関数を使ってください"
                    )));
                }
                callbacks.push("std::less<>{}".to_owned());
            } else if !(narrow_integers(&keys)
                || keys[0] == keys[1] && spread::equality(&self.records, &keys[0], false))
            {
                return Err(Diagnostic::new(
                    "要素型を揃えるか、2引数の比較述語を指定してください",
                ));
            }
            if name != "equal" && floating(&self.records, &keys[0]) {
                let mut checks = projection_guard(&self.records, scope, &keys[0], "a")?;
                checks.push_str(&projection_guard(&self.records, scope, &keys[0], "b")?);
                let op = if ordered { "<" } else { "==" };
                callbacks = vec![format!(
                    "[](const auto& a, const auto& b) {{ {checks}return a {op} b; }}"
                )];
            }
        }
        let permutation = name == "is_permutation";
        let orders = if permutation && callbacks.is_empty() {
            inputs.orders(self, scope, node)
        } else {
            None
        };
        let bounded = !options.is_empty();
        scope.effects.uses_sequence_reorder |= bounded;
        borrow(
            scope,
            &inputs.values,
            Type::named("bool"),
            |scope, names| {
                let mut setup = String::new();
                let mut operands = Vec::new();
                let mut lengths = Vec::new();
                for (i, bound) in bounds.iter().enumerate() {
                    let source = &inputs.values[i].ty;
                    let (expr, len) =
                        bound.operand(scope, &mut setup, names, i, source, &inputs.elements[i])?;
                    operands.push(expr);
                    if let Some(length) = len {
                        lengths.push(if bounded {
                            format!("({length} - static_cast<::i128>({}))", bound.offset(names))
                        } else {
                            length
                        });
                    }
                }
                let routine = if let Some([a, b]) = orders {
                    if a != b {
                        operands[1] = format!("std::views::reverse({})", operands[1]);
                    }
                    "std::ranges::equal".to_owned()
                } else {
                    format!("::{name}")
                };
                let mut checks = String::new();
                if permutation {
                    for (i, v) in inputs.values[..2].iter().enumerate() {
                        if has_dynamic(&v.ty) {
                            let source = if bounded { &operands[i] } else { &names[i] };
                            write!(checks, "::kuma_rt::validate_current_modints({source}); ")
                                .unwrap();
                        }
                    }
                }
                operands.extend(callbacks);
                let mut call = format!("{routine}({})", operands.join(", "));
                if !checks.is_empty() {
                    call = format!("([&]() {{ {checks}return {call}; }}())");
                }
                if name != "lexicographical_compare"
                    && let [a, b] = lengths.as_slice()
                {
                    call = format!("({a} == {b} && {call})");
                }
                if bounded {
                    call = format!("([&]() {{ {setup}return {call}; }}())");
                }
                Ok(call)
            },
        )
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bounds {
    pub(super) start: Option<usize>,
    pub(super) end: Option<usize>,
}

impl Bounds {
    pub(super) fn offset<'a>(&self, names: &'a [String]) -> &'a str {
        self.start.map_or("0", |n| names[n].as_str())
    }

    pub(super) fn operand(
        &self,
        scope: &mut Scope,
        setup: &mut String,
        names: &[String],
        index: usize,
        source: &Type,
        item: &Type,
    ) -> Result<(String, Option<String>)> {
        let owner = &names[index];
        let bounded = self.start.is_some() || self.end.is_some();
        let kind = source.name.as_str();
        let mut expr = if kind == "SortedList" {
            if bounded {
                format!("{owner}.values_view()")
            } else {
                format!("{owner}.snapshot()")
            }
        } else if bounded && kind == "range" {
            owner.clone()
        } else if forward(source) {
            format!("::kuma_rt::forward_values<{}>({owner})", cpp(item)?)
        } else {
            format!("std::as_const({owner})")
        };
        if bounded {
            let interval = scope.fresh("search_interval");
            let start = self.offset(names);
            let end = self.end.map_or("std::nullopt", |n| names[n].as_str());
            write!(setup,"const auto {interval} = ::kuma_rt::checked_search_interval({expr}, {start}, {end}); ").unwrap();
            expr = format!("::kuma_rt::sequence_algorithm_range({interval})");
        }
        // A view without a known end may be strict or lazy. Inspecting its
        // length before the comparison can force a failure in an unused tail.
        let length = if let Some(end) = self.end {
            Some(format!("static_cast<::i128>({})", names[end]))
        } else if matches!(kind, "zip_view" | "enumerate_view" | "product_view") {
            None
        } else {
            Some(format!("::kuma_rt::sequence_length({owner})"))
        };
        Ok((expr, length))
    }
}
