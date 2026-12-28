//! Permutations, heap updates, selection and in-place merging.
//! Bind all inputs before creating any validators: the oracle's temporary
//! names and callback capture order are observable in generated C++.
use super::{
    Checker, Result,
    dictionary::source_type,
    ordered_set::contains,
    projections::{check_key_work, has_dynamic, map_or_index_view, projection_guard},
    utility::empty_array,
};
use crate::{
    Diagnostic, Type,
    infer::{self, Context},
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn handles(name: &str) -> bool {
    matches!(
        name,
        "merge"
            | "next_permutation"
            | "prev_permutation"
            | "make_heap"
            | "sort_heap"
            | "push_heap"
            | "pop_heap"
            | "inplace_merge"
            | "nth_element"
            | "partial_sort"
            | "partial_sort_copy"
    )
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn snapshot(mut value: Value) -> Result<Value> {
    value.code = format!("static_cast<{}>({})", cpp(&value.ty)?, value.code);
    Ok(value)
}

fn random_access(kind: &str) -> bool {
    matches!(kind, "vec" | "string" | "array" | "deque" | "matrix")
}

struct Ordering {
    key: Type,
    compare: Option<String>,
    project: Option<String>,
    output: Option<String>,
}

#[derive(Default)]
struct Bounds {
    start: Option<usize>,
    end: Option<usize>,
}

impl Bounds {
    fn present(&self) -> bool {
        self.start.is_some() || self.end.is_some()
    }
}

impl Checker<'_> {
    /// Compute input and optional output keys before checking the comparator.
    /// Distinct numeric keys use the oracle's narrow (i32/i64/f64) promotion.
    fn reorder_ordering(
        &mut self,
        scope: &mut Scope,
        element: &Type,
        output: &Type,
        callbacks: [Option<&Expr<'_>>; 3],
        guarded: &BTreeSet<String>,
    ) -> Result<Ordering> {
        let [comparator, projection, out] = callbacks;
        let mut lower = |arg: &Expr<'_>, ty: &Type, error: &str| -> Result<(String, Type)> {
            let (code, key) = self.order_callback(
                scope,
                arg,
                std::slice::from_ref(ty),
                guarded,
                true,
                Diagnostic::new(error).at(arg.site),
            )?;
            key.owned(false).map_err(|e| e.at(arg.site))?;
            Ok((code, key))
        };
        let (project, mut key) = if let Some(arg) = projection {
            let (code, key) = lower(arg, element, "射影には1引数の関数を指定してください")?;
            (Some(code), key)
        } else {
            (None, element.clone())
        };
        let (output, other_key) = if let Some(arg) = out {
            let (code, key) = lower(arg, output, "出力側の射影には1引数の関数を指定してください")?;
            (Some(code), key)
        } else if output != element {
            (Some("std::identity{}".to_string()), output.clone())
        } else {
            (None, key.clone())
        };
        if key != other_key {
            if [&key, &other_key]
                .iter()
                .any(|x| !matches!(x.name.as_str(), "i32" | "i64" | "f64"))
            {
                return Err(Diagnostic::new(
                    "partial_sort_copy の射影は同じ型か数値型を返してください",
                ));
            }
            key = Type::named(if key.name == "f64" || other_key.name == "f64" {
                "f64"
            } else {
                "i64"
            });
        }
        let compare = if let Some(arg) = comparator {
            let (code, returned) = self.order_callback(
                scope,
                arg,
                &[key.clone(), key.clone()],
                guarded,
                true,
                Diagnostic::new("比較には2引数の関数を指定してください").at(arg.site),
            )?;
            if returned.name != "bool" {
                return Err(Diagnostic::new("比較関数は bool を返してください").at(arg.site));
            }
            Some(code)
        } else {
            check_key_work(&self.records, &key)?;
            if !self.can_order(&key) {
                return Err(Diagnostic::new(
                    "順序のない値には比較関数または射影を指定してください",
                ));
            }
            None
        };
        Ok(Ordering {
            key,
            compare,
            project,
            output,
        })
    }

    pub(super) fn reorder(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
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
                ..
            } => (*name, *method, false, keywords.as_slice()),
            _ => return Err(unsupported("reorder")),
        };
        let args = &node.args;
        if method {
            if !options.is_empty() {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            let values = args
                .iter()
                .map(|arg| self.expr(scope, arg, None, protected))
                .collect::<Result<Vec<_>>>()?;
            for value in values {
                value.ty.owned(false)?;
            }
            return Err(
                Diagnostic::new(format!("現在は未対応の関数・メソッドです: {name}"))
                    .with_code("KUMA_API"),
            );
        }
        if name == "merge" {
            if !options.is_empty() {
                return Err(unsupported("merge intervals"));
            }
            if typed {
                return Err(Diagnostic::new("merge には位置引数を指定してください"));
            }
            return self.merge_values(scope, args, protected);
        }
        let copy = name == "partial_sort_copy";
        let merging = name == "inplace_merge";
        let selecting = matches!(name, "nth_element" | "partial_sort" | "partial_sort_copy");
        let heap = name.ends_with("_heap");
        let update = matches!(name, "push_heap" | "pop_heap");
        let required = if merging || selecting { 2 } else { 1 };
        let option = |label: &str| options.iter().find_map(|(k, v)| (*k == label).then_some(v));
        let max_optional = if copy { 3 } else { 2 };
        if !(required..=required + max_optional).contains(&args.len())
            || typed
            || options.iter().any(|(k, _)| match *k {
                "compare" => args.len() > required,
                "projection" => args.len() > required + 1,
                "projection_out" => !copy || args.len() > required + 2,
                "start" | "end" => copy,
                _ => true,
            })
        {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        }
        let hint =
            (copy && empty_array(&args[0])).then(|| Type::new("vec", vec![Type::named("i64")]));
        let sequence = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let kind = sequence.ty.name.as_str();
        if copy {
            if !source_type(&sequence.ty) {
                return Err(
                    Diagnostic::new(format!("{name} には対応する列を渡してください"))
                        .at(args[0].site),
                );
            }
        } else {
            if !random_access(kind) {
                if selecting || heap {
                    return Err(Diagnostic::new(format!(
                        "{name} は添字で移動できる変更可能な列に使ってください"
                    )));
                }
                if kind != "list" {
                    return Err(Diagnostic::new(format!(
                        "{name} は変更可能な双方向の列に使ってください"
                    )));
                }
            }
            sequence.writable_in(scope, protected)?;
        }
        let element = sequence.ty.loop_element().map_err(|e| e.at(args[0].site))?;
        let callbacks = ["compare", "projection", "projection_out"].map(option);
        let callbacks = std::array::from_fn(|i| args.get(required + i).or(callbacks[i]));
        let mut output = element.clone();
        let mut destination = false;
        let mut guarded = protected.clone();
        guarded.extend(sequence.origins.iter().cloned());
        let mut operands = vec![sequence];
        if required == 2 {
            let arg = &args[1];
            let middle = self.expr(scope, arg, None, &guarded)?;
            if copy && random_access(&middle.ty.name) {
                middle
                    .writable_in(scope, protected)
                    .map_err(|e| e.at(arg.site))?;
                output = middle.ty.loop_element().map_err(|e| e.at(arg.site))?;
                infer::coerce(&element, &output, None, Context::Implicit)
                    .map_err(|e| e.at(arg.site))?;
                guarded.extend(middle.origins.iter().cloned());
                destination = true;
                operands.push(middle);
            } else if middle.ty.is_integer() {
                operands.push(snapshot(middle)?);
            } else {
                return Err(
                    Diagnostic::new(format!("{name} の第2引数を確認してください")).at(arg.site),
                );
            }
        }
        if let Some(arg) = callbacks[2]
            && !destination
        {
            return Err(Diagnostic::new(
                "projection_out には partial_sort_copy の出力先が必要です",
            )
            .at(arg.site));
        }
        let mut bounds = Bounds::default();
        let mut indices: Vec<_> = options
            .iter()
            .filter(|(k, _)| matches!(*k, "start" | "end"))
            .collect();
        indices.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
        for (key, arg) in indices {
            let value = self.expr(scope, arg, None, &guarded)?;
            if !value.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の端点は整数にしてください")).at(arg.site),
                );
            }
            if *key == "start" {
                bounds.start = Some(operands.len());
            } else {
                bounds.end = Some(operands.len());
            }
            operands.push(snapshot(value)?);
        }
        let ordering = self.reorder_ordering(scope, &element, &output, callbacks, &guarded)?;
        if heap || required == 2 || bounds.present() {
            scope.effects.uses_sequence_reorder = true;
        }
        let result = if destination {
            Type::named("i64")
        } else if copy {
            Type::new("vec", vec![element.clone()])
        } else if heap || required == 2 {
            Type::named("void")
        } else {
            Type::named("bool")
        };

        let mut body = "([&]() { ".to_string();
        let mut names = Vec::with_capacity(operands.len());
        for operand in &operands {
            let tmp = scope.fresh("tmp");
            write!(body, "auto&& {tmp} = {}; ", operand.code).unwrap();
            names.push(tmp);
        }
        let (item, check, arguments) =
            self.reorder_validation(scope, ordering, &element, bounds.present() || update)?;
        let validate = if check.is_empty() {
            "nullptr".to_string()
        } else {
            format!("[](const auto& {item}) {{ {check}}}")
        };
        let source = &names[0];
        let kind = operands[0].ty.name.as_str();
        let start = bounds.start.map_or("0", |i| names[i].as_str());
        let end = bounds
            .end
            .map(|i| names[i].clone())
            .unwrap_or_else(|| format!("{source}.size()"));
        let mut call = if heap {
            let routine = if update {
                format!("sequence_update_heap<{}>", name == "push_heap")
            } else {
                format!("sequence_{name}")
            };
            if bounds.present() {
                let interval = scope.fresh("heap_interval");
                format!(
                    "([&]() {{ auto {interval} = ::kuma_rt::checked_heap_interval({source}, {start}, {end}); ::kuma_rt::{routine}({interval}, {validate}, {arguments}); }}())"
                )
            } else {
                format!("::kuma_rt::{routine}({source}, {validate}, {arguments})")
            }
        } else if copy {
            let actual = if matches!(
                kind,
                "enumerate_view"
                    | "zip_view"
                    | "product_view"
                    | "dict"
                    | "multimap"
                    | "unordered_map"
                    | "unordered_multimap"
            ) {
                format!("::kuma_rt::forward_values<{}>({source})", cpp(&element)?)
            } else {
                source.clone()
            };
            let arg = &names[1];
            let count = if destination {
                format!("::kuma_rt::sequence_length({arg})")
            } else {
                arg.clone()
            };
            let call = format!(
                "::kuma_rt::sequence_partial_sort_copy<{}>({actual}, {count}, {validate}, {arguments})",
                cpp(&output)?
            );
            if destination {
                format!("::kuma_rt::sequence_copy_to<false>({call}, {arg}, 0LL)")
            } else {
                call
            }
        } else if required == 2 {
            let routine = if merging {
                "sequence_inplace_merge".to_owned()
            } else {
                format!("sequence_select<{}>", name == "nth_element")
            };
            let interval = if bounds.present() {
                format!("{start}, {end}, ")
            } else {
                String::new()
            };
            format!(
                "::kuma_rt::{routine}({source}, {}, {interval}{validate}, {arguments})",
                names[1]
            )
        } else if bounds.present() {
            format!(
                "::kuma_rt::sequence_permutation<{}>({source}, {start}, {end}, {validate}, {arguments})",
                name == "next_permutation"
            )
        } else {
            let permute = format!("::{name}({source}, {arguments}).found");
            if check.is_empty() {
                permute
            } else {
                format!(
                    "([&]() {{ for (const auto& {item} : {source}) {{ {check}}} return {permute}; }}())"
                )
            }
        };
        if !bounds.present() && !update && has_dynamic(&operands[0].ty) {
            call = format!(
                "([&]() {{ ::kuma_rt::validate_current_modints({source}); return {call}; }}())"
            );
        }
        if result.name != "void" {
            body.push_str("return ");
        }
        write!(body, "{call}; }}())").unwrap();
        Ok(Value::new(body, result))
    }

    fn reorder_validation(
        &self,
        scope: &mut Scope,
        order: Ordering,
        element: &Type,
        subrange: bool,
    ) -> Result<(String, String, String)> {
        let Ordering {
            key,
            compare,
            project,
            output,
        } = order;
        let mut item = String::new();
        let mut check = String::new();
        let mut comparison = if let Some(code) = compare {
            code
        } else {
            let mut code = "std::less<>{}".to_string();
            if contains(&self.records, &key, |t| {
                matches!(t.name.as_str(), "f64" | "ld")
            }) {
                if project.is_none() {
                    item = scope.fresh("ordered_value");
                    check = projection_guard(&self.records, scope, element, &item)?;
                }
                if project.is_some() || output.is_some() {
                    let mut checks = projection_guard(&self.records, scope, &key, "a")?;
                    checks.push_str(&projection_guard(&self.records, scope, &key, "b")?);
                    code = format!("[](const auto& a, const auto& b) {{ {checks}return a < b; }}");
                }
            }
            code
        };
        if let Some(output) = output {
            write!(
                comparison,
                ", {}, {output}",
                project.as_deref().unwrap_or("std::identity{}")
            )
            .unwrap();
        } else if let Some(project) = project {
            write!(comparison, ", {project}").unwrap();
        }
        if subrange && has_dynamic(element) {
            if item.is_empty() {
                item = scope.fresh("subrange_value");
            }
            write!(check, "::kuma_rt::validate_current_modints({item}); ").unwrap();
        }
        Ok((item, check, comparison))
    }
}

fn merge_element(value: &Value, arg: &Expr<'_>) -> Result<Type> {
    if !source_type(&value.ty) {
        return Err(Diagnostic::new("merge には対応する列を渡してください").at(arg.site));
    }
    value.ty.loop_element().map_err(|e| e.at(arg.site))
}

impl Checker<'_> {
    /// The returning, two-input overload. Destination and interval overloads
    /// need the binary-sequence range checks and remain unsupported here.
    fn merge_values(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !(2..=7).contains(&args.len()) {
            return Err(Diagnostic::new(
                "merge の列と比較条件の引数を確認してください",
            ));
        }
        if args.len() > 3 {
            return Err(unsupported("merge projections or destination"));
        }
        let mut guarded = protected.clone();
        // An empty left array takes its element type from the right operand,
        // so the latter is checked first but still emitted second.
        let reverse_hint = empty_array(&args[0]) && !empty_array(&args[1]);
        let (first, second) = if reverse_hint { (1, 0) } else { (0, 1) };
        let hint = empty_array(&args[first]).then(|| Type::new("vec", vec![Type::named("i64")]));
        let a = self.expr(scope, &args[first], hint.as_ref(), protected)?;
        let first_type = merge_element(&a, &args[first])?;
        if !reverse_hint {
            guarded.extend(a.origins.iter().cloned());
        }
        let hint = empty_array(&args[second]).then(|| Type::new("vec", vec![first_type.clone()]));
        let b = self.expr(scope, &args[second], hint.as_ref(), &guarded)?;
        let second_type = merge_element(&b, &args[second])?;
        guarded.extend(a.origins.iter().chain(&b.origins).cloned());
        let mut inputs = [a, b];
        let mut types = [first_type, second_type];
        if reverse_hint {
            inputs.reverse();
            types.reverse();
        }
        let widened = types[0] != types[1];
        let out = if !widened {
            types[0].clone()
        } else if types
            .iter()
            .all(|t| matches!(t.name.as_str(), "i32" | "i64"))
        {
            Type::named("i64")
        } else {
            if let Some(arg) = args.get(2) {
                self.expr(scope, arg, None, &guarded)?;
            }
            return Err(Diagnostic::new(
                "merge は同じ型へ射影してから比較してください",
            ));
        };
        let comparison = if let Some(arg) = args.get(2) {
            let (code, ty) = self.order_callback(
                scope,
                arg,
                &[out.clone(), out.clone()],
                &guarded,
                true,
                Diagnostic::new("比較には bool を返す2引数の関数を指定してください").at(arg.site),
            )?;
            if ty.name != "bool" {
                return Err(Diagnostic::new("比較述語は bool を返してください").at(arg.site));
            }
            if widened {
                format!(
                    "[compare = {code}](const auto& a, const auto& b) {{ return std::invoke(compare, static_cast<long long>(a), static_cast<long long>(b)); }}"
                )
            } else {
                code
            }
        } else {
            check_key_work(&self.records, &out)?;
            if !self.can_order(&out) {
                return Err(Diagnostic::new(
                    "merge には順序のある値か比較関数を使ってください",
                ));
            }
            if contains(&self.records, &out, |t| {
                matches!(t.name.as_str(), "f64" | "ld")
            }) {
                let a = projection_guard(&self.records, scope, &out, "a")?;
                let b = projection_guard(&self.records, scope, &out, "b")?;
                format!("[](const auto& a, const auto& b) {{ {a}{b}return a < b; }}")
            } else {
                "std::less<>{}".to_owned()
            }
        };
        let cpp_items = [cpp(&types[0])?, cpp(&types[1])?];
        let dst = cpp(&out)?;
        let vec = Type::new("vec", vec![out]);
        ordered_with_borrow(scope, &inputs, vec, true, |ns| {
            let mut checks = String::new();
            let mut operand = |i: usize| {
                let name = &ns[i];
                let ty = &inputs[i].ty;
                if has_dynamic(ty) {
                    write!(checks, "::kuma_rt::validate_current_modints({name}); ").unwrap();
                }
                if map_or_index_view(ty) || ty.name == "product_view" {
                    format!("::kuma_rt::forward_values<{}>({name})", cpp_items[i])
                } else if ty.name == "SortedList" {
                    format!("{name}.snapshot()")
                } else {
                    format!("std::as_const({name})")
                }
            };
            let call = format!(
                "::kuma_rt::sequence_merge<{dst}>({}, {}, {comparison})",
                operand(0),
                operand(1)
            );
            if checks.is_empty() {
                call
            } else {
                format!("([&]() {{ {checks}return {call}; }}())")
            }
        })
    }
}
