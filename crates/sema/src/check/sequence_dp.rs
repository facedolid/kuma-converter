//! Exact DP algorithms, options, subset-sum state and direct recurrences.
//! Match v2 argument order, including named budgets and callback captures.
use super::{
    Checker, HeaderFeature, Result, automaton,
    dictionary::{ordered_keys, source_type},
    dispatch_graph::guarded,
    graph::{cpp, vector},
    utility::{declared_type, empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::{self, Coercion, Context},
    parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn counter(scope: &Scope, expr: &Expr<'_>) -> bool {
    if let Some(ty) = declared_type(scope, expr) {
        return ty.name == "subset_sum_counter";
    }
    matches!(
        expr.kind,
        E::Call {
            name: "subset_sum_counter",
            method: false,
            ..
        } | E::KeywordCall {
            name: "subset_sum_counter",
            method: false,
            ..
        } | E::TypedOptions {
            name: "subset_sum_counter",
            method: false,
            ..
        }
    ) && scope.find("subset_sum_counter").is_none()
}

pub(super) fn handles(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, method) = match node.kind {
        E::Call { name, method, .. }
        | E::KeywordCall { name, method, .. }
        | E::TypedOptions { name, method, .. } => (name, method),
        _ => return false,
    };
    if matches!(name, "lcs_length" | "edit_distance") {
        return true;
    }
    if method {
        return matches!(name, "target" | "count" | "add" | "erase")
            && node.args.first().is_some_and(|e| counter(scope, e));
    }
    matches!(
        name,
        "dp_options"
            | "subset_sum_counter"
            | "subset_sum_max_leq"
            | "subset_sum_possible"
            | "bounded_subset_sum_possible"
            | "knapsack01_max_value"
            | "min_cost_to_reach"
            | "try_min_cost_to_reach"
            | "min_partition_max_sum"
            | "linear_recurrence_nth"
            | "recurrence"
    )
}

struct Call<'a, 's> {
    name: &'s str,
    types: &'a [&'s str],
    args: &'a [Expr<'s>],
    keywords: Vec<(&'s str, &'a Expr<'s>)>,
}

impl<'a, 's> Call<'a, 's> {
    fn read(node: &'a Expr<'s>) -> Result<Self> {
        let args = node.args.as_slice();
        Ok(match &node.kind {
            E::Call { name, types, .. } => Self {
                name,
                types,
                args,
                keywords: vec![],
            },
            E::KeywordCall { name, keywords, .. } => Self {
                name,
                types: &[],
                args,
                keywords: keywords.iter().map(|(k, v)| (*k, v)).collect(),
            },
            E::TypedOptions {
                name,
                types,
                keywords,
                ..
            } => {
                let split = args
                    .len()
                    .checked_sub(keywords.len())
                    .ok_or_else(|| unsupported(name))?;
                let (args, values) = args.split_at(split);
                Self {
                    name,
                    types,
                    args,
                    keywords: keywords.iter().copied().zip(values).collect(),
                }
            }
            _ => return Err(unsupported("dp call")),
        })
    }

    // An optional trailing operand can be supplied by position or by name.
    fn tail(&self, required: usize, key: &str, error: &str) -> Result<Option<&'a Expr<'s>>> {
        if self.args.len() == required {
            match self.keywords.as_slice() {
                [] => return Ok(None),
                [(name, arg)] if *name == key => return Ok(Some(*arg)),
                _ => {}
            }
        } else if self.args.len() == required + 1 && self.keywords.is_empty() {
            return Ok(self.args.get(required));
        }
        Err(Diagnostic::new(error))
    }
}

pub(super) fn assign_option(
    scope: &mut Scope,
    owner: Value,
    name: &str,
    op: &str,
    ty: &Type,
    right: Value,
) -> Result<String> {
    if (name == "method" && op != "=")
        || !matches!(
            op,
            "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>="
        )
    {
        return Err(Diagnostic::new(
            "dp_options のこの複合代入には対応していません",
        ));
    }
    let wide = ty.name == "u64";
    let right = if wide {
        if !right.ty.is_integer() {
            return Err(Diagnostic::new("dp_options の上限は整数にしてください"));
        }
        Value::new(
            format!(
                "::ac_detail::dp::checked_kuma_limit<unsigned long long>({})",
                right.code
            ),
            ty.clone(),
        )
    } else {
        right.convert(ty, Context::Implicit)?
    };
    scope.effects.header_features.insert(HeaderFeature::Dp);
    let update = ordered_with_borrow(scope, &[owner, right], Type::named("void"), true, |ns| {
        let target = format!("{}.{name}", ns[0]);
        let rhs = &ns[1];
        if name == "method" {
            return format!("{target} = ::ac_detail::dp::checked_kuma_method({rhs})");
        }
        let check = match op {
            "/=" | "%=" => format!(
                "if ({rhs} == 0) throw std::invalid_argument(\"dp_options: division by zero\"); "
            ),
            "<<=" | ">>=" => format!(
                "if (static_cast<::u128>({rhs}) >= 64) throw std::out_of_range(\"dp_options: shift count out of range\"); "
            ),
            "-=" if wide => format!(
                "if ({target} < {rhs}) throw std::out_of_range(\"dp_options: limits must be non-negative and representable\"); "
            ),
            _ => String::new(),
        };
        // Compute in double width and validate before writing either budget.
        let binary = op.trim_end_matches('=');
        let value = if op == "=" {
            rhs.clone()
        } else if wide {
            format!("static_cast<::u128>({target}) {binary} {rhs}")
        } else {
            format!(
                "::ac_detail::checked_ll(static_cast<::i128>({target}) {binary} {rhs}, \"dp_options\")"
            )
        };
        format!(
            "{check}{target} = ::ac_detail::dp::checked_kuma_limit<decltype({target})>({value})"
        )
    })?;
    Ok(format!("{};", update.code))
}

impl Checker<'_> {
    pub(super) fn sequence_dp(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if let E::KeywordCall {
            name,
            method: false,
            ..
        }
        | E::TypedOptions {
            name,
            method: false,
            ..
        } = node.kind
            && scope.find(name).is_some()
        {
            return Err(super::math_call::keyword(scope, node));
        }
        let call = Call::read(node)?;
        match call.name {
            "dp_options" => self.dp_options(scope, &call, hint, protected),
            "subset_sum_counter" => self.subset_counter(scope, &call, hint, protected),
            "target" | "count" | "add" | "erase" => {
                self.counter_method(scope, node, &call, protected)
            }
            "linear_recurrence_nth" => self.linear_recurrence_nth(scope, &call, protected),
            "recurrence" => self.recurrence(scope, &call, protected),
            "lcs_length" | "edit_distance" => self.dp_strings(scope, &call, protected),
            _ => self.exact_dp(scope, &call, protected),
        }
    }

    fn dp_options(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if call.args.len() > 1
            || call.keywords.iter().any(|(key, _)| match *key {
                "method" => !call.args.is_empty(),
                "memory_limit_bytes" | "work_limit" => false,
                _ => true,
            })
        {
            return Err(Diagnostic::new(
                "dp_options([method], memory_limit_bytes=..., work_limit=...) と書いてください",
            ));
        }
        let wide_ty = Type::new("dp_options", vec![Type::named("u64")]);
        let wide = match call.types {
            [] => hint == Some(&wide_ty),
            [ty] if parse_type(ty)?.name == "u64" => true,
            _ => {
                return Err(Diagnostic::new(
                    "dp_options の予算型を指定する場合は dp_options<u64> と書いてください",
                ));
            }
        };
        let result = if wide {
            wide_ty
        } else {
            Type::named("dp_options")
        };
        let mut values = vec![];
        let mut keys = vec![];
        // Evaluate keywords in source order, then permute the bound names for C++.
        for (key, arg) in call
            .args
            .iter()
            .map(|v| ("method", v))
            .chain(call.keywords.iter().copied())
        {
            let value = self.expr(scope, arg, None, protected)?;
            let valid = if key == "method" {
                value.ty.name == "string"
            } else if wide {
                value.ty.is_integer()
            } else {
                matches!(value.ty.name.as_str(), "i32" | "i64")
            };
            if !valid {
                return Err(
                    Diagnostic::new("dp_options の解法は文字列、上限は整数にしてください")
                        .at(arg.site),
                );
            }
            keys.push(key);
            values.push(value);
        }
        scope.effects.header_features.insert(HeaderFeature::Dp);
        snapshots(scope, &values, result, |ns| {
            let get = |key| keys.iter().position(|k| *k == key).map(|i| ns[i].as_str());
            let method = get("method").unwrap_or("\"auto\"");
            let memory = get("memory_limit_bytes").unwrap_or("::DpOptions{}.memory_limit_bytes");
            let work = get("work_limit").unwrap_or("::DpOptions{}.work_limit");
            format!("::ac_detail::dp::checked_kuma_options({method}, {memory}, {work})")
        })
    }

    fn subset_counter(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let usage = "subset_sum_counter<T>(target[, memory_limit_bytes]) と書いてください";
        let budget = call.tail(1, "memory_limit_bytes", usage)?;
        let element = match call.types {
            [] => hint
                .filter(|t| t.name == call.name)
                .and_then(|t| t.args.first())
                .cloned()
                .unwrap_or_else(|| Type::named("mint998244353")),
            [ty] => parse_type(ty)?,
            _ => return Err(Diagnostic::new(usage)),
        };
        if !element.is_integer() && !element.is_modint() {
            return Err(Diagnostic::new(
                "subset_sum_counter の要素型は整数またはmodintにしてください",
            ));
        }
        let mut values = vec![self.expr(scope, &call.args[0], None, protected)?];
        if let Some(arg) = budget {
            values.push(self.expr(scope, arg, None, protected)?);
        }
        if !values[0].ty.is_integer() {
            return Err(
                Diagnostic::new("subset_sum_counter の最大和は整数にしてください")
                    .at(call.args[0].site),
            );
        }
        if let Some(arg) = budget
            && !values[1].ty.is_integer()
        {
            return Err(
                Diagnostic::new("subset_sum_counter のメモリ上限は整数にしてください").at(arg.site),
            );
        }
        let ty = Type::new(call.name, vec![element]);
        let container = cpp(&ty)?;
        scope.effects.annotation(&ty);
        snapshots(scope, &values, ty, |ns| {
            let target = &ns[0];
            let below = negative(&values[0].ty, target);
            let mut check = format!(
                "if ({below}{target} >= std::numeric_limits<int>::max()) throw std::out_of_range(\"subset_sum_counter: target must be in [0, INT_MAX)\"); "
            );
            let mut arguments = format!("static_cast<int>({target})");
            if let Some(limit) = ns.get(1) {
                let below = negative(&values[1].ty, limit);
                check += &format!(
                    "if ({below}static_cast<::u128>({limit}) > std::numeric_limits<std::size_t>::max()) throw std::out_of_range(\"subset_sum_counter: invalid memory limit\"); "
                );
                arguments += &format!(", static_cast<std::size_t>({limit})");
            }
            format!("([&]() {{ {check}return {container}({arguments}); }}())")
        })
    }

    fn counter_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        call: &Call<'_, '_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = call.name;
        // Earlier associative, trie and Aho-Corasick overloads visit the receiver.
        // Preserve both the expression's temporary numbers and navigation uses.
        let probes = match name {
            "count" | "erase" => 2,
            "add" => 1,
            _ => 0,
        };
        let owner = self.receiver_with_probes(scope, node, &call.args[0], protected, probes)?;
        if owner.ty.name != "subset_sum_counter" {
            return Err(unsupported(name));
        }
        if call.args.len() != 1 + usize::from(name != "target")
            || !call.types.is_empty()
            || !call.keywords.is_empty()
        {
            return Err(Diagnostic::new(format!(
                "subset_sum_counter の {name} の引数を確認してください"
            )));
        }
        let element = owner.ty.args[0].clone();
        let dynamic = element.name == "dynamic_modint";
        let mutating = matches!(name, "add" | "erase");
        if mutating {
            owner.writable_in(scope, protected)?;
        }
        let mut values = vec![owner];
        let result = if name == "target" {
            Type::named("i32")
        } else {
            let index = self.expr(scope, &call.args[1], None, &guarded(protected, &values[0]))?;
            if !index.ty.is_integer() {
                return Err(Diagnostic::new(
                    "subset_sum_counter の値と和は整数にしてください",
                ));
            }
            values.push(index);
            if mutating {
                Type::named("void")
            } else {
                element.clone()
            }
        };
        ordered_with_borrow(scope, &values, result, true, |ns| {
            let s = if dynamic {
                format!("{}.current()", ns[0])
            } else {
                ns[0].clone()
            };
            if name == "target" {
                return format!("{s}.target()");
            }
            let x = &ns[1];
            let below = if mutating {
                format!("{x} < 1 || ")
            } else {
                negative(&values[1].ty, x)
            };
            let index = format!("static_cast<int>({x})");
            let action = if name == "add" && element.is_integer() {
                format!("kuma_checked_subset_sum_add({s}, {index})")
            } else {
                format!(
                    "{}{s}.{name}({index})",
                    if mutating { "" } else { "return " }
                )
            };
            format!(
                "([&]() {{ if ({below}{x} > {s}.target()) throw std::out_of_range(\"subset_sum_counter: value or sum out of range\"); {action}; }}())"
            )
        })
    }

    fn linear_recurrence_nth(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = call.args;
        if args.len() != 3 || !call.keywords.is_empty() || !call.types.is_empty() {
            return Err(Diagnostic::new(
                "linear_recurrence_nth(initial, coefficients, index) と書いてください",
            ));
        }
        let hint = empty_array(&args[0]).then(|| vector(Type::named("i64")));
        let initial = self.expr(scope, &args[0], hint.as_ref(), protected)?;
        let element = if source_type(&initial.ty) {
            initial.ty.loop_element()?
        } else {
            Type::named("void")
        };
        if !element.is_numeric() && !element.is_modint() {
            return Err(
                Diagnostic::new("初期項には数値またはmodintの列を渡してください").at(args[0].site),
            );
        }

        let mut guard = guarded(protected, &initial);
        let hint = empty_array(&args[1]).then(|| vector(element.clone()));
        let coefficients = self.expr(scope, &args[1], hint.as_ref(), &guard)?;
        let coefficient = if source_type(&coefficients.ty) {
            coefficients.ty.loop_element()?
        } else {
            Type::named("void")
        };
        if coefficient.name == "void" {
            return Err(Diagnostic::new("漸化式の係数には列を渡してください").at(args[1].site));
        }
        // The kernel converts each term, so keep the original coefficient
        // type for materialization and only check the widening here.
        if !(element.is_modint() && coefficient.is_integer()) {
            infer::coerce(&coefficient, &element, None, Context::Implicit)
                .map_err(|e| e.at(args[1].site))?;
        }
        guard.extend(coefficients.origins.iter().cloned());
        let index = self.expr(scope, &args[2], None, &guard)?;
        if !index.ty.is_integer() {
            return Err(Diagnostic::new("漸化式の添字は整数にしてください").at(args[2].site));
        }
        scope.effects.uses_math = true;
        let signed = index.ty.name.starts_with('i');
        let materialize = initial.ty.name != "vec" || coefficients.ty.name != "vec";
        let initial_type = cpp(&element)?;
        let coefficient_type = cpp(&coefficient)?;
        let dynamic = [
            element.name == "dynamic_modint",
            coefficient.name == "dynamic_modint",
        ];
        ordered_keys(
            scope,
            &[initial, coefficients, index],
            element,
            true,
            |scope, ns| {
                let position = &ns[2];
                let mut checks = String::new();
                if signed {
                    checks = format!(
                        "if ({position} < 0) throw std::out_of_range(\"linear_recurrence_nth: negative index\"); "
                    );
                }
                // Bound both lengths before constructing either vector. Ranges
                // can exceed max_size or differ in length even for small indices.
                let (first, second) = if materialize {
                    let limit = scope.fresh("limit");
                    let order = scope.fresh("order");
                    let first = scope.fresh("initial");
                    let second = scope.fresh("coefficients");
                    checks += &format!(
                        "const auto {limit} = std::min(std::vector<{initial_type}>{{}}.max_size(), std::vector<{coefficient_type}>{{}}.max_size()); \
                     const auto {order} = ::kuma_rt::bounded_sequence_length({0}, static_cast<::i128>({limit}) + 1); \
                     if ({order} == 0) throw std::invalid_argument(\"linear_recurrence_nth: initial must not be empty\"); \
                     if ({order} > {limit}) throw std::length_error(\"linear_recurrence_nth: order exceeds max_size\"); \
                     if (::kuma_rt::bounded_sequence_length({1}, {order} + 1) != {order}) throw std::invalid_argument(\"linear_recurrence_nth: initial and coefficients must have the same size\"); \
                     const auto& {first} = ::kuma_rt::sequence_as_vector<{initial_type}>({0}, {order}); \
                     const auto& {second} = ::kuma_rt::sequence_as_vector<{coefficient_type}>({1}, {order}); ",
                        ns[0], ns[1]
                    );
                    (first, second)
                } else {
                    (ns[0].clone(), ns[1].clone())
                };
                let mut call = format!(
                    "::ac_detail::linear_recurrence_term({first}, {second}, static_cast<::u128>({position}))"
                );
                let mut validate = String::new();
                for (required, value) in dynamic.into_iter().zip([first, second]) {
                    if required {
                        validate += &format!("::kuma_rt::validate_current_modints({value}); ");
                    }
                }
                if !validate.is_empty() {
                    call = format!("([&]() {{ {validate}return {call}; }}())");
                }
                if checks.is_empty() {
                    call
                } else {
                    format!("([&]() {{ {checks}return {call}; }}())")
                }
            },
        )
    }

    fn recurrence_callback(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        function: &Value,
        element: &Type,
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let params = std::slice::from_ref(element);
        if self.is_local_arrow(scope, arg) {
            let closure = self.local_value(scope, arg, function)?;
            self.apply_callback(scope, &closure, params, protected, None)
        } else {
            self.named_callback(scope, arg, params)
        }
    }

    fn recurrence(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = call.args;
        if args.len() != 3 || !call.keywords.is_empty() || !call.types.is_empty() {
            return Err(Diagnostic::new(
                "recurrence(x, n, next) または recurrence(x, next, pred) と書いてください",
            ));
        }
        let initial = self.expr(scope, &args[0], None, protected)?;
        initial.ty.owned(false).map_err(|e| e.at(args[0].site))?;
        let second = self.expr(scope, &args[1], None, protected)?;
        let third = self.expr(scope, &args[2], None, protected)?;
        let fixed = second.ty.is_integer();
        if third.ty.name != "function" || !fixed && second.ty.name != "function" {
            return Err(Diagnostic::new(
                "次項関数と項数、または次項関数と継続条件を指定してください",
            ));
        }
        let element = initial.ty.clone();
        let (next, returned) = if fixed {
            self.recurrence_callback(scope, &args[2], &third, &element, protected)?
        } else {
            self.recurrence_callback(scope, &args[1], &second, &element, protected)?
        };
        // Capture the initial value before computing the count, even if the
        // count expression modifies the initial value's storage.
        let mut operands = vec![snapshot(initial)?];
        if fixed {
            operands.push(second);
        }
        operands.push(Value::new(next, Type::named("function")));
        if !fixed {
            let (predicate, result) =
                self.recurrence_callback(scope, &args[2], &third, &element, protected)?;
            if result.name != "bool" {
                return Err(
                    Diagnostic::new("recurrence の継続条件は bool を返してください")
                        .at(args[2].site),
                );
            }
            operands.push(Value::new(predicate, Type::named("function")));
        }
        let conversion = infer::coerce(&returned, &element, None, Context::Implicit)?;
        let ty = cpp(&element)?;
        ordered_with_borrow(scope, &operands, vector(element), true, |ns| {
            let mut next = ns[if fixed { 2 } else { 1 }].clone();
            if conversion != Coercion::Identity {
                let body = conversion.cpp(&format!("{next}(item)"));
                next = format!("[&]({ty} item) {{ return {body}; }}");
            }
            if !fixed {
                return format!("::recurrence({}, {next}, {})", ns[0], ns[2]);
            }
            let count = format!(
                "::kuma_rt::checked_vector_index({}, std::numeric_limits<int>::max(), true, \"recurrence: invalid count\")",
                ns[1]
            );
            format!("::recurrence({}, static_cast<int>({count}), {next})", ns[0])
        })
    }

    fn dp_option_value(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let option = self.expr(scope, arg, None, protected)?;
        if option.ty.name != "dp_options" {
            return Err(Diagnostic::new("options には dp_options を渡してください").at(arg.site));
        }
        Ok(option)
    }

    fn dp_strings(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = call.name;
        let usage = format!("{name} のバイト列引数と options を確認してください");
        let option = call.tail(2, "options", &usage)?;
        if !call.types.is_empty() {
            return Err(Diagnostic::new(usage));
        }
        let mut operands = Vec::with_capacity(3);
        let mut guard = protected.clone();
        for arg in &call.args[..2] {
            let source = self.expr(scope, arg, None, &guard)?;
            let value = automaton::text(
                scope,
                arg,
                source,
                name,
                "static_cast<::i128>(std::numeric_limits<int>::max()) + 1",
            )?;
            guard.extend(value.origins.iter().cloned());
            operands.push(value);
        }
        if let Some(arg) = option {
            operands.push(self.dp_option_value(scope, arg, &guard)?);
        }
        scope.effects.header_features.insert(HeaderFeature::Dp);
        ordered_with_borrow(scope, &operands, Type::named("i32"), true, |ns| {
            let check = ns[..2]
                .iter()
                .map(|s| {
                    format!(
                        "{s}.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())"
                    )
                })
                .collect::<Vec<_>>()
                .join(" || ");
            format!(
                "([&]() {{ if ({check}) throw std::length_error(\"{name}: string too long\"); return ::ac_detail::dp::{name}({}); }}())",
                ns.join(", ")
            )
        })
    }

    fn exact_dp(
        &mut self,
        scope: &mut Scope,
        call: &Call<'_, '_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = call.name;
        let algorithm = name.strip_prefix("try_").unwrap_or(name);
        let arrays = if matches!(
            algorithm,
            "bounded_subset_sum_possible" | "knapsack01_max_value" | "min_cost_to_reach"
        ) {
            2
        } else {
            1
        };
        let required = arrays + usize::from(name != "min_partition_max_sum");
        let option = call.tail(
            required,
            "options",
            &format!("{name} の配列・目標値・options を確認してください"),
        )?;
        let mut guard = protected.clone();
        let mut operands = Vec::with_capacity(required + 1);
        let mut elements = Vec::with_capacity(arrays);
        for (i, arg) in call.args[..required].iter().enumerate() {
            let hint = (i < arrays && empty_array(arg)).then(|| vector(Type::named("i64")));
            let mut value = self.expr(scope, arg, hint.as_ref(), &guard)?;
            if i < arrays {
                let item = if source_type(&value.ty) {
                    value.ty.loop_element()?
                } else {
                    Type::named("void")
                };
                if !item.is_integer() {
                    return Err(
                        Diagnostic::new(format!("{name} には整数の列を渡してください"))
                            .at(arg.site),
                    );
                }
                elements.push(item);
            } else {
                if !value.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} の目標値には整数を使ってください"
                    ))
                    .at(arg.site));
                }
                value = snapshot(value)?;
                if value.ty.name == "u128" {
                    scope.effects.add("INTEGRAL_CAST");
                }
            }
            guard.extend(value.origins.iter().cloned());
            operands.push(value);
        }
        if let Some(arg) = option {
            operands.push(self.dp_option_value(scope, arg, &guard)?);
        }
        scope.effects.header_features.insert(HeaderFeature::Dp);
        let result = match name {
            "min_cost_to_reach" => Type::new("pair", vec![Type::named("bool"), Type::named("i64")]),
            "try_min_cost_to_reach" => Type::new("optional", vec![Type::named("i64")]),
            _ if name.ends_with("_possible") => Type::named("bool"),
            _ => Type::named("i64"),
        };
        ordered_with_borrow(scope, &operands, result, true, |ns| {
            let mut actual = ns.to_vec();
            let options = ns.get(required).map_or("::DpOptions{}", String::as_str);
            let mut checks = String::new();
            for (i, element) in elements.iter().enumerate() {
                let source = &ns[i];
                match operands[i].ty.name.as_str() {
                    "SortedList" => actual[i] = format!("{source}.snapshot()"),
                    "range" => {
                        checks += &format!(
                            "if (::kuma_rt::sequence_length({source}) > {options}.work_limit) throw std::length_error(\"{name}: range exceeds work limit\"); "
                        )
                    }
                    _ => {}
                }
                if element.name == "u128" {
                    actual[i] = format!(
                        "std::views::transform({}, [](::u128 value) {{ return ::kuma_rt::checked_u128_to_signed<::i128>(value); }})",
                        actual[i]
                    );
                }
            }
            if required > arrays {
                let target = &ns[arrays];
                actual[arrays] = match operands[arrays].ty.name.as_str() {
                    "i64" => target.clone(),
                    "i32" => format!("static_cast<long long>({target})"),
                    "u128" => format!("::kuma_rt::checked_integral_cast<long long>({target})"),
                    _ => format!("::ac_detail::checked_ll({target}, \"i64\")"),
                };
            }
            let call = format!("::ac_detail::dp::{algorithm}({})", actual.join(", "));
            if name == "min_cost_to_reach" {
                format!(
                    "([&]() {{ {checks}auto result = {call}; return std::pair{{result.has_value(), result.value_or(0LL)}}; }}())"
                )
            } else if !checks.is_empty() {
                format!("([&]() {{ {checks}return {call}; }}())")
            } else {
                call
            }
        })
    }
}

fn negative(ty: &Type, name: &str) -> String {
    if ty.name.starts_with('i') {
        format!("{name} < 0 || ")
    } else {
        String::new()
    }
}
