//! Checked v2 bit, inclusion-exclusion and convolution APIs.
use super::{
    Checker, HeaderFeature, Result,
    dictionary::ordered_keys,
    graph::{cpp, vector},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type,
    infer::Context,
    parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

fn transform(name: &str) -> bool {
    matches!(
        name,
        "subset_zeta_transform"
            | "subset_mobius_transform"
            | "superset_zeta_transform"
            | "superset_mobius_transform"
    )
}

pub(super) fn handles(_scope: &Scope, node: &Expr<'_>) -> bool {
    match node.kind {
        E::Call { name, method, .. }
        | E::KeywordCall { name, method, .. }
        | E::TypedOptions { name, method, .. } => {
            transform(name)
                || !method
                    && matches!(
                        name,
                        "convolution_mod"
                            | "convolution"
                            | "ipow"
                            | "wide_mul"
                            | "count_multiples_union"
                            | "inclusion_exclusion_sum"
                            | "bit_ctz"
                            | "subsets"
                            | "nonempty_subsets"
                    )
        }
        _ => false,
    }
}

fn ordinary(t: &Type) -> bool {
    matches!(t.name.as_str(), "i32" | "i64")
}

fn sized_sequence(t: &Type) -> bool {
    matches!(
        t.name.as_str(),
        "vec"
            | "array"
            | "deque"
            | "list"
            | "set"
            | "multiset"
            | "SortedList"
            | "window_row"
            | "range"
            | "unordered_set"
            | "unordered_multiset"
    )
}

fn enumeration(scope: &mut Scope, ty: &Type) {
    scope
        .effects
        .header_features
        .insert(HeaderFeature::Enumeration);
    if ty.is_modint() {
        scope.effects.acl_modints.insert(ty.name.clone());
    }
}

impl Checker<'_> {
    pub(super) fn math_extra(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.math_extra_with_hint(scope, node, None, protected)
    }

    pub(super) fn math_extra_with_hint(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, keywords) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), false),
            E::KeywordCall { name, .. } | E::TypedOptions { name, .. } => {
                if !matches!(*name, "bit_ctz" | "subsets" | "nonempty_subsets") {
                    return Err(super::math_call::keyword(scope, node));
                }
                (*name, &[][..], true)
            }
            _ => return Err(unsupported("math call")),
        };
        let args = node.args.as_slice();
        let plain = !keywords && types.is_empty();
        match name {
            "ipow" | "wide_mul" => {
                if !plain || args.len() != 2 {
                    return Err(Diagnostic::new(if name == "ipow" {
                        "ipow(base, exp) と書いてください"
                    } else {
                        "wide_mul(a, b) と書いてください"
                    }));
                }
                let a = self.expr(scope, &args[0], None, protected)?;
                let b = self.expr(scope, &args[1], None, protected)?;
                if name == "wide_mul" {
                    return crate::wide::wide_mul(scope, a, b);
                }
                if !a.ty.is_integer() || !b.ty.is_integer() {
                    return Err(Diagnostic::new("ipow の底と指数は整数にしてください"));
                }
                crate::wide::integer_power(scope, a, b)
            }
            "convolution" => {
                if keywords || types.len() > 1 || args.len() != 2 {
                    return Err(Diagnostic::new(
                        "convolution<M>(a, b) または convolution(a, b) と書いてください",
                    ));
                }
                self.convolution_mod(scope, node, hint, protected)
            }
            "convolution_mod" => {
                if !plain || !matches!(args.len(), 2 | 3) {
                    return Err(Diagnostic::new(
                        "convolution_mod(a, b, modulus) またはmodint列の convolution_mod(a, b) と書いてください",
                    ));
                }
                self.convolution_mod(scope, node, hint, protected)
            }
            "count_multiples_union" => {
                if !plain || args.len() != 2 {
                    return Err(Diagnostic::new(
                        "count_multiples_union(limit, divisors) と書いてください",
                    ));
                }
                self.count_multiples_union(scope, args, protected)
            }
            "inclusion_exclusion_sum" => {
                if keywords || types.len() > 1 || args.len() != 2 {
                    return Err(Diagnostic::new(
                        "inclusion_exclusion_sum(n, term) と書いてください",
                    ));
                }
                self.inclusion_exclusion_sum(scope, args, types.first().copied(), protected)
            }
            name if transform(name) => {
                if !plain || args.len() != 1 {
                    return Err(Diagnostic::new(format!("{name}(配列) と書いてください")));
                }
                let hint = empty_array(&args[0]).then(|| vector(Type::named("i64")));
                let values = self.expr(scope, &args[0], hint.as_ref(), protected)?;
                if values.ty.name != "vec" {
                    return Err(
                        Diagnostic::new(format!("{name} には配列を指定してください"))
                            .at(args[0].site),
                    );
                }
                let element = &values.ty.args[0];
                if !element.is_number() && !element.is_modint() {
                    return Err(Diagnostic::new(format!(
                        "{name} の要素には数値またはmodintを使ってください"
                    ))
                    .at(args[0].site));
                }
                values.writable_in(scope, protected)?;
                enumeration(scope, element);
                let integer = ordinary(element);
                let dynamic = element.name == "dynamic_modint";
                ordered_with_borrow(scope, &[values], Type::named("bool"), true, |ns| {
                    if integer {
                        format!(
                            "::ac_detail::algorithm::checked_integer_subset_transform({}, &::ac_detail::algorithm::{name}<::i128>, \"{name}\")",
                            ns[0]
                        )
                    } else {
                        super::matrix::checked(
                            dynamic,
                            &ns[0],
                            format!("::ac_detail::algorithm::{name}({})", ns[0]),
                        )
                    }
                })
            }
            "bit_ctz" | "subsets" | "nonempty_subsets" => {
                if !plain || args.len() != 1 {
                    return Err(Diagnostic::new(format!("{name}(x) と書いてください")));
                }
                let value = self.expr(scope, &args[0], None, protected)?;
                if !value.ty.is_integer() {
                    return Err(
                        Diagnostic::new(format!("{name} の引数は整数にしてください"))
                            .at(args[0].site),
                    );
                }
                if name == "bit_ctz" {
                    let ty = cpp(&value.ty)?;
                    return ordered(scope, &[value], Type::named("i32"), |ns| {
                        format!(
                            "static_cast<int>(std::countr_zero(static_cast<std::make_unsigned_t<{ty}>>({})))",
                            ns[0]
                        )
                    });
                }
                let start = u8::from(name == "nonempty_subsets");
                let result = Type::new("subsets_view", vec![Type::named("u64")]);
                snapshots(scope, &[value], result, |ns| {
                    format!(
                        "([&]() {{ if (static_cast<unsigned __int128>({0}) >= 64) throw std::out_of_range(\"{name}: n must be 0..63\"); \
                     return std::views::iota({start}ULL, 1ULL << static_cast<int>({0})); }}())",
                        ns[0]
                    )
                })
            }
            _ => Err(unsupported(name)),
        }
    }

    fn count_multiples_union(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let limit = self.expr(scope, &args[0], None, protected)?;
        if !limit.ty.is_integer() {
            return Err(
                Diagnostic::new("count_multiples_union の上限は整数にしてください")
                    .at(args[0].site),
            );
        }
        let hint = empty_array(&args[1]).then(|| vector(Type::named("i64")));
        let divisors = self.expr(scope, &args[1], hint.as_ref(), protected)?;
        let invalid = || {
            Diagnostic::new("count_multiples_union の約数は整数の列にしてください").at(args[1].site)
        };
        if !sized_sequence(&divisors.ty) && divisors.ty.name != "Point" {
            return Err(invalid());
        }
        let element = divisors.ty.loop_element()?;
        if !element.is_integer() {
            return Err(invalid());
        }
        let wide = if element.name == "u128" {
            "::u128"
        } else {
            "::i128"
        };
        let large = !ordinary(&limit.ty);
        let range = divisors.ty.name.clone();
        let limit = snapshot(limit)?;
        scope.effects.uses_math = true;
        ordered_keys(
            scope,
            &[limit, divisors],
            Type::named("i64"),
            true,
            |scope, ns| {
                let mut bound = ns[0].clone();
                let mut setup = String::new();
                if large {
                    bound = scope.fresh("limit");
                    setup = format!(
                        "if ({0} > std::numeric_limits<long long>::max()) throw std::overflow_error(\"count_multiples_union: limit does not fit i64\"); \
                     const long long {bound} = {0} > 0 ? static_cast<long long>({0}) : 0LL; ",
                        ns[0]
                    );
                }
                let source = match range.as_str() {
                    "SortedList" => format!("{}.snapshot()", ns[1]),
                    "range" => format!("::kuma_rt::bounded_multiple_divisors({bound}, {})", ns[1]),
                    _ => ns[1].clone(),
                };
                let call =
                    format!("::ac_detail::count_multiples_union_impl<{wide}>({bound}, {source})");
                if large {
                    format!("([&]() {{ {setup}return {call}; }}())")
                } else {
                    call
                }
            },
        )
    }

    fn inclusion_exclusion_sum(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        explicit: Option<&str>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let n = self.expr(scope, &args[0], None, protected)?;
        if !ordinary(&n.ty) {
            return Err(
                Diagnostic::new("inclusion_exclusion_sum の条件数は整数にしてください")
                    .at(args[0].site),
            );
        }
        let term = &args[1];
        let function = self.expr(scope, term, None, protected)?;
        if function.ty.name != "function" {
            return Err(
                Diagnostic::new("term はマスクを1つ受け取る関数にしてください").at(term.site),
            );
        }
        let params = [Type::named("i32")];
        let (original, returned) = if self.is_local_arrow(scope, term) {
            let closure = self.local_value(scope, term, &function)?;
            self.apply_callback(scope, &closure, &params, protected, None)?
        } else {
            self.named_callback(scope, term, &params)?
        };
        let result = if let Some(ty) = explicit {
            parse_type(ty)?
        } else {
            returned.clone()
        };
        if !result.is_number() && !result.is_modint() {
            return Err(
                Diagnostic::new("包除の結果には数値またはmodintを使ってください").at(term.site),
            );
        }
        // Type conversion wraps the bound term, not the original lambda expression.
        let adapter = if result != returned {
            let name = scope.fresh("term");
            let body = Value::new(format!("{name}(mask)"), returned)
                .convert(&result, Context::Implicit)
                .map_err(|e| e.at(term.site))?;
            Some((name, format!("[&](int mask) {{ return {}; }}", body.code)))
        } else {
            None
        };
        enumeration(scope, &result);
        let count = Value::new(
            format!("static_cast<long long>({})", n.code),
            Type::named("i64"),
        );
        let callback = Value::new(original, Type::named("function"));
        let ty = cpp(&result)?;
        let integer = ordinary(&result);
        let dynamic = result.name == "dynamic_modint";
        let accumulator = if integer { "::i128" } else { &ty };
        ordered_keys(scope, &[count, callback], result, true, |scope, ns| {
            let n = &ns[0];
            let mut setup = String::new();
            let term = if let Some((name, code)) = adapter {
                setup = format!("auto&& {name} = {}; ", ns[1]);
                code
            } else {
                ns[1].clone()
            };
            if dynamic {
                let lock = scope.fresh("subset_modulus");
                setup.push_str(&format!(
                    "{ty}::ModulusLock {lock}(\"an inclusion-exclusion sum\"); "
                ));
            }
            let mut call = format!(
                "::ac_detail::algorithm::inclusion_exclusion_sum<{accumulator}>(static_cast<int>({n}), {term})"
            );
            if integer {
                call = format!(
                    "::ac_detail::algorithm::narrow_subset_result<{ty}>({call}, \"inclusion_exclusion_sum\")"
                );
            }
            format!(
                "([&]() {{ if ({n} < 0 || {n} > 20) throw std::invalid_argument(\"inclusion_exclusion_sum: n must be between 0 and 20\"); {setup}return {call}; }}())"
            )
        })
    }

    fn convolution_mod(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let E::Call { name, types, .. } = &node.kind else {
            return Err(unsupported("convolution"));
        };
        let same = *name == "convolution";
        let infer_element = args.len() == 2;
        let default = hint
            .filter(|t| infer_element && t.name == "vec")
            .cloned()
            .unwrap_or_else(|| vector(Type::named("i64")));
        let empty = [empty_array(&args[0]), empty_array(&args[1])];
        let mut operands = Vec::with_capacity(3);
        let mut elements = Vec::with_capacity(2);
        let mut guarded = protected.clone();
        for (arg, is_empty) in args[..2].iter().zip(empty) {
            let value = self.expr(scope, arg, is_empty.then_some(&default), &guarded)?;
            if !sized_sequence(&value.ty) {
                return Err(Diagnostic::new(format!(
                    "{name} には対応する係数の列を渡してください"
                ))
                .at(arg.site));
            }
            elements.push(value.ty.loop_element()?);
            guarded.extend(value.origins.iter().cloned());
            operands.push(value);
        }

        // The two-argument overload infers literal [] from the other operand.
        // Only when both inputs are empty does the surrounding vector type decide.
        let element = elements[usize::from(empty[0])].clone();
        if infer_element {
            for (i, is_empty) in empty.iter().enumerate() {
                if *is_empty {
                    elements[i] = element.clone();
                    let ty = vector(element.clone());
                    operands[i] = Value::new(format!("{}{{}}", cpp(&ty)?), ty);
                }
            }
        }
        if same && elements[0] != elements[1] {
            return Err(Diagnostic::new("convolution の係数は同じ型にしてください"));
        }
        let typed = infer_element && (!same || element.is_modint());
        let (result, static_modulus, routine) = if typed {
            if same && (element.modulus().is_none() || !types.is_empty()) {
                return Err(Diagnostic::new(
                    "convolution のmodint係数には同じ固定法型を使い、法の指定を省いてください",
                ));
            }
            if !element.is_modint() || elements[0] != elements[1] {
                return Err(Diagnostic::new(
                    "convolution_mod(a, b) には同じmodint型の係数の列を渡してください",
                ));
            }
            let modulus = element.modulus();
            (
                vector(element),
                modulus,
                "checked_convolution_mod_mint".to_owned(),
            )
        } else if same {
            if !element.is_integer() {
                return Err(Diagnostic::new(
                    "convolution の係数は整数または固定法modintにしてください",
                ));
            }
            let modulus = if let Some(m) = types.first() {
                let ty = parse_type(&format!("modint<{m}>"))?;
                scope.effects.annotation(&ty);
                ty.modulus().ok_or_else(|| unsupported("modulus"))?
            } else {
                998244353
            };
            (
                vector(element),
                Some(modulus),
                format!("checked_convolution_mod<{modulus}>"),
            )
        } else {
            if elements.iter().any(|t| !t.is_integer()) {
                return Err(Diagnostic::new(
                    "convolution_mod には整数の係数の列を渡してください",
                ));
            }
            let modulus = self.expr(scope, &args[2], None, &guarded)?;
            if !modulus.ty.is_integer() {
                return Err(
                    Diagnostic::new("convolution_mod の法には整数を指定してください")
                        .at(args[2].site),
                );
            }
            if modulus
                .integer
                .is_some_and(|m| !(1..1_i128 << 31).contains(&m))
            {
                return Err(
                    Diagnostic::new("convolution_mod の法には正のi32を指定してください")
                        .at(args[2].site),
                );
            }
            let literal = modulus
                .integer
                .filter(|_| matches!(args[2].kind, E::Literal { .. }))
                .map(|m| m as u32);
            let routine = if let Some(m) = literal {
                format!("checked_convolution_mod<{m}>")
            } else {
                operands.push(Value::new(
                    format!("::kuma_rt::check_convolution_modulus({})", modulus.code),
                    Type::named("i64"),
                ));
                "checked_convolution_mod_runtime".to_owned()
            };
            (vector(Type::named("i64")), literal, routine)
        };
        let target = format!("::kuma_rt::{routine}");
        let limit = format!(
            "::kuma_rt::convolution_mod_sequence_limit<{}>",
            static_modulus.unwrap_or(0)
        );
        let error = format!("{name}: output length exceeds the limit for this modulus");
        let wide = !typed && elements.iter().any(|t| !ordinary(t));
        let both_vec = operands[..2].iter().all(|v| v.ty.name == "vec");
        let dynamic = result.args[0].name == "dynamic_modint";
        let output = if typed {
            cpp(&result.args[0])?
        } else {
            "long long".to_owned()
        };
        let convert = same && !typed && result.args[0].name != "i64";
        let storage = cpp(&result)?;
        let inputs = [cpp(&elements[0])?, cpp(&elements[1])?];
        ordered_keys(scope, &operands, result, true, |scope, ns| {
            let extra = ns.get(2).map(|m| format!(", {m}")).unwrap_or_default();
            let call = if wide {
                let modulus = ns
                    .get(2)
                    .cloned()
                    .unwrap_or_else(|| static_modulus.unwrap().to_string());
                let helper = self.convolution_residues(scope, node.site);
                let a = scope.fresh("coefficient_count");
                let b = scope.fresh("coefficient_count");
                let parts = [&a, &b]
                    .iter()
                    .enumerate()
                    .map(|(i, count)| {
                        if ordinary(&elements[i]) {
                            format!(
                                "::kuma_rt::sequence_as_vector<long long>({}, {count})",
                                ns[i]
                            )
                        } else {
                            format!("{helper}<{}>({}, {count}, {modulus})", inputs[i], ns[i])
                        }
                    })
                    .collect::<Vec<_>>();
                format!(
                    "([&]() -> std::vector<long long> {{ const auto {a} = ::kuma_rt::sequence_length({}); \
                     const auto {b} = ::kuma_rt::sequence_length({}); if ({a} == 0 || {b} == 0) return {{}}; \
                     if ({a} + {b} - 1 > {limit}) throw std::length_error(\"{error}\"); \
                     return ({target})({}{extra}); }}())",
                    ns[0],
                    ns[1],
                    parts.join(", ")
                )
            } else if both_vec {
                format!("{target}({})", ns.join(", "))
            } else {
                format!(
                    "::kuma_rt::convolve_sequences<{limit}, {output}>({}, {}, \
                    [&](const auto& x, const auto& y) {{ return {target}(x, y{extra}); }}, \"{error}\")",
                    ns[0], ns[1]
                )
            };
            if convert {
                let residues = scope.fresh("residues");
                return format!(
                    "([&]() {{ auto {residues} = {call}; return {storage}({residues}.begin(), {residues}.end()); }}())"
                );
            }
            if dynamic {
                format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({}); ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                    ns[0], ns[1]
                )
            } else {
                call
            }
        })
    }
}
