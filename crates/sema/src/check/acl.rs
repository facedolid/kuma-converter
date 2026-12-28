//! Pure-v2 ACL calls keep the checked runtime ABI and argument order.
//! Numeric operations take snapshots, while sequence algorithms borrow.
use super::{
    Checker, Result,
    dictionary::{key_supported, nested_check, ordered_keys},
};
use crate::{
    Diagnostic, Location, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

fn vector(name: &str) -> Type {
    Type::new("vec", vec![Type::named(name)])
}

fn ordinary(ty: &Type) -> bool {
    matches!(ty.name.as_str(), "i32" | "i64")
}

fn sized(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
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

fn empty_array(arg: &Expr<'_>) -> bool {
    matches!(arg.kind, E::Array) && arg.args.is_empty()
}

impl Checker<'_> {
    pub(super) fn wide_modular_helpers(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(scope, site, "wide_modular", "wide_modular", |name| {
            format!(
                r#"struct {name} {{
    static ::u128 reduce(::u128 value, ::u128 modulus) {{ return value % modulus; }}
    static ::u128 reduce(::i128 value, ::u128 modulus) {{
        if (value >= 0) return static_cast<::u128>(value) % modulus;
        const auto magnitude = (::u128{{}} - static_cast<::u128>(value)) % modulus;
        return magnitude == 0 ? 0 : modulus - magnitude;
    }}
    static ::u128 add(::u128 a, ::u128 b, ::u128 modulus) {{
        return a >= modulus - b ? a - (modulus - b) : a + b;
    }}
    static ::u128 multiply(::u128 a, ::u128 b, ::u128 modulus) {{
        if (modulus <= std::numeric_limits<unsigned long long>::max()) return a * b % modulus;
        if (a < b) std::swap(a, b);
        ::u128 result = 0;
        while (b != 0) {{
            if (b & 1) result = add(result, a, modulus);
            b >>= 1;
            if (b != 0) a = add(a, a, modulus);
        }}
        return result;
    }}
    static ::u128 pow(::u128 base, ::u128 exponent, ::u128 modulus) {{
        ::u128 result = 1 % modulus;
        while (exponent != 0) {{
            if (exponent & 1) result = multiply(result, base, modulus);
            exponent >>= 1;
            if (exponent != 0) base = multiply(base, base, modulus);
        }}
        return result;
    }}
    static ::u128 inv(::u128 value, ::u128 modulus) {{
        if (modulus == 1) return 0;
        ::u128 a = modulus, b = value, x = 0, y = 1;
        while (b != 0) {{
            const auto remainder = a % b;
            const auto product = multiply(a / b % modulus, y, modulus);
            const auto coefficient = x >= product ? x - product : modulus - (product - x);
            a = b;
            b = remainder;
            x = y;
            y = coefficient;
        }}
        if (a != 1) throw std::invalid_argument("inv_mod: value and modulus must be coprime");
        return x;
    }}
}};"#
            )
        })
    }

    fn wide_crt(&mut self, scope: &mut Scope, site: Location) -> String {
        let gcd = self.helper(scope, site, "gcd_u128", "gcd_u128", |name| {
            format!(
                r#"static ::u128 {name}(::u128 a, ::u128 b) {{
    while (b != 0) {{
        const auto remainder = a % b;
        a = b;
        b = remainder;
    }}
    return a;
}}"#
            )
        });
        let modular = self.wide_modular_helpers(scope, site);
        self.helper(scope,site,"wide_crt","wide_crt",|name|format!(r#"template<class T, class R, class M>
static std::pair<T, T> {name}(const R& residues, const M& moduli) {{
    ::kuma_rt::checked_crt_size(residues, moduli);
    constexpr auto limit = static_cast<::u128>(std::numeric_limits<T>::max());
    ::u128 period = 1;
    for (const auto raw : moduli) {{
        if (raw <= 0) throw std::invalid_argument("crt: moduli must be positive");
        const auto modulus = static_cast<::u128>(raw);
        const auto factor = modulus / {gcd}(period, modulus);
        if (period > limit / factor) throw std::overflow_error("crt: least common multiple does not fit in result type");
        period *= factor;
    }}
    ::u128 result = 0;
    period = 1;
    auto residue_it = residues.begin();
    for (const auto raw : moduli) {{
        const auto modulus = static_cast<::u128>(raw);
        const auto residue = []<class Value>(Value value, ::u128 m) {{
            using Wide = std::conditional_t<std::signed_integral<Value> || std::same_as<Value, ::i128>, ::i128, ::u128>;
            return {modular}::reduce(static_cast<Wide>(value), m);
        }}(*residue_it, modulus);
        ++residue_it;
        const auto common = {gcd}(period, modulus);
        if (result % common != residue % common) return {{0, 0}};
        const auto factor = modulus / common;
        if (factor == 1) continue;
        const auto a = residue / common;
        const auto b = result / common % factor;
        const auto difference = a >= b ? a - b : factor - (b - a);
        const auto inverse = {modular}::inv(period / common % factor, factor);
        const auto offset = {modular}::multiply(difference, inverse, factor);
        // offset < factor and result < period, so this fits the checked LCM.
        result += period * offset;
        period *= factor;
    }}
    return {{static_cast<T>(result), static_cast<T>(period)}};
}}"#))
    }

    pub(super) fn wide_modular_call(
        &mut self,
        scope: &mut Scope,
        site: Location,
        name: &str,
        values: &[Value],
    ) -> Result<Value> {
        let modulus = match (name, values) {
            ("inv_mod", [_, m]) | ("pow_mod" | "mul_mod", [_, _, m]) => m,
            _ => return Err(unsupported(name)),
        };
        let helper = self.wide_modular_helpers(scope, site);
        let result = if ordinary(&modulus.ty) {
            Type::named("i64")
        } else {
            modulus.ty.clone()
        };
        let ty = cpp(&result)?;
        let signed = |i: usize| matches!(values[i].ty.name.as_str(), "i32" | "i64" | "i128");
        ordered(scope, values, result, |ns| {
            let modulus = &ns[ns.len() - 1];
            let mut checks = String::new();
            if name == "pow_mod" && signed(1) {
                write!(checks,"if ({} < 0) throw std::invalid_argument(\"pow_mod: exponent must be non-negative\"); ",ns[1]).unwrap();
            }
            let error = if name == "pow_mod" {
                "out_of_range"
            } else {
                "invalid_argument"
            };
            let parameter = if name == "mul_mod" { "mod" } else { "modulus" };
            write!(
                checks,
                "if ({modulus} <= 0) throw std::{error}(\"{name}: {parameter} must be positive\"); "
            )
            .unwrap();
            let reduce = |i: usize| {
                let from = if signed(i) { "::i128" } else { "::u128" };
                format!("{helper}::reduce(static_cast<{from}>({}), m)", ns[i])
            };
            let call = match name {
                "pow_mod" => format!(
                    "{helper}::pow({}, static_cast<::u128>({}), m)",
                    reduce(0),
                    ns[1]
                ),
                "mul_mod" => format!("{helper}::multiply({}, {}, m)", reduce(0), reduce(1)),
                _ => format!("{helper}::inv({}, m)", reduce(0)),
            };
            format!(
                "([&]() {{ {checks}const auto m = static_cast<::u128>({modulus}); return static_cast<{ty}>({call}); }}())"
            )
        })
    }

    pub(super) fn acl(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let E::Call { types, .. } = &node.kind else {
            return Err(unsupported(name));
        };
        let typed = !types.is_empty();
        match name {
            "z_algorithm" | "suffix_array" | "lcp_array" => {
                self.acl_sequence(scope, node, name, typed, protected)
            }
            "z_algorithm_bytes" | "suffix_array_bytes" | "lcp_array_bytes" => {
                self.acl_bytes(scope, node, name, protected)
            }
            "crt" => self.crt(scope, node, types, protected),
            "convolution998" | "convolution_ll" => {
                self.acl_convolution(scope, node, name, typed, hint, protected)
            }
            "floor_sum" | "inv_mod" | "pow_mod" => {
                self.acl_integer(scope, node, name, typed, protected)
            }
            _ => Err(unsupported(name)),
        }
    }

    fn acl_integer(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (arity, message) = match name {
            "floor_sum" => (4, "floor_sum(n, m, a, b) と書いてください"),
            "inv_mod" => (2, "inv_mod(x, m) または inv_mod(modint) と書いてください"),
            _ => (
                3,
                "pow_mod(x, n, m) または pow_mod(modint, n) と書いてください",
            ),
        };
        if typed || node.args.len() != arity {
            return Err(Diagnostic::new(message));
        }
        let mut values = node
            .args
            .iter()
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let long = Type::named("i64");
        if name == "floor_sum" {
            if values.iter().any(|v| !ordinary(&v.ty)) {
                return Err(Diagnostic::new(
                    "floor_sum の引数は i32 または i64 にしてください",
                ));
            }
            scope.effects.uses_acl_floor_sum = true;
            return ordered(scope, &values, long, |ns| {
                format!("(::kuma_rt::checked_floor_sum)({})", ns.join(", "))
            });
        }
        if values.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "{name} の引数には整数を指定してください"
            )));
        }
        if values.iter().any(|v| !ordinary(&v.ty)) {
            return self.wide_modular_call(scope, node.site, name, &values);
        }
        scope.effects.uses_math = true;
        if name == "inv_mod" {
            for v in &mut values {
                *v = Value::new(format!("static_cast<ll>({})", v.code), long.clone());
            }
            return ordered(scope, &values, long, |ns| {
                let (x, m) = (&ns[0], &ns[1]);
                format!(
                    concat!(
                        "([&]() {{ if ({m} <= 0) throw std::invalid_argument(\"inv_mod: modulus must be positive\"); ",
                        "ll r = {x} % {m}; if (r < 0) r += {m}; ",
                        "if (std::gcd(r, {m}) != 1) throw std::invalid_argument(\"inv_mod: value and modulus must be coprime\"); ",
                        "return ::inv_mod(r, {m}); }}())"
                    ),
                    x = x,
                    m = m
                )
            });
        }
        ordered(scope, &values, long, |ns| {
            let (x, n, m) = (&ns[0], &ns[1], &ns[2]);
            format!(
                concat!(
                    "([&]() {{ if ({n} < 0) throw std::invalid_argument(\"pow_mod: exponent must be non-negative\"); ",
                    "if ({m} <= 0) throw std::out_of_range(\"pow_mod: modulus must be positive\"); ",
                    "if ({m} <= std::numeric_limits<int>::max()) return ::pow_mod({x}, {n}, static_cast<int>({m})); ",
                    "auto reduced = static_cast<long long>({x}) % {m}; if (reduced < 0) reduced += {m}; ",
                    "return static_cast<long long>(::ac_detail::prime_detail::pow_mod_u64(reduced, {n}, {m})); }}())"
                ),
                x = x,
                n = n,
                m = m
            )
        })
    }

    fn crt(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        types: &[&str],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if node.args.len() != 2 || types.len() > 1 {
            return Err(Diagnostic::new("crt(余りの列, 法の列) と書いてください"));
        }
        let result = if let Some(s) = types.first() {
            parse_type(s)?
        } else {
            Type::named("i64")
        };
        if !matches!(result.name.as_str(), "i64" | "u64" | "i128" | "u128") {
            return Err(Diagnostic::new(
                "crt の結果型は i64・u64・i128・u128 のいずれかにしてください",
            ));
        }
        let mut guarded = protected.clone();
        let mut wide = result.name != "i64";
        let mut args = Vec::with_capacity(2);
        for arg in &node.args {
            let hint = empty_array(arg).then(|| vector("i64"));
            let mut value = self.expr(scope, arg, hint.as_ref(), &guarded)?;
            let item = if sized(&value.ty) {
                value.ty.loop_element().map_err(|e| e.at(arg.site))?
            } else {
                Type::named("void")
            };
            if !item.is_integer() {
                return Err(Diagnostic::new("crt には整数列を渡してください").at(arg.site));
            }
            wide |= !ordinary(&item);
            guarded.extend(value.origins.iter().cloned());
            if value.ty.name == "SortedList" {
                value = Value::new(
                    format!("({}).snapshot()", value.code),
                    Type::new("vec", vec![item]),
                );
            }
            args.push(value);
        }
        let routine = if wide {
            format!("{}<{}>", self.wide_crt(scope, node.site), cpp(&result)?)
        } else {
            "::kuma_rt::checked_crt".to_owned()
        };
        ordered_with_borrow(
            scope,
            &args,
            Type::new("pair", vec![result; 2]),
            true,
            |ns| format!("{routine}({}, {})", ns[0], ns[1]),
        )
    }

    pub(super) fn convolution_residues(&mut self, scope: &mut Scope, site: Location) -> String {
        self.helper(scope, site, "convolution_residues", "convolution_residues", |name| {
            format!(
                r#"template<class T, class R>
static std::vector<long long> {name}(const R& values, std::size_t count, long long modulus) {{
    if constexpr (requires {{ values.snapshot(); }}) {{
        return {name}<T>(values.snapshot(), count, modulus);
    }} else {{
        std::vector<long long> result;
        result.reserve(count);
        for (const T value : values) {{
            if constexpr (std::same_as<T, ::i128>) {{
                const auto remainder = value % modulus;
                result.push_back(static_cast<long long>(remainder < 0 ? remainder + modulus : remainder));
            }} else {{
                result.push_back(static_cast<long long>(static_cast<::u128>(value) % modulus));
            }}
        }}
        return result;
    }}
}}"#
            )
        })
    }

    fn acl_convolution(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if typed || node.args.len() != 2 {
            return Err(Diagnostic::new(format!("{name}(a, b) と書いてください")));
        }
        let modular = name == "convolution998";
        let minted = vector("mint998244353");
        let longs = vector("i64");
        let mut guarded = protected.clone();
        let mut args = Vec::with_capacity(2);
        for (index, arg) in node.args.iter().enumerate() {
            let default = if index == 0 && modular && hint == Some(&minted) {
                &minted
            } else {
                &longs
            };
            let value = self.expr(scope, arg, empty_array(arg).then_some(default), &guarded)?;
            guarded.extend(value.origins.iter().cloned());
            args.push(value);
        }
        for (arg, value) in node.args.iter().zip(&args) {
            if !sized(&value.ty) {
                return Err(Diagnostic::new(format!(
                    "{name} には対応する係数の列を渡してください"
                ))
                .at(arg.site));
            }
        }
        let mut elements = args
            .iter()
            .zip(&node.args)
            .map(|(v, arg)| v.ty.loop_element().map_err(|e| e.at(arg.site)))
            .collect::<Result<Vec<_>>>()?;
        let (target, result) = if modular && elements.contains(&minted.args[0]) {
            for (index, arg) in node.args.iter().enumerate() {
                if empty_array(arg) {
                    args[index] = Value::new(format!("{}{{}}", cpp(&minted)?), minted.clone());
                    elements[index] = minted.args[0].clone();
                }
            }
            if elements.iter().any(|t| t != &minted.args[0]) {
                return Err(Diagnostic::new(
                    "convolution998 のmodint係数は両方とも mint998244353 にしてください",
                ));
            }
            ("::kuma_rt::checked_convolution998_mint", minted)
        } else {
            if elements.iter().any(|t| !t.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} には対応する整数の列を渡してください"
                )));
            }
            if modular {
                scope.effects.uses_math = true;
                scope.effects.uses_convolution998 = true;
                ("::convolution998", longs)
            } else {
                ("::kuma_rt::checked_convolution_ll", longs)
            }
        };
        let both_vec = args.iter().all(|v| v.ty.name == "vec");
        let wide = target == "::convolution998" && elements.iter().any(|t| !ordinary(t));
        let output = cpp(&result.args[0])?;
        let inputs = [cpp(&elements[0])?, cpp(&elements[1])?];
        ordered_keys(scope, &args, result, true, |scope, ns| {
            if wide {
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
                            format!("{helper}<{}>({}, {count}, 998244353LL)", inputs[i], ns[i])
                        }
                    })
                    .collect::<Vec<_>>();
                return format!(
                    "([&]() -> std::vector<long long> {{ const auto {a} = ::kuma_rt::sequence_length({}); \
                    const auto {b} = ::kuma_rt::sequence_length({}); if ({a} == 0 || {b} == 0) return {{}}; \
                    if ({a} + {b} - 1 > (std::size_t{{1}} << 23)) throw std::length_error(\"convolution998: output length must be at most 2^23\"); \
                    return ({target})({}); }}())",
                    ns[0],
                    ns[1],
                    parts.join(", ")
                );
            }
            if both_vec {
                return format!("({target})({}, {})", ns[0], ns[1]);
            }
            let limit = if modular { 23 } else { 24 };
            let coefficients = if modular {
                String::new()
            } else {
                format!(", {}, {}", inputs[0], inputs[1])
            };
            format!(
                "::kuma_rt::convolve_sequences<(std::size_t{{1}} << {limit}), {output}{coefficients}>({}, {}, \
                [](const auto& x, const auto& y) {{ return ({target})(x, y); }}, \"{name}: output length must be at most 2^{limit}\")",
                ns[0], ns[1]
            )
        })
    }

    fn acl_sequence(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let lcp = name == "lcp_array";
        let bounded = name == "suffix_array" && args.len() == 2;
        if typed || (!bounded && args.len() != if lcp { 2 } else { 1 }) {
            return Err(Diagnostic::new(format!(
                "{name} の引数の個数を確認してください"
            )));
        }
        let first = &args[0];
        let default = empty_array(first).then(|| vector("i64"));
        let value = self.expr(scope, first, default.as_ref(), protected)?;
        let kind = value.ty.name.as_str();
        let bytes = kind == "string";
        if !bytes
            && !sized(&value.ty)
            && !matches!(kind, "enumerate_view" | "zip_view" | "product_view")
        {
            return Err(
                Diagnostic::new(format!("{name} の第1引数には対応する列を使ってください"))
                    .at(first.site),
            );
        }
        let item = value.ty.loop_element().map_err(|e| e.at(first.site))?;
        if bounded && !item.is_integer() {
            return Err(
                Diagnostic::new("上限付きの suffix_array には整数の列を使ってください")
                    .at(first.site),
            );
        }
        let z = name == "z_algorithm";
        if !(key_supported(&item) || z && equality(&item, false)) {
            let requirement = if z { "等価比較" } else { "順序比較" };
            return Err(Diagnostic::new(format!(
                "{name} の第1引数には{requirement}できる要素の列を使ってください"
            ))
            .at(first.site));
        }
        let output = vector("i32");
        let convert_input = !matches!(kind, "vec" | "string");
        let mut values = vec![value];
        if let Some(second) = args.get(1) {
            let mut guarded = protected.clone();
            guarded.extend(values[0].origins.iter().cloned());
            let extra = if lcp {
                self.lcp_offsets(scope, second, name, &guarded)?
            } else {
                let upper = self.expr(scope, second, None, &guarded)?;
                if !upper.ty.is_integer() {
                    return Err(
                        Diagnostic::new("suffix_array の上限は整数にしてください").at(second.site)
                    );
                }
                upper
            };
            values.push(extra);
        }
        let convert_offsets = lcp && values[1].ty != output;
        let element = cpp(&item)?;
        ordered_keys(scope, &values, output, true, |scope, names| {
            let mut ns = names.to_vec();
            let mut bindings = String::new();
            if bounded && !ordinary(&values[1].ty) {
                let upper = scope.fresh("suffix_upper");
                write!(
                    bindings,
                    "const int {upper} = ::kuma_rt::checked_suffix_upper({}); ",
                    ns[1]
                )
                .unwrap();
                ns[1] = upper;
            }
            if convert_offsets {
                let offsets = scope.fresh("suffix_offsets");
                write!(
                    bindings,
                    "const auto {offsets} = ::kuma_rt::checked_lcp_offsets({}, {}, \"{name}\"); ",
                    ns[0], ns[1]
                )
                .unwrap();
                ns[1] = offsets;
            }
            if convert_input {
                let size = scope.fresh("sequence_length");
                let compare = if z { ">" } else { ">=" };
                write!(
                    bindings,
                    "const auto {size} = ::kuma_rt::acl_sequence_length({}); \
                    if ({size} {compare} std::numeric_limits<int>::max()) \
                    throw std::length_error(\"{name}: input too large\"); ",
                    ns[0]
                )
                .unwrap();
                if lcp && !convert_offsets {
                    write!(
                        bindings,
                        "if (::kuma_rt::sequence_length({}) != {size}) \
                        throw std::invalid_argument(\"lcp_array: suffix array size differs from input length\"); ",
                        ns[1]
                    ).unwrap();
                }
                let seq = scope.fresh("sequence");
                write!(
                    bindings,
                    "const auto& {seq} = ::kuma_rt::sequence_as_vector<{element}>({}, {size}); ",
                    ns[0]
                )
                .unwrap();
                ns[0] = seq;
            }
            let suffix = if bytes { "bytes" } else { "ints" };
            let mut call = format!("(::kuma_rt::{name}_{suffix})({})", ns.join(", "));
            if has_dynamic_modint(&item) {
                call = format!(
                    "([&]() {{ ::kuma_rt::validate_current_modints({}); return {call}; }}())",
                    ns[0]
                );
            }
            let checks = nested_check(scope, &item, "item");
            if !checks.is_empty() {
                write!(
                    bindings,
                    "for (const auto& item : {}) {{ {checks} }} ",
                    ns[0]
                )
                .unwrap();
            }
            if bindings.is_empty() {
                call
            } else {
                format!("([&]() {{ {bindings}return {call}; }}())")
            }
        })
    }

    fn lcp_offsets(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        name: &str,
        guarded: &BTreeSet<String>,
    ) -> Result<Value> {
        let hint = empty_array(arg).then(|| vector("i32"));
        let suffixes = self.expr(scope, arg, hint.as_ref(), guarded)?;
        if !sized(&suffixes.ty)
            || !suffixes
                .ty
                .loop_element()
                .map_err(|e| e.at(arg.site))?
                .is_integer()
        {
            return Err(Diagnostic::new(format!(
                "{name} の接尾辞配列には整数の列を使ってください"
            ))
            .at(arg.site));
        }
        Ok(suffixes)
    }

    fn acl_bytes(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let lcp = name == "lcp_array_bytes";
        if node.args.len() != if lcp { 2 } else { 1 } {
            let args = if lcp {
                "バイト列, 接尾辞配列"
            } else {
                "バイト列"
            };
            return Err(Diagnostic::new(format!("{name}({args}) と書いてください")));
        }
        let first = &node.args[0];
        let source = self.expr(scope, first, None, protected)?;
        let value = if source.ty.name == "string" {
            source
        } else {
            if !sized(&source.ty)
                || source.ty.loop_element().map_err(|e| e.at(first.site))?.name != "char"
            {
                return Err(Diagnostic::new(format!(
                    "{name} には文字列または char の列を指定してください"
                ))
                .at(first.site));
            }
            let sorted = source.ty.name == "SortedList";
            let mut value = ordered_keys(
                scope,
                std::slice::from_ref(&source),
                Type::named("string"),
                true,
                |scope, ns| {
                    let owner = &ns[0];
                    let chars = if sorted {
                        format!("{owner}.values_view()")
                    } else {
                        owner.clone()
                    };
                    let output = scope.fresh("text");
                    let count = scope.fresh("count");
                    let limit = scope.fresh("limit");
                    let extra = if name == "z_algorithm_bytes" {
                        " + 1"
                    } else {
                        ""
                    };
                    format!(
                        "([&]() {{ std::string {output}; const auto {limit} = static_cast<::i128>(std::numeric_limits<int>::max()){extra}; \
                    const auto {count} = ::kuma_rt::bounded_sequence_length({owner}, {limit}); \
                    if ({count} >= {limit}) throw std::length_error(\"{name}: too many bytes\"); \
                    {output}.reserve(static_cast<std::size_t>({count})); for (char byte : {chars}) {output}.push_back(byte); return {output}; }}())"
                    )
                },
            )?;
            value.origins = source.origins;
            value
        };
        let output = vector("i32");
        if !lcp {
            return Ok(Value::new(
                format!("(::kuma_rt::{name})({})", value.code),
                output,
            ));
        }
        let mut guarded = protected.clone();
        guarded.extend(value.origins.iter().cloned());
        let suffixes = self.lcp_offsets(scope, &node.args[1], name, &guarded)?;
        let convert = suffixes.ty != output;
        ordered_with_borrow(scope, &[value, suffixes], output, true, |ns| {
            let offsets = if convert {
                format!(
                    "::kuma_rt::checked_lcp_offsets({}, {}, \"{name}\")",
                    ns[0], ns[1]
                )
            } else {
                ns[1].clone()
            };
            format!("(::kuma_rt::{name})({}, {offsets})", ns[0])
        })
    }
}

fn has_dynamic_modint(ty: &Type) -> bool {
    ty.name == "dynamic_modint" || ty.args.iter().any(has_dynamic_modint)
}

// Z accepts element equality even for types such as modint without an order.
fn equality(ty: &Type, key: bool) -> bool {
    match ty.name.as_str() {
        "char" | "string" | "bool" => true,
        "array" | "deque" | "list" if !key => ty.args.first().is_some_and(|t| equality(t, false)),
        "vec" | "pair" | "tuple" | "optional" => {
            !ty.args.is_empty() && ty.args.iter().all(|t| equality(t, key))
        }
        "dict" | "set" if !key => ty.args.iter().enumerate().all(|(i, t)| equality(t, i == 0)),
        _ => ty.is_numeric() || !key && ty.is_modint(),
    }
}
