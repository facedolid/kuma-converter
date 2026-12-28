//! Checked integer calls common to the pure v2 arithmetic layer.
//! Preserve Python's source-order snapshots and helper allocation order.
use super::{
    Checker, Result,
    dispatch_graph::receiver_kind,
    graph::{cpp, vector},
    utility::{empty_array, snapshot},
};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

pub(super) fn handles(scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = n.kind
    else {
        return false;
    };
    if method {
        return matches!(
            name,
            "init" | "fact" | "inv_fact" | "C" | "P" | "H" | "catalan"
        ) && n.args.first().and_then(|a| receiver_kind(scope, a)) == Some("comb");
    }
    matches!(
        name,
        "gcd"
            | "lcm"
            | "floor_div"
            | "ceil_div"
            | "comb"
            | "arith_sum"
            | "geom_sum"
            | "sum_sq"
            | "sum_cu"
            | "extended_gcd"
            | "nCr"
            | "nHr"
            | "nPr"
            | "primes_in_range"
            | "nth_root"
            | "exact_nth_root"
            | "is_prime"
            | "prime_factorize"
            | "prime_factorize_with_sieve"
            | "smallest_prime_factor_sieve"
            | "primes_up_to"
            | "divisors"
            | "euler_phi"
            | "divisor_count"
            | "divisor_sum"
            | "primitive_root_prime"
            | "multiplicative_order_prime"
    )
}
/// Name binding precedes the ordinary keyword gate in the v2 dispatcher.
/// Constructors and combinatorics methods validate their own signatures.
pub(super) fn keyword(scope: &mut Scope, node: &Expr<'_>) -> Diagnostic {
    if let E::KeywordCall {
        name,
        method: false,
        ..
    }
    | E::TypedOptions {
        name,
        method: false,
        ..
    } = &node.kind
        && let Some(symbol) = scope.find(name)
    {
        let callable = symbol.ty.name == "function";
        scope.record_use(name, node.site);
        return if callable {
            Diagnostic::new("アロー関数は位置引数だけに対応しています")
        } else {
            Diagnostic::new(format!("{name} は関数として呼び出せません"))
        };
    }
    Diagnostic::new("この組み込み関数は名前付き引数に対応していません")
}

pub(super) fn ordinary(t: &Type) -> bool {
    matches!(t.name.as_str(), "i32" | "i64")
}
fn signed(t: &Type) -> bool {
    ordinary(t) || t.name == "i128"
}
pub(super) fn u128_gcd(name: &str) -> String {
    format!(
        "static ::u128 {name}(::u128 a, ::u128 b) {{\n    while (b != 0) {{\n        const auto remainder = a % b;\n        a = b;\n        b = remainder;\n    }}\n    return a;\n}}"
    )
}
fn widest(values: &[Value]) -> Type {
    if values.iter().all(|v| ordinary(&v.ty)) {
        return Type::named("i64");
    }
    if values.iter().all(|v| !signed(&v.ty)) {
        for t in ["u128", "u64", "u32"] {
            if values.iter().any(|v| v.ty.name == t) {
                return Type::named(t);
            }
        }
    }
    Type::named("i128")
}
fn operation(name: &str) -> &'static str {
    match name {
        "C" | "nCr" => "choose",
        "P" | "nPr" => "permute",
        _ => "repeat",
    }
}
fn comb_bound(v: &Value, n: &str) -> String {
    if ordinary(&v.ty) {
        n.into()
    } else {
        format!(
            "::kuma_rt::checked_vector_index({n}, std::numeric_limits<int>::max(), true, \"comb: argument outside i32 range\")"
        )
    }
}
pub(super) fn field(value: Value, name: &str) -> Result<Value> {
    let code = format!("({}).{name}()", value.code);
    match name {
        "max_n" | "mod" => Ok(Value::new(code, Type::named("i32"))),
        "fac" | "ifac" => {
            let ty = Type::new("vec", value.ty.args);
            Ok(Value::new(format!("{}({code})", cpp(&ty)?), ty))
        }
        _ => Err(Diagnostic::new(format!(
            "comb のフィールドがありません: {name}"
        ))),
    }
}
impl Checker<'_> {
    pub(super) fn math_call(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, types, method, kw) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, types.as_slice(), *method, false),
            E::KeywordCall { name, method, .. } | E::TypedOptions { name, method, .. } => {
                if !*method && *name != "comb" {
                    return Err(keyword(scope, node));
                }
                (*name, &[][..], *method, true)
            }
            E::DirectInit { .. } if hint.is_some_and(|t| t.name == "comb") => {
                ("comb", &[][..], false, false)
            }
            _ => return Err(unsupported("arithmetic")),
        };
        let args = &node.args;
        if method {
            let recv = self.expr(scope, &args[0], None, protected)?;
            let t = recv
                .ty
                .args
                .first()
                .ok_or_else(|| unsupported("comb"))?
                .clone();
            let count = args.len() - 1;
            if kw
                || !types.is_empty()
                || match name {
                    "init" if t.name == "i64" => !(1..=2).contains(&count),
                    "C" | "P" | "H" => count != 2,
                    _ => count != 1,
                }
            {
                return Err(Diagnostic::new(format!(
                    "comb の {name} の引数を確認してください"
                )));
            }
            if name == "init" {
                recv.writable_in(scope, protected)?;
            }
            let mut guard = protected.clone();
            guard.extend(recv.origins.iter().cloned());
            let mut values = vec![recv];
            for a in &args[1..] {
                values.push(self.expr(scope, a, None, &guard)?);
            }
            if values[1..].iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "comb の {name} には整数を渡してください"
                )));
            }
            let wide = values[1..].iter().any(|v| !ordinary(&v.ty));
            for v in &mut values[1..] {
                *v = snapshot(v.clone())?;
            }
            let result = if name == "init" {
                Type::named("bool")
            } else {
                t
            };
            return ordered_with_borrow(scope, &values, result, true, |ns| {
                let mut routine = name.to_string();
                let mut params = ns[1..].to_vec();
                if wide {
                    match name {
                        "C" | "P" | "H" => {
                            routine = format!(
                                "kuma_count<::ac_detail::KumaCombCount::{}>",
                                operation(name)
                            )
                        }
                        "catalan" => routine = "kuma_catalan".into(),
                        _ => {
                            params = values[1..]
                                .iter()
                                .zip(&ns[1..])
                                .map(|(v, n)| comb_bound(v, n))
                                .collect()
                        }
                    }
                }
                format!("{}.{routine}({})", ns[0], params.join(", "))
            });
        }
        if matches!(name, "gcd" | "lcm" | "ceil_div" | "floor_div") {
            if args.len() != 2 || kw || !types.is_empty() {
                return Err(Diagnostic::new(format!("{name}(a, b) と書いてください")));
            }
            let vs = [
                self.expr(scope, &args[0], None, protected)?,
                self.expr(scope, &args[1], None, protected)?,
            ];
            let div = name.ends_with("_div");
            if vs.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(if div {
                    format!("{name} の引数は整数にしてください")
                } else {
                    format!("{name} の引数には整数を指定してください")
                }));
            }
            if div {
                let t = widest(&vs);
                let routine = if vs.iter().all(|v| ordinary(&v.ty)) {
                    format!("::{name}")
                } else {
                    format!(
                        "::ac_detail::kuma_rounded_division<{}, {}>",
                        name == "ceil_div",
                        cpp(&t)?
                    )
                };
                return snapshots(scope, &vs, t, |ns| {
                    format!("{routine}({}, {})", ns[0], ns[1])
                });
            }
            let order = ["i32", "u32", "i64", "u64", "i128", "u128"];
            let ty = vs
                .iter()
                .max_by_key(|v| order.iter().position(|t| *t == v.ty.name))
                .unwrap()
                .ty
                .clone();
            let target = cpp(&ty)?;
            let signed_result = signed(&ty);
            let wide = matches!(ty.name.as_str(), "i128" | "u128");
            let magnitude = cpp(&Type::named(if wide { "u128" } else { "u64" }))?;
            return super::dictionary::ordered_keys(scope, &vs, ty, false, |scope, ns| {
                let helper = if wide {
                    self.helper(scope, node.site, "gcd_u128", "gcd_u128", u128_gcd)
                } else {
                    "std::gcd".into()
                };

                let mut code = vec![];
                if signed_result || name == "lcm" {
                    code.push(format!(
                        "constexpr {magnitude} limit = std::numeric_limits<{target}>::max();"
                    ));
                }
                for ((v, n), var) in vs.iter().zip(ns).zip(["a", "b"]) {
                    let calc = format!("static_cast<{magnitude}>({n})");
                    let abs = if signed(&v.ty) {
                        format!("{n} < 0 ? static_cast<{magnitude}>(0) - {calc} : {calc}")
                    } else {
                        calc
                    };
                    code.push(format!("const {magnitude} {var} = {abs};"));
                }
                if signed_result {
                    code.push(format!("if (a > limit || b > limit) throw std::overflow_error(\"{name}: absolute value exceeds result type\");"));
                }
                if name == "lcm" {
                    code.push(format!(
                        "if (a == 0 || b == 0) return static_cast<{target}>(0);"
                    ));
                }
                code.push(format!("const auto x = {helper}(a, b);"));
                if name == "lcm" {
                    code.push("const auto factor = a / x; if (factor > limit / b) throw std::overflow_error(\"lcm: result exceeds result type\");".into());
                    code.push(format!("return static_cast<{target}>(factor * b);"));
                } else {
                    code.push(format!("return static_cast<{target}>(x);"));
                }
                format!("([&]() {{ {} }}())", code.join(" "))
            });
        }
        scope.effects.uses_math = true;
        if name == "comb" {
            if args.len() > 2 || types.len() > 1 || kw {
                return Err(Diagnostic::new("comb([n[, modulus]]) と書いてください"));
            }
            let t = if let [raw] = types {
                parse_type(raw)?
            } else {
                hint.filter(|t| t.name == "comb")
                    .and_then(|t| t.args.first())
                    .cloned()
                    .unwrap_or_else(|| Type::named("i64"))
            };
            if t.name != "i64" && (!t.is_modint() || args.len() > 1) {
                return Err(Diagnostic::new(
                    "modint の comb は要素型を指定し、引数には上限だけを渡してください",
                ));
            }
            let ty =
                parse_type(&format!("comb<{t}>")).map_err(|err| Diagnostic::new(err.message))?;
            scope.effects.annotation(&ty);
            let vals = args
                .iter()
                .map(|a| self.expr(scope, a, None, protected))
                .collect::<Result<Vec<_>>>()?;
            if matches!(node.kind, E::DirectInit { .. }) && vals.len() == 1 && vals[0].ty == ty {
                vals[0].ty.owned(false).map_err(|e| e.at(args[0].site))?;
                return Ok(vals.into_iter().next().unwrap());
            }
            if vals.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new("comb の上限と法は整数にしてください"));
            }
            let target = cpp(&ty)?;
            return snapshots(scope, &vals, ty, |ns| {
                let args = vals
                    .iter()
                    .zip(ns)
                    .map(|(v, n)| comb_bound(v, n))
                    .collect::<Vec<_>>();
                format!("{target}({})", args.join(", "))
            });
        }
        if matches!(
            name,
            "sum_sq" | "sum_cu" | "arith_sum" | "geom_sum" | "extended_gcd" | "nHr" | "nCr" | "nPr"
        ) {
            return self.formula(scope, node, name, types, kw, protected);
        }
        self.number_query(scope, node, name, types, kw, protected)
    }

    fn formula(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        kw: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let series = matches!(name, "arith_sum" | "geom_sum");
        let bezout = name == "extended_gcd";
        let count = matches!(name, "nCr" | "nHr" | "nPr");
        let arity = if series {
            3
        } else if count || bezout {
            2
        } else {
            1
        };
        let args = &node.args;
        let writes = bezout && args.len() == 4;
        if kw || (args.len() != arity && !writes) || types.len() > usize::from(!bezout) {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        }
        let mut vs = args[..arity]
            .iter()
            .map(|a| self.expr(scope, a, None, protected))
            .collect::<Result<Vec<_>>>()?;
        let mut result = Type::named("i64");
        if let [raw] = types {
            result = parse_type(raw)?;
            if !result.is_modint() {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数はmodintにしてください"
                )));
            }
            scope.effects.annotation(&result);
            if series {
                if vs[0].ty.is_integer() {
                    vs[0] =
                        Value::new(format!("{}({})", cpp(&result)?, vs[0].code), result.clone());
                } else if vs[0].ty != result {
                    return Err(Diagnostic::new(format!(
                        "{name} の初項は整数または {result} にしてください"
                    ))
                    .at(args[0].site));
                }
            }
        }
        let minted = series && vs[0].ty.is_modint();
        if vs
            .iter()
            .enumerate()
            .any(|(i, v)| !(v.ty.is_integer() || minted && i < 2 && v.ty == vs[0].ty))
        {
            return Err(Diagnostic::new(format!(
                "{name} の整数・modintの組み合わせを確認してください"
            )));
        }
        let wide = vs.iter().any(|v| !ordinary(&v.ty));
        if bezout {
            let scalar = Type::named(if wide { "i128" } else { "i64" });
            let result = Type::named(if wide { "u128" } else { "i64" });
            if writes {
                let x = self.expr(scope, &args[2], None, protected)?;
                x.writable_in(scope, protected)
                    .map_err(|e| e.at(args[2].site))?;
                let mut guard = protected.clone();
                guard.extend(x.origins.iter().cloned());
                let y = self.expr(scope, &args[3], None, &guard)?;
                y.writable_in(scope, protected)
                    .map_err(|e| e.at(args[3].site))?;
                for (arg, v) in args[2..].iter().zip([&x, &y]) {
                    if v.ty != scalar {
                        return Err(Diagnostic::new(format!(
                            "extended_gcd の係数の出力先は {scalar} にしてください"
                        ))
                        .at(arg.site));
                    }
                }
                let values = [snapshot(vs[0].clone())?, snapshot(vs[1].clone())?, x, y];
                return ordered_with_borrow(scope, &values, result, true, |ns| {
                    if wide {
                        format!(
                            "([&]() {{ const auto [g, x, y] = ::ac_detail::kuma_extended_gcd({}, {}); {} = x; {} = y; return g; }}())",
                            ns[0], ns[1], ns[2], ns[3]
                        )
                    } else {
                        format!("::extended_gcd({})", ns.join(", "))
                    }
                });
            }
            return snapshots(
                scope,
                &vs,
                Type::new("tuple", vec![result, scalar.clone(), scalar]),
                |ns| {
                    if wide {
                        format!("::ac_detail::kuma_extended_gcd({})", ns.join(", "))
                    } else {
                        format!(
                            "([&]() {{ long long x = 0, y = 0; const auto gcd = ::extended_gcd({}, x, y); return std::tuple{{gcd, x, y}}; }}())",
                            ns.join(", ")
                        )
                    }
                },
            );
        }
        let routine = if minted {
            result = vs[0].ty.clone();
            format!("::ac_detail::kuma_{name}")
        } else if series && wide {
            result = widest(&vs[..2]);
            format!("::ac_detail::kuma_{name}_integer<{}>", cpp(&result)?)
        } else if !count && !series && wide {
            let kind = if types.is_empty() {
                result = vs[0].ty.clone();
                "integer"
            } else {
                "modular"
            };
            format!(
                "::ac_detail::kuma_{kind}_power_sum<{}, {}>",
                name == "sum_cu",
                cpp(&result)?
            )
        } else if count && wide {
            format!(
                "::ac_detail::kuma_wide_count<::ac_detail::KumaCombCount::{}, {}>",
                operation(name),
                cpp(&result)?
            )
        } else if !types.is_empty() {
            let prefix = if count { "::ac_detail::kuma_" } else { "::" };
            format!("{prefix}{name}<{}>", cpp(&result)?)
        } else {
            format!("::{name}")
        };
        snapshots(scope, &vs, result, |ns| {
            let call = format!("{routine}({})", ns.join(", "));
            let mut checks = String::new();
            for (v, n) in vs.iter().zip(ns) {
                if v.ty.name == "dynamic_modint" {
                    checks.push_str(&format!("::kuma_rt::validate_current_modints({n}); "));
                }
            }
            if checks.is_empty() {
                call
            } else {
                format!("([&]() {{ {checks}return {call}; }}())")
            }
        })
    }
    fn number_query(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        types: &[&str],
        kw: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let sieve = matches!(
            name,
            "smallest_prime_factor_sieve" | "primes_up_to" | "prime_factorize_with_sieve"
        );
        let paired = matches!(name, "primes_in_range" | "nth_root" | "exact_nth_root");
        let group = matches!(name, "primitive_root_prime" | "multiplicative_order_prime");
        let divisors = matches!(
            name,
            "divisors" | "divisor_count" | "divisor_sum" | "euler_phi"
        );
        let arity = match name {
            "multiplicative_order_prime" => 3,
            "primitive_root_prime" | "prime_factorize_with_sieve" => 2,
            _ if paired => 2,
            _ => 1,
        };
        let typed = matches!(
            name,
            "prime_factorize" | "prime_factorize_with_sieve" | "primes_in_range"
        ) || divisors
            || group;
        if args.len() != arity || kw || types.len() > usize::from(typed) {
            return Err(Diagnostic::new(match name {
                "is_prime" => "is_prime(n) と書いてください".to_owned(),
                "prime_factorize" => {
                    "prime_factorize(n) または prime_factorize<u64>(n) と書いてください".to_owned()
                }
                _ if group => format!("{name} の法と p-1 の因数表を確認してください"),
                _ if sieve => format!("{name} の上端または最小素因数表を確認してください"),
                _ if paired => format!("{name} の整数引数を確認してください"),
                _ => format!("{name} の引数を確認してください"),
            }));
        }
        let type_arg = |scope: &mut Scope| -> Result<Type> {
            let Some(raw) = types.first() else {
                return Ok(Type::named("i64"));
            };
            let ty = parse_type(raw)?;
            let allowed = match name {
                "divisor_sum" if ty.name != "u128" && !ty.is_modint() => Some("u128 または modint"),
                "divisor_sum" => None,
                "euler_phi" if !matches!(ty.name.as_str(), "u64" | "u128") => {
                    Some("u64 または u128")
                }
                "euler_phi" => None,
                _ if ty.name != "u64" => Some("u64"),
                _ => None,
            };
            if let Some(list) = allowed {
                return Err(Diagnostic::new(format!(
                    "{name} の型引数は {list} にしてください"
                )));
            }
            scope.effects.annotation(&ty);
            Ok(ty)
        };
        if paired {
            let values = args
                .iter()
                .map(|a| self.expr(scope, a, None, protected))
                .collect::<Result<Vec<_>>>()?;
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の引数は整数にしてください"
                )));
            }
            if name == "primes_in_range" {
                let element = type_arg(scope)?;
                let target = cpp(&element)?;
                return snapshots(scope, &values, vector(element), |ns| {
                    format!(
                        "::ac_detail::checked_kuma_primes_in_range<{target}>({})",
                        ns.join(", ")
                    )
                });
            }
            let exact = name == "exact_nth_root";
            let t = &values[0].ty;
            let rt = Type::named(match t.name.as_str() {
                "i32" | "i64" => "i64",
                "u32" if exact => "i64",
                "u64" if exact => "i128",
                t => t,
            });
            let target = cpp(&rt)?;
            let optional = exact && rt.name == "u128";
            let result = if optional {
                Type::new("optional", vec![rt])
            } else {
                rt
            };
            return snapshots(scope, &values, result, |ns| {
                let check = if signed(t) {
                    format!("{} < 0 || ", ns[0])
                } else {
                    String::new()
                };
                let prefix = if exact { "exact_" } else { "" };
                let suffix = if exact && !optional {
                    ".value_or(-1)"
                } else {
                    ""
                };
                format!(
                    "([&]() {{ if ({check}{} < 1) throw std::out_of_range(\"{name}: expected x >= 0 and n >= 1\"); return ::ac_detail::{prefix}integer_nth_root(static_cast<{target}>({}), static_cast<::u128>({})){suffix}; }}())",
                    ns[1], ns[0], ns[1]
                )
            });
        }
        if sieve {
            let number = self.expr(scope, &args[0], None, protected)?;
            if !number.ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の第1引数は整数にしてください"))
                        .at(args[0].site),
                );
            }
            let table_ty = vector(Type::named("i32"));
            if arity == 1 {
                return Ok(Value::new(
                    format!(
                        "::{name}(::ac_detail::checked_kuma_sieve_bound({}))",
                        number.code
                    ),
                    table_ty,
                ));
            }
            let prime = type_arg(scope)?;
            let mut guard = protected.clone();
            guard.extend(number.origins.iter().cloned());
            let table = self.expr(
                scope,
                &args[1],
                empty_array(&args[1]).then_some(&table_ty),
                &guard,
            )?;
            if !matches!(
                table.ty.name.as_str(),
                "vec" | "array" | "deque" | "window_row"
            ) || !table.ty.loop_element()?.is_integer()
            {
                return Err(Diagnostic::new(
                    "最小素因数表には添字で読める整数の列を使ってください",
                )
                .at(args[1].site));
            }
            let tag = if types.is_empty() {
                String::new()
            } else {
                format!(", std::type_identity<{}>{{}}", cpp(&prime)?)
            };
            return ordered_with_borrow(
                scope,
                &[snapshot(number)?, table],
                factor_type(prime),
                true,
                |ns| {
                    format!(
                        "::ac_detail::checked_kuma_sieve_factors({}, {}{tag})",
                        ns[0], ns[1]
                    )
                },
            );
        }
        let t = type_arg(scope)?;
        let element = cpp(&t)?;
        let default = factor_type(Type::named("i64"));
        if group {
            let mut values = args[..arity - 1]
                .iter()
                .map(|a| self.expr(scope, a, None, protected))
                .collect::<Result<Vec<_>>>()?;
            if values.iter().any(|v| !v.ty.is_integer()) {
                return Err(Diagnostic::new(format!(
                    "{name} の値と法は整数にしてください"
                )));
            }
            for v in &mut values {
                *v = snapshot(v.clone())?;
            }
            let src = &args[arity - 1];
            let factors = self.expr(scope, src, empty_array(src).then_some(&default), protected)?;
            values.push(factor_range(factors).map_err(|e| e.at(src.site))?);
            return ordered_with_borrow(scope, &values, t, true, |ns| {
                format!("::ac_detail::kuma_{name}<{element}>({})", ns.join(", "))
            });
        }
        let mut v = self.expr(
            scope,
            &args[0],
            (divisors && empty_array(&args[0])).then_some(&default),
            protected,
        )?;
        if matches!(v.ty.name.as_str(), "i128" | "u128") {
            v = Value::new(
                format!(
                    "::ac_detail::checked_kuma_prime_input({}, \"{name}\")",
                    v.code
                ),
                Type::named("u64"),
            );
        }
        if divisors {
            if !v.ty.is_integer() {
                v = factor_range(v).map_err(|e| e.at(args[0].site))?;
            }
            let result = if name == "divisors" { vector(t) } else { t };
            return Ok(Value::new(
                format!("::ac_detail::kuma_{name}<{element}>({})", v.code),
                result,
            ));
        }
        if !v.ty.is_integer() {
            return Err(Diagnostic::new(format!(
                "{name} の引数は整数にしてください"
            )));
        }
        if name == "is_prime" {
            return ordered(scope, &[v], Type::named("bool"), |ns| {
                format!("::is_prime({})", ns[0])
            });
        }
        if t.name == "u64" {
            return Ok(Value::new(
                format!("::prime_factorize({})", v.code),
                factor_type(t),
            ));
        }
        let prime_cast = if v.ty.name == "u64" {
            "::ac_detail::checked_ll(prime, \"prime_factorize\")"
        } else {
            "static_cast<long long>(prime)"
        };
        ordered(scope, &[v], factor_type(t), |ns| {
            format!(
                "([&]() {{ const auto factors = ::prime_factorize({}); std::vector<std::pair<long long, int>> result; result.reserve(factors.size()); for (const auto& [prime, exponent] : factors) result.emplace_back({prime_cast}, exponent); return result; }}())",
                ns[0]
            )
        })
    }
}
fn factor_type(prime: Type) -> Type {
    vector(Type::new("pair", vec![prime, Type::named("i32")]))
}
fn factor_range(mut v: Value) -> Result<Value> {
    let item = v
        .ty
        .loop_element()
        .ok()
        .filter(|t| {
            matches!(t.name.as_str(), "pair" | "tuple")
                && t.args.len() == 2
                && t.args.iter().all(Type::is_integer)
        })
        .ok_or_else(|| Diagnostic::new("因数表は (素因数, 指数) の整数の組の列にしてください"))?;
    if v.ty.name == "SortedList" {
        v.code = format!("({}).snapshot()", v.code);
        v.ty = vector(item);
    }
    Ok(v)
}
