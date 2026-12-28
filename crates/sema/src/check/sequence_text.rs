//! Byte-based text operations and the checked trie/rolling-hash APIs.
use super::{
    Checker, Result,
    automaton::text,
    dispatch_graph::receiver_kind,
    graph::{cpp, vector},
    utility::snapshot,
};
use crate::{
    Diagnostic, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered, ordered_with_borrow, snapshots, unsupported},
};
use std::collections::BTreeSet;

// Storage methods and global byte helpers have overlapping names. Only
// route valid receiver/method pairs to the container implementation.
fn storage_method(scope: &Scope, node: &Expr<'_>, name: &str) -> bool {
    let Some(owner) = node.args.first() else {
        return false;
    };
    let kind = match owner.kind {
        E::TypedOptions {
            name: "rolling_hash",
            method: false,
            ..
        } if scope.find("rolling_hash").is_none() => Some("rolling_hash"),
        _ => receiver_kind(scope, owner),
    };
    match kind {
        Some("trie") => matches!(
            name,
            "clear"
                | "insert"
                | "erase"
                | "prefix_count"
                | "size"
                | "empty"
                | "contains"
                | "starts_with"
                | "count"
        ),
        Some("rolling_hash") => matches!(name, "size" | "whole" | "equal" | "get"),
        _ => false,
    }
}

pub(super) fn handles(scope: &Scope, n: &Expr<'_>) -> bool {
    let (E::Call { name, method, .. }
    | E::KeywordCall { name, method, .. }
    | E::TypedOptions { name, method, .. }) = n.kind
    else {
        return false;
    };
    if !method && scope.find(name).is_some() {
        return false;
    }
    if method && storage_method(scope, n, name) {
        return true;
    }
    match name {
        "length" | "is_palindrome" => method,
        "trie" | "rolling_hash" | "map_char" => !method,
        "prefix_function" | "z_function" | "kmp_search" | "to_upper" | "to_lower" | "ctoi"
        | "itoc" | "is_chars" | "eq_ignore_case" | "is_digits" | "is_hex_digits" | "is_even"
        | "is_odd" => true,
        _ => matches!(
            name,
            "is_digit"
                | "is_upper"
                | "is_lower"
                | "is_alpha"
                | "is_alnum"
                | "is_hex_digit"
                | "is_space"
        ),
    }
}
fn ascii(name: &str, c: &str) -> Option<String> {
    let digit = format!("'0' <= {c} && {c} <= '9'");
    let upper = format!("'A' <= {c} && {c} <= 'Z'");
    let lower = format!("'a' <= {c} && {c} <= 'z'");
    Some(match name {
        "is_digit" => digit,
        "is_upper" => upper,
        "is_lower" => lower,
        "is_alpha" => format!("({upper}) || ({lower})"),
        "is_alnum" => format!("({digit}) || ({upper}) || ({lower})"),
        "is_hex_digit" => {
            format!("({digit}) || ('A' <= {c} && {c} <= 'F') || ('a' <= {c} && {c} <= 'f')")
        }
        "is_space" => format!("{c} == ' ' || (9 <= {c} && {c} <= 13)"),
        _ => return None,
    })
}
impl Checker<'_> {
    pub(super) fn scalar_method(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let Some((arg, extras)) = node.args.split_first() else {
            return Err(unsupported(name));
        };
        let owner = self.expr(scope, arg, None, protected)?;
        owner.ty.owned(false)?;
        if matches!(node.kind, E::KeywordCall { .. } | E::TypedOptions { .. }) {
            return Err(Diagnostic::new(format!(
                "{name} の引数は位置指定で渡してください"
            )));
        }
        let (convert, result) = match (name, owner.ty.name.as_str()) {
            ("to_int" | "to_num", "char") => ("ctoi", "i32"),
            ("to_int" | "stoi", "string") => ("stoi", "i32"),
            ("to_ll" | "to_num" | "stoll", "string") => ("stoll", "i64"),
            ("to_f64" | "to_double", "string") => ("stod", "f64"),
            ("to_int", _) if owner.ty.is_number() => ("to_int", "i32"),
            ("to_ll", _) if owner.ty.is_number() => ("to_ll", "i64"),
            ("to_f64" | "to_double", _) if owner.ty.is_number() => ("to_f64", "f64"),
            ("to_string", _) if owner.ty.is_number() => ("to_string", "string"),
            _ => {
                return Err(
                    Diagnostic::new(format!("{} には {name} を使えません", owner.ty))
                        .with_code("KUMA_API"),
                );
            }
        };
        if extras.len() > usize::from(matches!(convert, "stoi" | "stoll")) {
            return Err(Diagnostic::new(format!(
                "{name} の引数の数を確認してください"
            )));
        }
        let mut values = vec![owner];
        if let Some(extra) = extras.first() {
            let base = self.expr(scope, extra, None, protected)?;
            if !base.ty.is_integer() {
                return Err(Diagnostic::new("基数には整数を指定してください").at(extra.site));
            }
            values.push(base);
        }
        ordered(scope, &values, Type::named(result), |ns| {
            let s = &ns[0];
            match convert {
                "to_int" => format!("kuma_rt::numeric_cast<int>({s})"),
                "to_ll" => format!("kuma_rt::numeric_cast<long long>({s})"),
                "to_f64" => format!("::kuma_rt::numeric_cast<double>({s})"),
                "stod" => format!("::kuma_rt::numeric_cast<double>(::std::stod({s}))"),
                "ctoi" => format!("::ctoi({s})"),
                "stoi" | "stoll" => {
                    let base = ns.get(1).map_or("10", String::as_str);
                    format!("std::{convert}({s}, nullptr, kuma_rt::checked_radix({base}))")
                }
                _ => format!("std::to_string({s})"),
            }
        })
    }

    pub(super) fn sequence_text(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (name, method, types, kwargs) = match &node.kind {
            E::Call {
                name,
                method,
                types,
            } => (*name, *method, types.as_slice(), false),
            E::KeywordCall { name, method, .. } => (*name, *method, &[][..], true),
            E::TypedOptions {
                name,
                method,
                types,
                ..
            } => (*name, *method, types.as_slice(), true),
            _ => return Err(unsupported("text call")),
        };
        let plain = types.is_empty() && !kwargs;
        let args = &node.args;
        if matches!(name, "length" | "is_palindrome") {
            if !plain || args.len() != 1 {
                return Err(Diagnostic::new(format!(
                    "文字列の {name}() は引数なしで呼び出してください"
                )));
            }
            let s = self.expr(scope, &args[0], None, protected)?;
            if s.ty.name != "string" {
                return Err(Diagnostic::new(format!(
                    "{name}() は文字列に使ってください"
                )));
            }
            if name == "length" {
                return ordered_with_borrow(scope, &[s], Type::named("i64"), true, |ns| {
                    format!("static_cast<long long>({}.size())", ns[0])
                });
            }
            return Ok(Value::new(
                format!(
                    "([](const std::string& text) {{ const auto n = text.size(); for (std::string::size_type i = 0; i < n / 2; ++i) if (text[i] != text[n - 1 - i]) return false; return true; }}(({})))",
                    s.code
                ),
                Type::named("bool"),
            ));
        }
        if name == "trie" {
            if !args.is_empty() || !plain {
                return Err(Diagnostic::new("trie() は引数を取りません"));
            }
            scope.effects.uses_text = true;
            return Ok(Value::new("::CheckedTrie()", Type::named("trie")));
        }
        if name == "rolling_hash" {
            let invalid = || Diagnostic::new("rolling_hash(s[, base]) と書いてください");
            let base = match &node.kind {
                E::KeywordCall { keywords, .. } => match keywords.as_slice() {
                    [("base", v)] if args.len() == 1 => Some(v),
                    _ => return Err(invalid()),
                },
                E::TypedOptions { keywords, .. }
                    if keywords.as_slice() != ["base"] || args.len() != 2 =>
                {
                    return Err(invalid());
                }
                _ => args.get(1),
            };
            if !(1..=2).contains(&args.len()) || types.len() > 1 {
                return Err(invalid());
            }
            let out = if let [raw] = types {
                let t = parse_type(raw)?;
                match t.name.as_str() {
                    "u64" => Type::new("rolling_hash", vec![t]),
                    "i64" => Type::named("rolling_hash"),
                    _ => {
                        return Err(Diagnostic::new(
                            "rolling_hash の型引数は i64 または u64 にしてください",
                        ));
                    }
                }
            } else {
                hint.filter(|t| t.name == "rolling_hash")
                    .cloned()
                    .unwrap_or_else(|| Type::named("rolling_hash"))
            };
            let data = self.expr(scope, &args[0], None, protected)?;
            let mut vs = vec![text(
                scope,
                &args[0],
                data,
                name,
                "std::numeric_limits<int>::max()",
            )?];
            if let Some(b) = base {
                let mut guard = protected.clone();
                guard.extend(vs[0].origins.iter().cloned());
                let val = self.expr(scope, b, None, &guard)?;
                if !val.ty.is_integer() {
                    return Err(Diagnostic::new("rolling_hash の底は整数にしてください").at(b.site));
                }
                vs.push(val);
            }
            let cpp = cpp(&out)?;
            return ordered_with_borrow(scope, &vs, out, true, |ns| {
                format!("{cpp}({})", ns.join(", "))
            });
        }
        if method && storage_method(scope, node, name) {
            return self.text_storage(scope, node, protected, name, plain);
        }
        if matches!(
            name,
            "prefix_function" | "z_function" | "kmp_search" | "map_char"
        ) {
            let arity = match name {
                "kmp_search" => 2,
                "map_char" => 3,
                _ => 1,
            };
            if !plain || args.len() != arity {
                return Err(Diagnostic::new(if name == "map_char" {
                    "map_char(c, from, to) と書いてください".to_string()
                } else {
                    format!("{name} のバイト列引数と options を確認してください")
                }));
            }
            let mut guard = protected.clone();
            let mut vs = Vec::new();
            for (i, arg) in args.iter().enumerate() {
                let v = self.expr(scope, arg, None, &guard)?;
                if name == "map_char" && i == 0 {
                    if v.ty.name != "char" {
                        return Err(Diagnostic::new(
                            "map_char の最初の引数には char を指定してください",
                        )
                        .at(arg.site));
                    }
                    vs.push(snapshot(v)?);
                } else {
                    let max = if name == "map_char" {
                        ""
                    } else {
                        "static_cast<::i128>(std::numeric_limits<int>::max()) + 1"
                    };
                    let t = text(scope, arg, v, name, max)?;
                    guard.extend(t.origins.iter().cloned());
                    vs.push(t);
                }
            }
            scope.effects.uses_text = true;
            let out = if name == "map_char" {
                Type::named("char")
            } else {
                vector(Type::named("i32"))
            };
            return ordered_with_borrow(scope, &vs, out, true, |ns| {
                let call = format!("::ac_detail::text::{name}({})", ns.join(", "));
                if name == "map_char" {
                    return call;
                }
                let check = ns
                    .iter()
                    .map(|n| {
                        format!(
                            "{n}.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())"
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" || ");
                format!(
                    "([&]() {{ if ({check}) throw std::length_error(\"{name}: string too long\"); return {call}; }}())"
                )
            });
        }
        if kwargs {
            return Err(super::math_call::keyword(scope, node));
        }
        let arity = if matches!(name, "eq_ignore_case" | "is_chars") {
            2
        } else {
            1
        };
        if args.len() != arity || !plain {
            return Err(Diagnostic::new(format!("{name} の引数を確認してください")));
        }
        let a = &args[0];
        let v = self.expr(scope, a, None, protected)?;
        let boolean = Type::named("bool");
        if matches!(name, "is_even" | "is_odd") {
            if !v.ty.is_integer() {
                return Err(Diagnostic::new(format!("{name} には整数を渡してください")));
            }
            return snapshots(scope, &[v], boolean, |ns| format!("::{name}({})", ns[0]));
        }
        if let Some(test) = ascii(name, "c") {
            if method && v.ty.name == "string" {
                return ordered_with_borrow(scope, &[v], boolean, true, |ns| {
                    format!(
                        "::is_chars({}, [](unsigned char c) {{ return {test}; }})",
                        ns[0]
                    )
                });
            }
            if v.ty.name != "char" {
                return Err(
                    Diagnostic::new(format!("{name} の入力は char にしてください")).at(a.site),
                );
            }
            return snapshots(scope, &[v], boolean, |ns| ascii(name, &ns[0]).unwrap());
        }
        let case = matches!(name, "to_upper" | "to_lower");
        if name == "ctoi" {
            if v.ty.name != "char" {
                return Err(Diagnostic::new("ctoi の入力は char にしてください").at(a.site));
            }
            if method {
                return ordered(scope, &[v], Type::named("i32"), |ns| {
                    format!("::ctoi({})", ns[0])
                });
            }
            return Ok(Value::new(
                format!("::ctoi({})", v.code),
                Type::named("i32"),
            ));
        }
        if name == "itoc" {
            if !v.ty.is_integer() {
                return Err(Diagnostic::new("itoc の入力は整数にしてください").at(a.site));
            }
            return ordered(scope, &[v], Type::named("char"), |ns| {
                let n = &ns[0];
                format!(
                    "([&]() {{ if ({n} < 0 || {n} > 9) throw std::invalid_argument(\"itoc: value must be in [0, 9]\"); return ::itoc(static_cast<int>({n})); }}())"
                )
            });
        }
        if case && v.ty.name == "char" {
            return Ok(Value::new(
                format!("::ac_detail::ascii::{name}({})", v.code),
                Type::named("char"),
            ));
        }
        if v.ty.name != "string" {
            let expected = if case {
                " char または文字列"
            } else {
                "文字列"
            };
            return Err(
                Diagnostic::new(format!("{name} の入力には{expected}を渡してください")).at(a.site),
            );
        }
        let mut guard = protected.clone();
        guard.extend(v.origins.iter().cloned());
        if name == "is_chars" {
            let p = &args[1];
            let arg = [Type::named("char")];
            let (code, out) = if self.is_local_arrow(scope, p) {
                self.arrow_callback(scope, p, &arg, &guard, false)?
            } else {
                if self.expr(scope, p, None, &guard)?.ty.name != "function" {
                    return Err(Diagnostic::new(
                        "is_chars の述語には1バイトを受け取る関数を渡してください",
                    )
                    .at(p.site));
                }
                self.named_callback(scope, p, &arg)?
            };
            if out != boolean {
                return Err(Diagnostic::new("is_chars の述語は bool を返してください").at(p.site));
            }
            return ordered_with_borrow(scope, &[v], boolean, true, |ns| {
                format!("::is_chars({}, {code})", ns[0])
            });
        }
        let mut values = vec![v];
        if name == "eq_ignore_case" {
            let b = self.expr(scope, &args[1], None, &guard)?;
            if b.ty.name != "string" {
                return Err(
                    Diagnostic::new("eq_ignore_case は2つの文字列を比較します").at(args[1].site)
                );
            }
            values.push(b);
        }
        ordered_with_borrow(
            scope,
            &values,
            if case { Type::named("string") } else { boolean },
            true,
            |ns| format!("::{name}({})", ns.join(", ")),
        )
    }

    fn text_storage(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        name: &str,
        plain: bool,
    ) -> Result<Value> {
        // The overload search visits the receiver once per earlier candidate.
        let probes = match name {
            "size" if receiver_kind(scope, &node.args[0]) == Some("trie") => 9,
            "size" => 10,
            "empty" => 4,
            "insert" | "erase" | "count" | "contains" | "clear" | "get" => 1,
            _ => 0,
        };
        let recv = self.receiver_with_probes(scope, node, &node.args[0], protected, probes)?;
        let trie = recv.ty.name == "trie";
        let arity = match name {
            "size" | "empty" | "clear" | "whole" => 0,
            "get" => 2,
            "equal" => 5,
            _ => 1,
        };
        if !plain || node.args.len() != arity + 1 {
            return Err(Diagnostic::new(format!(
                "{} の {name} の引数を確認してください",
                recv.ty.name
            )));
        }
        if trie && matches!(name, "insert" | "clear" | "erase") {
            recv.writable_in(scope, protected)?;
        }
        let mut guard = protected.clone();
        guard.extend(recv.origins.iter().cloned());
        let result = match name {
            "insert" | "clear" => Type::named("void"),
            "contains" | "empty" | "starts_with" | "erase" | "equal" => Type::named("bool"),
            "whole" | "get" => recv
                .ty
                .args
                .first()
                .cloned()
                .unwrap_or_else(|| Type::named("i64")),
            _ => Type::named("i32"),
        };
        let mut vs = vec![recv];
        for (i, a) in node.args[1..].iter().enumerate() {
            let v = self.expr(scope, a, None, &guard)?;
            vs.push(if trie {
                text(scope, a, v, &format!("trie.{name}"), "")?
            } else if name == "equal" && i == 2 {
                if v.ty.name != "rolling_hash" {
                    return Err(
                        Diagnostic::new("equal の比較先は rolling_hash にしてください").at(a.site),
                    );
                }
                guard.extend(v.origins.iter().cloned());
                v
            } else if matches!(v.ty.name.as_str(), "i32" | "i64") {
                Value::new(
                    format!("static_cast<long long>({})", v.code),
                    Type::named("i64"),
                )
            } else if v.ty.is_integer() {
                snapshot(v)?
            } else {
                return Err(Diagnostic::new("rolling_hash の端点は整数にしてください").at(a.site));
            });
        }
        ordered_with_borrow(scope, &vs, result, true, |ns| {
            let args = ns[1..]
                .iter()
                .zip(&vs[1..])
                .map(|(s, v)| match v.ty.name.as_str() {
                    "u32" | "u64" => format!("::kuma_rt::numeric_cast<long long>({s})"),
                    "i128" | "u128" => {
                        super::range_tables::wide_index(s, "rolling_hash", "interval")
                    }
                    _ => s.clone(),
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{}.{name}({args})", ns[0])
        })
    }
}
