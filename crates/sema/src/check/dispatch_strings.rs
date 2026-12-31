//! String construction, substring and comparison share the checked subview
//! contract. Bind position and count before any later argument mutates them.
use super::{
    Checker, Result, dictionary::ordered_keys, linear, utility::snapshot, vector::element_cast,
};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots},
};
use std::collections::BTreeSet;

pub(super) fn handles(name: &str, method: bool) -> bool {
    matches!(
        (name, method),
        ("string" | "str", false)
            | (
                "substr" | "compare" | "pad_start" | "pad_end" | "zfill",
                true
            )
    )
}

fn subview(scope: &mut Scope, name: &str, names: &[String], values: &[Value]) -> String {
    let owner = &names[0];
    let view = format!("std::string_view({owner})");
    let Some(start) = names.get(1) else {
        return view;
    };
    let checked = format!(
        "::kuma_rt::checked_vector_index({start}, {owner}.size(), true, \"{name}: position out of range\")"
    );
    let Some(count) = names.get(2) else {
        return format!("{view}.substr({checked})");
    };
    let pos = scope.fresh("position");
    let (guard, length) = string_count(name, count, &values[2].ty);
    format!(
        "([&]() {{ const auto {pos} = {checked}; {guard}return {view}.substr({pos}, {length}); }}())"
    )
}

fn string_count(name: &str, count: &str, ty: &Type) -> (String, String) {
    let guard = if matches!(ty.name.as_str(), "u32" | "u64" | "u128") {
        String::new()
    } else {
        format!("if ({count} < 0) throw std::out_of_range(\"{name}: negative count\"); ")
    };
    (
        guard,
        format!("static_cast<std::size_t>(std::min<::u128>({count}, std::string_view::npos))"),
    )
}

impl Checker<'_> {
    pub(super) fn string_position_edit(
        &mut self,
        scope: &mut Scope,
        name: &str,
        receiver: Value,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let replacing = name == "replace";
        let source = if replacing { 3 } else { 2 };
        let arity = match name {
            "erase" => 0..=2,
            "insert" => 2..=4,
            _ => 3..=5,
        };
        if !arity.contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "文字列の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let mut guarded = protected.clone();
        guarded.extend(receiver.origins.iter().cloned());
        let mut values = vec![receiver];
        for arg in args {
            let mut value = self.expr(scope, arg, None, &guarded)?;
            if value.ty.name == "string" {
                guarded.extend(value.origins.iter().cloned());
            } else if value.ty.is_integer() {
                value = snapshot(value)?;
            }
            values.push(value);
        }
        if !args.is_empty() {
            if !values[1].ty.is_integer() {
                return Err(
                    Diagnostic::new(format!("{name} の位置には整数を指定してください"))
                        .at(args[0].site),
                );
            }
            scope.effects.add("STOCK_VECTOR_INDEX");
        }
        if (replacing || name == "erase" && args.len() == 2) && !values[2].ty.is_integer() {
            return Err(
                Diagnostic::new(format!("{name} の長さには整数を指定してください"))
                    .at(args[1].site),
            );
        }
        let repeated = values.len() == source + 2
            && values[source].ty.is_integer()
            && values[source + 1].ty.name == "char";
        if name != "erase"
            && !repeated
            && (values[source].ty.name != "string"
                || values[source + 1..].iter().any(|v| !v.ty.is_integer()))
        {
            return Err(Diagnostic::new(format!(
                "{name} の追加内容には文字列と必要ならその範囲、または個数と char を指定してください"
            )));
        }
        ordered_keys(scope, &values, Type::named("void"), true, |scope, ns| {
            let owner = &ns[0];
            if ns.len() == 1 {
                return format!("{owner}.clear()");
            }
            let checked = format!(
                "::kuma_rt::checked_vector_index({}, {owner}.size(), true, \"{name}: position out of range\")",
                ns[1]
            );
            if ns.len() == 2 {
                return format!("{owner}.erase({checked})");
            }
            let mut destination = scope.fresh("position");
            let mut body = format!("const auto {destination} = {checked}; ");
            let mut capacity = format!("{owner}.max_size() - {owner}.size()");
            if name == "erase" || replacing {
                let (guard, length) = string_count(name, &ns[2], &values[2].ty);
                if name == "erase" {
                    return format!(
                        "([&]() {{ {body}{guard}{owner}.erase({destination}, {length}); }}())"
                    );
                }
                let removed = scope.fresh("removed");
                body.push_str(&format!("{guard}const auto {removed} = std::min({length}, {owner}.size() - {destination}); "));
                capacity.push_str(&format!(" + {removed}"));
                destination.push_str(&format!(", {removed}"));
            }
            let payload = if repeated {
                format!(
                    "::kuma_rt::checked_vector_index({}, {capacity}, true, \"{name}: count out of range\"), {}",
                    ns[source],
                    ns[source + 1]
                )
            } else {
                subview(scope, name, &ns[source..], &values[source..])
            };
            format!("([&]() {{ {body}{owner}.{name}({destination}, {payload}); }}())")
        })
    }

    pub(super) fn string_append_or_assign(
        &mut self,
        scope: &mut Scope,
        name: &str,
        receiver: Value,
        args: &[Expr<'_>],
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !(1..=3).contains(&args.len()) {
            return Err(Diagnostic::new(format!(
                "文字列の {name} の引数を確認してください"
            )));
        }
        receiver.writable_in(scope, protected)?;
        let mut guard = protected.clone();
        guard.extend(receiver.origins.iter().cloned());
        let first = self.expr(scope, &args[0], None, &guard)?;
        if first.ty.name == "string" {
            guard.extend(first.origins.iter().cloned());
        }
        let mut tail = args[1..]
            .iter()
            .map(|a| self.expr(scope, a, None, &guard))
            .collect::<Result<Vec<_>>>()?;
        let void = Type::named("void");
        let append = name == "append";
        if append && first.ty.name == "char" && tail.is_empty() {
            return ordered_keys(scope, &[receiver, first], void, true, |_, ns| {
                format!("{}.push_back({})", ns[0], ns[1])
            });
        }
        if first.ty.is_integer() && tail.len() == 1 && tail[0].ty.name == "char" {
            scope.effects.add("STOCK_VECTOR_INDEX");
            let values = [receiver, snapshot(first)?, tail.remove(0)];
            return ordered_keys(scope, &values, void, true, |_, ns| {
                let owner = &ns[0];
                let (capacity, reason) = if append {
                    (
                        format!("{owner}.max_size() - {owner}.size()"),
                        "append: count out of range",
                    )
                } else {
                    (
                        format!("{owner}.max_size()"),
                        "assign: size must be in 0..max_size",
                    )
                };
                let count = format!(
                    "::kuma_rt::checked_vector_index({}, {capacity}, true, \"{reason}\")",
                    ns[1]
                );
                if append {
                    format!("{owner}.append({count}, {})", ns[2])
                } else {
                    format!("{owner} = std::string({count}, {})", ns[2])
                }
            });
        }
        if first.ty.name != "string" || tail.iter().any(|v| !v.ty.is_integer()) {
            return Err(Diagnostic::new(format!(
                "s.{name}(文字列[, 位置[, 長さ]]) または s.{name}(個数, char) と書いてください"
            )));
        }
        let mut values = vec![receiver, first];
        for bound in tail {
            scope.effects.add("STOCK_VECTOR_INDEX");
            values.push(snapshot(bound)?);
        }
        ordered_keys(scope, &values, void, true, |scope, ns| {
            let view = subview(scope, name, &ns[1..], &values[1..]);
            format!("{}.{name}({view})", ns[0])
        })
    }

    // Keep the constant expression intact. The target compiler checks
    // narrowing against the actual signedness of its plain char type.
    pub(in crate::check) fn braced_character(value: Value) -> Result<Value> {
        let code = value
            .integer
            .ok_or_else(|| Diagnostic::new("文字コードに整数定数を指定してください"))?;
        if i8::try_from(code).is_err() && u8::try_from(code).is_err() {
            return Err(Diagnostic::new("文字コードが1バイトに収まりません"));
        }
        Ok(Value::new(
            format!("char{{{}}}", value.code),
            Type::named("char"),
        ))
    }

    pub(super) fn string_list(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let string = Type::named("string");
        let ch = Type::named("char");
        let single = node.args.len() == 1;
        let standard = matches!(node.kind, E::StandardInit { .. });
        let mut values = Vec::new();
        for arg in &node.args {
            let v = self.expr(
                scope,
                arg,
                Some(if single { &string } else { &ch }),
                protected,
            )?;
            if single && v.ty == string {
                if matches!(node.kind, E::DirectInit { .. }) {
                    return Ok(v);
                }
                return Ok(Value::new(format!("std::string({})", v.code), string));
            }
            if standard && values.is_empty() && v.ty == string && node.args.len() <= 3 {
                return self.string_slice_args(scope, node, "string", protected, Some(v));
            }
            if standard && v.ty.is_integer() && v.integer.is_some() {
                // initializer_list<char> wins over the fill constructor.
                values.push(Self::braced_character(v).map_err(|e| e.at(arg.site))?);
                continue;
            }
            if v.ty != ch {
                return Err(Diagnostic::new(
                    "文字列の波括弧には文字列1つか char の列を指定してください。繰り返しには (個数, char) を使います",
                ).at(arg.site));
            }
            values.push(v);
        }
        snapshots(scope, &values, string, |args| {
            format!("std::string{{{}}}", args.join(", "))
        })
    }

    pub(super) fn string_slice(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        plain: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let name = if name == "str" { "string" } else { name };
        let args = &node.args;
        let size = args.len();
        let string = Type::named("string");
        if matches!(name, "zfill" | "pad_start" | "pad_end") {
            if !plain || !(2..=if name == "zfill" { 2 } else { 3 }).contains(&size) {
                return Err(Diagnostic::new(format!(
                    "{name} の引数の数を確認してください"
                )));
            }
            let receiver = self.expr(scope, &args[0], None, protected)?;
            if receiver.ty != string {
                return Err(
                    Diagnostic::new(format!("{} には {name} を使えません", receiver.ty))
                        .with_code("KUMA_API"),
                );
            }
            let width = self.expr(scope, &args[1], None, protected)?;
            if !width.ty.is_integer() {
                return Err(Diagnostic::new("幅には整数を指定してください").at(args[1].site));
            }
            let mut values = vec![receiver, width];
            if let Some(arg) = args.get(2) {
                let fill = self.expr(scope, arg, None, protected)?;
                if fill.ty.name != "char" {
                    return Err(
                        Diagnostic::new("埋め文字には char を指定してください").at(arg.site)
                    );
                }
                values.push(fill);
            }
            return snapshots(scope, &values, string, |ns| {
                let (side, default) = match name {
                    "zfill" => ("ZFill", "'0'"),
                    "pad_start" => ("Start", "' '"),
                    _ => ("End", "' '"),
                };
                let fill = ns.get(2).map(String::as_str).unwrap_or(default);
                format!(
                    "kuma_rt::string_pad({}, {}, {fill}, kuma_rt::StringPadSide::{side})",
                    ns[0], ns[1]
                )
            });
        }
        let compare = name == "compare";
        if name == "string" {
            if !plain || size > 3 {
                return Err(Diagnostic::new(
                    "string([文字列[, 位置[, 長さ]]]) または string(個数, char) と書いてください",
                ));
            }
            if size == 0 {
                return Ok(Value::new("std::string{}", string));
            }
        }
        if !plain
            || if compare {
                !matches!(size, 2 | 4..=6)
            } else {
                !(1..=3).contains(&size)
            }
        {
            return Err(Diagnostic::new(format!(
                "文字列の {name} の引数を確認してください"
            )));
        }
        self.string_slice_args(scope, node, name, protected, None)
    }

    // A qualified braced initializer has already evaluated the first
    // argument to distinguish a character list from a substring.
    fn string_slice_args(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
        mut first: Option<Value>,
    ) -> Result<Value> {
        let string = Type::named("string");
        let args = &node.args;
        let size = args.len();
        let compare = name == "compare";
        let split = if !compare {
            size
        } else if size == 2 {
            1
        } else {
            3
        };
        let mut guarded = protected.clone();
        let mut values = Vec::with_capacity(size);
        for (index, arg) in args.iter().enumerate() {
            let val = match first.take() {
                Some(value) => value,
                None => self.expr(scope, arg, None, &guarded)?,
            };
            if index == 0 && name == "string" && size == 2 && val.ty.is_integer() {
                let arg = &args[1];
                let ch = Type::named("char");
                let fill = self.expr(scope, arg, Some(&ch), protected)?;
                fill.ty.owned(false).map_err(|e| e.at(arg.site))?;
                let fill = element_cast(scope, fill, &ch).map_err(|e| e.at(arg.site))?;
                return linear::counted(scope, &[val, fill], string);
            }
            if index == 0 || index == split {
                if val.ty != string {
                    return Err(
                        Diagnostic::new(format!("{name} には文字列を指定してください"))
                            .at(arg.site),
                    );
                }
                guarded.extend(val.origins.iter().cloned());
                values.push(val);
            } else {
                if !val.ty.is_integer() {
                    return Err(Diagnostic::new(format!(
                        "{name} の位置と長さは整数にしてください"
                    ))
                    .at(arg.site));
                }
                scope.effects.add("STOCK_VECTOR_INDEX");
                values.push(snapshot(val)?);
            }
        }
        let ty = if compare { Type::named("i32") } else { string };
        ordered_keys(scope, &values, ty, true, |scope, ns| {
            let left = subview(scope, name, &ns[..split], &values[..split]);
            if compare {
                let right = subview(scope, name, &ns[split..], &values[split..]);
                format!("{left}.compare({right})")
            } else {
                format!("std::string({left})")
            }
        })
    }
}
