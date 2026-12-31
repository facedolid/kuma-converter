//! C++ owns lookup within a recognized construct. Only substitute a span
//! which resolves to a Kuma binding or a checked Kuma stream operand.
use super::{Checker, Context, Result, native};
use crate::{Diagnostic, Location, Type, scope::Scope, value::Value};
use kuma_syntax::cpp23::{Form, Fragment, OPAQUE_TYPE};
use std::fmt::Write;

pub(super) fn definition(part: &Fragment) -> String {
    let mut code = part.code().to_owned();
    // Offsets are for the original definition. Resolve right to left so
    // that earlier tokens retain their original source ranges.
    for span in part.field_types().iter().rev() {
        if let Ok(ty) = crate::parse_type(&part.code()[span.clone()])
            && let Some(cpp) = ty.cpp()
        {
            code.replace_range(span.clone(), &cpp);
        }
    }
    code.push(';');
    code
}

impl Checker<'_> {
    pub(super) fn cpp23(
        &mut self,
        scope: &mut Scope,
        part: &Fragment,
        args: &[crate::program::Expr<'_>],
        ctx: &Context,
        top: bool,
    ) -> Result<String> {
        if part.form() == Form::Definition {
            if !top {
                return Err(Diagnostic::new(
                    "C++の関数や名前空間の定義はトップレベルに置いてください",
                )
                .with_code("KUMA_V2_CPP"));
            }
            return Ok(String::new());
        }
        // Only a Kuma view needs staging. For ordinary named inputs, the
        // original references still go through the native transfer checks.
        if part.form() == Form::PushRange
            && let [(_, Some(owner)), (_, source)] = part.references()
            && scope
                .find(&owner.text)
                .is_some_and(|s| s.ty.name == OPAQUE_TYPE)
        {
            let named;
            let operand = match (args, source) {
                ([arg], None) => Some(arg),
                ([], Some(t))
                    if scope.find(&t.text).is_some_and(|s| {
                        matches!(
                            s.ty.name.as_str(),
                            "enumerate_view" | "zip_view" | "product_view"
                        )
                    }) =>
                {
                    named = crate::program::Expr {
                        site: Location::token(t.line, t.column, &t.text),
                        kind: crate::program::ExprKind::Name(&t.text),
                        args: Vec::new(),
                    };
                    Some(&named)
                }
                _ => None,
            };
            if let Some(arg) = operand {
                let receiver = Value::name(scope, &owner.text)?;
                scope.record_use(
                    &owner.text,
                    Location::token(owner.line, owner.column, &owner.text),
                );
                let call = self.adaptor_range(scope, arg, &receiver, &ctx.protected)?;
                return Ok(format!("{};", call.code));
            }
        }
        let mut code = String::new();
        let declare = |scope: &mut Scope| -> Result<()> {
            for token in part.declarations() {
                let name = &token.text;
                let site = Location::token(token.line, token.column, name);
                scope
                    .at_site(site, |scope| {
                        let (ty, readonly) = if let Some((ty, readonly)) = part.binding_type() {
                            (crate::parse_type(ty)?, readonly)
                        } else {
                            (Type::named(OPAQUE_TYPE), false)
                        };
                        let sym = if part.form() == Form::Inferred {
                            scope.bind(name, ty)?
                        } else {
                            scope.bind_native(name, ty)?
                        };
                        sym.readonly = readonly;
                        sym.code.clone_from(name);
                        Ok(())
                    })
                    .map_err(|e: Diagnostic| e.at(site))?;
            }
            Ok(())
        };
        // The range expression refers to the enclosing scope, e.g.
        // for (int x : x). Likewise := evaluates its right-hand side first.
        if !part.declare_after_expression() {
            declare(scope)?;
        }
        let invalid =
            || Diagnostic::new("C++式の位置と引数が一致しません").with_code("KUMA_V2_CPP");
        let mut body = String::new();
        let mut cursor = 0;
        let mut args = args.iter();
        let mut values = Vec::new();
        let mut runtime_array = false;
        let mut commas = part.separators().iter().copied().peekable();
        let mut copy_until = |stop: usize, body: &mut String, cursor: &mut usize| -> Result<()> {
            while commas.peek().is_some_and(|&at| at < stop) {
                let at = commas.next().unwrap();
                body.push_str(part.code().get(*cursor..at).ok_or_else(invalid)?);
                *cursor = at + 1;
                values.push(std::mem::take(body));
            }
            body.push_str(part.code().get(*cursor..stop).ok_or_else(invalid)?);
            Ok(())
        };
        for (range, token) in part.references() {
            copy_until(range.start, &mut body, &mut cursor)?;
            cursor = range.end;
            let Some(token) = token else {
                let arg = args.next().ok_or_else(invalid)?;
                let operand = self.expr(scope, arg, None, &ctx.protected)?;
                write!(body, "({})", operand.code).unwrap();
                continue;
            };
            let name = &token.text;
            let site = Location::token(token.line, token.column, name);
            if part.declarations().contains(token) {
                body.push_str(name);
                continue;
            }
            let Some(sym) = scope.find(name) else {
                if range.start == 0 && part.answer_call() {
                    body.push_str("([]<class T>(T x) requires ::std::is_arithmetic_v<T> { return (::YN)(x); })");
                } else {
                    body.push_str(name);
                }
                continue;
            };
            if sym.ty.name == OPAQUE_TYPE {
                scope.record_use(name, site);
                body.push_str(name);
                continue;
            }
            if sym.ty.name == "function" {
                body.push_str(self.native_callback(scope, name, site)?);
                scope.record_use(name, site);
                continue;
            }
            let value = Value::name(scope, name).map_err(|e| e.at(site))?;
            if !native::transferable(&sym.ty) || !value.lvalue {
                return Err(
                    Diagnostic::new("この型はC++の省略記法から直接参照できません")
                        .with_code("KUMA_V2_CPP")
                        .at(site),
                );
            }
            if !value.readonly
                && matches!(value.ty.name.as_str(), "i32" | "u32" | "i64" | "u64")
                && let Some(bound) = part.scalar_bound(token)
            {
                // Evaluate once before allocating. Clang supports GNU VLAs
                // but rejects an initializer on the declaration, so assign
                // every scalar its value-initialized value before any use.
                let ty = &bound.element;
                write!(body, "([](auto count) {{ if (count <= 0 || static_cast<unsigned long long>(count) > (::std::numeric_limits<::std::ptrdiff_t>::max)() / sizeof({ty})) throw ::std::length_error(\"Kuma: invalid array bound\"); return count; }})({})",value.code).unwrap();
                let item = scope.fresh("array_item");
                write!(
                    body,
                    "]; for (auto& {item} : {}) {{ {item} = {{}}; }}",
                    bound.array
                )
                .unwrap();
                // The recognizer permits only ']' and optional '{}' here.
                // Replace this suffix and its constant-bound assertion only.
                cursor = bound.after.unwrap_or(part.code().len());
                runtime_array |= bound.after.is_none();
            } else if value.readonly && !part.bare_name(token) {
                // A compact range or conditional ends in a single ':'.
                // Keep it separate from the leading global qualifier.
                if body.ends_with(':') {
                    body.push(' ');
                }
                write!(body, "::std::as_const({})", value.code).unwrap();
            } else {
                if !value.readonly {
                    value
                        .writable_in(scope, &ctx.protected)
                        .map_err(|e| e.at(site))?;
                }
                body.push_str(&value.code);
            }
            scope.record_use(name, site);
        }
        copy_until(part.code().len(), &mut body, &mut cursor)?;
        if part.declare_after_expression() {
            declare(scope)?;
        }
        if args.len() != part.options().len() {
            return Err(invalid());
        }
        match part.form() {
            Form::Print | Form::Println => {
                code.push_str("{ ");
                values.push(body);
                scope.effects.print_kinds.insert("cpp23_argument".into());
                // A tuple of forwarding references would observe later
                // mutations before copying earlier arguments. Materialize
                // each value in a separate statement before the options.
                if values.len() > 1 || !part.options().is_empty() {
                    for expr in &mut values {
                        let name = scope.fresh("print_arg");
                        write!(code, "auto {name} = ::kuma_gen_print_arg(({expr})); ").unwrap();
                        *expr = name;
                    }
                } else {
                    values[0] = format!("::kuma_gen_print_arg(({}))", values[0]);
                }
                let values = values.join(", ");
                if part.form() == Form::Print {
                    scope.effects.add("STOCK_PRINT");
                    scope.effects.add("STOCK_TUPLE_PRINT");
                    scope.effects.add("STOCK_MATRIX_PRINT");
                    scope.effects.print_kinds.insert("vec".into());
                    let options = scope.fresh("options");
                    write!(code, "kuma_rt::PrintOptions {options}; ").unwrap();
                    for (key, arg) in part.options().iter().zip(args) {
                        let ty = Type::named(if key.text == "flush" {
                            "bool"
                        } else {
                            "string"
                        });
                        let value = self
                            .expr(scope, arg, Some(&ty), &ctx.protected)?
                            .convert(&ty, crate::infer::Context::Implicit)
                            .map_err(|e| e.at(arg.site))?;
                        write!(code, "{options}.{} = {}; ", key.text, value.code).unwrap();
                    }
                    write!(code, "kuma_rt::print({options}, {values});").unwrap();
                } else {
                    for kind in ["println", "pair", "tuple"] {
                        scope.effects.print_kinds.insert(format!("stream:{kind}"));
                    }
                    write!(code, "(kuma_gen_stream::emit_println)({values});").unwrap();
                }
                code.push_str(" }");
            }
            Form::Return => {
                if let Some(sig) = &ctx.function {
                    let result = sig.result.as_ref().and_then(Type::cpp).ok_or_else(|| {
                        Diagnostic::new("C++の式を返す関数には戻り値の型を指定してください")
                            .with_code("KUMA_V2_CPP")
                    })?;
                    write!(code,"static_assert(::std::is_same_v<::std::remove_cvref_t<decltype(({body}))>, {result}>); ").unwrap();
                } else {
                    write!(code,"static_assert(::std::is_integral_v<::std::remove_cvref_t<decltype(({body}))>>); ").unwrap();
                }
                write!(code, "return {body};").unwrap();
            }
            Form::Integer => {
                // Deduction by value also accepts a bit-field. Use the same
                // integer-only assertion and checked narrowing as Kuma ranges.
                scope.effects.add("STOCK_RANGE_BOUND");
                write!(code, "::kuma_rt::range_bound(({body}))").unwrap();
            }
            Form::Inferred => {
                let name = &part.declarations().first().ok_or_else(invalid)?.text;
                write!(code, "auto {name} = {body};").unwrap();
            }
            Form::If | Form::Loop => code.push_str(&body),
            Form::Statement | Form::PushRange => {
                write!(code, "{body};").unwrap();
                if !runtime_array {
                    code.push_str(&part.array_checks());
                }
            }
            Form::Definition => unreachable!(),
        }
        Ok(code)
    }
}
