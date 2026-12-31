//! The positional fallback evaluates operands left to right. Arity errors for
//! input and minmax precede that evaluation. An unknown API is reported last.
use super::{PositionalCall, unsupported_api};
use crate::{
    Diagnostic, Type, builtin,
    check::{self, Checker, Result, reads::ReadType},
    infer::Extrema,
    input, output, parse_type,
    program::Expr,
    range,
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

impl Checker<'_> {
    pub(super) fn explicit_numeric(scope: &mut Scope, name: &str, value: Value) -> Result<Value> {
        let (value, feature) = builtin::numeric_cast(scope, name, value)?;
        if let Some(feature) = feature {
            scope.effects.add(match feature {
                builtin::CastFeature::IntegralCast => "INTEGRAL_CAST",
                builtin::CastFeature::StockUnsignedCast => "STOCK_UNSIGNED_CAST",
            });
        }
        Ok(value)
    }

    pub(super) fn eager_call(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
        invalid_update: bool,
    ) -> Result<Value> {
        let PositionalCall {
            node: n,
            name,
            method,
            types,
        } = call;
        let args = n.args.as_slice();
        if !types.is_empty() && name != "input" {
            return Err(unsupported(name));
        }
        if !method && matches!(name, "popv" | "popb") && args.len() != 1 {
            return Err(Diagnostic::new(format!(
                "{name}(変更可能なコンテナ) と書いてください"
            )));
        }
        if !method && name == "minmax" && args.len() != 2 {
            return Err(Diagnostic::new(
                "minmax(a, b) には位置引数を2つ指定してください",
            ));
        }
        let types = types
            .iter()
            .map(|s| {
                if method {
                    parse_type(s)
                } else {
                    crate::annotation::parse_type_with_records(s, self.records.names())
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if name == "input" && !method {
            let base = input::base_type(&types, args.len(), hint, |record| {
                Ok(matches!(
                    self.read_type(scope, record)?,
                    ReadType::Fixed | ReadType::Stock
                ))
            })?;
            let dims = self.expression_values(scope, args, protected)?;
            let value = input::input_with_base(scope, self.options.filename, n.site, base, &dims)?;
            scope.effects.input(&types, &dims, &value.ty);
            return Ok(value);
        }
        let mut values = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let value = if i == 0 && method && matches!(name, "push" | "pop") {
                // Queue and heap probes precede both fallbacks.
                // pop also tests the SortedList receiver.
                let probes = if name == "pop" { 3 } else { 2 };
                self.receiver_with_probes(scope, n, arg, protected, probes)
            } else if i == 0 && method {
                self.receiver(scope, n, arg, protected)
            } else {
                self.expr(scope, arg, None, protected)
            }?;
            if i == 0
                && value.ty.name == "bitset"
                && let Some((method, _)) = check::bitset::method(n)
            {
                return self.fixed_bitset_method(scope, n, method, value, protected);
            }
            if i == 0
                && (value.ty.name == "list"
                    && (method && matches!(name, "front" | "back" | "pop_front")
                        || matches!(name, "popv" | "popb"))
                    || name == "popb" && matches!(value.ty.name.as_str(), "vec" | "string")
                    || matches!(name, "popv" | "popb") && value.ty.name == "deque")
            {
                return self.list_end(scope, n, &value, protected);
            }
            if i == 0 && method && name == "size" && value.ty.name == "coordinate_compressor" {
                return self.compressor_member(scope, n, value, protected);
            }
            if i == 0 && method && check::adaptors::handles(&value.ty.name) {
                return self.adaptor_method(scope, n, &value, protected);
            }
            if i == 0
                && method
                && name == "size"
                && matches!(value.ty.name.as_str(), "list" | "deque")
            {
                return check::linear::query(scope, n, &value);
            }
            values.push(value);
        }
        self.eager_builtin(scope, call, values, invalid_update)
    }

    fn eager_builtin(
        &mut self,
        scope: &mut Scope,
        call: PositionalCall<'_>,
        values: Vec<Value>,
        invalid_update: bool,
    ) -> Result<Value> {
        let PositionalCall {
            node: n,
            name,
            method,
            ..
        } = call;
        let args = n.args.as_slice();
        match name {
            _ if !method && output::alias_name(name) => output::output_alias(scope, name, &values),
            "discard_line" if !method && values.is_empty() => {
                Ok(Value::new("kuma_rt::discard_line()", Type::named("void")))
            }
            "fast_io" if !method => {
                if !values.is_empty() {
                    return Err(Diagnostic::new("fast_io は引数を取りません"));
                }
                crate::value::ordered(scope, &values, Type::named("bool"), |_| {
                    "(::fast_io)()".to_owned()
                })
            }
            "print" | "debug" if !method => self.write_values(scope, args, values, name == "debug"),
            "range" | "irange" if !method => range::integer_range(scope, name, &values),
            "size" if method && values.first().is_some_and(|v| v.ty.name == "aho_corasick") => {
                if values.len() != 1 {
                    return Err(check::automaton::invalid(name));
                }
                check::automaton::call(scope, name, &values)
            }
            "size"
                if method
                    && values.len() == 1
                    && matches!(
                        values[0].ty.name.as_str(),
                        "unordered_set" | "unordered_multiset" | "multiset"
                    ) =>
            {
                crate::value::ordered_with_borrow(scope, &values, Type::named("i64"), true, |ns| {
                    format!(
                        "([&]() {{ return static_cast<long long>({}.size()); }}())",
                        ns[0]
                    )
                })
            }
            "size" | "len" if values.len() == 1 => {
                self.checked_length(scope, name, &args[0], &values[0])
            }
            "sum" | "size" | "len" => builtin::reduction(scope, name, &values),
            "min" | "max" | "minmax" if !method && values.len() == 2 => {
                if name == "minmax" {
                    for (v, arg) in values.iter().zip(args) {
                        v.ty.owned(false).map_err(|e| e.at(arg.site))?;
                    }
                }
                let op = match name {
                    "min" => Extrema::Min,
                    "max" => Extrema::Max,
                    _ => Extrema::MinMax,
                };
                let pair = values.try_into().map_err(|_| unsupported(name))?;
                Value::extrema(scope, op, pair)
            }
            "i32" | "i64" | "i128" | "u32" | "u64" | "u128" | "ld" | "f64" | "double" | "ll"
            | "longlong" | "int" | "char"
                if !method && values.len() == 1 =>
            {
                let [value] = values.try_into().map_err(|_| unsupported(name))?;
                Self::explicit_numeric(scope, name, value)
            }
            // Reach this fallback only after checking every argument,
            // so a nested unresolved call retains its own location.
            _ if (!method
                && (self.unknown_free_call(scope, name)
                    || (matches!(name, "max" | "min") && values.len() != 1)))
                || invalid_update
                || (method && check::api_diagnostic::unknown_method(name))
                || (method
                    && values.first().is_some_and(|owner| {
                        owner.ty.name.starts_with("record:")
                            || (matches!(name, "push" | "pop") && owner.ty.name == "vec")
                            || matches!(name, "replace_all" | "partition_text" | "count_substr")
                    })) =>
            {
                for value in &values {
                    value.ty.owned(false)?;
                }
                Err(unsupported_api(name))
            }
            _ => Err(unsupported(name)),
        }
    }

    fn write_values(
        &self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        values: Vec<Value>,
        debug: bool,
    ) -> Result<Value> {
        let values = values
            .into_iter()
            .zip(args)
            .map(|(v, arg)| output::summary(scope, v, debug).map_err(|e| e.at(arg.site)))
            .collect::<Result<Vec<_>>>()?;
        if !debug
            && let [view] = values.as_slice()
            && view.ty.name == "windows_view"
        {
            let row = Type::new("window_row", view.ty.args.clone());
            if let Some(element) = output::numeric_window(&row) {
                let code = output::print_windows(scope, view, element, &[])?;
                scope.effects.print(&[Value::new("", row)]);
                return Ok(code);
            }
        }
        let value = output::write(
            scope,
            &values,
            self.options.optimize,
            args.iter().all(Expr::pure),
            debug,
        )?;
        scope.effects.uses_struct_format |=
            values.iter().any(|v| self.records.describes(&v.ty, debug));
        scope.effects.print(&values);
        Ok(value)
    }

    fn checked_length(
        &mut self,
        scope: &mut Scope,
        name: &str,
        arg: &Expr<'_>,
        value: &Value,
    ) -> Result<Value> {
        if let Some((original, predicate)) = value.filtered.as_deref() {
            let item = original
                .ty
                .args
                .first()
                .and_then(Type::cpp)
                .ok_or_else(|| unsupported(&original.ty.name))?;
            return check::dictionary::ordered_keys(
                scope,
                std::slice::from_ref(original),
                Type::named("i64"),
                true,
                |scope, names| {
                    let input = &names[0];
                    self.threshold_reduce(scope, arg, original, input, predicate)
                        .unwrap_or_else(|| {
                            format!("kuma_rt::count_matching<{item}>({input}, {predicate})")
                        })
                },
            );
        }
        // Preserve diagnostics and temporary numbering from checking the sort.
        if let Some(owner) = self.unordered_input(scope, arg, value) {
            self.facts.used_refinements = true;
            builtin::reduction(scope, name, &[owner])
        } else {
            builtin::reduction(scope, name, std::slice::from_ref(value))
        }
    }
}
