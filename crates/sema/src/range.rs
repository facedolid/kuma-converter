//! Integer ranges with checked i64 bounds. Call after positional argument
//! resolution, before allocating a loop's pattern or item names.
use crate::{
    Diagnostic, Type,
    scope::Scope,
    value::{Value, ordered, unsupported},
};
use std::fmt::Write;

fn check_arguments(name: &str, args: &[Value]) -> Result<(), Diagnostic> {
    if !(1..=3).contains(&args.len()) {
        return Err(Diagnostic::new(format!(
            "{name}(stop)、{name}(start, stop[, step]) の形で使用してください"
        )));
    }
    if args.iter().any(|value| !value.ty.is_integer()) {
        return Err(Diagnostic::new(format!(
            "{name} の引数は整数にしてください"
        )));
    }
    Ok(())
}

fn narrow(value: &Value) -> bool {
    matches!(value.ty.name.as_str(), "i32" | "i64")
}

fn bound(value: &Value, code: &str) -> String {
    if narrow(value) {
        code.to_owned()
    } else {
        format!("::kuma_rt::range_bound({code})")
    }
}

/// Successful range expressions require INTEGER_RANGE and, when this is true,
/// STOCK_RANGE_BOUND. A directly lowered loop has its own feature flag.
pub fn needs_range_bound(name: &str, args: &[Value]) -> bool {
    name != "irange" || args.iter().any(|arg| !narrow(arg))
}

/// The visitor resolves a shadowed irange as a regular call before this point.
pub fn integer_range(scope: &mut Scope, name: &str, args: &[Value]) -> Result<Value, Diagnostic> {
    if !matches!(name, "range" | ".." | "irange") {
        return Err(unsupported(name));
    }
    check_arguments(name, args)?;
    scope.effects.add("INTEGER_RANGE");
    if needs_range_bound(name, args) {
        scope.effects.add("STOCK_RANGE_BOUND");
    }
    let ty = Type::named("range");
    if name == "irange" {
        // Check bounds only after taking a snapshot of every argument.
        return ordered(scope, args, ty, |names| {
            let bounds = args
                .iter()
                .zip(names)
                .map(|(value, code)| bound(value, code))
                .collect::<Vec<_>>();
            format!("kuma_rt::range({})", bounds.join(", "))
        });
    }
    let bounds = args
        .iter()
        .map(|arg| format!("::kuma_rt::range_bound({})", arg.code))
        .collect::<Vec<_>>();
    Ok(Value::new(
        format!("::kuma_rt::range_args({{{}}})", bounds.join(", ")),
        ty,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RangeLoop {
    /// Emit in the scope surrounding the loop, before the header.
    pub setup: String,
    pub head: String,
    /// Use to initialize a separate loop binding at the top of every iteration.
    pub item: String,
    pub stock_range_bound: bool,
}

const ZERO_STEP: &str = r#"throw ::std::runtime_error("range step must not be zero")"#;

/// None means fall back to general expression lowering. Only pass plain calls
/// without keyword, pointer, or explicit type arguments, or a binary '..'.
pub fn compact_range_loop(
    scope: &mut Scope,
    name: &str,
    args: &[Value],
    snapshot: bool,
) -> Result<Option<RangeLoop>, Diagnostic> {
    if !scope.compact_names() {
        return Ok(None);
    }
    let candidate = match name {
        ".." => args.len() == 2,
        "range" => (1..=3).contains(&args.len()),
        "irange" => (1..=3).contains(&args.len()) && scope.find("irange").is_none(),
        _ => false,
    };
    if !candidate {
        return Ok(None);
    }
    check_arguments(name, args)?;
    let stock_range_bound = args.iter().any(|arg| !narrow(arg));
    if stock_range_bound {
        scope.effects.add("STOCK_RANGE_BOUND");
    }
    let save_args = stock_range_bound && name == "irange" && args.len() > 1;
    let mut setup = String::new();
    let mut bounds = Vec::with_capacity(args.len());
    for value in args {
        if save_args {
            let arg = scope.fresh("range_arg");
            let ty = value
                .ty
                .cpp()
                .ok_or_else(|| unsupported(&value.ty.to_string()))?;
            writeln!(setup, "{ty} {arg} = {};", value.code).unwrap();
            bounds.push(bound(value, &arg));
        } else {
            bounds.push(bound(value, &value.code));
        }
    }
    if snapshot {
        for expr in &mut bounds {
            let saved = scope.fresh("range_bound");
            writeln!(setup, "const long long {saved} = {expr};").unwrap();
            *expr = saved;
        }
        if let [_, _, step] = bounds.as_slice() {
            writeln!(setup, "if ({step} == 0) {ZERO_STEP};").unwrap();
        }
    }
    let index = scope.fresh("cursor");
    let limit = scope.fresh("limit");
    let (head, item) = if let [first, last, step] = bounds.as_slice() {
        // The final addition can overshoot either signed 64-bit endpoint.
        let stride = scope.fresh("step");
        let mut descending = format!("{index} > {limit}");
        if !snapshot {
            descending = format!("{stride} < 0 ? {descending} : {ZERO_STEP}");
        }
        let head = format!(
            "for (__int128 {index} = ({first}), {limit} = ({last}), {stride} = ({step}); ({stride} > 0 ? {index} < {limit} : {descending}); {index} += {stride})"
        );
        (head, format!("static_cast<long long>({index})"))
    } else {
        let (first, last) = if bounds.len() == 1 {
            ("0", &bounds[0])
        } else {
            (bounds[0].as_str(), &bounds[1])
        };
        let head = format!(
            "for (long long {index} = ({first}), {limit} = ({last}); {index} < {limit}; ++{index})"
        );
        (head, index)
    };
    Ok(Some(RangeLoop {
        setup,
        head,
        item,
        stock_range_bound,
    }))
}
