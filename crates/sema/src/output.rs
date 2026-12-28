//! Positional print after resolving builtin names and checking the operands.
use crate::{
    Diagnostic, Type,
    scope::Scope,
    value::{Value, ordered_with_borrow, quote, unsupported},
};

fn contains(ty: &Type, name: &str) -> bool {
    ty.name == name || ty.args.iter().any(|t| contains(t, name))
}

pub(crate) fn numeric_window(ty: &Type) -> Option<&Type> {
    let ("window_row", [source]) = (ty.name.as_str(), ty.args.as_slice()) else {
        return None;
    };
    let ("vec", [item]) = (source.name.as_str(), source.args.as_slice()) else {
        return None;
    };
    item.is_numeric().then_some(item)
}

fn supported(ty: &Type) -> bool {
    ty.is_numeric()
        || (matches!(
            ty.name.as_str(),
            "array" | "Point" | "matrix" | "SortedList"
        ) && ty.args.first().is_some_and(supported))
        || matches!(ty.name.as_str(), "grid_bounds_result" | "prefix2d")
        || ty.name.starts_with("record:")
        || matches!(
            ty.name.as_str(),
            "char" | "string" | "bool" | "bitset" | "dynamic_bitset"
        )
        || (matches!(
            ty.name.as_str(),
            "vec"
                | "set"
                | "multiset"
                | "list"
                | "deque"
                | "pair"
                | "tuple"
                | "optional"
                | "dict"
                | "queue"
                | "stack"
                | "min_heap"
                | "max_heap"
                | "setpq"
                | "multimap"
                | "unordered_map"
                | "unordered_multimap"
                | "unordered_set"
                | "unordered_multiset"
        ) && ty.args.iter().all(supported))
}

pub(crate) fn check(ty: &Type, debug: bool) -> Result<(), Diagnostic> {
    check_output(ty, debug, false)
}

fn check_output(ty: &Type, debug: bool, alias: bool) -> Result<(), Diagnostic> {
    ty.owned(false)?;
    if matches!(
        ty.name.as_str(),
        "combination_indices_view" | "combinations_view"
    ) {
        return Err(
            Diagnostic::new("組合せは for で1行ずつ取り出して出力してください")
                .with_code("KUMA_API"),
        );
    }
    if !debug && numeric_window(ty).is_some()
        || (ty.name == "window_row" && ty.args.first().is_some_and(|t| t.name == "string"))
    {
        return Ok(());
    }
    if contains(ty, "window_row") || contains(ty, "windows_view") {
        return Err(Diagnostic::new(
            "windows の結果は直接出力できません。for や添字で要素を取り出してください",
        ));
    }
    for mint in [
        "mint998244353",
        "mint1000000007",
        "modint",
        "dynamic_modint",
        "atcoder::modint",
        "atcoder::dynamic_modint",
    ] {
        if ty.name != "prefix2d" && contains(ty, mint) {
            return Err(Diagnostic::new(format!(
                "{mint} を出力するには .val() で整数にしてください"
            )));
        }
    }
    if alias {
        return Ok(());
    }
    let mut inner = ty;
    let mut rank = 0;
    while inner.name == "vec" {
        rank += 1;
        inner = inner
            .args
            .first()
            .ok_or_else(|| unsupported("vec element"))?;
    }
    if rank > 2 {
        return Err(Diagnostic::new(
            "3次元以上の出力は 現在は明示的なループを使ってください",
        ));
    }
    if !supported(ty) {
        return Err(unsupported(&format!("print({ty})")));
    }
    Ok(())
}

// Stock print and checked stream insertion need different C++ overloads.
// Carry stream requests in the reserved "stream:" namespace of print_kinds.
// The checked-program adapter splits them before selecting either provider.
pub(crate) fn stream_type(ty: &Type, kinds: &mut std::collections::BTreeSet<String>) -> bool {
    kinds.insert(format!("stream:{}", ty.name));
    match ty.name.as_str() {
        "char" | "bool" | "string" | "bitset" => true,
        "vec" | "array" | "deque" | "list" | "set" | "multiset" | "unordered_set" | "optional" => {
            ty.args
                .first()
                .is_some_and(|element| stream_type(element, kinds))
        }
        "dict" | "tuple" | "pair" => {
            if ty.name == "dict" {
                kinds.insert("stream:pair".into());
            }
            ty.args.iter().all(|item| stream_type(item, kinds))
        }
        _ => ty.is_numeric() || ty.is_modint(),
    }
}

pub(crate) fn alias_name(name: &str) -> bool {
    matches!(
        name,
        "pr" | "println" | "print_fixed" | "fast_io" | "Yes" | "No" | "YES" | "NO" | "YN"
    )
}

pub(crate) fn output_alias(
    scope: &mut Scope,
    name: &str,
    values: &[Value],
) -> Result<Value, Diagnostic> {
    if name == "fast_io" && !values.is_empty() {
        return Err(Diagnostic::new("fast_io は引数を取りません"));
    }
    let fixed = name == "print_fixed";
    if fixed && !values.first().is_some_and(|v| v.ty.is_integer()) {
        return Err(Diagnostic::new(
            "print_fixed の第1引数は精度を表す整数にしてください",
        ));
    }
    if !matches!(name, "pr" | "println" | "print_fixed") {
        return boolean_alias(scope, name, values);
    }
    for v in values {
        check_output(&v.ty, true, true)?;
    }
    let mut kinds = std::collections::BTreeSet::from([format!("stream:{name}")]);
    let callee = if values.iter().all(|v| stream_type(&v.ty, &mut kinds)) {
        scope.effects.print_kinds.extend(kinds);
        format!("kuma_gen_stream::emit_{name}")
    } else {
        scope.effects.full_io = true;
        format!("::{name}")
    };
    crate::value::ordered(scope, values, Type::named("bool"), |names| {
        if fixed {
            let p = &names[0];
            let mut actual = names.to_vec();
            actual[0] = format!("static_cast<int>({p})");
            return format!(
                "([&]() {{ if ({p} < 0 || {p} > std::numeric_limits<int>::max()) throw std::out_of_range(\"print_fixed: invalid precision\"); return {callee}({}); }}())",
                actual.join(", ")
            );
        }
        let separator = names.len() == 2
            || (name == "println" && names.len() == 3 && values[2].ty.name == "bool");
        let mut args = names.to_vec();
        if separator
            && matches!(values[0].ty.name.as_str(), "vec" | "deque" | "dict" | "set")
            && values[1].ty.name == "string"
        {
            args[1] = format!("std::string_view({})", names[1]);
        }
        format!("({callee})({})", args.join(", "))
    })
}

/// Boolean-output aliases use ordinary owning argument evaluation and the
/// unqualified runtime's overloads. These calls return a condition.
pub(crate) fn boolean_alias(
    scope: &mut Scope,
    name: &str,
    values: &[Value],
) -> Result<Value, Diagnostic> {
    let condition = |ty: &Type| ty.is_numeric() || matches!(ty.name.as_str(), "bool" | "char");
    if name == "YN" {
        let valid = match values {
            [first, rest @ ..] if matches!(first.ty.name.as_str(), "vec" | "deque" | "set") => {
                first.ty.args.first().is_some_and(condition)
                    && (rest.is_empty() || rest.len() == 1 && rest[0].ty.name == "bool")
            }
            _ => !values.is_empty() && values.iter().all(|v| condition(&v.ty)),
        };
        if !valid {
            return Err(Diagnostic::new(
                "YN の条件には真偽値か数値、その配列を渡してください",
            ));
        }
    } else if values.len() > 1 || values.first().is_some_and(|v| v.ty.name != "bool") {
        return Err(Diagnostic::new(format!(
            "{name} の改行指定は bool にしてください"
        )));
    }
    crate::value::ordered(scope, values, Type::named("bool"), |names| {
        format!("(::{name})({})", names.join(", "))
    })
}

/// Borrow only if all operands are proven pure and optimization is enabled.
/// Passing false for an uncertain expression preserves its snapshot.
pub fn print(
    scope: &mut Scope,
    args: &[Value],
    optimize: bool,
    pure: bool,
) -> Result<Value, Diagnostic> {
    write(scope, args, optimize, pure, false)
}

pub(crate) fn write(
    scope: &mut Scope,
    args: &[Value],
    optimize: bool,
    pure: bool,
    debug: bool,
) -> Result<Value, Diagnostic> {
    for arg in args {
        check_output(&arg.ty, debug, false)?;
    }
    ordered_with_borrow(scope, args, Type::named("void"), optimize && pure, |ns| {
        render(ns, args, debug, "kuma_rt::PrintOptions{}")
    })
}

pub(crate) fn option_assignments<'a>(
    id: &str,
    keys: impl Iterator<Item = &'a str>,
    values: &[String],
) -> String {
    keys.zip(values)
        .map(|(key, value)| format!("{id}.{key} = {value};"))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(crate) fn render(ns: &[String], args: &[Value], debug: bool, options: &str) -> String {
    let helper = if debug { "debug_print" } else { "print" };
    let mut call = format!("kuma_rt::{helper}({options}");
    for (name, value) in ns.iter().zip(args) {
        call.push_str(", ");
        if let Some(element) = numeric_window(&value.ty) {
            let cpp = element.cpp().expect("numeric type");
            call.push_str(&format!(
                "std::span<const {cpp}>{{{name}.begin(), {name}.end()}}"
            ));
        } else {
            call.push_str(name);
        }
    }
    call.push(')');
    call
}

/// Stream a single numeric windows view one row at a time. Save the
/// terminator and flush setting until the entire view has been written.
pub(crate) fn print_windows(
    scope: &mut Scope,
    view: &Value,
    element: &Type,
    options: &[(&str, Value)],
) -> Result<Value, Diagnostic> {
    view.ty.owned(false)?;
    let ty = element.cpp().ok_or_else(|| unsupported(&element.name))?;
    let [opt, end, flush, first, row] =
        ["options", "end", "flush", "first", "row"].map(|key| scope.fresh(key));
    let mut args = vec![view.clone()];
    args.extend(options.iter().map(|(_, v)| v.clone()));
    ordered_with_borrow(scope, &args, Type::named("void"), true, |args| {
        let assignments = option_assignments(&opt, options.iter().map(|(k, _)| *k), &args[1..]);
        format!(
            "[&]() {{ kuma_rt::PrintOptions {opt}; {assignments} \
            auto {end} = std::move({opt}.end); {opt}.end.clear(); \
            const bool {flush} = {opt}.flush; {opt}.flush = false; bool {first} = true; \
            for (const auto& {row} : {}) {{ \
            if (!{first}) std::cout << {opt}.row_sep; {first} = false; \
            kuma_rt::print({opt}, std::span<const {ty}>{{{row}.begin(), {row}.end()}}); }} \
            std::cout << {end}; if ({flush}) std::cout.flush(); }}()",
            args[0]
        )
    })
}

/// Imos output observes the reconstructed values once. Diagnostic output
/// may display residues, while ordinary print requires an explicit conversion.
fn imos_snapshot(scope: &mut Scope, value: Value, debug: bool) -> Result<Value, Diagnostic> {
    let [element] = value.ty.args.as_slice() else {
        return Err(unsupported("imos element"));
    };
    let matrix = value.ty.name == "imos2d";
    let modular = element.is_modint();
    if !element.is_numeric() && !(debug && modular) {
        return Err(Diagnostic::new(
            "modint のいもす法の出力には .build() で復元し、各要素を .val() で整数にしてください",
        ));
    }
    let row = Type::new(
        "vec",
        vec![if modular {
            Type::named("i64")
        } else {
            element.clone()
        }],
    );
    let result = if matrix {
        Type::new("vec", vec![row])
    } else {
        row
    };
    if !modular {
        return ordered_with_borrow(scope, &[value], result, true, |ns| {
            format!("{}.build()", ns[0])
        });
    }
    let current = if element.name == "dynamic_modint" {
        ".current()"
    } else {
        ""
    };
    let cpp = result.cpp().ok_or_else(|| unsupported("imos output"))?;
    let values = scope.fresh("imos_values");
    let output = scope.fresh("imos_output");
    let cell = scope.fresh("imos_cell");
    // Allocate row names after the operand temporary, including in compact mode.
    let arg = scope.fresh("tmp");
    let mut code = format!(
        "([&]() {{ auto&& {arg} = {}; return ([&]() {{ auto {values} = {arg}{current}.build(); {cpp} {output}; {output}.reserve({values}.size()); ",
        value.code
    );
    let (row, target) = if matrix {
        let row = scope.fresh("imos_row");
        let target = scope.fresh("imos_target");
        code += &format!(
            "for (const auto& {row} : {values}) {{ auto& {target} = {output}.emplace_back(); {target}.reserve({row}.size()); "
        );
        (row, target)
    } else {
        (values, output.clone())
    };
    code += &format!(
        "for (const auto& {cell} : {row}) {target}.push_back(static_cast<long long>({cell}.val())); "
    );
    if matrix {
        code += "} ";
    }
    code += &format!("return {output}; }}()); }}())");
    Ok(Value::new(code, result))
}

/// Summaries use const queries. A traced checked container is not copied.
pub(crate) fn summary(scope: &mut Scope, value: Value, debug: bool) -> Result<Value, Diagnostic> {
    if value.ty.name.starts_with("geo:")
        || (value.ty.name == "vec"
            && value
                .ty
                .args
                .first()
                .is_some_and(|t| t.name.starts_with("geo:")))
    {
        return crate::check::geometry::output(scope, value);
    }
    if matches!(value.ty.name.as_str(), "imos" | "imos2d") {
        return imos_snapshot(scope, value, debug);
    }
    let numeric = value.ty.args.first().is_none_or(Type::is_numeric);
    let element = value.ty.args.first();
    let integer = element.is_none_or(Type::is_integer);
    // Read only the const size query. In particular, trace must never copy a
    // queue or run the user's aggregation callback outside LOCAL.
    let size = match value.ty.name.as_str() {
        "sliding_window_aggregation" if integer => {
            Some(("SlidingWindowAggregation", ".checked_range()"))
        }
        "sparse_table" if integer => Some(("SparseTable", ".checked_range()")),
        "wavelet_matrix" if integer => Some(("WaveletMatrix", "")),
        "k_smallest_sum" if numeric => Some(("KSmallestSum", "")),
        _ => None,
    };
    if let Some((name, storage)) = size {
        return Ok(Value::new(
            format!(
                r#"("{name}(size=" + std::to_string(({}){storage}.size()) + ")")"#,
                value.code
            ),
            Type::named("string"),
        ));
    }
    let (name, count) = match value.ty.name.as_str() {
        "range_add_range_sum"
            if element.is_none_or(|t| matches!(t.name.as_str(), "i32" | "i64")) =>
        {
            ("RangeAddRangeSum", false)
        }
        "coordinate_compressor" if integer || element.is_some_and(|t| t.name == "string") => {
            ("CoordinateCompressor", false)
        }
        "union_find" => ("UnionFind", true),
        "weighted_union_find" if numeric => ("WeightedUnionFind", true),
        "fenwick" if numeric => ("Fenwick", false),
        "range_fenwick" if numeric => ("RangeFenwick", false),
        _ => return Ok(value),
    };
    ordered_with_borrow(scope, &[value], Type::named("string"), true, |ns| {
        let obj = format!("std::as_const({})", ns[0]);
        let extra = if count {
            format!(" + \", components=\" + std::to_string({obj}.count())")
        } else {
            String::new()
        };
        format!("\"{name}(size=\" + std::to_string({obj}.size()){extra} + \")\"")
    })
}

fn drawable(ty: &Type) -> bool {
    let scalar = |t: &Type| t.is_numeric() || matches!(t.name.as_str(), "bool" | "char");
    match ty.name.as_str() {
        "string" | "bitset" => true,
        "Point" => ty
            .args
            .get(1)
            .is_some_and(|d| matches!(d.name.as_str(), "2" | "3")),
        "pair" | "tuple" => matches!(ty.args.len(), 2 | 3) && ty.args.iter().all(scalar),
        "vec" | "array" | "deque" | "list" | "optional" | "queue" | "stack" | "min_heap"
        | "max_heap" | "set" | "unordered_set" => ty.args.first().is_some_and(drawable),
        "multiset" | "unordered_multiset" | "dict" | "multimap" | "unordered_map"
        | "unordered_multimap" => ty.args.iter().all(scalar),
        _ => scalar(ty),
    }
}

/// Leave the entire operation inside LOCAL so submission builds never evaluate
/// drawing arguments, including input, updates or view materialization.
pub(crate) fn graphical(
    scope: &mut Scope,
    args: &[crate::program::Expr<'_>],
    mut values: Vec<Value>,
) -> Result<Value, Diagnostic> {
    let offset = if values.len() >= 3 && values[..2].iter().all(|v| v.ty.is_integer()) {
        2
    } else {
        0
    };
    let graph = matches!(&values[offset..],[item] if item.ty.name == "graph");
    if graph {
        scope.effects.add("GRAPHICAL_GRAPH");
    } else {
        for (i, value) in values.iter_mut().enumerate().skip(offset) {
            match value.ty.name.as_str() {
                "matrix" if value.ty.args.first().is_some_and(drawable) => {
                    *value=Value::new(format!("({}).values",value.code),Type::new("vec",vec![Type::new("vec",value.ty.args.clone())]));
                }
                "range"|"enumerate_view"|"zip_view"|"product_view"|"SortedList"|"window_row" => {
                    let item=value.ty.loop_element()?;
                    if !drawable(&item) {
                        return Err(Diagnostic::new("graphical_print で描画できる要素の列を指定してください").at(args[i].site));
                    }
                    let ty=Type::new("vec",vec![item]);
                    *value=if value.ty.name == "SortedList" {
                        Value::new(format!("({}).snapshot()",value.code),ty)
                    } else {
                        let cpp=ty.cpp().ok_or_else(||unsupported(&ty.name))?;
                        ordered_with_borrow(scope,std::slice::from_ref(value),ty,true,|ns|format!("([&]() {{ {cpp} output; for (const auto& item : {}) output.emplace_back(item); return output; }}())",ns[0]))?
                    };
                }
                _ if !drawable(&value.ty) => return Err(Diagnostic::new("graphical_print には数値・座標・対応するコレクションかグラフ1個を指定してください").at(args[i].site)),
                _=>{}
            }
        }
    }
    scope.effects.add("GRAPHICAL_PRINT");
    if values.iter().any(|v| contains(&v.ty, "Point")) {
        scope.effects.add("GRAPHICAL_POINT");
    }
    let void = Type::named("void");
    let draw = ordered_with_borrow(
        scope,
        &values,
        void.clone(),
        args.iter().all(crate::program::Expr::pure),
        |names| {
            let mut bound = names.to_vec();
            for n in &mut bound[..offset] {
                *n = format!("static_cast<int>({n})");
            }
            if graph {
                bound[offset].push_str(".native()");
            }
            format!("::graphical_print({})", bound.join(", "))
        },
    )?;
    Ok(Value::new(
        format!("([&]() {{\n#ifdef LOCAL\n{};\n#endif\n}}())", draw.code),
        void,
    ))
}

/// Keep all operand evaluation inside LOCAL, including calls and updates.
pub(crate) fn trace(
    scope: &mut Scope,
    args: &[Value],
    labels: &[&str],
    filename: &str,
    line: usize,
    pure: bool,
) -> Result<Value, Diagnostic> {
    for arg in args {
        if arg.ty.name != "range" {
            arg.ty.owned(false)?;
        }
    }
    let file = quote(filename.rsplit('/').next().unwrap_or(filename));
    let labels = labels
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.is_empty() {
                quote(&format!("arg{i}"))
            } else {
                quote(s)
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let body = ordered_with_borrow(scope, args, Type::named("void"), pure, |ns| {
        let mut call = format!("::debug::trace_impl_named({file}, {line}, {{{labels}}}");
        for name in ns {
            call.push_str(", ");
            call.push_str(name);
        }
        call.push(')');
        call
    })?;
    Ok(Value::new(
        format!("([&]() {{\n#ifdef LOCAL\n{};\n#endif\n}}())", body.code),
        Type::named("void"),
    ))
}
