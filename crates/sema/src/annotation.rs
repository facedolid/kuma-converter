//! Type annotations parsed independently of the declaration environment.
//! Mirrors the module-level `kuma.compiler.parse_type` with its default arguments.

use crate::{Diagnostic, Type, value::unsupported};

// Rust implementation bound, distinct from Kuma's 128-dimensional vec rule.
// The parser is iterative, but downstream formatting, cloning and dropping a
// Type recurse. Leave room around a full-rank vector for ordinary wrappers.
const MAX_TYPE_DEPTH: usize = 192;

fn check_depth(depth: usize) -> Result<(), Diagnostic> {
    if depth > MAX_TYPE_DEPTH {
        return Err(unsupported(&format!(
            "型の入れ子が{MAX_TYPE_DEPTH}段を超えています"
        )));
    }
    Ok(())
}

fn syntax(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_SYNTAX")
}

// The outer grammar has already checked punctuation. Match the type helper's
// ASCII identifiers, signed decimal tokens, and delimiters, skipping other text.
fn tokens(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let first = bytes[i];
        i += 1;
        if first.is_ascii_alphabetic() || first == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if &text[start..i] == "atcoder" && bytes[i..].starts_with(b"::") {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
            }
        } else if first.is_ascii_digit()
            || (first == b'-' && bytes.get(i).is_some_and(u8::is_ascii_digit))
        {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if !b"<>,()".contains(&first) {
            continue;
        }
        out.push(&text[start..i]);
    }
    out
}

fn alias(name: &str) -> &str {
    match name {
        "int" => "i32",
        "ll" | "longlong" => "i64",
        "double" => "f64",
        "str" => "string",
        "vector" => "vec",
        "map" => "dict",
        "atcoder::modint998244353" => "mint998244353",
        "atcoder::modint1000000007" => "mint1000000007",
        "atcoder::static_modint" => "modint",
        other => other,
    }
}

fn decimal(text: &str) -> Option<u64> {
    text.parse().ok()
}

fn literal_argument(name: &str, input: &mut &[&str]) -> Result<Type, Diagnostic> {
    let [raw, ">", rest @ ..] = *input else {
        let parameter = match name {
            "dynamic_modint" | "atcoder::dynamic_modint" => "ID",
            "modint" => "M",
            _ => "N",
        };
        return Err(syntax(format!("型は {name}<{parameter}> と書いてください")));
    };
    *input = rest;
    let value = match name {
        "dynamic_modint" | "atcoder::dynamic_modint" => raw
            .parse::<i32>()
            .map_err(|_| syntax("dynamic_modint のIDにはi32整数リテラルを使ってください"))?
            .to_string(),
        "modint" => match decimal(raw) {
            Some(998244353) => return Ok(Type::named("mint998244353")),
            Some(1000000007) => return Ok(Type::named("mint1000000007")),
            Some(n @ 1..=2_147_483_647) => n.to_string(),
            _ => return Err(syntax("modint の法には正のi32整数リテラルを使ってください")),
        },
        _ => decimal(raw)
            .filter(|&n| n <= i64::MAX as u64)
            .ok_or_else(|| syntax("bitset の幅は 0 以上の i64 整数リテラルにしてください"))?
            .to_string(),
    };
    // ACL defines modint as dynamic_modint<-1>. The Kuma runtime owns a
    // different modulus even when its integer ID happens to match.
    if name == "atcoder::dynamic_modint" && value == "-1" {
        return Ok(Type::named("atcoder::modint"));
    }
    Ok(Type::new(name, vec![Type::named(value)]))
}

fn fixed_extent(name: &str, elem: Type, input: &mut &[&str]) -> Result<Type, Diagnostic> {
    let raw = match name {
        "Point2" | "Point3" => {
            let [">", rest @ ..] = *input else {
                return Err(syntax(format!("型は {name}<T> と書いてください")));
            };
            *input = rest;
            &name[5..]
        }
        _ => {
            let [",", raw, ">", rest @ ..] = *input else {
                return Err(syntax(format!("型は {name}<T,N> と書いてください")));
            };
            *input = rest;
            *raw
        }
    };
    if name == "array" {
        if elem.name == "void" {
            return Err(syntax("型は array<T,N> と書いてください"));
        }
        let n = decimal(raw)
            .filter(|&n| n <= i32::MAX as u64)
            .ok_or_else(|| syntax("array の長さには0以上のi32整数リテラルを使ってください"))?;
        Ok(Type::new(name, vec![elem, Type::named(n.to_string())]))
    } else {
        let extent = raw.trim_start_matches('0');
        if !elem.is_numeric() || !matches!(extent, "2" | "3") {
            return Err(syntax(
                "Point の型には数値型と次元2または3を指定してください",
            ));
        }
        Ok(Type::new("Point", vec![elem, Type::named(extent)]))
    }
}

fn vector_layers(
    mut elem: Type,
    raw: &str,
    child_depth: usize,
) -> Result<(Type, usize), Diagnostic> {
    const LIMIT: &str = "vec の次元数が大きすぎます（上限は128）";
    let rank = match decimal(raw) {
        Some(0) => {
            return Err(syntax(
                "vec の次元数には正の10進整数リテラルを使ってください",
            ));
        }
        Some(n @ 1..=128) => n as usize,
        _ => return Err(syntax(LIMIT)),
    };
    if elem.name == "void" {
        return Err(syntax("vec の要素型には void を使えません"));
    }
    let mut inner = &elem;
    let mut depth = rank;
    while inner.name == "vec" {
        depth += 1;
        if depth > 128 {
            return Err(syntax(LIMIT));
        }
        inner = &inner.args[0];
    }
    let expanded_depth = child_depth + rank;
    check_depth(expanded_depth)?;
    for _ in 0..rank {
        elem = Type::new("vec", vec![elem]);
    }
    Ok((elem, expanded_depth))
}

pub(crate) fn prime(n: u32) -> bool {
    if n.is_multiple_of(2) {
        return n == 2;
    }
    n > 1 && (3..=n.isqrt()).step_by(2).all(|d| !n.is_multiple_of(d))
}

fn resolve(text: &str, name: &str, mut args: Vec<Type>) -> Result<Type, Diagnostic> {
    match (name, args.as_slice()) {
        (
            "i64"
            | "i32"
            | "i128"
            | "u32"
            | "u64"
            | "u128"
            | "f64"
            | "ld"
            | "bool"
            | "char"
            | "string"
            | "void"
            | "mint998244353"
            | "mint1000000007"
            | "two_sat"
            | "scc_graph"
            | "heavy_light"
            | "union_find"
            | "atcoder::dsu"
            | "atcoder::modint"
            | "random_engine"
            | "trie"
            | "aho_corasick"
            | "functional_graph_info"
            | "functional_graph_orbit"
            | "functional_graph_doubling"
            | "connected_components_result"
            | "strongly_connected_components_result"
            | "grid_bounds_result"
            | "grid_bfs_result"
            | "tree_info"
            | "euler_trail_result"
            | "graph_cycle_result"
            | "low_link_result"
            | "dfs_result",
            [],
        ) => {}
        (
            "min_heap"
            | "max_heap"
            | "setpq"
            | "coordinate_compressor"
            | "fenwick"
            | "range_fenwick"
            | "imos"
            | "imos2d"
            | "comb",
            [],
        ) => args.push(Type::named("i64")),
        (
            "vec" | "set" | "optional" | "list" | "multiset" | "unordered_set"
            | "unordered_multiset" | "deque" | "queue" | "stack",
            [t],
        ) if t.name != "void" => {}
        ("dict" | "pair" | "multimap" | "unordered_map" | "unordered_multimap", [k, v])
            if k.name != "void" && v.name != "void" => {}
        ("tuple", [_, _, ..]) if args.iter().all(|t| t.name != "void") => {}
        ("min_heap" | "max_heap", [t])
            if t.name == "pair" && t.args.iter().all(|x| x.name == "i64") => {}
        (
            "matrix"
            | "setpq"
            | "coordinate_compressor"
            | "range_min_static"
            | "segment_tree"
            | "disjoint_sparse_table"
            | "sliding_window_aggregation"
            | "sparse_table",
            [_],
        ) => {}
        ("wavelet_matrix" | "weighted_wavelet_matrix", [t]) if t.is_integer() => {}
        ("prefix2d" | "fenwick" | "range_fenwick" | "imos" | "imos2d", [t])
            if t.is_numeric() || t.is_modint() => {}
        ("subset_sum_counter", [t]) if t.is_integer() || t.is_modint() => {}
        ("comb", [t]) if t.name == "i64" => {}
        ("gauss_jordan_result" | "shaped_gauss_jordan_result" | "linear_system_result", [t])
            if matches!(t.name.as_str(), "f64" | "ld") => {}
        (
            "comb" | "gauss_jordan_result" | "shaped_gauss_jordan_result" | "linear_system_result",
            [t],
        ) if t.is_modint() => {
            if t.modulus().is_some_and(|n| !prime(n)) {
                return Err(syntax(format!("{name} のmodintには素数法を使ってください")));
            }
        }
        // These types omit the default i64 parameter in their canonical form.
        (
            "range_add_range_sum"
            | "range_add_range_min"
            | "range_add_range_max"
            | "range_assign_range_min"
            | "range_assign_range_sum"
            | "max_flow"
            | "min_cost_flow"
            | "weighted_union_find"
            | "k_smallest_sum"
            | "interval_set"
            | "rolling_hash"
            | "graph"
            | "minimum_spanning_forest"
            | "shortest_path_result"
            | "bellman_ford_result"
            | "floyd_warshall_result"
            | "tree_diameter_result"
            | "lowest_common_ancestor"
            | "dp_options",
            [],
        ) => {}
        (
            "range_add_range_sum"
            | "range_add_range_min"
            | "range_add_range_max"
            | "range_assign_range_min"
            | "range_assign_range_sum"
            | "max_flow"
            | "interval_set",
            [t],
        ) if t.is_integer() => {
            if t.name == "i64" {
                args.clear();
            }
        }
        ("min_cost_flow", [cap, cost])
            if cap.is_integer() && matches!(cost.name.as_str(), "i32" | "i64" | "i128") =>
        {
            if cap.name == "i64" && cost.name == "i64" {
                args.clear();
            }
        }
        ("interval_set", [key, count])
            if key.is_integer() && matches!(count.name.as_str(), "i64" | "u64" | "u128") =>
        {
            if count.name == "i64" {
                args.truncate(usize::from(key.name != "i64"));
            }
        }
        ("dp_options" | "rolling_hash", [t]) if t.name == "u64" => {}
        ("rolling_hash", [t]) if t.name == "i64" => args.clear(),
        ("weighted_union_find", [t]) if t.is_modint() => {}
        ("weighted_union_find" | "graph" | "k_smallest_sum" | "minimum_spanning_forest", [t])
            if t.is_numeric() =>
        {
            if t.name == "i64" {
                args.clear();
            }
        }
        (
            "shortest_path_result"
            | "bellman_ford_result"
            | "floyd_warshall_result"
            | "tree_diameter_result"
            | "lowest_common_ancestor",
            [t],
        ) if matches!(t.name.as_str(), "i64" | "i128" | "u128" | "f64" | "ld") => {
            if t.name == "i64" {
                args.clear();
            }
        }
        _ => return Err(syntax(format!("現在は未対応の型です: {text}"))),
    }
    Ok(Type::new(name, args))
}

struct Frame<'a> {
    name: &'a str,
    close: &'a str,
    args: Vec<Type>,
    max_child_depth: usize,
}

/// Parse one annotation. The caller supplies the source position of any error.
pub fn parse_type(text: &str) -> Result<Type, Diagnostic> {
    parse(text, &[], false)
}

pub(crate) fn parse_type_with_records(text: &str, records: &[&str]) -> Result<Type, Diagnostic> {
    parse(text, records, true)
}

// Compiler.parse_type opts into owned heap keys, unlike the public helper.
// Records can only be checked in full once their fields have been resolved.
pub(crate) fn heap_key<'a>(
    ty: &'a Type,
    mut fields: impl FnMut(&str) -> Option<Vec<&'a Type>>,
) -> bool {
    let mut stack = vec![ty];
    let mut visited = std::collections::BTreeSet::new();
    let mut has_collection = false;
    let mut descending = false;
    while let Some(t) = stack.pop() {
        match t.name.as_str() {
            "string" | "bool" | "char" => {}
            "Point" if t.args.first().is_some_and(Type::is_numeric) => {}
            "descending_integral_key" if t.args.first().is_some_and(Type::is_integer) => {
                descending = true
            }
            "tuple" | "pair" => stack.extend(&t.args),
            "dict" | "multimap" => {
                has_collection = true;
                stack.extend(&t.args);
            }
            "optional" | "array" | "vec" | "list" | "deque" | "set" | "multiset" => {
                has_collection = true;
                let Some(item) = t.args.first() else {
                    return false;
                };
                stack.push(item);
            }
            name if name.starts_with("record:") => {
                if visited.insert(name) {
                    let Some(children) = fields(&name["record:".len()..]) else {
                        return false;
                    };
                    stack.extend(children);
                }
            }
            _ if t.is_numeric() => {}
            _ => return false,
        }
    }
    !(has_collection && descending)
}

fn parse(text: &str, records: &[&str], allow_owned_heaps: bool) -> Result<Type, Diagnostic> {
    let normalized = text.replace("long long", "longlong");
    let parts = tokens(&normalized);
    let mut input = parts.as_slice();
    let mut stack = Vec::new();

    // Explicit frames let an unfinished nested annotation fail without recursing.
    loop {
        check_depth(stack.len())?;
        let Some((&raw, rest)) = input.split_first() else {
            return Err(syntax("型の記述が途中で終わっています"));
        };
        input = rest;
        let name = alias(raw);
        let mut ty = if name == "(" {
            stack.push(Frame {
                name: "tuple",
                close: ")",
                args: vec![],
                max_child_depth: 0,
            });
            continue;
        } else if let ["<", rest @ ..] = input {
            input = rest;
            if matches!(
                name,
                "modint" | "dynamic_modint" | "atcoder::dynamic_modint" | "bitset"
            ) {
                literal_argument(name, &mut input)?
            } else {
                stack.push(Frame {
                    name,
                    close: ">",
                    args: vec![],
                    max_child_depth: 0,
                });
                continue;
            }
        } else if records.contains(&name) {
            Type::named(format!("record:{name}"))
        } else if crate::check::geometry::shape(name).is_some() {
            Type::named(format!("geo:{name}"))
        } else {
            resolve(text, name, vec![])?
        };
        // Track the deepest branch after compact vec<T,N> expansion too.
        // Adjacent tuple fields do not add to one another's nesting.
        let mut depth = usize::from(!ty.args.is_empty());
        loop {
            check_depth(depth)?;
            let Some(mut frame) = stack.pop() else {
                if input.is_empty() {
                    return Ok(ty);
                }
                return Err(syntax(format!("型を解釈できません: {text}")));
            };
            if matches!(frame.name, "Point" | "Point2" | "Point3" | "array") {
                ty = fixed_extent(frame.name, ty, &mut input)?;
                depth += 1;
                continue;
            }
            if frame.name == "vec"
                && frame.args.is_empty()
                && let [",", rank, ">", rest @ ..] = input
                && rank.bytes().all(|b| b.is_ascii_digit())
            {
                (ty, depth) = vector_layers(ty, rank, depth)?;
                input = rest;
                continue;
            }
            frame.max_child_depth = frame.max_child_depth.max(depth);
            frame.args.push(ty);
            if let [",", rest @ ..] = input {
                input = rest;
                stack.push(frame);
                break;
            }
            if input.first() != Some(&frame.close) {
                return Err(syntax("型の括弧が閉じていません"));
            }
            input = &input[1..];
            ty = if allow_owned_heaps
                && matches!(frame.name, "min_heap" | "max_heap")
                && frame.args.len() == 1
            {
                if !heap_key(&frame.args[0], |_| Some(Vec::new())) {
                    return Err(syntax("ヒープには比較できる所有値を使ってください"));
                }
                Type::new(frame.name, frame.args)
            } else {
                resolve(text, frame.name, frame.args)?
            };
            depth = frame.max_child_depth + 1;
        }
    }
}
