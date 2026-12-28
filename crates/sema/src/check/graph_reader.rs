//! Graph-valued readers. The two/three-argument untyped weighted reader
//! continues to return adjacency rows unless explicitly asked for a graph.
use super::{
    Checker, Result,
    graph::{cpp, weight},
};
use crate::{
    Diagnostic, Type, input, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, snapshots},
};
use std::collections::BTreeSet;

pub(crate) fn reader(name: &str) -> bool {
    matches!(
        name,
        "read_edges"
            | "read_weighted_graph"
            | "read_weighted_tree"
            | "read_unweighted_graph"
            | "read_unweighted_tree"
    )
}

/// Without a type hint, an untyped read_weighted_graph can also denote
/// adjacency rows. Do not route that receiver to graph-only projections.
pub(super) fn produces_graph(scope: &Scope, node: &Expr<'_>) -> bool {
    let (name, explicit) = match &node.kind {
        E::Call {
            name,
            method: false,
            types,
        } => (*name, !types.is_empty()),
        E::TypedOptions {
            name,
            method: false,
            ..
        } => (*name, true),
        E::KeywordCall {
            name,
            method: false,
            keywords,
        } => (
            *name,
            keywords
                .iter()
                .any(|(k, _)| matches!(*k, "as_graph" | "with_id")),
        ),
        _ => return false,
    };
    name != "read_edges"
        && reader(name)
        && scope.find(name).is_none()
        && (name != "read_weighted_graph" || explicit)
}

fn endpoint_reader(reader: &str) -> String {
    format!(
        r#"template<class Base>
static int {reader}(Base base, int vertices, const char* operation) {{
    const auto token = ::kuma_rt::read<std::string>();
    const bool negative = token.front() == '-';
    const std::size_t begin = negative || token.front() == '+' ? 1 : 0;
    const auto limit = negative ? (::u128{{1}} << 127) : std::numeric_limits<::u128>::max();
    ::u128 magnitude;
    if (!::ac_detail::int128_io::parse_u128(token, begin, limit, magnitude))
        throw std::invalid_argument(std::string(operation) + ": invalid endpoint token");
    if (negative && magnitude != 0)
        return ::ac_graph_detail::checked_graph_endpoint(-static_cast<::i128>(magnitude - 1) - 1,
                                                         base, vertices, operation);
    return ::ac_graph_detail::checked_graph_endpoint(magnitude, base, vertices, operation);
}}"#
    )
}

impl Checker<'_> {
    pub(super) fn graph_reader(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = node.args.as_slice();
        let (name, types, args, mut keywords) = match &node.kind {
            E::Call { name, types, .. } => (*name, types.as_slice(), args, vec![]),
            E::KeywordCall { name, keywords, .. } => (
                *name,
                &[][..],
                args,
                keywords.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
            ),
            E::TypedOptions {
                name,
                types,
                keywords,
                ..
            } => {
                let (pos, values) = args.split_at(args.len().saturating_sub(keywords.len()));
                (
                    *name,
                    types.as_slice(),
                    pos,
                    keywords.iter().copied().zip(values).collect(),
                )
            }
            _ => unreachable!(),
        };
        if name == "read_edges" {
            if scope.observing {
                return Err(Diagnostic::new("照会中に辺の入力はできません"));
            }
            let invalid = || Diagnostic::new("read_edges(m[, index_base]) と書いてください");
            if !types.is_empty() {
                return Err(invalid());
            }
            let (count, base) = match (args, keywords.as_slice()) {
                ([n], []) => (n, None),
                ([n, b], []) => (n, Some(b)),
                ([n], [("index_base", b)]) => (n, Some(*b)),
                _ => return Err(invalid()),
            };
            let mut values = vec![self.expr(scope, count, None, protected)?];
            if let Some(base) = base {
                values.push(self.expr(scope, base, None, protected)?);
            }
            if !values.iter().all(|v| v.ty.is_integer()) {
                return Err(Diagnostic::new(
                    "read_edges の辺数と基数は整数にしてください",
                ));
            }
            let result = Type::new("vec", vec![Type::new("pair", vec![Type::named("i32"); 2])]);
            let edges = cpp(&result)?;
            let mut value = snapshots(scope, &values, result, |ns| {
                let count = &ns[0];
                let base = ns.get(1).map_or("1LL", String::as_str);
                format!(
                    concat!(
                        "([&]() {{ const auto count = {count}; const auto input_base = {base}; ",
                        "if (count < 0 || (input_base != 0 && input_base != 1)) ",
                        "throw std::invalid_argument(\"read_edges: invalid count or index base\"); ",
                        "const int base = static_cast<int>(input_base); {edges} edges; ",
                        "if (static_cast<::u128>(count) > edges.max_size()) throw std::length_error(\"read_edges: edge count too large\"); ",
                        "const auto size = static_cast<std::size_t>(count); edges.reserve(size); ",
                        "const auto normalize = [base](long long endpoint) {{ ",
                        "if (endpoint < base || endpoint - base > std::numeric_limits<int>::max()) ",
                        "throw std::out_of_range(\"read_edges: endpoint outside i32 range after normalization\"); ",
                        "return static_cast<int>(endpoint - base); }}; ",
                        "const auto read_integer = [] {{ const long long value = kuma_rt::read<long long>(); ",
                        "using Traits = std::char_traits<char>; const auto next = std::cin.rdbuf()->sgetc(); ",
                        "if (!Traits::eq_int_type(next, Traits::eof()) && ",
                        "!std::use_facet<std::ctype<char>>(std::cin.getloc()).is(",
                        "std::ctype_base::space, Traits::to_char_type(next))) ",
                        "throw std::invalid_argument(\"read_edges: invalid integer token\"); return value; }}; ",
                        "for (std::size_t i = 0; i < size; ++i) {{ ",
                        "const long long from = read_integer(); const long long to = read_integer(); ",
                        "edges.emplace_back(normalize(from), normalize(to)); }} return edges; }}())"
                    ),
                    count = count,
                    base = base,
                    edges = edges
                )
            })?;
            value.code = input::guard(self.options.filename, node.site, &value.code);
            return Ok(value);
        }
        let expected = hint.filter(|t| t.name == "graph");
        if name == "read_weighted_graph"
            && types.is_empty()
            && expected.is_none()
            && !keywords
                .iter()
                .any(|(k, _)| matches!(*k, "as_graph" | "with_id"))
        {
            if !keywords.is_empty() {
                return Err(Diagnostic::new(
                    "この組み込み関数は名前付き引数に対応していません",
                ));
            }
            return self.read_adjacency(scope, node, name, protected);
        }
        if scope.observing {
            return Err(Diagnostic::new("照会中にグラフの入力はできません"));
        }
        let weighted = name.starts_with("read_weighted");
        let tree = name.ends_with("_tree");
        let mut ty = Type::named("graph");
        if !types.is_empty() {
            let invalid = || {
                Diagnostic::new(format!(
                    "{name}<T> には整数・f64・ld の重み型を指定してください"
                ))
            };
            if !weighted || types.len() != 1 {
                return Err(invalid());
            }
            let w = parse_type(types[0])?;
            if !w.is_numeric() {
                return Err(invalid());
            }
            if w.name != "i64" {
                ty = Type::new("graph", vec![w]);
            }
        } else if weighted && let Some(target) = expected {
            ty = target.clone();
        }
        let required = if tree { 1 } else { 2 };
        let options = if tree {
            &["index_base", "with_id"][..]
        } else {
            &["directed", "index_base", "with_id"][..]
        };
        if name == "read_weighted_graph"
            && let Some(i) = keywords.iter().position(|(k, _)| *k == "as_graph")
        {
            let (_, flag) = keywords.remove(i);
            if !matches!(
                flag.kind,
                E::Literal {
                    ty: "bool",
                    raw: "true"
                }
            ) {
                return Err(
                    Diagnostic::new("グラフ値を読む指定は as_graph=true と書いてください")
                        .at(flag.site),
                );
            }
        }
        if !(required..=required + options.len()).contains(&args.len())
            || keywords
                .iter()
                .any(|(k, _)| !options[args.len() - required..].contains(k))
        {
            return Err(Diagnostic::new(format!(
                "{name} の頂点数・辺数・オプションを確認してください"
            )));
        }
        keywords.sort_by_key(|(_, v)| (v.site.line, v.site.column));
        let keys = options
            .iter()
            .copied()
            .take(args.len() - required)
            .chain(keywords.iter().map(|(k, _)| *k))
            .collect::<Vec<_>>();
        let values = args
            .iter()
            .chain(keywords.into_iter().map(|(_, v)| v))
            .map(|arg| self.expr(scope, arg, None, protected))
            .collect::<Result<Vec<_>>>()?;
        if !values[..required].iter().all(|v| v.ty.is_integer()) {
            return Err(Diagnostic::new(
                "グラフ入力の頂点数と辺数は整数にしてください",
            ));
        }
        for (k, v) in keys.iter().zip(&values[required..]) {
            if if *k == "index_base" {
                !v.ty.is_integer()
            } else {
                v.ty.name != "bool"
            } {
                return Err(Diagnostic::new(
                    "directed・with_id は bool、index_base は整数にしてください",
                ));
            }
        }
        let reader = self.helper(
            scope,
            node.site,
            "read_graph_endpoint",
            "read_graph_endpoint",
            endpoint_reader,
        );
        scope.effects.uses_graph_path = true;
        let w = weight(&ty);
        let validate = weighted && matches!(w.name.as_str(), "i32" | "i64" | "f64");
        let with_id = keys.contains(&"with_id");
        let token = if validate || with_id {
            format!(
                "const auto validate_token = [](const char* field) {{ using Traits = std::char_traits<char>; const auto next = std::cin.rdbuf()->sgetc(); if (!Traits::eq_int_type(next, Traits::eof()) && !std::use_facet<std::ctype<char>>(std::cin.getloc()).is(std::ctype_base::space, Traits::to_char_type(next))) throw std::invalid_argument(std::string(\"{name}: invalid \") + field + \" token\"); }}; "
            )
        } else {
            String::new()
        };
        let mut cost = if weighted {
            scope.effects.input_type(&w);
            format!("const auto cost = kuma_rt::read<{}>(); ", cpp(&w)?)
        } else {
            String::from("const auto cost = 1LL; ")
        };
        if validate {
            cost.push_str("validate_token(\"edge weight\"); ");
        }
        let storage = cpp(&ty)?;
        let mut value = snapshots(scope, &values, ty, |ns| {
            let option = |key: &str| {
                keys.iter()
                    .position(|k| *k == key)
                    .map(|i| ns[required + i].as_str())
            };
            let directed = option("directed").unwrap_or("false");
            let base = option("index_base").unwrap_or("1LL");
            let count = if tree {
                "std::max(0, vertices - 1)".into()
            } else {
                format!("kuma_rt::checked_input_dimension({})", ns[1])
            };
            let (edge_id, read_id) = if let Some(flag) = option("with_id") {
                (
                    "edge_id",
                    format!(
                        "int edge_id = id; if ({flag}) {{ edge_id = kuma_rt::read<int>(); validate_token(\"edge ID\"); if (edge_id < 0) throw std::out_of_range(\"{name}: negative edge ID\"); }} "
                    ),
                )
            } else {
                ("id", String::new())
            };
            let endpoint = format!("{reader}({base}, vertices, \"{name}\")");
            format!(
                "([&]() {{ const int vertices = kuma_rt::checked_input_dimension({}); const int count = {count}; {storage} graph(vertices, {directed}); {token}for (int id = 0; id < count; ++id) {{ const int from = {endpoint}; const int to = {endpoint}; {cost}{read_id}graph.add_edge(from, to, cost, {edge_id}); }} return graph; }}())",
                ns[0]
            )
        })?;
        value.code = input::guard(self.options.filename, node.site, &value.code);
        Ok(value)
    }
}
