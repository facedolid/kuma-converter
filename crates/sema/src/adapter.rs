//! Convert only the parser fields represented by the borrowed semantic tree.
use crate::{
    Location,
    binding::Pattern,
    program::{
        Clause, Collection, Expr, ExprKind as E, Handler, Statement, StatementKind as S,
        SwitchLabel,
    },
};
use kuma_syntax::{Node, Value as Field};

fn site(n: &Node) -> Location {
    Location::token(n.token.line, n.token.column, &n.token.text)
}

fn only(n: &Node, fields: &[&str]) -> bool {
    n.extra.keys().all(|k| {
        fields.contains(&k.as_str()) || (k == "trace_name" && n.extra[k].as_str().is_some())
    })
}

fn flag(n: &Node, key: &str) -> Option<bool> {
    match n.extra.get(key) {
        None => Some(false),
        Some(Field::Bool(value)) => Some(*value),
        _ => None,
    }
}

fn optional<'a>(n: &'a Node, key: &str) -> Option<Option<&'a str>> {
    match n.extra.get(key) {
        None | Some(Field::Null) => Some(None),
        Some(value) => Some(Some(value.as_str()?)),
    }
}

fn strings(value: &Field) -> Option<Vec<&str>> {
    value.as_list()?.iter().map(Field::as_str).collect()
}

fn expr(n: &Node) -> Expr<'_> {
    let kind = expr_kind(n).unwrap_or(E::Unsupported(&n.kind));
    let mut args: Vec<_> = if matches!(kind, E::Unsupported(_))
        || (matches!(kind, E::Standard(_) | E::StandardTemplate { .. })
            && n.extra
                .get("kwargs")
                .is_some_and(|field| !matches!(field, Field::Map(kwargs) if kwargs.is_empty())))
    {
        vec![]
    } else {
        n.children.iter().map(expr).collect()
    };
    let kind = match kind {
        E::KeywordCall {
            name,
            method,
            keywords,
        } if matches!(
            name,
            "split"
                | "split_into"
                | "rolling_hash"
                | "dp_options"
                | "subset_sum_counter"
                | "lcs_length"
                | "edit_distance"
                | "recurrence"
                | "input"
                | "SortedList"
                | "graph"
                | "graph_from_edges"
                | "to_graph"
                | "to_graph_from_matrix"
                | "to_edge_list"
                | "write_graph"
        ) || crate::check::graph_walk::builtin(name)
            || crate::check::graph_reader::reader(name)
            || (!method
                && (crate::check::read_extra::handles(name)
                    || matches!(name, "setpq" | "max_heap" | "bitset"))) =>
        {
            let types = n.extra.get("types").and_then(strings).unwrap_or_default();
            let typed_call = name != "input" && !types.is_empty();
            let set_input =
                name == "input" && matches!(types.as_slice(), [t] if t.starts_with("set<"));
            if typed_call || set_input {
                let (keys, values): (Vec<_>, Vec<_>) = keywords.into_iter().unzip();
                args.extend(values);
                E::TypedOptions {
                    name,
                    method,
                    types,
                    keywords: keys,
                }
            } else {
                E::KeywordCall {
                    name,
                    method,
                    keywords,
                }
            }
        }
        other => other,
    };
    Expr {
        site: site(n),
        kind,
        args,
    }
}

fn clause(n: &Node) -> Option<Clause<'_>> {
    let [child] = n.children.as_slice() else {
        return None;
    };
    match n.kind.as_str() {
        "comp_for" if only(n, &["pattern"]) => Some(Clause::For {
            site: site(n),
            pattern: pattern(n.extra.get("pattern")?.as_node()?)?,
            source: expr(child),
        }),
        "comp_if" if n.extra.is_empty() => Some(Clause::If {
            site: site(n),
            condition: expr(child),
        }),
        _ => None,
    }
}

fn arrow_parameters(n: &Node) -> Option<Vec<(&str, Option<&str>)>> {
    n.extra
        .get("params")?
        .as_list()?
        .iter()
        .map(|param| {
            let Field::Tuple(parts) = param else {
                return None;
            };
            let [name, annotation] = parts.as_slice() else {
                return None;
            };
            let ty = match annotation {
                Field::Null => None,
                _ => Some(annotation.as_str()?),
            };
            Some((name.as_str()?, ty))
        })
        .collect()
}

fn arrow_pattern(value: &Field) -> Option<(Pattern<'_>, bool)> {
    let node = value.as_node()?;
    if node.kind != "bind_tuple" || !only(node, &["reference"]) {
        return None;
    }
    Some((binding_pattern(node)?, flag(node, "reference")?))
}

fn arrow(n: &Node) -> Option<E<'_>> {
    let body = match n.children.as_slice() {
        [] if only(n, &["params", "body", "param_pattern", "param_patterns"]) => {
            Some(block(n, "body")?)
        }
        [_] if only(
            n,
            &["params", "expression", "param_pattern", "param_patterns"],
        ) && flag(n, "expression")? =>
        {
            None
        }
        _ => return None,
    };
    let params = arrow_parameters(n)?;
    let single = n.extra.get("param_pattern");
    let multiple = n.extra.get("param_patterns");
    if single.is_some() || multiple.is_some() {
        let mut patterns = vec![None; params.len()];
        match (single, multiple) {
            (Some(value), None) if params.len() == 1 => patterns[0] = Some(arrow_pattern(value)?),
            (None, Some(Field::Indices(slots))) if !slots.is_empty() => {
                for (&index, value) in slots {
                    *patterns.get_mut(index)? = Some(arrow_pattern(value)?);
                }
            }
            _ => return None,
        }
        for ((name, ty), pattern) in params.iter().zip(&patterns) {
            if name.is_empty() != pattern.is_some() || (pattern.is_some() && ty.is_some()) {
                return None;
            }
        }
        return Some(E::PatternLambda {
            params,
            patterns,
            body,
        });
    }
    if params.iter().any(|(name, _)| name.is_empty()) {
        return None;
    }
    Some(if let Some(body) = body {
        E::BlockLambda { params, body }
    } else if params.iter().any(|(_, ty)| ty.is_some()) {
        E::TypedLambda { params }
    } else {
        E::Lambda {
            params: params.into_iter().map(|p| p.0).collect(),
        }
    })
}

fn expr_kind(n: &Node) -> Option<E<'_>> {
    let plain = only(n, &[]);
    Some(match (n.kind.as_str(), n.children.as_slice()) {
        ("acl_vector_list", _) if plain => E::AclVectorList,
        ("direct_init" | "adaptor_init", _) if plain => E::DirectInit {
            braced: n.value.as_str() == Some("{"),
        },
        // Only a ranked vector declaration carries constructor type arguments.
        ("direct_init", _) if only(n, &["types"]) && n.value.as_str() == Some("(") => {
            let Field::Tuple(fields) = n.extra.get("types")? else {
                return None;
            };
            let [element, rank] = fields.as_slice() else {
                return None;
            };
            E::Call {
                name: "vec",
                method: false,
                types: vec![element.as_str()?, rank.as_str()?],
            }
        }
        ("default_init", []) if plain => E::DefaultInit,
        ("contextual_println", [_]) if only(n, &["bound", "parenthesized"]) => {
            E::ContextualPrintln {
                bound: Box::new(expr(n.extra.get("bound")?.as_node()?)),
                parenthesized: flag(n, "parenthesized")?,
            }
        }
        ("interpolated", _) if only(n, &["texts", "specs"]) => {
            E::Interpolated(crate::literal::Interpolation {
                texts: n.extra.get("texts")?.as_list()?,
                specs: n.extra.get("specs")?.as_list()?,
            })
        }
        ("literal", []) if only(n, &["type"]) => E::Literal {
            ty: n.extra.get("type")?.as_str()?,
            raw: n.value.as_str()?,
        },
        ("acl_call", _) if only(n, &["types"]) => E::Acl {
            name: n.value.as_str()?,
            types: strings(n.extra.get("types")?)?,
        },
        ("std_init", _) if only(n, &["braced"]) => E::StandardInit {
            ty: n.value.as_str()?,
            braced: flag(n, "braced")?,
        },
        ("std_call", _) if only(n, &["kwargs"]) => E::Standard(n.value.as_str()?),
        ("std_call", _) if only(n, &["kwargs", "types"]) => E::StandardTemplate {
            name: n.value.as_str()?,
            types: strings(n.extra.get("types")?)?,
        },
        ("cpp23_integer", _) if plain => {
            let Field::Cpp23(part) = &n.value else {
                return None;
            };
            if part.form() != kuma_syntax::cpp23::Form::Integer {
                return None;
            }
            E::NativeInteger(part)
        }
        ("cpp_expr", _) if plain && n.token.text == "cpp" => E::Native(Some(n.value.as_str()?)),
        ("cpp_stmt", _) if plain && n.token.text == "cpp" && n.value == Field::Null => {
            E::Native(None)
        }
        ("name", []) if plain => E::Name(n.value.as_str()?),
        ("exception_value", _) if plain => E::ExceptionValue(n.value.as_str()?),
        ("scalar_update", [_]) if only(n, &["postfix"]) => E::ScalarUpdate {
            decrement: match n.value.as_str()? {
                "++" => false,
                "--" => true,
                _ => return None,
            },
            postfix: flag(n, "postfix")?,
        },
        ("unary", [_]) if plain => E::Unary(n.value.as_str()?),
        ("binary", [_, _]) if plain => E::Binary(n.value.as_str()?),
        ("compare_chain", [_, _, _, ..]) if only(n, &["operators"]) => {
            let operators = n.extra.get("operators")?.as_list()?;
            if operators.len() + 1 != n.children.len() {
                return None;
            }
            E::CompareChain(
                operators
                    .iter()
                    .map(|field| {
                        let Field::Token(op) = field else {
                            return None;
                        };
                        Some((
                            op.text.as_str(),
                            Location::token(op.line, op.column, &op.text),
                        ))
                    })
                    .collect::<Option<_>>()?,
            )
        }
        ("index", [_, _]) if plain => E::Index,
        ("slice", [_, ..]) if only(n, &["present"]) => {
            let [Field::Bool(start), Field::Bool(stop), Field::Bool(step)] =
                n.extra.get("present")?.as_list()?
            else {
                return None;
            };
            E::Slice([*start, *stop, *step])
        }
        ("ternary", [_, _, _]) if plain => E::Conditional,
        ("array", _) if plain => E::Array,
        ("array_spread", _) if plain => E::ArraySpread,
        ("dict_spread", _) if plain => E::DictSpread,
        ("spread_element", [_]) if plain => E::SpreadElement,
        ("call_spread", _) if only(n, &["callee_token", "kwargs"]) => {
            let Field::Token(callee) = n.extra.get("callee_token")? else {
                return None;
            };
            let Field::Map(kwargs) = n.extra.get("kwargs")? else {
                return None;
            };
            E::CallSpread {
                name: n.value.as_str()?,
                callee: Location::token(callee.line, callee.column, &callee.text),
                keywords: kwargs
                    .iter()
                    .map(|(k, v)| Some((k.as_str(), expr(v.as_node()?))))
                    .collect::<Option<Vec<_>>>()?,
            }
        }
        ("dict_spread_entry", [_, _]) if plain => E::SpreadEntry,
        ("comprehension" | "set_comprehension", [_]) | ("dict_comprehension", [_, _])
            if only(n, &["clauses"]) =>
        {
            E::Comprehension {
                collection: match n.kind.as_str() {
                    "dict_comprehension" => Collection::Dict,
                    "set_comprehension" => Collection::Set,
                    _ => Collection::Vector,
                },
                clauses: n
                    .extra
                    .get("clauses")?
                    .as_list()?
                    .iter()
                    .map(|c| clause(c.as_node()?))
                    .collect::<Option<_>>()?,
            }
        }
        ("tuple", _) if plain => E::Tuple,
        ("member", [_]) if only(n, &["pointer"]) && !flag(n, "pointer")? => {
            E::Member(n.value.as_str()?)
        }
        ("lambda", _) => arrow(n)?,
        ("invoke", [_, ..]) if only(n, &["kwargs"]) => {
            let Field::Map(kwargs) = n.extra.get("kwargs")? else {
                return None;
            };
            E::Invoke {
                named: !kwargs.is_empty(),
            }
        }
        ("call", _)
            if n.value.as_str() == Some("convolution")
                && only(n, &["kwargs", "modulus"])
                && n.extra.contains_key("modulus") =>
        {
            if let Some(field) = n.extra.get("kwargs")
                && !matches!(field, Field::Map(kwargs) if kwargs.is_empty())
            {
                return None;
            }
            E::Call {
                name: "convolution",
                method: false,
                types: vec![n.extra.get("modulus")?.as_str()?],
            }
        }
        ("call", _) | ("method", [_, ..])
            if n.value.as_str() == Some("range_sum")
                && only(n, &["kwargs", "range_edges"])
                && n.extra.contains_key("range_edges") =>
        {
            let Field::Map(kwargs) = n.extra.get("kwargs")? else {
                return None;
            };
            E::RangeSum {
                method: n.kind == "method",
                edges: n
                    .extra
                    .get("range_edges")?
                    .as_list()?
                    .iter()
                    .map(|flag| match flag {
                        Field::Bool(v) => Some(*v),
                        _ => None,
                    })
                    .collect::<Option<_>>()?,
                kwargs: !kwargs.is_empty(),
            }
        }
        ("call", _) | ("method", [_, ..])
            if only(n, &["types", "kwargs", "pointer"])
                || n.value.as_str() == Some("between")
                    && only(n, &["kwargs", "interval_endpoints"]) =>
        {
            if flag(n, "pointer")? {
                return None;
            }
            if let Some(field) = n.extra.get("kwargs") {
                let Field::Map(kwargs) = field else {
                    return None;
                };
                if !kwargs.is_empty() {
                    let name = n.value.as_str()?;
                    // Sliced still has no typed keyword form.
                    if name == "sliced"
                        && n.extra
                            .get("types")
                            .is_some_and(|f| f.as_list().is_some_and(|v| !v.is_empty()))
                    {
                        return None;
                    }
                    if n.kind == "method"
                        && !crate::check::api_diagnostic::unknown_method(name)
                        && !matches!(
                            name,
                            "length"
                                | "is_palindrome"
                                | "prefix_function"
                                | "z_function"
                                | "kmp_search"
                                | "lis_member_indices"
                                | "lis_length"
                                | "inversion_count"
                                | "lis_indices"
                                | "prefix_lis_query"
                                | "lcs_length"
                                | "edit_distance"
                                | "next_smaller_indices"
                                | "sliding_window_max"
                                | "connected_component_ids"
                                | "strongly_connected_component_ids"
                                | "strongly_connected_component_groups"
                                | "find_cycle"
                                | "substr"
                                | "compare"
                                | "try_find_cycle"
                                | "euler_trail"
                                | "try_euler_trail"
                                | "low_link"
                                | "is_tree"
                                | "dijkstra"
                                | "bfs"
                                | "zero_one_bfs"
                                | "reachable"
                                | "distance"
                                | "parent"
                                | "parent_edge"
                                | "path_to"
                                | "edge_path_to"
                                | "negative"
                                | "well_defined"
                                | "has_negative_cycle"
                                | "adjacent"
                                | "reversed"
                                | "rerooting"
                                | "to_string"
                                | "graph_from_grid"
                                | "grid_passable"
                                | "grid_from_graph"
                                | "grid_id"
                                | "grid_rc"
                                | "to_graph"
                                | "to_graph_from_matrix"
                                | "grid_bfs"
                                | "bits"
                                | "jump"
                                | "tree_info"
                                | "tree_diameter"
                                | "is_ancestor"
                                | "heavy_light"
                                | "position"
                                | "vertex_at"
                                | "subtree"
                                | "lca"
                                | "path"
                                | "topological_order"
                                | "bipartite_colors"
                                | "condensation_graph"
                                | "connected_components"
                                | "topological_sort"
                                | "bipartite_coloring"
                                | "same"
                                | "sliding_window_min"
                                | "next_greater_indices"
                                | "windows"
                                | "abs"
                                | "split"
                                | "snapshot"
                                | "try_kth"
                                | "bisect_left"
                                | "bisect_right"
                                | "add"
                                | "build"
                                | "discard"
                                | "pop"
                                | "rectangles"
                                | "transform"
                                | "and_then"
                                | "or_else"
                                | "is_point_symmetric"
                                | "count_if"
                                | "all"
                                | "grid_bfs_dist_if"
                                | "expand_at"
                                | "transpose"
                                | "rotate90"
                                | "rotate90_left"
                                | "rotate180"
                                | "diagonal"
                                | "anti_diagonal"
                                | "find_subgrid"
                                | "copy_if"
                                | "partition"
                                | "stable_partition"
                                | "enumerate_view"
                                | "argmin"
                                | "argmax"
                                | "min_by"
                                | "max_by"
                                | "kth_largest_by"
                                | "kth_smallest_by"
                                | "reverse"
                                | "lower_bound_idx"
                                | "upper_bound_idx"
                                | "binary_search"
                                | "equal_range_idx"
                                | "search_n_idx"
                                | "copy"
                                | "copy_backward"
                                | "move"
                                | "move_backward"
                                | "rotate"
                                | "rotate_copy"
                                | "reverse_copy"
                                | "is_sorted"
                                | "includes"
                                | "set_union"
                                | "set_intersection"
                                | "set_difference"
                                | "set_symmetric_difference"
                                | "zip_view"
                                | "has_bit"
                                | "bit_count"
                                | "set_bits"
                                | "submasks"
                                | "combination_indices"
                                | "combinations"
                                | "kth_largest"
                                | "kth_smallest"
                                | "range_min"
                                | "range_max"
                                | "range_minmax"
                                | "range_span"
                                | "try_range_min"
                                | "try_range_max"
                                | "try_range_minmax"
                                | "try_range_span"
                                | "mex"
                                | "run_length_decode"
                                | "run_length_encode"
                                | "pairwise"
                                | "pairwise_view"
                                | "to_edge_list"
                                | "write_graph"
                                | "lowest_common_ancestor"
                                | "find"
                                | "rfind"
                                | "find_idx"
                                | "rfind_idx"
                                | "find_last_idx"
                                | "find_if_idx"
                                | "find_if_not_idx"
                                | "find_last_if_idx"
                                | "find_last_if_not_idx"
                                | "adjacent_find_idx"
                                | "partition_point_idx"
                                | "remove"
                                | "remove_if"
                                | "remove_copy"
                                | "erase_if"
                                | "replace"
                                | "replace_if"
                                | "replace_copy"
                                | "unique"
                                | "unique_copy"
                                | "unique_stable"
                                | "unique_by"
                                | "is_unique"
                                | "all_unique"
                                | "sort_unique"
                                | "count_by"
                                | "group_by"
                                | "sum_by_key"
                                | "partition_vec"
                                | "sum_by"
                                | "to_int"
                                | "to_ll"
                                | "to_double"
                                | "to_f64"
                                | "stoi"
                                | "stoll"
                                | "to_num"
                                | "cache_size"
                                | "dot"
                                | "mul_each"
                                | "concat"
                                | "repeat"
                                | "delta_update"
                                | "wrap0"
                                | "wrap1"
                                | "same_parity"
                                | "sgn"
                                | "sample"
                                | "shuffle"
                                | "splice"
                                | "some"
                                | "every"
                                | "reduce"
                                | "array"
                                | "in_array"
                                | "enumerate"
                                | "zip"
                                | "sliced"
                                | "insert_at"
                                | "emplace_at"
                                | "erase_at"
                                | "erase_range"
                                | "pop_at"
                                | "front"
                                | "back"
                                | "pop_front"
                                | "pop_back"
                                | "popv"
                                | "popb"
                                | "emplace_front"
                                | "emplace_back"
                                | "insert_range"
                                | "assign_range"
                                | "append_range"
                                | "prepend_range"
                                | "replace_with_range"
                                | "has_value"
                                | "value"
                                | "value_or"
                                | "reset"
                                | "none"
                                | "flip"
                                | "push"
                                | "emplace"
                                | "sort"
                                | "sorted"
                                | "equal"
                                | "is_permutation"
                                | "lexicographical_compare"
                                | "has_common"
                                | "set_union_of"
                                | "set_intersection_of"
                                | "set_difference_of"
                                | "set_symmetric_difference_of"
                                | "set_complement_of"
                                | "set_cartesian_product_of"
                                | "next_permutation"
                                | "prev_permutation"
                                | "make_heap"
                                | "sort_heap"
                                | "push_heap"
                                | "pop_heap"
                                | "inplace_merge"
                                | "nth_element"
                                | "partial_sort"
                                | "partial_sort_copy"
                                | "stable_sort"
                                | "argsort"
                                | "sorted_copy"
                                | "partition_copy"
                                | "is_partitioned"
                                | "lazy"
                                | "map"
                                | "filter"
                                | "fold"
                                | "any"
                                | "collect"
                                | "sum"
                                | "count"
                                | "is_heap"
                                | "min_element_idx"
                                | "max_element_idx"
                                | "minmax_element_idx"
                                | "is_sorted_until_idx"
                                | "is_heap_until_idx"
                                | "to_str"
                                | "to_set"
                                | "filter_vec"
                                | "map_vec"
                                | "map_if"
                                | "flat_map"
                                | "sort_by"
                                | "sorted_by"
                                | "row_count"
                                | "column_count"
                                | "empty"
                                | "size"
                                | "values"
                                | "at"
                                | "set"
                                | "get"
                                | "prod"
                                | "transposed"
                                | "insert"
                                | "erase"
                                | "erase_one"
                                | "contains"
                                | "clear"
                                | "reserve"
                                | "push_range"
                                | "push_front"
                                | "push_back"
                                | "resize"
                                | "shrink_to_fit"
                                | "assign"
                                | "max_size"
                                | "capacity"
                                | "at_wrap"
                                | "fill"
                                | "generate"
                                | "fill_range"
                                | "swap_ranges"
                                | "replace_all"
                                | "count_substr"
                                | "partition_text"
                                | "test"
                                | "or_shift_left"
                                | "iota"
                                | "remove_copy_if"
                                | "replace_copy_if"
                                | "search_idx"
                                | "find_end_idx"
                                | "find_first_of_idx"
                                | "mismatch_idx"
                                | "chunks"
                                | "product_all"
                                | "product_by"
                                | "sum_as"
                                | "sum_all"
                                | "count_all"
                                | "all_adjacent"
                                | "any_adjacent"
                                | "filter_adjacent"
                                | "all_pairs"
                                | "any_pair"
                                | "each_pair"
                                | "each_pair_eq"
                                | "each_ordered_pair"
                                | "all_of"
                                | "any_of"
                                | "none_of"
                                | "prefix_scan"
                                | "average"
                                | "variance"
                                | "stddev"
                                | "scan"
                                | "rd"
                                | "in"
                                | "in_tuple"
                                | "fold_left"
                                | "fold_right"
                                | "for_each"
                                | "frequencies"
                                | "fold_left_first"
                                | "fold_right_last"
                                | "fold_left_with_iter"
                                | "fold_left_first_with_iter"
                                | "indices"
                                | "index"
                                | "lower_bound"
                                | "upper_bound"
                                | "all_equal"
                                | "any_equal"
                                | "between"
                                | "find_first_of"
                                | "find_last_of"
                                | "find_first_not_of"
                                | "find_last_not_of"
                                | "diagonal_sum"
                        )
                    {
                        return None;
                    }
                    // The syntax map is keyed by spelling. Preserve evaluation
                    // order for calls such as move(start=f(), end=g()).
                    let mut keywords = kwargs
                        .iter()
                        .map(|(key, value)| Some((key.as_str(), expr(value.as_node()?))))
                        .collect::<Option<Vec<_>>>()?;
                    keywords.sort_by_key(|(_, arg)| (arg.site.line, arg.site.column));
                    if n.kind == "call" && name == "input" {
                        let types = n.extra.get("types").and_then(strings).unwrap_or_default();
                        // Keep set counts and validators on the typed collection path.
                        if !matches!(types.as_slice(), [t] if t.starts_with("set<")) {
                            return Some(E::InputOptions { types, keywords });
                        }
                    }
                    return Some(E::KeywordCall {
                        name,
                        method: n.kind == "method",
                        keywords,
                    });
                }
            }
            if n.kind == "call" && n.value.as_str() == Some("trace") {
                return Some(E::Trace(
                    n.children
                        .iter()
                        .map(|a| {
                            a.extra
                                .get("trace_name")
                                .and_then(Field::as_str)
                                .unwrap_or_default()
                        })
                        .collect(),
                ));
            }
            E::Call {
                name: n.value.as_str()?,
                method: n.kind == "method",
                types: match n
                    .extra
                    .get("types")
                    .or_else(|| n.extra.get("interval_endpoints"))
                {
                    Some(Field::Tuple(edges)) if n.value.as_str() == Some("between") => {
                        edges.iter().map(Field::as_str).collect::<Option<_>>()?
                    }
                    Some(field) => strings(field)?,
                    None => vec![],
                },
            }
        }
        _ => return None,
    })
}

fn pattern(n: &Node) -> Option<Pattern<'_>> {
    if flag(n, "reference")? || flag(n, "cpp_reference")? {
        return None;
    }
    binding_pattern(n)
}

fn binding_pattern(n: &Node) -> Option<Pattern<'_>> {
    if n.kind == "bind_tuple"
        && let Some(Field::Int(rest)) = n.extra.get("rest_index")
    {
        if !only(
            n,
            &[
                "readonly",
                "rest_index",
                "reference",
                "cpp_reference",
                "structured",
            ],
        ) || *rest >= n.children.len()
        {
            return None;
        }
        let fields = n
            .children
            .iter()
            .enumerate()
            .map(|(i, child)| {
                if child.kind != "bind_name"
                    || !only(child, &["rest_index"])
                    || (i == *rest) != child.extra.contains_key("rest_index")
                {
                    return None;
                }
                Some(Pattern::Name(child.value.as_str()?, site(child)))
            })
            .collect::<Option<_>>()?;
        return Some(Pattern::Unpack(fields, *rest, site(n)));
    }
    if !only(n, &["readonly", "reference", "cpp_reference", "structured"]) {
        return None;
    }
    match (n.kind.as_str(), n.children.as_slice()) {
        ("bind_name", []) => Some(Pattern::Name(n.value.as_str()?, site(n))),
        ("bind_tuple", [_, _, ..]) if n.children.iter().all(|p| p.extra.is_empty()) => {
            Some(Pattern::Tuple(
                n.children.iter().map(pattern).collect::<Option<_>>()?,
                site(n),
            ))
        }
        _ => None,
    }
}

fn block<'a>(n: &'a Node, key: &str) -> Option<Vec<Statement<'a>>> {
    n.extra
        .get(key)?
        .as_list()?
        .iter()
        .map(|v| Some(statement(v.as_node()?)))
        .collect()
}

fn initializer<'a>(n: &'a Node, key: &str) -> Option<Option<Box<Statement<'a>>>> {
    match n.extra.get(key) {
        None | Some(Field::Null) => Some(None),
        Some(field) => Some(Some(Box::new(statement(field.as_node()?)))),
    }
}

fn parameter(value: &Field) -> Option<(&str, &str)> {
    let Field::Tuple(parts) = value else {
        return None;
    };
    let [name, ty] = parts.as_slice() else {
        return None;
    };
    Some((name.as_str()?, ty.as_str()?))
}

pub fn statement(node: &Node) -> Statement<'_> {
    Statement {
        site: site(node),
        kind: statement_kind(node).unwrap_or(S::Unsupported(&node.kind)),
    }
}

fn handler(n: &Node) -> Option<Handler<'_>> {
    if n.kind != "catch" || !only(n, &["type_token", "name", "const", "reference", "body"]) {
        return None;
    }
    let Field::Token(ty) = n.extra.get("type_token")? else {
        return None;
    };
    let name = match n.extra.get("name")? {
        Field::Null => None,
        Field::Token(t) => Some((t.text.as_str(), Location::token(t.line, t.column, &t.text))),
        _ => return None,
    };
    Some(Handler {
        ty: match &n.value {
            Field::Null => None,
            spelling => Some((
                spelling.as_str()?,
                Location::token(ty.line, ty.column, &ty.text),
            )),
        },
        name,
        readonly: flag(n, "const")?,
        reference: flag(n, "reference")?,
        body: block(n, "body")?,
    })
}

fn label(n: &Node) -> Option<SwitchLabel<'_>> {
    if n.kind != "switch_label" || !only(n, &["body"]) || n.children.len() > 1 {
        return None;
    }
    Some(SwitchLabel {
        site: site(n),
        operand: n.children.first().map(expr),
        body: block(n, "body")?,
    })
}

fn statement_kind(n: &Node) -> Option<S<'_>> {
    let plain = n.extra.is_empty();
    Some(match (n.kind.as_str(), n.children.as_slice()) {
        ("cpp23", _) => {
            let Field::Cpp23(part) = &n.value else {
                return None;
            };
            let (body, otherwise) = if part.form().is_header() && only(n, &["body", "else"]) {
                (block(n, "body")?, block(n, "else")?)
            } else if !part.form().is_header() && plain {
                (Vec::new(), Vec::new())
            } else {
                return None;
            };
            S::Cpp23 {
                part,
                args: n.children.iter().map(expr).collect(),
                body,
                otherwise,
            }
        }
        ("record", []) if only(n, &["fields"]) => S::Record {
            name: n.value.as_str()?,
            fields: n
                .extra
                .get("fields")?
                .as_list()?
                .iter()
                .map(|value| {
                    let field = value.as_node()?;
                    if field.kind != "field" || !only(field, &["type"]) {
                        return None;
                    }
                    Some((
                        site(field),
                        field.extra.get("type")?.as_str()?,
                        strings(&field.value)?,
                    ))
                })
                .collect::<Option<_>>()?,
        },
        ("function", []) if only(n, &["params", "result", "syntax", "body"]) => S::Function {
            name: n.value.as_str()?,
            params: n
                .extra
                .get("params")?
                .as_list()?
                .iter()
                .map(parameter)
                .collect::<Option<_>>()?,
            result: optional(n, "result")?,
            fn_syntax: n.extra.get("syntax")?.as_str()? == "fn",
            body: block(n, "body")?,
        },
        ("main_entry", []) if only(n, &["body"]) => S::Main(block(n, "body")?),
        ("ref_declare" | "structured_declare", [init]) if only(n, &["pattern", "type"]) => {
            let p = n.extra.get("pattern")?.as_node()?;
            S::Reference {
                structured: n.kind == "structured_declare",
                pattern: binding_pattern(p)?,
                annotation: optional(n, "type")?,
                reference: flag(p, "reference")?,
                readonly: flag(p, "readonly")?,
                init: expr(init),
            }
        }
        ("control_initializers", children) if plain && !children.is_empty() => {
            S::ControlInitializers(children.iter().map(statement).collect())
        }
        ("declare_group", children) if plain && children.len() >= 2 => {
            let declarations = children.iter().map(statement).collect::<Vec<_>>();
            if declarations
                .iter()
                .any(|child| !matches!(&child.kind, S::Declare { names, .. } if names.len() == 1))
            {
                return None;
            }
            S::DeclareGroup(declarations)
        }
        ("declare", [init])
            if only(n, &["type", "name_tokens", "rest_index"])
                && n.extra.contains_key("rest_index") =>
        {
            let Field::Int(rest) = n.extra.get("rest_index")? else {
                return None;
            };
            let names = strings(&n.value)?;
            if *rest >= names.len() || optional(n, "type")?.is_some() {
                return None;
            }
            let tokens = n.extra.get("name_tokens").and_then(Field::as_list);
            let fields = names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let at = match tokens.and_then(|t| t.get(i)) {
                        Some(Field::Token(token)) => {
                            Location::token(token.line, token.column, &token.text)
                        }
                        _ => site(n),
                    };
                    Pattern::Name(name, at)
                })
                .collect();
            S::Reference {
                structured: true,
                pattern: Pattern::Unpack(fields, *rest, site(n)),
                annotation: None,
                reference: false,
                readonly: false,
                init: expr(init),
            }
        }
        ("declare", [init]) if only(n, &["type", "readonly", "name_tokens"]) => S::Declare {
            names: strings(&n.value)?,
            annotation: optional(n, "type")?,
            readonly: flag(n, "readonly")?,
            init: expr(init),
        },
        ("assign", [lhs, rhs])
            if only(n, &["operator_token"])
                && lhs.kind == "name"
                && lhs.extra.is_empty()
                && lhs.children.is_empty() =>
        {
            S::Assign {
                name: lhs.value.as_str()?,
                op: n.value.as_str()?,
                rhs: expr(rhs),
            }
        }
        ("assign", [lhs, rhs])
            if only(n, &["operator_token"])
                && (matches!(
                    lhs.kind.as_str(),
                    "index" | "member" | "call" | "invoke" | "slice"
                ) || (lhs.kind == "unary" && lhs.value.as_str() == Some("*"))
                    || (lhs.kind == "method"
                        && matches!(
                            lhs.value.as_str(),
                            Some("at" | "front" | "back" | "top")
                        ))) =>
        {
            let Field::Token(op) = n.extra.get("operator_token")? else {
                return None;
            };
            S::AssignTarget {
                lhs: expr(lhs),
                op: n.value.as_str()?,
                operator: Location::token(op.line, op.column, &op.text),
                rhs: expr(rhs),
            }
        }
        ("read", [_, ..]) if only(n, &["index1"]) => S::Read {
            targets: n.children.iter().map(expr).collect(),
            index1: flag(n, "index1")?,
        },
        ("write", [_, ..]) if plain => S::Write(n.children.iter().map(expr).collect()),
        ("cpp_stmt", _) if plain => S::Expression(expr(n)),
        ("exprstmt", [expression]) if plain => S::Expression(expr(expression)),
        ("entry_return", [] | [_]) if only(n, &["direct_input"]) => {
            S::EntryReturn(n.children.first().map(expr))
        }
        ("return", [] | [_]) if only(n, &["direct_input"]) => S::Return {
            value: n.children.first().map(expr),
            direct_input: flag(n, "direct_input")?,
        },
        ("if", [test]) if only(n, &["initializer", "body", "else"]) => S::If {
            initializer: initializer(n, "initializer")?,
            test: expr(test),
            body: block(n, "body")?,
            otherwise: block(n, "else")?,
        },
        ("while" | "do_while", [test]) if only(n, &["initializer", "body"]) => S::While {
            post_test: n.kind == "do_while",
            initializer: initializer(n, "initializer")?,
            test: expr(test),
            body: block(n, "body")?,
        },
        ("counted_for", [] | [_])
            if only(
                n,
                &["initializers", "condition_declaration", "updates", "body"],
            ) =>
        {
            let condition_declaration = initializer(n, "condition_declaration")?;
            if let Some(declaration) = &condition_declaration
                && !matches!((&declaration.kind, n.children.as_slice()),
                    (S::Declare { names, .. }, [test]) if names.len() == 1
                        && test.kind == "name" && test.value.as_str() == Some(names[0]))
            {
                return None;
            }
            S::CountedFor {
                initializers: block(n, "initializers")?,
                condition_declaration,
                test: n.children.first().map(expr),
                updates: block(n, "updates")?,
                body: block(n, "body")?,
            }
        }
        ("rep", [count]) if only(n, &["body"]) => S::Rep {
            name: n.value.as_str()?,
            count: expr(count),
            body: block(n, "body")?,
        },
        ("for", [source]) if only(n, &["pattern", "type", "body"]) => {
            let binding = n.extra.get("pattern")?.as_node()?;
            if flag(binding, "reference")? {
                let readonly = flag(binding, "readonly")?;
                return Some(S::ReferenceFor {
                    pattern: binding_pattern(binding)?,
                    readonly,
                    allow_temporary: readonly
                        || flag(binding, "structured")?
                        || flag(binding, "cpp_reference")?,
                    annotation: optional(n, "type")?,
                    source: expr(source),
                    body: block(n, "body")?,
                });
            }
            S::For {
                pattern: pattern(binding)?,
                structured: flag(binding, "structured")?,
                readonly: flag(binding, "readonly")?,
                annotation: optional(n, "type")?,
                source: expr(source),
                body: block(n, "body")?,
            }
        }
        ("throw", [] | [_]) if plain => S::Throw(n.children.first().map(expr)),
        ("try", []) if only(n, &["body", "handlers", "finally"]) => S::Try {
            body: block(n, "body")?,
            handlers: n
                .extra
                .get("handlers")?
                .as_list()?
                .iter()
                .map(|v| handler(v.as_node()?))
                .collect::<Option<_>>()?,
            cleanup: match n.extra.get("finally")? {
                Field::Null => None,
                Field::Node(cleanup) if cleanup.kind == "finally" && only(cleanup, &["body"]) => {
                    Some((site(cleanup), block(cleanup, "body")?))
                }
                _ => return None,
            },
        },
        ("case_block", []) if only(n, &["body"]) => S::CaseBlock(block(n, "body")?),
        ("switch", [subject]) if only(n, &["cases", "initializer"]) => S::Switch {
            initializer: initializer(n, "initializer")?,
            subject: expr(subject),
            labels: n
                .extra
                .get("cases")?
                .as_list()?
                .iter()
                .map(|v| label(v.as_node()?))
                .collect::<Option<_>>()?,
        },
        ("break", []) if plain => S::Break,
        ("continue", []) if plain => S::Continue,
        _ => return None,
    })
}

/// Preserve the envelope of the original tokens retained by each syntax node.
/// Truncated punctuation (for example a closing brace) has no node token. The
/// envelope is useful for diagnostics, not for rewriting the original text.
pub(crate) struct Extents<'a> {
    index: kuma_core::LineIndex<'a>,
    by_node: std::collections::BTreeMap<(&'a str, usize, usize), kuma_core::Span>,
}

impl<'a> Extents<'a> {
    pub fn new(source: &'a str, nodes: &'a [Node]) -> Self {
        let mut this = Self {
            index: kuma_core::LineIndex::new(source),
            by_node: Default::default(),
        };
        for n in nodes {
            this.visit(n);
        }
        this
    }

    pub fn get(&self, kind: &str, at: Location) -> Option<kuma_core::Span> {
        self.by_node.get(&(kind, at.line, at.column)).copied()
    }

    fn token(&self, token: &kuma_syntax::Token) -> Option<kuma_core::Span> {
        token.span(&self.index)
    }

    fn visit(&mut self, n: &'a Node) -> Option<kuma_core::Span> {
        let mut span = self.token(&n.token);
        for child in &n.children {
            extend(&mut span, self.visit(child));
        }
        self.field(&n.value, &mut span);
        for value in n.extra.values() {
            self.field(value, &mut span);
        }
        if let Some(s) = span {
            self.by_node
                .insert((&n.kind, n.token.line, n.token.column), s);
        }
        span
    }

    fn field(&mut self, field: &'a Field, span: &mut Option<kuma_core::Span>) {
        match field {
            Field::Token(t) => extend(span, self.token(t)),
            Field::Node(n) => extend(span, self.visit(n)),
            Field::Tuple(list) | Field::List(list) => {
                for value in list {
                    self.field(value, span);
                }
            }
            Field::Map(map) => {
                for value in map.values() {
                    self.field(value, span);
                }
            }
            Field::Indices(map) => {
                for value in map.values() {
                    self.field(value, span);
                }
            }
            _ => {}
        }
    }
}

fn extend(dest: &mut Option<kuma_core::Span>, other: Option<kuma_core::Span>) {
    if let Some(other) = other {
        let span = dest.get_or_insert(other);
        span.start = span.start.min(other.start);
        span.end = span.end.max(other.end);
    }
}
