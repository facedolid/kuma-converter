//! Names crossing the checked Kuma / libstdc++ boundary. The parser and
//! editor share spellings. Only sema decides which calls and values are safe.
pub const TYPES: &[(&str, &str)] = &[
    ("array", "array"),
    ("bitset", "bitset"),
    ("deque", "deque"),
    ("list", "list"),
    ("map", "map"),
    ("multimap", "map"),
    ("multiset", "set"),
    ("pair", "utility"),
    ("queue", "queue"),
    ("set", "set"),
    ("stack", "stack"),
    ("string", "string"),
    ("tuple", "tuple"),
    ("unordered_map", "unordered_map"),
    ("unordered_multimap", "unordered_map"),
    ("unordered_multiset", "unordered_set"),
    ("unordered_set", "unordered_set"),
    ("vector", "vector"),
];

pub fn type_header(name: &str) -> Option<&'static str> {
    TYPES
        .iter()
        .find_map(|&(ty, header)| (name == ty).then_some(header))
}

// Parameter names describe the most common form and drive snippets only.
// Do not infer overloads or return types from the editor text.
pub struct Function {
    pub name: &'static str,
    pub header: &'static str,
    pub args: &'static str,
    pub result: &'static str,
}

macro_rules! functions {
    ($( $header:literal => { $( $name:literal: $args:literal => $result:literal ),+ $(,)? } ),+ $(,)?) => {
        pub const FUNCTIONS: &[Function] = &[
            $($(Function { name: $name, header: $header, args: $args, result: $result },)+)+
        ];
    };
}

functions! {
    "numeric" => {
        "gcd": "a, b" => "common_type_t<M, N>",
        "lcm": "a, b" => "common_type_t<M, N>",
        "midpoint": "a, b" => "T",
        "accumulate": "a.begin(), a.end(), init" => "T (init)",
        "iota": "a.begin(), a.end(), value" => "void",
    },
    "iterator" => {
        "begin": "a" => "iterator",
        "end": "a" => "iterator",
        "cbegin": "a" => "const_iterator",
        "cend": "a" => "const_iterator",
        "size": "a" => "size_type",
        "ssize": "a" => "signed size",
        "empty": "a" => "bool",
    },
    "ranges" => {
        "ranges::begin": "a" => "iterator_t<R>",
        "ranges::end": "a" => "sentinel_t<R>",
        "ranges::cbegin": "a" => "const_iterator_t<R>",
        "ranges::cend": "a" => "const_sentinel_t<R>",
        "ranges::size": "a" => "range_size_t<R>",
        "ranges::ssize": "a" => "signed size",
        "ranges::empty": "a" => "bool",
    },
    "algorithm" => {
        "min": "x, y" => "const T&",
        "max": "x, y" => "const T&",
        "minmax": "x, y" => "pair<const T&, const T&>",
        "clamp": "x, lo, hi" => "const T&",
        "sort": "a.begin(), a.end()" => "void",
        "stable_sort": "a.begin(), a.end()" => "void",
        "reverse": "a.begin(), a.end()" => "void",
        "is_sorted": "a.begin(), a.end()" => "bool",
        "next_permutation": "a.begin(), a.end()" => "bool",
        "prev_permutation": "a.begin(), a.end()" => "bool",
        "find": "a.begin(), a.end(), value" => "iterator",
        "min_element": "a.begin(), a.end()" => "iterator",
        "max_element": "a.begin(), a.end()" => "iterator",
        "lower_bound": "a.begin(), a.end(), value" => "iterator",
        "upper_bound": "a.begin(), a.end(), value" => "iterator",
        "binary_search": "a.begin(), a.end(), value" => "bool",
        "count": "a.begin(), a.end(), value" => "difference_type",
        "fill": "a.begin(), a.end(), value" => "void",
        "ranges::sort": "a" => "borrowed_iterator_t<R>",
        "ranges::stable_sort": "a" => "borrowed_iterator_t<R>",
        "ranges::reverse": "a" => "borrowed_iterator_t<R>",
        "ranges::is_sorted": "a" => "bool",
        "ranges::find": "a, value" => "borrowed_iterator_t<R>",
        "ranges::min_element": "a" => "borrowed_iterator_t<R>",
        "ranges::max_element": "a" => "borrowed_iterator_t<R>",
        "ranges::lower_bound": "a, value" => "borrowed_iterator_t<R>",
        "ranges::upper_bound": "a, value" => "borrowed_iterator_t<R>",
        "ranges::binary_search": "a, value" => "bool",
        "ranges::count": "a, value" => "range_difference_t<R>",
        "ranges::fill": "a, value" => "borrowed_iterator_t<R>",
        "ranges::min": "a" => "range_value_t<R>",
        "ranges::max": "a" => "range_value_t<R>",
    },
    "utility" => {
        "swap": "a, b" => "void",
        "make_pair": "a, b" => "pair<T, U>",
    },
    "tuple" => {
        "get": "value" => "tuple_element_t<I, T>&",
        "make_tuple": "a, b" => "tuple<T...>",
    },
    "bit" => {
        "popcount": "x" => "int",
        "countl_zero": "x" => "int",
        "countr_zero": "x" => "int",
        "countl_one": "x" => "int",
        "countr_one": "x" => "int",
        "bit_width": "x" => "int",
        "has_single_bit": "x" => "bool",
        "bit_floor": "x" => "T",
        "bit_ceil": "x" => "T",
    },
    "functional" => {
        "greater": "" => "greater<>",
        "less": "" => "less<>",
        "plus": "" => "plus<>",
        "multiplies": "" => "multiplies<>",
    },
    "cmath" => {
        "abs": "x" => "T",
        "sqrt": "x" => "floating-point",
        "floor": "x" => "floating-point",
        "ceil": "x" => "floating-point",
        "round": "x" => "floating-point",
        "hypot": "x, y" => "floating-point",
        "pow": "x, y" => "floating-point",
    },
}

pub fn function(name: &str) -> Option<&'static Function> {
    FUNCTIONS.iter().find(|entry| entry.name == name)
}

pub fn is_header(name: &str) -> bool {
    matches!(
        name,
        "bits/stdc++.h" | "ranges" | "iostream" | "exception" | "stdexcept"
    ) || TYPES.iter().any(|&(_, header)| name == header)
        || FUNCTIONS.iter().any(|entry| entry.header == name)
}

/// C++ regions can contain @bindings and other tokens outside the Kuma
/// grammar. Inspect only the qualified paths left after masking literals and
/// comments. Never derive an include path from an arbitrary identifier.
pub fn qualified_headers(source: &str) -> (bool, std::collections::BTreeSet<&'static str>) {
    let mut standard = false;
    let mut acl = std::collections::BTreeSet::new();
    if !source.contains("::") || !(source.contains("std") || source.contains("atcoder")) {
        return (standard, acl);
    }
    let code = crate::code_mask(source, Default::default()).text;
    let word = |ch: char| ch == '_' || ch.is_alphanumeric();
    for (i, _) in code.match_indices("::") {
        let head = code[..i].trim_end();
        if let Some(before) = head.strip_suffix("std") {
            standard |= !before.ends_with(word);
        } else if let Some(before) = head.strip_suffix("atcoder") {
            if before.ends_with(word) {
                continue;
            }
            let tail = code[i + 2..].trim_start();
            let name = &tail[..tail.find(|ch| !word(ch)).unwrap_or(tail.len())];
            if let Some(header) = crate::acl::header(name) {
                acl.insert(header);
            }
        }
    }
    (standard, acl)
}
