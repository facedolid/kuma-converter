//! Explicit names from the pinned AtCoder Library. Plain Kuma calls never
//! consult this table. The editor and checked parser share the same surface.
use crate::standard::Function;

pub const TYPES: &[(&str, &str)] = &[
    ("dsu", "dsu"),
    ("modint", "modint"),
    ("static_modint", "modint"),
    ("dynamic_modint", "modint"),
    ("modint998244353", "modint"),
    ("modint1000000007", "modint"),
];

pub const FUNCTIONS: &[Function] = &[
    Function {
        name: "convolution",
        header: "convolution",
        args: "a, b",
        result: "vector<T>",
    },
    Function {
        name: "convolution_ll",
        header: "convolution",
        args: "a, b",
        result: "vector<long long>",
    },
];

pub const DSU_METHODS: &[(&str, &str, &str)] = &[
    ("merge", "a, b", "int"),
    ("same", "a, b", "bool"),
    ("leader", "a", "int"),
    ("size", "a", "int"),
    ("groups", "", "vector<vector<int>>"),
];

pub const MODINT_METHODS: &[(&str, &str, &str)] = &[
    ("val", "", "int"),
    ("mod", "", "int"),
    ("pow", "n", "mint"),
    ("inv", "", "mint"),
];

pub fn type_header(name: &str) -> Option<&'static str> {
    TYPES
        .iter()
        .find_map(|&(ty, header)| (name == ty).then_some(header))
}

pub fn header(name: &str) -> Option<&'static str> {
    let name = name.split("::").next()?;
    type_header(name).or_else(|| FUNCTIONS.iter().find(|f| f.name == name).map(|f| f.header))
}
