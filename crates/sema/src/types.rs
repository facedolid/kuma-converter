use crate::Diagnostic;
use std::fmt;

/// Structural identity includes callback specializations and dynamic modulus guards.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Type {
    pub name: String,
    pub args: Vec<Type>,
    pub callbacks: Vec<String>,
    pub modulus_guards: Vec<Type>,
}

impl Type {
    pub fn named(name: impl Into<String>) -> Self {
        Self::new(name, Vec::new())
    }

    pub fn new(name: impl Into<String>, args: Vec<Self>) -> Self {
        Self {
            name: name.into(),
            args,
            callbacks: Vec::new(),
            modulus_guards: Vec::new(),
        }
    }

    pub fn modulus(&self) -> Option<u32> {
        match self.name.as_str() {
            "mint998244353" => Some(998244353),
            "mint1000000007" => Some(1000000007),
            "modint" => self.args.first()?.name.parse().ok(),
            _ => None,
        }
    }

    pub(crate) fn is_acl_dynamic(&self) -> bool {
        matches!(
            self.name.as_str(),
            "atcoder::dynamic_modint" | "atcoder::modint"
        )
    }

    pub fn is_modint(&self) -> bool {
        self.name == "dynamic_modint" || self.is_acl_dynamic() || self.modulus().is_some()
    }

    pub fn is_integer(&self) -> bool {
        matches!(
            self.name.as_str(),
            "i32" | "i64" | "i128" | "u32" | "u64" | "u128"
        )
    }

    pub fn is_numeric(&self) -> bool {
        self.is_integer() || matches!(self.name.as_str(), "f64" | "ld")
    }

    // Type spelling alone does not instantiate a container. Check the keys
    // when constructing storage, including empty and nested initializers.
    pub(crate) fn check_hash_containers(&self) -> Result<(), Diagnostic> {
        if self.name.starts_with("unordered_")
            && let Some(key) = self.args.first()
        {
            key.check_hash_key(&self.name)?;
        }
        self.args.iter().try_for_each(Self::check_hash_containers)
    }

    pub(crate) fn check_hash_key(&self, container: &str) -> Result<(), Diagnostic> {
        if self.is_numeric()
            || matches!(self.name.as_str(), "char" | "bool" | "string")
            || self.name == "Point"
                && self
                    .args
                    .first()
                    .is_some_and(|t| matches!(t.name.as_str(), "i32" | "i64" | "u32" | "u64"))
        {
            return Ok(());
        }
        Err(Diagnostic::new(format!(
            "{container} のキー型には数値・文字列・char・bool、または32/64ビット整数のPointを使ってください"
        )))
    }

    /// The narrower NUMBER category used for ordinary arithmetic in compiler.py.
    pub fn is_number(&self) -> bool {
        matches!(self.name.as_str(), "i32" | "i64" | "f64")
    }

    pub fn scalar_sum_type(&self) -> Option<Self> {
        match self.name.as_str() {
            "i32" | "i64" | "u32" => Some(Self::named("i64")),
            _ if self.is_numeric() || self.is_modint() => Some(self.clone()),
            _ => None,
        }
    }

    pub fn owned(&self, allow_void: bool) -> Result<(), Diagnostic> {
        fn contains(ty: &Type, names: &[&str]) -> bool {
            names.contains(&ty.name.as_str()) || ty.args.iter().any(|arg| contains(arg, names))
        }
        if contains(
            self,
            &["recur", "memoize", "recursive_self", "memoized_self"],
        ) {
            return Err(Diagnostic::new(
                "再帰関数はローカル名への束縛と呼び出しに使ってください",
            ));
        }
        if contains(self, &["lazy_segment_tree"]) {
            return Err(Diagnostic::new(
                "lazy_segment_tree はローカル変数、または型を指定した引数・戻り値に使ってください",
            ));
        }
        if self.name == "function" {
            return Err(Diagnostic::new(
                "関数はローカル名・呼び出し・map/filter/他アローの引数にだけ使えます。返却やコンテナ保存は未対応です",
            ));
        }
        if self.name == "range" || (self.name == "void" && !allow_void) {
            return Err(Diagnostic::new("ここには所有する値が必要です"));
        }
        Ok(())
    }

    pub fn binding_fields(&self) -> Vec<Self> {
        match (self.name.as_str(), self.args.as_slice()) {
            ("tuple" | "pair", fields) => fields.to_vec(),
            ("Point", [element, n]) if n.name == "2" || n.name == "3" => {
                vec![element.clone(); if n.name == "2" { 2 } else { 3 }]
            }
            _ => vec![],
        }
    }

    pub fn iter_element(&self) -> Result<Self, Diagnostic> {
        let ty = match (self.name.as_str(), self.args.as_slice()) {
            ("matrix", [element]) => Self::new("vec", vec![element.clone()]),
            ("windows_view", [source]) => Self::new("window_row", vec![source.clone()]),
            ("window_row", [source]) if source.name == "string" => Self::named("char"),
            ("window_row", [source]) if !source.args.is_empty() => source.args[0].clone(),
            ("rectangles_view", args) => Self::new("rectangle", args.to_vec()),
            ("enumerate_view", [_, element, ..]) => {
                Self::new("tuple", vec![Self::named("i64"), element.clone()])
            }
            (
                "vec"
                | "array"
                | "list"
                | "set"
                | "multiset"
                | "unordered_set"
                | "unordered_multiset"
                | "submasks_view"
                | "subsets_view"
                | "zip_view"
                | "product_view"
                | "combination_indices_view"
                | "combinations_view",
                [first, ..],
            ) => first.clone(),
            ("dict" | "multimap" | "unordered_map" | "unordered_multimap", [key, value]) => {
                Self::new("pair", vec![key.clone(), value.clone()])
            }
            ("string", []) => Self::named("char"),
            ("range", _) => Self::named("i64"),
            ("set_bits_view", _) => Self::named("i32"),
            _ => {
                return Err(Diagnostic::new(
                    "走査対象は配列・文字列・整数範囲・set・dictにしてください",
                ));
            }
        };
        Ok(ty)
    }

    pub fn loop_element(&self) -> Result<Self, Diagnostic> {
        match (self.name.as_str(), self.args.as_slice()) {
            ("interval_set", args) => {
                let endpoint = args.first().cloned().unwrap_or_else(|| Self::named("i64"));
                Ok(Self::new("pair", vec![endpoint; 2]))
            }
            ("SortedList" | "deque" | "Point", [first, ..]) => Ok(first.clone()),
            _ => self.iter_element(),
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.args.is_empty() {
            let name = self.name.strip_prefix("record:").unwrap_or(&self.name);
            return f.write_str(name.strip_prefix("geo:").unwrap_or(name));
        }
        write!(f, "{}<", self.name)?;
        for (i, arg) in self.args.iter().enumerate() {
            if i != 0 {
                f.write_str(",")?;
            }
            write!(f, "{arg}")?;
        }
        if self.name == "lazy_segment_tree" {
            for callback in &self.callbacks {
                let code = callback.strip_prefix("&::kuma_gen_fn_").unwrap_or(callback);
                write!(f, ",{}", code.rsplit_once('_').map_or(code, |p| p.0))?;
            }
        }
        f.write_str(">")
    }
}
