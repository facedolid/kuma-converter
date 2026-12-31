//! Type spellings and speculative template argument lists.

use super::*;

pub(super) use crate::standard::type_header as std_type_header;

fn decimal(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

pub(super) fn vec_dimension(text: &str, token: &Token) -> Result<usize, KumaError> {
    let digits = text.trim_start_matches('0');
    if digits.is_empty() || !decimal(text) {
        return Err(KumaError::new(
            "vec の次元数には正の10進整数リテラルを使ってください",
            token.clone(),
        ));
    }
    // Parse only the significant digits. An arbitrarily long zero prefix is legal.
    match digits.parse::<u8>() {
        Ok(dim @ 1..=128) => Ok(usize::from(dim)),
        _ => Err(KumaError::new(
            "vec の次元数が大きすぎます（上限は128）",
            token.clone(),
        )),
    }
}

fn kuma_template(name: &str) -> bool {
    matches!(
        name,
        "coordinate_compressor"
            | "fenwick"
            | "range_fenwick"
            | "imos"
            | "imos2d"
            | "optional"
            | "setpq"
            | "list"
            | "matrix"
            | "multiset"
            | "multimap"
            | "unordered_set"
            | "unordered_multiset"
            | "unordered_map"
            | "unordered_multimap"
            | "segment_tree"
            | "disjoint_sparse_table"
            | "sliding_window_aggregation"
            | "sparse_table"
            | "subset_sum_counter"
            | "comb"
            | "weighted_union_find"
            | "interval_set"
            | "k_smallest_sum"
            | "rolling_hash"
            | "max_flow"
            | "min_cost_flow"
            | "range_add_range_sum"
            | "range_add_range_min"
            | "range_add_range_max"
            | "range_assign_range_min"
            | "range_assign_range_sum"
            | "gauss_jordan_result"
            | "shaped_gauss_jordan_result"
            | "linear_system_result"
            | "minimum_spanning_forest"
            | "shortest_path_result"
            | "tree_diameter_result"
            | "lowest_common_ancestor"
            | "bellman_ford_result"
            | "floyd_warshall_result"
            | "graph"
            | "dp_options"
    )
}

impl Parser {
    pub(super) fn restore_type_trial(&mut self, position: usize, depth: usize, split_mark: usize) {
        self.position = position;
        self.group_depth = depth;
        for (index, token) in self.type_splits.drain(split_mark..).rev() {
            self.tokens[index] = token;
        }
    }

    pub(super) fn joined(left: &Token, right: &Token) -> bool {
        left.line == right.line && left.column + left.text.chars().count() == right.column
    }

    pub(super) fn queue_stack_type_head(&self, name: &Token, following: &Token) -> bool {
        !self.cpp
            && matches!(name.text.as_str(), "queue" | "stack")
            && !self.user_types.contains(&name.text)
            && following.text == "<"
            && Self::joined(name, following)
    }

    pub(super) fn adaptor_compressor(&self, name: &Token, argument: usize) -> bool {
        self.pure_mode
            && name.text == "coordinate_compressor"
            && self.tokens.get(argument..).is_some_and(|rest| {
                rest.len() >= 2 && self.queue_stack_type_head(&rest[0], &rest[1])
            })
    }

    fn standard_header_at(&self, offset: usize) -> Option<&'static str> {
        let offset = offset + usize::from(self.peek(offset).text == "::");
        if !self.pure_v2 || self.peek(offset + 1).text != "::" {
            return None;
        }
        let name = self.peek(offset + 2).text.as_str();
        match self.peek(offset).text.as_str() {
            "std" => std_type_header(name),
            "atcoder" => crate::acl::type_header(name),
            _ => None,
        }
    }

    pub(super) fn standard_type_head(&self, offset: usize) -> bool {
        self.standard_header_at(offset).is_some()
    }

    pub(super) fn type_name(&mut self) -> Result<String, KumaError> {
        if self.native_layout.is_some() {
            return self.cpp_type_name();
        }
        if self.sites.is_none() {
            return self.nested(Self::read_type_name);
        }
        self.soft_newlines();
        let token = self
            .peek(if self.standard_type_head(0) {
                2 + usize::from(self.text() == "::")
            } else {
                0
            })
            .clone();
        let ty = self.nested(Self::read_type_name)?;
        if token.kind == "IDENT" {
            self.sites
                .as_mut()
                .unwrap()
                .types
                .insert((token.line, token.column), (token, ty.clone()));
        }
        Ok(ty)
    }

    pub(super) fn ac_type(&self, name: &str) -> Option<&'static str> {
        if !self.pure_mode
            || !self.pure_v2
            || !self.standard_headers.contains("ac.hpp")
            || self.user_types.contains(name)
        {
            return None;
        }
        crate::Projection::AC_TYPE_ALIASES
            .iter()
            .find_map(|&(alias, ty)| (name == alias).then_some(ty))
    }

    fn read_type_name(&mut self) -> Result<String, KumaError> {
        self.soft_newlines();
        let standard = self.standard_type_head(0);
        if standard {
            self.accept("::");
            if self.text() == "atcoder" {
                self.position += 2;
                let name = self.identifier()?;
                let mut path = format!("atcoder::{}", name.text);
                if name.text == "static_modint" {
                    self.expect("<")?;
                    path.push_str(&format!("<{}>", self.modulus_argument(&name.text)?));
                } else if name.text == "dynamic_modint" {
                    self.expect("<")?;
                    path.push_str(&format!("<{}>", self.modint_id_argument()?));
                }
                return Ok(path);
            }
            self.position += 2;
        }
        if self.accept("(") {
            self.group_depth += 1;
            self.soft_newlines();
            let mut items = vec![self.type_name()?];
            while self.accept(",") {
                self.newlines();
                items.push(self.type_name()?);
            }
            self.soft_newlines();
            self.require(")", "タプル型を閉じる ) が必要です")?;
            self.group_depth -= 1;
            if items.len() < 2 {
                return Err(self.err("括弧付きタプル型には2つ以上の型が必要です"));
            }
            return Ok(format!("tuple<{}>", items.join(",")));
        }
        let name = self.identifier()?;
        let ty = name.text.as_str();
        if !standard {
            if let Some(alias) = self.ac_type(ty) {
                return Ok(alias.into());
            }
        }
        if self.pure_mode && self.pure_v2 && !standard && matches!(ty, "unsigned" | "signed") {
            let wide = self.accept("long");
            if wide {
                self.require("long", "64bit 整数には long long を使ってください")?;
            }
            self.accept("int");
            return Ok(match (ty, wide) {
                ("unsigned", false) => "u32",
                ("unsigned", true) => "u64",
                (_, false) => "i32",
                (_, true) => "i64",
            }
            .into());
        }
        if ty == "long" {
            if self.pure_mode && self.pure_v2 && self.accept("double") {
                return Ok("ld".into());
            }
            self.require(
                "long",
                "64bit 整数には long long または ll を使ってください",
            )?;
            if self.pure_mode && self.pure_v2 {
                self.accept("int");
            }
            return Ok("long long".into());
        }
        if !self.cpp && ty == "lazy_segment_tree" && self.accept("<") {
            return self.lazy_segment_tree_type();
        }
        if (matches!(ty, "min_heap" | "max_heap" | "deque")
            && (standard || !self.user_types.contains(ty))
            && self.current().text == "<")
            || self.queue_stack_type_head(&name, self.current())
            || (!self.cpp
                && matches!(
                    ty,
                    "range_min_static" | "wavelet_matrix" | "weighted_wavelet_matrix"
                ))
            || (!self.cpp && self.current().text == "<" && kuma_template(ty))
        {
            return self.container_type(name);
        }
        if ty == "bitset" && (standard || !self.user_types.contains(ty)) && self.accept("<") {
            return Ok(format!("bitset<{}>", self.bitset_width_literal(&name)?));
        }
        if !self.cpp {
            match ty {
                "Point" | "Point2" | "Point3"
                    if !self.user_types.contains(ty) && self.accept("<") =>
                {
                    let parts = self.point_type_arguments(ty)?;
                    return Ok(format!("{ty}<{}>", parts.join(",")));
                }
                "array" if self.accept("<") => {
                    let (element, length) = self.array_type_arguments("array の長さ")?;
                    return Ok(format!("array<{element},{length}>"));
                }
                "modint" if self.accept("<") => {
                    return Ok(format!("modint<{}>", self.modulus_argument(ty)?));
                }
                "dynamic_modint" if self.accept("<") => {
                    return Ok(format!("dynamic_modint<{}>", self.modint_id_argument()?));
                }
                "random_engine" => return Ok(name.text),
                _ => {}
            }
        }
        if scalar(ty)
            || matches!(
                ty,
                "auto"
                    | "max_heap"
                    | "min_heap"
                    | "coordinate_compressor"
                    | "range_fenwick"
                    | "fenwick"
                    | "union_find"
                    | "dfs_result"
            )
            || !standard && self.user_types.contains(ty)
        {
            return Ok(name.text);
        }
        if self.pure_v2 && ty == "vec" {
            self.expect("<")?;
            return Ok(format!("vec<{}>", self.vec_type_arguments()?.join(",")));
        }
        if matches!(
            ty,
            "vec" | "vector" | "tuple" | "prefix2d" | "set" | "dict" | "map" | "pair"
        ) {
            self.expect("<")?;
            let arguments = self.type_arguments_after_open()?;
            let arity = if matches!(ty, "dict" | "map" | "pair") {
                2
            } else {
                1
            };
            if ty != "tuple" && arguments.len() != arity {
                return Err(KumaError::new(
                    format!("{ty} の型引数は {arity} 個です"),
                    name,
                ));
            }
            return Ok(format!("{ty}<{}>", arguments.join(",")));
        }
        Err(KumaError::new(
            format!("現時点では未対応の型です: {ty}"),
            name,
        ))
    }

    fn lazy_segment_tree_type(&mut self) -> Result<String, KumaError> {
        self.newlines();
        let mut parts = vec![self.type_name()?];
        for i in 0..6 {
            self.newlines();
            self.require(
                ",",
                "lazy_segment_tree の型には S, F と5つの演算関数名が必要です",
            )?;
            self.newlines();
            parts.push(if i == 0 {
                self.type_name()?
            } else {
                self.identifier()?.text
            });
        }
        self.newlines();
        self.close_type_arguments()?;
        Ok(format!("lazy_segment_tree<{}>", parts.join(",")))
    }

    fn container_type(&mut self, name: Token) -> Result<String, KumaError> {
        self.expect("<")?;
        let arguments = self.type_arguments_after_open()?;
        if name.text == "interval_set" {
            if !(1..=2).contains(&arguments.len()) {
                return Err(KumaError::new(
                    "interval_set の型引数は端点型と省略可能な件数型です",
                    name,
                ));
            }
        } else {
            let arity = if matches!(
                name.text.as_str(),
                "multimap" | "unordered_map" | "unordered_multimap" | "min_cost_flow"
            ) {
                2
            } else {
                1
            };
            if arguments.len() != arity {
                return Err(KumaError::new(
                    format!("型引数は{arity}個にしてください"),
                    name,
                ));
            }
        }
        Ok(format!("{}<{}>", name.text, arguments.join(",")))
    }

    pub(super) fn bitset_width_literal(&mut self, token: &Token) -> Result<String, KumaError> {
        const INVALID: &str = "bitset の幅は 0 以上の10進整数リテラルにしてください";
        if self.current().kind != "NUMBER" || self.current().text.contains('.') {
            return Err(KumaError::new(INVALID, self.current().clone()));
        }
        let width = self.take().text;
        if !decimal(&width) {
            return Err(KumaError::new(INVALID, token.clone()));
        }
        self.soft_newlines();
        self.close_angle("bitset の型引数を閉じる > が必要です")?;
        Ok(width)
    }

    pub(super) fn modint_id_argument(&mut self) -> Result<String, KumaError> {
        self.newlines();
        let negative = self.accept("-");
        let id = self.take();
        if id.kind != "NUMBER" || !decimal(&id.text) {
            return Err(KumaError::new(
                "dynamic_modint のIDには10進整数リテラルを使ってください",
                id,
            ));
        }
        self.newlines();
        self.close_type_arguments()?;
        Ok(if negative {
            format!("-{}", id.text)
        } else {
            id.text
        })
    }

    pub(super) fn modulus_argument(&mut self, name: &str) -> Result<String, KumaError> {
        self.newlines();
        let modulus = self.take();
        if modulus.kind != "NUMBER" || !decimal(&modulus.text) {
            return Err(KumaError::new(
                format!("{name} の法には正の10進整数リテラルを使ってください"),
                modulus,
            ));
        }
        self.newlines();
        self.close_type_arguments()?;
        Ok(modulus.text)
    }

    pub(super) fn point_type_head(&self) -> bool {
        !self.cpp
            && matches!(self.current().text.as_str(), "Point" | "Point2" | "Point3")
            && !self.user_types.contains(&self.current().text)
            && self.peek(1).text == "<"
            && scalar(&self.peek(2).text)
    }

    pub(super) fn point_type_arguments(&mut self, name: &str) -> Result<Vec<String>, KumaError> {
        if name == "Point" {
            let (element, length) = self.array_type_arguments("Point の次元")?;
            Ok(vec![element, length])
        } else {
            self.type_arguments_after_open()
        }
    }

    pub(super) fn vec_type_arguments(&mut self) -> Result<Vec<String>, KumaError> {
        self.newlines();
        let element = self.type_name()?;
        self.newlines();
        let parts = if self.accept(",") {
            self.newlines();
            let parts = if self.current().kind == "NUMBER"
                || matches!(self.current().text.as_str(), "-" | "+")
            {
                let marker = self.take();
                vec![element, vec_dimension(&marker.text, &marker)?.to_string()]
            } else {
                vec![format!("pair<{element},{}>", self.type_name()?)]
            };
            self.newlines();
            if self.current().text == "," {
                return Err(
                    self.err("vec の型引数は vec<T>、vec<T, 次元数>、vec<T, U> のいずれかです")
                );
            }
            parts
        } else {
            vec![element]
        };
        self.close_type_arguments()?;
        Ok(parts)
    }

    pub(super) fn array_type_arguments(
        &mut self,
        size_label: &str,
    ) -> Result<(String, String), KumaError> {
        self.newlines();
        let element = self.type_name()?;
        self.newlines();
        self.expect(",")?;
        self.newlines();
        let length = self.take();
        if length.kind != "NUMBER" || !decimal(&length.text) {
            return Err(KumaError::new(
                format!("{size_label}には0以上の10進整数リテラルを使ってください"),
                length,
            ));
        }
        self.newlines();
        self.close_type_arguments()?;
        Ok((element, length.text))
    }

    fn close_angle(&mut self, message: &str) -> Result<(), KumaError> {
        if self.current().text == ">>" {
            // Consume only the first angle and retain the other one's source
            // location. A failed template trial can restore the shift token.
            let token = self.current();
            let rest = Token::new(">", ">", token.line, token.column + 1, token.indent);
            let original = std::mem::replace(&mut self.tokens[self.position], rest);
            self.type_splits.push((self.position, original));
        } else {
            self.require(">", message)?;
        }
        Ok(())
    }

    pub(super) fn close_type_arguments(&mut self) -> Result<(), KumaError> {
        self.close_angle("型引数を閉じる > が必要です")
    }

    pub(super) fn type_arguments_after_open(&mut self) -> Result<Vec<String>, KumaError> {
        self.newlines();
        let mut arguments = vec![self.type_name()?];
        self.newlines();
        while self.accept(",") {
            self.newlines();
            arguments.push(self.type_name()?);
            self.newlines();
        }
        self.close_type_arguments()?;
        Ok(arguments)
    }
}
