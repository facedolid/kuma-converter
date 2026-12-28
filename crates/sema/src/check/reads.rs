//! Line and EOF input options have syntactic values. In particular EOF is
//! not a free variable, and an invalid option cannot evaluate its argument.
use super::{Checker, Result};
use crate::{
    Diagnostic, Type, input, literal,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

pub(super) fn split_failure(args: &[Expr<'_>], keys: &[(&str, Expr<'_>)]) -> Diagnostic {
    let has = |key| keys.iter().any(|(name, _)| *name == key);
    Diagnostic::new(if !args.is_empty() {
        "分割宣言では個数・次元付きの input は使えません"
    } else if keys.len() == 2 && has("mode") && has("until") {
        "分割宣言では行EOF入力は使えません。rows := input(mode=\"line\", until=EOF) のように1つの変数に束縛してください"
    } else if keys.len() == 1 && has("until") {
        "分割宣言では until=EOF 入力は使えません。1つの変数に配列として束縛してください"
    } else if keys.len() == 1 && has("mode") {
        "分割宣言では行入力は使えません。文字列を1つずつ読むか、行EOF入力を1つの変数に束縛してください"
    } else {
        "分割宣言ではこの input オプションは使えません"
    })
}

fn check_line(value: &Expr<'_>) -> Result<()> {
    if let E::Literal { ty: "string", raw } = value.kind
        && literal::decode(raw).is_ok_and(|s| s == "line")
    {
        return Ok(());
    }
    Err(Diagnostic::new(
        "mode は文字列リテラル \"line\" にしてください",
    ))
}

impl Checker<'_> {
    // A fixed shape can still be empty. EOF iteration must consume at least
    // one token even for nested records, or a successful read cannot advance.
    fn consumes_token(&self, ty: &Type) -> Result<bool> {
        let mut pending = vec![ty];
        let mut visited = BTreeSet::new();
        while let Some(ty) = pending.pop() {
            match (ty.name.as_str(), ty.args.as_slice()) {
                ("optional", [elem]) => pending.push(elem),
                ("array", [elem, n]) => {
                    if n.name != "0" {
                        pending.push(elem);
                    }
                }
                ("tuple" | "pair", fields) => pending.extend(fields),
                (name, _) if name.starts_with("record:") => {
                    let name = &name[7..];
                    if visited.insert(name) {
                        pending.extend(self.records.get(name)?.fields.iter().map(|f| &f.ty));
                    }
                }
                _ => return Ok(true),
            }
        }
        Ok(false)
    }

    pub(super) fn fixed_record(&self, scope: &mut Scope, ty: &Type) -> Result<bool> {
        Ok(matches!(
            self.read_type(scope, ty)?,
            ReadType::Fixed | ReadType::Stock
        ))
    }

    pub(super) fn read_options(
        &self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
    ) -> Result<Value> {
        let E::InputOptions { types, keywords } = &node.kind else {
            return Err(unsupported("input options"));
        };
        let mut types = types
            .iter()
            .map(|name| crate::annotation::parse_type_with_records(name, self.records.names()))
            .collect::<Result<Vec<_>>>()?;
        for ty in &types {
            scope.effects.annotation(ty);
        }
        let explicit = if types.len() > 1 {
            Some(Type::new("tuple", types))
        } else {
            types.pop()
        };
        if explicit.as_ref().is_some_and(|t| t.name == "set") {
            return Err(Diagnostic::new(
                "input<set<T>> には読み取る個数を1つ指定してください",
            ));
        }
        let get = |key| keywords.iter().find(|(k, _)| *k == key).map(|(_, v)| v);
        let line = Type::named("string");
        let vector = |ty| Type::new("vec", vec![ty]);
        let guard = |code: &str| input::guard(self.options.filename, node.site, code);
        let no_dims = node.args.is_empty();
        match (get("mode"), get("until")) {
            (Some(mode), Some(end)) => {
                if !no_dims || keywords.len() != 2 {
                    return Err(Diagnostic::new(
                        "行EOF入力は input<string>(mode=\"line\", until=EOF) と書いてください",
                    ));
                }
                if !matches!(end.kind, E::Name("EOF")) {
                    return Err(Diagnostic::new("until は EOF を指定してください"));
                }
                check_line(mode)?;
                if explicit.as_ref().is_some_and(|ty| *ty != line) {
                    return Err(Diagnostic::new(
                        "行EOF入力は input(mode=\"line\", until=EOF) または input<string> / input<str> と書いてください",
                    ));
                }
                let output = vector(line);
                if hint.is_some_and(|ty| *ty != output) {
                    return Err(Diagnostic::new("行EOF入力の結果は string の配列です"));
                }
                Ok(Value::new(guard("kuma_rt::read_all_lines()"), output))
            }
            (None, Some(end)) => {
                if !no_dims || keywords.len() != 1 || !matches!(end.kind, E::Name("EOF")) {
                    return Err(Diagnostic::new(
                        "EOF入力は input<T>(until=EOF) と書いてください",
                    ));
                }
                if hint.is_some_and(|ty| ty.name != "vec") {
                    return Err(Diagnostic::new("EOF入力の結果は配列です"));
                }
                let base = explicit
                    .or_else(|| hint.and_then(|t| t.args.first().cloned()))
                    .unwrap_or_else(|| Type::named("i64"));
                if !input::readable_with_records(&base, &mut |record| {
                    self.fixed_record(scope, record)
                })? {
                    return Err(Diagnostic::new("EOF入力は固定した形状の要素に限ります"));
                }
                if !self.consumes_token(&base)? {
                    return Err(Diagnostic::new(
                        "EOF入力の各要素には1つ以上の入力値が必要です",
                    ));
                }
                if scope.effects.input_type(&base) || base.name == "bitset" {
                    scope.effects.add("STOCK_READ_ALL");
                }
                let cpp = base.cpp().ok_or_else(|| unsupported("EOF input"))?;
                Ok(Value::new(
                    guard(&format!("kuma_rt::read_all<{cpp}>()")),
                    vector(base),
                ))
            }
            (Some(mode), None) if keywords.len() == 1 => {
                check_line(mode)?;
                if !no_dims
                    || explicit.as_ref().is_some_and(|ty| *ty != line)
                    || hint.is_some_and(|ty| *ty != line)
                {
                    return Err(Diagnostic::new(
                        "行入力は input<string>(mode=\"line\") と書いてください",
                    ));
                }
                Ok(Value::new(guard("kuma_rt::read_line()"), line))
            }
            _ => Err(Diagnostic::new(
                "現在の input オプションは mode=\"line\" のみです",
            )),
        }
    }

    pub(super) fn read_line_alias(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if !matches!(&node.kind,E::Call{types,..} if types.is_empty())
            || (!node.args.is_empty() && name != "GETLINE")
        {
            return Err(Diagnostic::new(format!(
                "{name} の入力先を確認してください"
            )));
        }
        let reader = if name == "rd_line_raw" {
            "::kuma_rt::read_line()"
        } else {
            "::kuma_rt::read_line_after_whitespace()"
        };
        if name != "GETLINE" {
            return Ok(Value::new(
                input::guard(self.options.filename, node.site, reader),
                Type::named("string"),
            ));
        }
        let mut guarded = protected.clone();
        let mut targets = vec![];
        for arg in &node.args {
            let value = self.expr(scope, arg, None, &guarded)?;
            if value.ty.name != "string" {
                return Err(
                    Diagnostic::new("GETLINE の入力先には string を使ってください").at(arg.site),
                );
            }
            value
                .writable_in(scope, protected)
                .map_err(|e| e.at(arg.site))?;
            guarded.extend(value.origins.iter().cloned());
            targets.push(value);
        }
        ordered_with_borrow(scope, &targets, Type::named("bool"), true, |names| {
            let mut body = String::from("([&]() { ");
            for target in names {
                write!(body, "{target} = {reader}; ").unwrap();
            }
            body.push_str("return true; }())");
            input::guard(self.options.filename, node.site, &body)
        })
    }
}

/// A vector can be scanned in place because the destination supplies its
/// lengths. A fresh input value, including an optional payload, cannot.
#[derive(PartialEq, Eq)]
pub(super) enum ReadType {
    Stock,
    Fixed,
    Existing,
    Invalid,
}

impl Checker<'_> {
    pub(super) fn read_type(&self, scope: &mut Scope, ty: &Type) -> Result<ReadType> {
        let stock = scope.effects.input_type(ty);
        let mut existing = false;
        let mut visited = BTreeSet::new();
        let mut pending = vec![(ty, true)];
        while let Some((ty, can_scan)) = pending.pop() {
            if let Some(name) = ty.name.strip_prefix("record:") {
                if visited.insert((name, can_scan)) {
                    for field in &self.records.get(name)?.fields {
                        scope.effects.input_type(&field.ty);
                        pending.push((&field.ty, can_scan));
                    }
                }
                continue;
            }
            match ty.name.as_str() {
                "optional" => pending.push((&ty.args[0], false)),
                "array" | "Point" => pending.push((&ty.args[0], can_scan)),
                "tuple" | "pair" => pending.extend(ty.args.iter().map(|t| (t, can_scan))),
                "vec" | "deque" | "list" if can_scan => {
                    existing = true;
                    scope.effects.input_type(&ty.args[0]);
                    pending.push((&ty.args[0], true));
                }
                _ if !input::readable(ty)? => return Ok(ReadType::Invalid),
                _ => {}
            }
        }
        Ok(if existing {
            ReadType::Existing
        } else if stock {
            ReadType::Stock
        } else {
            ReadType::Fixed
        })
    }

    pub(super) fn read_targets(
        &mut self,
        scope: &mut Scope,
        site: crate::Location,
        targets: &[Expr<'_>],
        index1: bool,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        if index1 {
            let [target] = targets else {
                return Err(unsupported("read : index1"));
            };
            let value = self.expr(scope, target, None, protected)?;
            value
                .writable_in(scope, protected)
                .map_err(|e| e.at(site))?;
            if !matches!(value.ty.name.as_str(), "i32" | "i64") {
                return Err(Diagnostic::new("read : index1 の対象は i32 または i64 です").at(site));
            }
            return Ok(format!("kuma_rt::read_index1_into({});", value.code));
        }

        // Allocate all target expression temporaries before the first read
        // reference. This matches the order used for indexed destinations.
        let mut checked = Vec::with_capacity(targets.len());
        for child in targets {
            if !matches!(child.kind, E::Name(_) | E::Index | E::Member(_)) {
                return Err(
                    Diagnostic::new("read の対象は変数または配列要素にしてください").at(site),
                );
            }
            let value = self.expr(scope, child, None, protected)?;
            value
                .writable_in(scope, protected)
                .map_err(|e| e.at(site))?;
            let mode = self.read_type(scope, &value.ty)?;
            if mode == ReadType::Invalid {
                return Err(Diagnostic::new(
                    "read の入力先には既存の形から読み取れる型を使ってください",
                )
                .at(site));
            }
            checked.push((value, mode));
        }
        let mut code = String::from("{ ");
        for (value, mode) in checked {
            let target = value.code;
            if mode == ReadType::Existing {
                write!(code, "kuma_rt::scan_kuma_sequence({target}); ").unwrap();
            } else {
                if mode == ReadType::Stock {
                    scope.effects.add("STOCK_READ");
                }
                let slot = scope.fresh("read_target");
                let cpp = value
                    .ty
                    .cpp()
                    .ok_or_else(|| unsupported(&value.ty.to_string()))?;
                write!(
                    code,
                    "auto&& {slot} = ({target}); {slot} = kuma_rt::read<{cpp}>(); "
                )
                .unwrap();
            }
        }
        code.push('}');
        Ok(code)
    }
}
