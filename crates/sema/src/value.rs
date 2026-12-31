//! Checked scalar and aggregate values. A checked operand is consumed once;
//! lowering an ordered operation materializes its inputs from left to right.
use crate::{
    Diagnostic, Type,
    infer::{self, Coercion, Context, Extrema},
    scope::Scope,
};
use std::collections::BTreeSet;
use std::fmt::Write;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Value {
    pub code: String,
    pub ty: Type,
    pub integer: Option<i128>,
    pub lvalue: bool,
    pub readonly: bool,
    pub origins: BTreeSet<String>,
    /// Container type and nesting depth of a position or stable element alias.
    pub iterator_owner: Option<Box<(Type, usize)>>,
    /// Checked source and predicate of a pure, immediately consumed filter.
    /// A new binding or any intermediate transformation drops this proof.
    pub filtered: Option<Box<(Value, String)>>,
}

pub(crate) fn unsupported(what: &str) -> Diagnostic {
    Diagnostic::new(format!("Rust 意味解析で未対応です: {what}")).with_code("KUMA_SEMA_UNSUPPORTED")
}

pub(crate) fn quote(text: &str) -> String {
    let mut escaped = String::new();
    for c in text.chars() {
        match c {
            '\\' | '"' => {
                escaped.push('\\');
                escaped.push(c);
            }
            '\0'..='\x1f' | '\x7f' => write!(escaped, "\\{:03o}", c as u32).unwrap(),
            _ => escaped.push(c),
        }
    }
    format!("\"{escaped}\"")
}

fn cpp(ty: &Type) -> Result<String, Diagnostic> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}

impl Value {
    pub fn new(code: impl Into<String>, ty: Type) -> Self {
        Self {
            code: code.into(),
            ty,
            integer: None,
            lvalue: false,
            readonly: false,
            origins: BTreeSet::new(),
            iterator_owner: None,
            filtered: None,
        }
    }

    pub fn name(scope: &Scope, name: &str) -> Result<Self, Diagnostic> {
        if let Some(c) = scope.v2_constant(name) {
            return Ok(Self {
                integer: c.constant,
                ..Self::new(c.code, c.ty)
            });
        }
        let sym = scope.lookup(name)?;
        if sym.ty.is_iterator() {
            return Err(Diagnostic::new(
                "イテレータはローカル束縛・比較・インクリメント・逆参照に使ってください",
            )
            .with_code("KUMA_BORROW"));
        }
        if sym.dictionary_entry {
            return Ok(Self::new(
                format!(
                    "{}{{{}.first, {}.second}}",
                    cpp(&sym.ty)?,
                    sym.code,
                    sym.code
                ),
                sym.ty.clone(),
            ));
        }
        if sym.ty.name == "function" {
            return Err(unsupported("entry/function"));
        }
        Ok(Self {
            lvalue: true,
            readonly: sym.readonly,
            origins: sym.origins.clone(),
            iterator_owner: sym.iterator_owner.clone(),
            ..Self::new(&sym.code, sym.ty.clone())
        })
    }

    /// The unary minus and digit token are separate in the grammar. Only their
    /// direct combination permits the extra magnitude for i64::MIN.
    pub fn integer_literal(raw: &str, negated: bool) -> Result<Self, Diagnostic> {
        let spelling = raw.replace(['_', '\''], "");
        let digits = spelling.trim_end_matches(['l', 'L']);
        let (radix, body) = if digits.starts_with("0x") || digits.starts_with("0X") {
            (16, &digits[2..])
        } else if digits.starts_with("0b") || digits.starts_with("0B") {
            (2, &digits[2..])
        } else {
            (10, digits)
        };
        if spelling.len() - digits.len() > 2
            || body.is_empty()
            || !body.chars().all(|ch| ch.is_digit(radix))
        {
            return Err(Diagnostic::new(
                "整数リテラルは符号付きi64です。unsigned接尾辞には未対応です",
            ));
        }
        let magnitude = u64::from_str_radix(body, radix).ok();
        let (code, n) = match magnitude {
            Some(n) if n == 1 << 63 && negated => {
                ("(-9223372036854775807LL - 1LL)".into(), i64::MIN)
            }
            Some(n) if n <= i64::MAX as u64 => {
                if negated {
                    (format!("(-({n}LL))"), -(n as i64))
                } else {
                    (format!("{n}LL"), n as i64)
                }
            }
            _ => return Err(Diagnostic::new("整数リテラルが i64 の範囲外です")),
        };
        Ok(Self {
            integer: Some(n.into()),
            ..Self::new(code, Type::named("i64"))
        })
    }

    pub fn float_literal(raw: &str) -> Result<Self, Diagnostic> {
        if raw.ends_with(['f', 'F', 'l', 'L', 'u', 'U']) {
            return Err(Diagnostic::new(
                "小数リテラルはf64です。接尾辞を外してください",
            ));
        }
        let n = raw
            .replace(['_', '\''], "")
            .parse::<f64>()
            .map_err(|_| unsupported("float literal"))?;
        if !n.is_finite() {
            return Err(Diagnostic::new("小数リテラルが f64 の範囲外です"));
        }
        let mut code = format!("{n:?}");
        if let Some((base, exponent)) = code.split_once('e') {
            let exp: i32 = exponent.parse().expect("decimal exponent");
            code = format!("{base}e{exp:+03}");
        }
        Ok(Self::new(code, Type::named("f64")))
    }

    /// Input is decoded text, with quotes and escape syntax already removed.
    pub fn text_literal(text: &str, character: bool) -> Result<Self, Diagnostic> {
        if character {
            if text.len() != 1 {
                return Err(Diagnostic::new(
                    "char は1 byteです。複数文字には二重引用符の string を使ってください",
                ));
            }
            return Ok(Self::new(
                format!("static_cast<char>({})", text.as_bytes()[0]),
                Type::named("char"),
            ));
        }
        Ok(Self::new(
            format!("std::string({}, {})", quote(text), text.len()),
            Type::named("string"),
        ))
    }

    pub fn convert(self, target: &Type, context: Context) -> Result<Self, Diagnostic> {
        let plan = infer::coerce(&self.ty, target, self.integer, context)?;
        if plan == Coercion::Identity {
            return Ok(self);
        }
        let mut result = Self::new(plan.cpp(&self.code), target.clone());
        if plan.preserves_constant() {
            result.integer = self.integer;
        }
        Ok(result)
    }

    pub(crate) fn iterator_origin(&self) -> Box<(Type, usize)> {
        Box::new((
            self.ty.clone(),
            self.iterator_owner
                .as_deref()
                .map_or(0, |(_, depth)| depth + 1),
        ))
    }

    /// Replacing a borrowed container invalidates live positions. A write
    /// through the matching position itself preserves its storage.
    pub(crate) fn writable_in(
        &self,
        scope: &Scope,
        protected: &BTreeSet<String>,
    ) -> Result<(), Diagnostic> {
        self.writable_with_owner(scope, protected, self.iterator_owner.as_deref())
    }

    pub(crate) fn writable_with_owner(
        &self,
        scope: &Scope,
        protected: &BTreeSet<String>,
        stable: Option<&(Type, usize)>,
    ) -> Result<(), Diagnostic> {
        self.writable(protected)?;
        if scope.live_borrows().any(|other| {
            (stable.is_none() || other.iterator_owner.as_deref() != stable)
                && !self.origins.is_disjoint(&other.origins)
        }) {
            return Err(borrow_conflict());
        }
        Ok(())
    }

    pub fn writable(&self, protected: &BTreeSet<String>) -> Result<(), Diagnostic> {
        if !self.lvalue {
            return Err(Diagnostic::new(
                "変更先は変数または配列要素にしてください。関数の再代入は未対応です",
            ));
        }
        if self.readonly {
            return Err(
                Diagnostic::new("この変数・要素は読み取り専用です").with_code("KUMA_BORROW")
            );
        }
        if !self.origins.is_disjoint(protected) {
            return Err(borrow_conflict());
        }
        Ok(())
    }
}

fn borrow_conflict() -> Diagnostic {
    Diagnostic::new("走査中、または要素参照を使用中のコンテナは変更できません")
        .with_code("KUMA_BORROW")
        .with_hint("独立したコピーを変更するか、走査が終わってから変更してください。")
}

pub(crate) fn ordered(
    scope: &mut Scope,
    values: &[Value],
    ty: Type,
    expression: impl FnOnce(&[String]) -> String,
) -> Result<Value, Diagnostic> {
    ordered_with_borrow(scope, values, ty, false, expression)
}

pub(crate) fn ordered_with_borrow(
    scope: &mut Scope,
    values: &[Value],
    ty: Type,
    borrow: bool,
    expression: impl FnOnce(&[String]) -> String,
) -> Result<Value, Diagnostic> {
    bind_ordered(scope, values, ty, borrow || scope.observing, |_, args| {
        expression(args)
    })
}

/// Own each argument in evaluation order, even inside an observing callback.
/// Lengths, fill values, coordinates and selected ACL inputs require snapshots.
pub(crate) fn snapshots(
    scope: &mut Scope,
    values: &[Value],
    ty: Type,
    expression: impl FnOnce(&[String]) -> String,
) -> Result<Value, Diagnostic> {
    bind_ordered(scope, values, ty, false, |_, args| expression(args))
}

pub(crate) fn bind_ordered(
    scope: &mut Scope,
    values: &[Value],
    ty: Type,
    borrow: bool,
    expression: impl FnOnce(&mut Scope, &[String]) -> String,
) -> Result<Value, Diagnostic> {
    let mut code = String::from("([&]() { ");
    let mut names = Vec::with_capacity(values.len());
    for value in values {
        let name = scope.fresh("tmp");
        let qualifier = if borrow {
            "auto&&".to_owned()
        } else {
            cpp(&value.ty)?
        };
        write!(code, "{qualifier} {name} = {}; ", value.code).unwrap();
        names.push(name);
    }
    if ty.name != "void" {
        code.push_str("return ");
    }
    code.push_str(&expression(scope, &names));
    code.push_str("; }())");
    Ok(Value::new(code, ty))
}

impl Value {
    pub fn conditional(
        test: Self,
        yes: Self,
        no: Self,
        expected: Option<&Type>,
    ) -> Result<Self, Diagnostic> {
        infer::condition(&test.ty)?;
        yes.ty.owned(true)?;
        no.ty.owned(true)?;
        let target = match expected {
            Some(ty) => ty.clone(),
            None => infer::common_type(&[yes.ty.clone(), no.ty.clone()])?,
        };
        let yes = yes.convert(&target, Context::Implicit)?;
        let no = no.convert(&target, Context::Implicit)?;
        let code = format!(
            "([&]() -> {} {{ return ({}) ? ({}) : ({}); }}())",
            cpp(&target)?,
            test.code,
            yes.code,
            no.code
        );
        Ok(Self::new(code, target))
    }

    pub fn extrema(scope: &mut Scope, op: Extrema, [a, b]: [Self; 2]) -> Result<Self, Diagnostic> {
        a.ty.owned(false)?;
        b.ty.owned(false)?;
        let result = op.result(&[a.ty.clone(), b.ty.clone()])?;
        let target = if op == Extrema::MinMax {
            &result.args[0]
        } else {
            &result
        };
        let values = [
            a.convert(target, Context::Implicit)?,
            b.convert(target, Context::Implicit)?,
        ];
        ordered(scope, &values, result, |names| {
            let (a, b) = (&names[0], &names[1]);
            match op {
                Extrema::Min => format!("std::min({a}, {b})"),
                Extrema::Max => format!("std::max({a}, {b})"),
                // Snapshot both operands. std::minmax would return dangling references.
                Extrema::MinMax => format!(
                    "({b} < {a} ? std::pair{{std::move({b}), std::move({a})}} : std::pair{{std::move({a}), std::move({b})}})"
                ),
            }
        })
    }

    pub fn array(
        scope: &mut Scope,
        values: Vec<Self>,
        expected: Option<&Type>,
    ) -> Result<Self, Diagnostic> {
        let hint = expected.filter(|ty| matches!(ty.name.as_str(), "array" | "vec"));
        if let Some(ty) = hint
            && ty.name == "array"
            && ty.args.get(1).and_then(|n| n.name.parse::<usize>().ok()) != Some(values.len())
        {
            return Err(Diagnostic::new(
                "配列リテラルの要素数を固定長配列の長さに揃えてください",
            ));
        }
        for v in &values {
            v.ty.owned(false)?;
        }
        let elem = if let Some(ty) = hint {
            ty.args
                .first()
                .ok_or_else(|| unsupported("array argument"))?
                .clone()
        } else {
            infer::common_type(&values.iter().map(|v| v.ty.clone()).collect::<Vec<_>>())?
        };
        let values = values
            .into_iter()
            .map(|v| v.convert(&elem, Context::Implicit))
            .collect::<Result<Vec<_>, _>>()?;
        let ty = hint
            .cloned()
            .unwrap_or_else(|| Type::new("vec", vec![elem]));
        let name = cpp(&ty)?;
        ordered(scope, &values, ty, |names| {
            format!("{name}{{{}}}", names.join(", "))
        })
    }

    pub fn tuple(
        scope: &mut Scope,
        values: Vec<Self>,
        expected: Option<&Type>,
    ) -> Result<Self, Diagnostic> {
        if values.len() < 2 {
            return Err(Diagnostic::new("タプルは2要素以上にしてください"));
        }
        let hint = expected.filter(|ty| ty.name == "tuple");
        if hint.is_some_and(|ty| ty.args.len() != values.len()) {
            return Err(Diagnostic::new("タプルの要素数が代入先と一致しません"));
        }
        for v in &values {
            v.ty.owned(false)?;
        }
        let values = if let Some(ty) = hint {
            values
                .into_iter()
                .zip(&ty.args)
                .map(|(v, t)| v.convert(t, Context::Implicit))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            values
        };
        let ty = Type::new("tuple", values.iter().map(|v| v.ty.clone()).collect());
        let name = cpp(&ty)?;
        ordered(scope, &values, ty, |names| {
            format!("{name}{{{}}}", names.join(", "))
        })
    }

    pub fn tuple_index(
        self,
        scope: &mut Scope,
        index: &Self,
        reference: bool,
    ) -> Result<Self, Diagnostic> {
        if !matches!(self.ty.name.as_str(), "pair" | "tuple") {
            return Err(unsupported("index"));
        }
        let Some(i) = index
            .integer
            .and_then(|i| usize::try_from(i).ok())
            .filter(|&i| matches!(index.ty.name.as_str(), "i32" | "i64") && i < self.ty.args.len())
        else {
            return Err(Diagnostic::new(
                "タプルの添字は範囲内の整数定数にしてください",
            ));
        };
        let target = self.ty.args[i].clone();
        if (reference || scope.observing) && self.lvalue {
            return Ok(Self {
                code: format!("std::get<{i}>({})", self.code),
                readonly: self.readonly || !reference,
                ty: target,
                integer: None,
                ..self
            });
        }
        ordered(scope, &[self], target, |names| {
            format!("std::get<{i}>({})", names[0])
        })
    }

    /// Lower a declaration once its initializer has been checked with its expected type.
    pub fn declare(
        self,
        scope: &mut Scope,
        names: &[&str],
        expected: Option<&Type>,
        readonly: bool,
    ) -> Result<String, Diagnostic> {
        self.declare_spelled(scope, names, expected, readonly, None)
    }

    pub(crate) fn declare_spelled(
        self,
        scope: &mut Scope,
        names: &[&str],
        expected: Option<&Type>,
        readonly: bool,
        spelling: Option<&str>,
    ) -> Result<String, Diagnostic> {
        match self.ty.name.as_str() {
            "recursive_self" | "memoized_self" => {
                return Err(Diagnostic::new("再帰の自己引数は呼び出しにだけ使えます"));
            }
            "void" | "range" => return Err(Diagnostic::new("この結果は変数に保持できません")),
            "function" => return Err(unsupported(&self.ty.name)),
            _ => {}
        }
        if names.is_empty() {
            return Err(unsupported("empty declaration"));
        }
        if names.len() > 1 && self.ty.name == "window_row" {
            // Evaluate once, then validate the dynamic width before copying any field.
            let row = scope.fresh("window_row");
            let element = self.ty.iter_element()?;
            let concrete = cpp(&element)?;
            let mut steps = vec![
                format!("const auto& {row} = {};", self.code),
                format!("::kuma_rt::check_window_binding<{}>({row});", names.len()),
            ];
            for (i, name) in names.iter().enumerate() {
                let symbol = scope.bind(name, element.clone())?;
                steps.push(format!("{concrete} {} = {row}[{i}];", symbol.code));
            }
            return Ok(steps.join(" "));
        }
        if names.len() > 1 {
            let fields = self.ty.binding_fields();
            if names.len() != fields.len() {
                return Err(Diagnostic::new(
                    "分割宣言の名前とタプル・pair・Pointの要素数が一致しません",
                ));
            }
            let mut bindings = Vec::with_capacity(fields.len());
            for (name, ty) in names.iter().zip(fields) {
                bindings.push(scope.bind(name, ty)?.code.clone());
            }
            return Ok(format!("auto [{}] = {};", bindings.join(", "), self.code));
        }
        if self.ty.name == "i64"
            && self.integer.is_none()
            && expected.is_some_and(|t| t.name == "i32")
        {
            scope.effects.add("INTEGRAL_CAST");
        }
        let value = match expected {
            Some(target) => self.convert(target, Context::PureScalarAssignment)?,
            None => self,
        };
        let concrete = scope
            .storage_type(&value.ty)
            .ok_or_else(|| unsupported(&value.ty.to_string()))?;
        let sym = scope.bind_declared(names[0], value.ty, spelling)?;
        sym.readonly = readonly;
        if sym.ty.is_iterator() {
            sym.origins = value.origins;
            sym.iterator_owner = value.iterator_owner;
        }
        if readonly {
            sym.case_constant = value.integer.map(Into::into);
        }
        let qualifier = if readonly { "const " } else { "" };
        Ok(format!(
            "{qualifier}{concrete} {} = {};",
            sym.code, value.code
        ))
    }
}

impl Value {
    /// Binary arithmetic for NUMBER scalars and their vectors. Other operator
    /// families have different runtime checks and must be dispatched separately.
    pub fn binary(scope: &mut Scope, op: &str, a: Self, b: Self) -> Result<Self, Diagnostic> {
        Self::binary_operand(scope, op, a, b, false)
    }

    pub(crate) fn binary_operand(
        scope: &mut Scope,
        op: &str,
        a: Self,
        b: Self,
        left_is_print: bool,
    ) -> Result<Self, Diagnostic> {
        let boolean = Type::named("bool");
        if matches!(op, "&&" | "||") {
            infer::condition(&a.ty)?;
            infer::condition(&b.ty)?;
            return Ok(Self::new(
                format!("(({}) {op} ({}))", a.code, b.code),
                boolean,
            ));
        }
        let kinds = [a.ty.name.as_str(), b.ty.name.as_str()];
        if matches!(op, "+" | "-" | "*" | "/") {
            if kinds.contains(&"array") {
                return crate::check::coordinates::array_binary(scope, op, a, b);
            }
            if kinds
                .iter()
                .any(|name| matches!(*name, "pair" | "tuple" | "Point"))
            {
                return crate::check::coordinates::binary(scope, op, a, b);
            }
        }
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") && kinds.contains(&"Point") {
            return crate::check::coordinates::compare(scope, op, a, b);
        }
        let record = |ty: &Type| ty.name.starts_with("record:");
        if record(&a.ty) || record(&b.ty) {
            let hint = "構造体を受け取る名前付き関数を定義して呼び出してください。";
            if matches!(op, "+" | "-" | "*" | "/") {
                return Err(Diagnostic::new(format!(
                    "純Kumaの構造体には演算子 {op} を定義できません"
                ))
                .with_hint(hint));
            }
            if op == "%" && [&a.ty, &b.ty].iter().all(|ty| ty.is_number() || record(ty)) {
                return Err(
                    Diagnostic::new("Kumaの構造体には演算子 % を使えません").with_hint(hint)
                );
            }
        }
        if a.ty.name == "bitset" || b.ty.name == "bitset" {
            let result = match op {
                "<<" | ">>"
                    if a.ty.name == "bitset" && matches!(b.ty.name.as_str(), "i32" | "i64") =>
                {
                    a.ty.clone()
                }
                "&" | "|" | "^" if a.ty == b.ty => a.ty.clone(),
                "==" | "!=" if a.ty == b.ty => Type::named("bool"),
                _ => {
                    return Err(Diagnostic::new(format!(
                        "演算 {op} に {} と {} は使えません",
                        a.ty, b.ty
                    )));
                }
            };
            return ordered(scope, &[a, b], result, |n| {
                format!("({} {op} {})", n[0], n[1])
            });
        }
        if crate::wide::wide_scalar(&a.ty)
            || crate::wide::wide_scalar(&b.ty)
            || op == "*"
                && ((a.ty.name == "string" && b.ty.is_integer())
                    || (b.ty.name == "string" && a.ty.is_integer()))
        {
            return crate::wide::binary(scope, op, a, b);
        }
        if op == "**" {
            return power(scope, a, b);
        }
        if !matches!(
            op,
            "+" | "-"
                | "*"
                | "/"
                | "%"
                | "&"
                | "|"
                | "^"
                | "<<"
                | ">>"
                | "=="
                | "!="
                | "<"
                | "<="
                | ">"
                | ">="
        ) {
            return Err(unsupported(op));
        }
        let numeric_vec = |t: &Type| t.name == "vec" && t.args.first().is_some_and(Type::is_number);
        let vector = match op {
            "+" | "-" if numeric_vec(&a.ty) && numeric_vec(&b.ty) => Some((
                if op == "+" { "add" } else { "sub" },
                &a.ty.args[0],
                &b.ty.args[0],
            )),
            "*" | "/" if numeric_vec(&a.ty) && b.ty.is_number() => {
                Some((if op == "*" { "mul" } else { "div" }, &a.ty.args[0], &b.ty))
            }
            "*" if a.ty.is_number() && numeric_vec(&b.ty) => Some(("rmul", &a.ty, &b.ty.args[0])),
            _ => None,
        };
        if let Some((helper, left, right)) = vector {
            let elem = infer::common_type(&[left.clone(), right.clone()])?;
            return ordered(scope, &[a, b], Type::new("vec", vec![elem]), |n| {
                format!("kuma_rt::kuma_vector_{helper}({}, {})", n[0], n[1])
            });
        }
        // Only compare equal, fully known value shapes here. Iterators,
        // records and containers with custom comparison rules go through
        // their own overloads.
        fn ordered_shape(ty: &Type) -> bool {
            match ty.name.as_str() {
                "vec" | "optional" | "pair" | "tuple" => {
                    !ty.args.is_empty() && ty.args.iter().all(ordered_shape)
                }
                "char" | "string" | "bool" => true,
                _ => ty.is_numeric(),
            }
        }
        if matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=")
            && a.ty == b.ty
            && matches!(a.ty.name.as_str(), "vec" | "tuple" | "pair" | "optional")
            && ordered_shape(&a.ty)
        {
            return ordered(scope, &[a, b], boolean, |n| {
                format!("({} {op} {})", n[0], n[1])
            });
        }
        let scalar = |t: &Type| {
            t.is_number()
                || t.name.starts_with("record:")
                || matches!(
                    t.name.as_str(),
                    "char" | "string" | "bool" | "void" | "range"
                )
        };
        // The operand pair can include a tuple captured by a SortedList key.
        // Keep the comparison closed over identical scalar field types.
        let tuple_equality = matches!(op, "==" | "!=")
            && a.ty == b.ty
            && a.ty.name == "tuple"
            && a.ty
                .args
                .iter()
                .all(|t| t.is_number() || matches!(t.name.as_str(), "bool" | "char" | "string"));
        if !(tuple_equality || scalar(&a.ty) && scalar(&b.ty))
            || (op == "*"
                && ((a.ty.name == "string" && b.ty.is_integer())
                    || (b.ty.name == "string" && a.ty.is_integer())))
        {
            return Err(unsupported(&format!("{} {op} {}", a.ty, b.ty)));
        }
        let comparison = matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let concat =
            op == "+" && a.ty.name == "string" && matches!(b.ty.name.as_str(), "string" | "char");
        // A zero integer constant denotes the null character in either
        // direction. Do not promote char to a number in other operations.
        let zero = |v: &Self| v.ty.is_integer() && v.integer == Some(0);
        let nul = matches!(op, "==" | "!=")
            && (a.ty.name == "char" && zero(&b) || b.ty.name == "char" && zero(&a));
        if !(a.ty.is_number() && b.ty.is_number() || concat || nul || a.ty == b.ty && comparison) {
            let error = Diagnostic::new(format!("演算 {op} に {} と {} は使えません", a.ty, b.ty));
            return Err(if left_is_print && a.ty.name == "void" {
                error.with_hint(
                    "演算結果を出力する場合は、式全体を print((...)) の括弧に入れてください。",
                )
            } else {
                error
            });
        }
        if matches!(a.ty.name.as_str(), "void" | "range") {
            return Err(Diagnostic::new(format!("{} に演算は使えません", a.ty)));
        }
        if matches!(op, "%" | "&" | "|" | "^" | "<<" | ">>")
            && !(a.ty.is_integer() && b.ty.is_integer())
        {
            return Err(Diagnostic::new(format!("{op} の両辺は整数にしてください")));
        }
        let result = if comparison {
            boolean
        } else if concat || matches!(op, "<<" | ">>") {
            a.ty.clone()
        } else {
            infer::common_type(&[a.ty.clone(), b.ty.clone()])?
        };
        let folded = a
            .integer
            .zip(b.integer)
            .and_then(|(x, y)| match op {
                "+" => x.checked_add(y),
                "-" => x.checked_sub(y),
                "*" => x.checked_mul(y),
                _ => None,
            })
            .filter(|n| i64::try_from(*n).is_ok());
        let mut v = ordered(scope, &[a, b], result, |n| {
            format!("({} {op} {})", n[0], n[1])
        })?;
        v.integer = folded;
        Ok(v)
    }
}

/// Power still executes at runtime. Folding only informs later coercions.
pub(crate) fn power(scope: &mut Scope, left: Value, right: Value) -> Result<Value, Diagnostic> {
    if !left.ty.is_number() || !right.ty.is_number() {
        return Err(Diagnostic::new("** の両辺は数値にしてください"));
    }
    let floating = left.ty.name == "f64" || right.ty.name == "f64";
    let result = Type::named(if floating { "f64" } else { "i64" });
    let folded = if floating {
        None
    } else {
        left.integer.zip(right.integer).and_then(|(x, y)| {
            let mut base = i64::try_from(x).ok()?;
            let mut exponent = u128::try_from(y).ok()?;
            let mut n = 1i64;
            while exponent != 0 {
                if exponent & 1 != 0 {
                    n = n.checked_mul(base)?;
                }
                exponent >>= 1;
                if exponent != 0 {
                    base = base.checked_mul(base)?;
                }
            }
            Some(i128::from(n))
        })
    };
    let mut value = ordered(scope, &[left, right], result, |args| {
        format!("kuma_rt::power_m8({}, {})", args[0], args[1])
    })?;
    value.integer = folded;
    scope.effects.add("POWER");
    scope.uses_power = true;
    Ok(value)
}
