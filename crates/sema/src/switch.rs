//! Compile-time switch labels. A bare signed literal can use the selector's
//! entire domain. Within an expression that same literal must fit i64.
use crate::{
    Diagnostic, Type, infer, literal,
    program::{Expr, ExprKind},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct CaseValue {
    negative: bool,
    magnitude: u128,
}

impl From<i128> for CaseValue {
    fn from(n: i128) -> Self {
        Self {
            negative: n < 0,
            magnitude: n.unsigned_abs(),
        }
    }
}

impl CaseValue {
    fn new(negative: bool, magnitude: u128) -> Self {
        Self {
            negative: negative && magnitude != 0,
            magnitude,
        }
    }

    pub fn as_i128(self) -> Option<i128> {
        if self.negative && self.magnitude == 1 << 127 {
            return Some(i128::MIN);
        }
        let n = i128::try_from(self.magnitude).ok()?;
        Some(if self.negative { -n } else { n })
    }

    fn fits(self, ty: &Type) -> bool {
        let signed = self.as_i128();
        match ty.name.as_str() {
            "char" => !self.negative && self.magnitude <= u8::MAX.into(),
            "i32" => signed.is_some_and(|n| i32::try_from(n).is_ok()),
            "i64" => signed.is_some_and(|n| i64::try_from(n).is_ok()),
            "i128" => signed.is_some(),
            "u32" => !self.negative && self.magnitude <= u32::MAX.into(),
            "u64" => !self.negative && self.magnitude <= u64::MAX.into(),
            "u128" => !self.negative,
            _ => false,
        }
    }

    /// C++ integer constant expression, excluding the case keyword and colon.
    pub fn cpp(self) -> String {
        if self.magnitude < 1 << 63 {
            return format!("{self}LL");
        }
        let n = self.magnitude - u128::from(self.negative);
        let wide = format!("((::u128{{{}ULL}} << 64) | {}ULL)", n >> 64, n as u64);
        if self.negative {
            format!("(-static_cast<::i128>({wide}) - 1)")
        } else {
            wide
        }
    }
}

impl std::fmt::Display for CaseValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.negative {
            f.write_str("-")?;
        }
        self.magnitude.fmt(f)
    }
}

pub fn is_selector(ty: &Type) -> bool {
    ty.is_integer() || ty.name == "char"
}

type Fold = Result<Option<(Type, CaseValue)>, Diagnostic>;

fn outside(ty: &Type) -> Diagnostic {
    Diagnostic::new(format!("case の定数式が {ty} の範囲外です"))
}

fn checked(ty: Type, n: CaseValue) -> Fold {
    if !n.fits(&ty) {
        return Err(outside(&ty));
    }
    Ok(Some((ty, n)))
}

fn signed_literal(
    node: &Expr<'_>,
    overflow: impl FnOnce() -> Diagnostic,
) -> Result<Option<CaseValue>, Diagnostic> {
    let (literal, negative) = match (&node.kind, node.args.as_slice()) {
        (ExprKind::Unary(op @ ("+" | "-")), [operand]) => (operand, *op == "-"),
        _ => (node, false),
    };
    let ExprKind::Literal { ty: "i64", raw } = literal.kind else {
        return Ok(None);
    };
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
        || !body.chars().all(|c| c.is_digit(radix))
    {
        return Err(
            Diagnostic::new("整数リテラルは符号付きi64です。unsigned接尾辞には未対応です")
                .at(literal.site),
        );
    }
    let magnitude = u128::from_str_radix(body, radix).map_err(|_| overflow())?;
    Ok(Some(CaseValue::new(negative, magnitude)))
}

/// The caller inserts the key only after successful validation, and tracks
/// default using None in the same set.
pub fn case_value(
    scope: &Scope,
    node: &Expr<'_>,
    selector: &Type,
    used: &BTreeSet<Option<CaseValue>>,
) -> Result<CaseValue, Diagnostic> {
    case_value_inner(scope, node, selector, used, &mut |_, _| {})
}

pub(crate) fn checked_label(
    scope: &mut Scope,
    node: &Expr<'_>,
    selector: &Type,
    used: &BTreeSet<Option<CaseValue>>,
) -> Result<CaseValue, Diagnostic> {
    with_references(scope, |scope, visit| {
        case_value_inner(scope, node, selector, used, visit)
    })
}

pub(crate) fn declaration_constant(scope: &mut Scope, node: &Expr<'_>) -> Fold {
    with_references(scope, |scope, visit| evaluate(scope, node, 0, visit))
}

fn with_references<T>(scope: &mut Scope, check: impl FnOnce(&Scope, Visitor<'_>) -> T) -> T {
    if scope.trace.is_none() {
        return check(scope, &mut |_, _| {});
    }
    // Replay only the names reached by the constant evaluator, including
    // the prefix of a failing expression, in evaluation order.
    let mut references = Vec::new();
    let result = check(scope, &mut |name, site| {
        references.push((name.to_owned(), site))
    });
    for (name, site) in references {
        scope.record_use(&name, site);
    }
    result
}

type Visitor<'a> = &'a mut dyn FnMut(&str, crate::Location);

fn case_value_inner(
    scope: &Scope,
    node: &Expr<'_>,
    selector: &Type,
    used: &BTreeSet<Option<CaseValue>>,
    visit: Visitor<'_>,
) -> Result<CaseValue, Diagnostic> {
    if !is_selector(selector) {
        return Err(Diagnostic::new(
            "switch の判定式には整数または char を使ってください",
        ));
    }
    let overflow = || Diagnostic::new(format!("case の値が {selector} の範囲外です")).at(node.site);
    let n = match signed_literal(node, overflow)? {
        Some(n) => n,
        None => {
            evaluate(scope, node, 0, visit)?
                .ok_or_else(|| {
                    Diagnostic::new("case には整数または char の定数式を書いてください")
                        .at(node.site)
                })?
                .1
        }
    };
    if !n.fits(selector) {
        return Err(overflow());
    }
    if used.contains(&Some(n)) {
        return Err(Diagnostic::new("同じ値の case は1つだけ書けます").at(node.site));
    }
    Ok(n)
}

/// None denotes a nonconstant expression, including operators that cannot
/// participate in a case expression even when ordinary expressions allow them.
pub fn constant_expression(scope: &Scope, node: &Expr<'_>) -> Fold {
    evaluate(scope, node, 0, &mut |_, _| {})
}

fn evaluate(scope: &Scope, node: &Expr<'_>, depth: usize, visit: Visitor<'_>) -> Fold {
    if depth > 128 {
        return Err(unsupported("case expression depth").at(node.site));
    }
    evaluate_inner(scope, node, depth, visit).map_err(|err| err.at(node.site))
}

fn evaluate_inner(scope: &Scope, node: &Expr<'_>, depth: usize, visit: Visitor<'_>) -> Fold {
    if let Some(n) = signed_literal(node, || outside(&Type::named("i64")))? {
        return checked(Type::named("i64"), n);
    }
    let mut child = |expr: &Expr<'_>| evaluate(scope, expr, depth + 1, visit);
    match (&node.kind, node.args.as_slice()) {
        (ExprKind::Literal { ty: "char", raw }, _) => {
            let text = literal::decode(raw)?;
            Value::text_literal(&text, true)?;
            return Ok(Some((
                Type::named("char"),
                CaseValue::from(i128::from(text.as_bytes()[0])),
            )));
        }
        (ExprKind::Name(name), _) => {
            if let Some(c) = scope.v2_constant(name) {
                return Ok(c.constant.map(|n| (c.ty, n.into())));
            }
            let symbol = scope.lookup(name)?;
            visit(name, node.site);
            return Ok(symbol.case_constant.map(|n| (symbol.ty.clone(), n)));
        }
        (
            ExprKind::Call {
                name,
                method: false,
                types,
            },
            [arg],
        ) if types.is_empty() => {
            let ty = Type::named(match *name {
                "int" => "i32",
                "ll" | "longlong" => "i64",
                other => other,
            });
            if ty.is_integer()
                && let Some((source, n)) = child(arg)?
                && source.is_integer()
            {
                return checked(ty, n);
            }
        }
        (ExprKind::Unary(op @ ("+" | "-" | "~")), [arg]) => {
            if let Some((ty, n)) = child(arg)?
                && ty.is_integer()
            {
                match *op {
                    "+" => return Ok(Some((ty, n))),
                    "-" if ty.name != "u128" => {
                        let result = if matches!(ty.name.as_str(), "u32" | "u64") {
                            Type::named("i128")
                        } else {
                            ty
                        };
                        return checked(result, CaseValue::new(!n.negative, n.magnitude));
                    }
                    "~" if matches!(ty.name.as_str(), "i32" | "i64") => {
                        let signed = n.as_i128().ok_or_else(|| outside(&ty))?;
                        return checked(ty, (!signed).into());
                    }
                    _ => {}
                }
            }
        }
        (
            ExprKind::Binary(
                op @ ("+" | "-" | "*" | "/" | "%" | "**" | "&" | "|" | "^" | "<<" | ">>"),
            ),
            [lhs, rhs],
        ) => {
            // Evaluate both operands even when the first is nonconstant. The
            // second may have a more specific diagnostic than the generic one.
            if let (Some(left), Some(right)) = (child(lhs)?, child(rhs)?)
                && left.0.is_integer()
                && right.0.is_integer()
            {
                return binary(op, left, right, rhs);
            }
        }
        (ExprKind::Unsupported(kind), _) => return Err(unsupported(kind)),
        _ => {}
    }
    Ok(None)
}

fn binary(
    op: &str,
    (lt, a): (Type, CaseValue),
    (rt, b): (Type, CaseValue),
    rhs: &Expr<'_>,
) -> Fold {
    let small = |ty: &Type| matches!(ty.name.as_str(), "i32" | "i64");
    if op == "**" {
        let target = if small(&lt) { Type::named("i64") } else { lt };
        if b.negative {
            return Err(Diagnostic::new("case の定数式に負の整数指数は使えません"));
        }
        let magnitude = if b.magnitude == 0 {
            1
        } else if a.magnitude <= 1 {
            a.magnitude
        } else {
            let exponent = u32::try_from(b.magnitude).map_err(|_| outside(&target))?;
            a.magnitude
                .checked_pow(exponent)
                .ok_or_else(|| outside(&target))?
        };
        return checked(
            target,
            CaseValue::new(a.negative && b.magnitude % 2 == 1, magnitude),
        );
    }
    if matches!(op, "&" | "|" | "^" | "<<" | ">>") && !(small(&lt) && small(&rt)) {
        return Ok(None);
    }
    if matches!(op, "<<" | ">>") {
        let bits = if lt.name == "i32" { 32 } else { 64 };
        if b.negative || b.magnitude >= bits {
            return Err(Diagnostic::new(format!(
                "case のシフト幅は 0..{} にしてください",
                bits - 1
            ))
            .at(rhs.site));
        }
        let n = a.as_i128().ok_or_else(|| outside(&lt))?;
        let shift = b.magnitude as u32;
        let result = match (op, bits) {
            (">>", _) => n >> shift,
            (_, 32) => i128::from((n as i32).wrapping_shl(shift)),
            _ => i128::from((n as i64).wrapping_shl(shift)),
        };
        return checked(lt, result.into());
    }
    let Ok(target) = infer::common_type(&[lt, rt]) else {
        return Ok(None);
    };
    if matches!(op, "/" | "%") && b.magnitude == 0 {
        return Err(Diagnostic::new("case の定数式は 0 で割れません").at(rhs.site));
    }
    let overflow = || outside(&target);
    let n = if target.name == "u128" {
        let (x, y) = (a.magnitude, b.magnitude);
        let magnitude = match op {
            "+" => x.checked_add(y),
            "-" => x.checked_sub(y),
            "*" => x.checked_mul(y),
            "/" => x.checked_div(y),
            "%" => x.checked_rem(y),
            _ => return Ok(None),
        }
        .ok_or_else(overflow)?;
        CaseValue::new(false, magnitude)
    } else {
        let x = a.as_i128().ok_or_else(overflow)?;
        let y = b.as_i128().ok_or_else(overflow)?;
        let result = match op {
            "+" => x.checked_add(y),
            "-" => x.checked_sub(y),
            "*" => x.checked_mul(y),
            "/" => x.checked_div(y),
            "%" => {
                if small(&target)
                    && !CaseValue::from(x.checked_div(y).ok_or_else(overflow)?).fits(&target)
                {
                    return Err(overflow());
                }
                // Only i32/i64 check quotient overflow for remainder in Kuma.
                Some(x.wrapping_rem(y))
            }
            "&" => Some(x & y),
            "|" => Some(x | y),
            "^" => Some(x ^ y),
            _ => return Ok(None),
        }
        .ok_or_else(overflow)?;
        result.into()
    };
    checked(target, n)
}
