//! Checked three-dimensional prefix construction and half-open cuboid queries.
use super::{Checker, Result, facts::Fact};
use crate::{
    Diagnostic, Type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

impl Checker<'_> {
    pub(super) fn prefix3d(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        typed: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let building = name == "prefix_sum3d";
        if typed || node.args.len() != if building { 1 } else { 7 } {
            return Err(Diagnostic::new(format!(
                "{name} の三次元版の引数を確認してください"
            )));
        }
        let first = &node.args[0];
        let empty = building && matches!(first.kind, E::Array) && first.args.is_empty();
        let hint = empty
            .then(|| (0..3).fold(Type::named("i64"), |inner, _| Type::new("vec", vec![inner])));
        let volume = self.expr(scope, first, hint.as_ref(), protected)?;
        let scalar = (0..3)
            .try_fold(&volume.ty, |t, _| {
                match (t.name.as_str(), t.args.as_slice()) {
                    ("vec", [child]) => Some(child),
                    _ => None,
                }
            })
            .filter(|t| t.is_numeric() || t.is_modint())
            .ok_or_else(|| {
                Diagnostic::new(format!(
                    "{name} の三次元版には数値・modintの三次元配列を渡してください"
                ))
                .at(first.site)
            })?;
        if building {
            return Ok(Value::new(
                format!("::kuma_rt::checked_prefix_sum3d({})", volume.code),
                volume.ty,
            ));
        }
        let mut guarded = protected.clone();
        guarded.extend(volume.origins.iter().cloned());
        let bounds = node.args[1..]
            .iter()
            .map(|arg| self.expr(scope, arg, None, &guarded))
            .collect::<Result<Vec<_>>>()?;
        if !bounds.iter().all(|b| b.ty.is_integer()) {
            return Err(Diagnostic::new("range_sum の端点は整数にしてください"));
        }
        let owner = scope.fresh("prefix3d");
        let mut code = format!(
            "([&]() {{ const auto& {owner} = {}; return ([&]() {{ ",
            volume.code
        );
        let mut names = Vec::new();
        for b in &bounds {
            let n = scope.fresh("tmp");
            let ty = b.ty.cpp().ok_or_else(|| unsupported(&b.ty.name))?;
            write!(code, "{ty} {n} = {}; ", b.code).unwrap();
            names.push(n);
        }
        let mut checks = String::new();
        for (b, n) in bounds.iter().zip(&mut names) {
            if !matches!(b.ty.name.as_str(), "i32" | "i64") {
                let checked = scope.fresh("prefix_endpoint");
                write!(
                    checks,
                    "const long long {checked} = ::kuma_rt::checked_prefix_endpoint({n}); "
                )
                .unwrap();
                *n = checked;
            }
        }
        let routine = if self.facts.get(scope, first, &volume) == Some(Fact::Prefix3d) {
            self.helper(scope, node.site, "box_sum", "box_sum", |name| {
                BOX_SUM.replace("HELPER", name)
            })
        } else {
            "::kuma_rt::checked_range_sum3d".to_owned()
        };
        let mut call = format!("{routine}({owner}, {})", names.join(", "));
        if !checks.is_empty() {
            call = format!("([&]() {{ {checks}return {call}; }}())");
        }
        write!(code, "return {call}; }}()); }}())").unwrap();
        Ok(Value::new(code, scalar.clone()))
    }
}

// A proven prefix table has a zero border. Bounds and final narrowing still
// need runtime checks even if the shape is known.
const BOX_SUM: &str = r#"template<class T>
T HELPER(const std::vector<std::vector<std::vector<T>>>& p, long long z1, long long y1, long long x1,
         long long z2, long long y2, long long x2) {
    if (z1 < 0 || y1 < 0 || x1 < 0 || z1 > z2 || y1 > y2 || x1 > x2
            || static_cast<unsigned long long>(z2) >= p.size()
            || static_cast<unsigned long long>(y2) >= p.front().size()
            || static_cast<unsigned long long>(x2) >= p.front().front().size())
        throw std::out_of_range("range_sum: invalid cuboid bounds");
    if (z1 == z2 || y1 == y2 || x1 == x2) return T{};
    auto sum = ::kuma_rt::PrefixTotal<T>(p[z2][y2][x2]);
    sum -= p[z1][y2][x2];
    sum -= p[z2][y1][x2];
    sum -= p[z2][y2][x1];
    sum += p[z1][y1][x2];
    sum += p[z1][y2][x1];
    sum += p[z2][y1][x1];
    sum -= p[z1][y1][x1];
    return ::kuma_rt::prefix_result<T>(sum, "range_sum: result does not fit the element type");
}"#;
