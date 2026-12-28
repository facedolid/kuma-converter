use crate::{Diagnostic, Type};

/// Use all operands at once. A left fold would reject [i128, f64, ld].
pub fn common_type(types: &[Type]) -> Result<Type, Diagnostic> {
    let Some(first) = types.first() else {
        return Err(Diagnostic::new(
            "空配列には vec<i64> などの期待型が必要です",
        ));
    };
    if types.iter().all(|t| t == first) {
        return Ok(first.clone());
    }
    let has = |name: &str| types.iter().any(|t| t.name == name);
    let common = if has("ld") && types.iter().all(Type::is_numeric) {
        "ld"
    } else if types
        .iter()
        .all(|t| matches!(t.name.as_str(), "u32" | "u64" | "u128"))
    {
        if has("u128") { "u128" } else { "u64" }
    } else if (has("u32") || has("u64") || has("i128"))
        && types.iter().all(|t| t.is_integer() && t.name != "u128")
    {
        "i128"
    } else if types.iter().all(Type::is_number) {
        if has("f64") { "f64" } else { "i64" }
    } else {
        return Err(Diagnostic::new(
            "要素の型を統一できません。異なる型の組にはタプルを使ってください",
        ));
    };
    Ok(Type::named(common))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coercion {
    Identity,
    StaticCast(&'static str),
    BoolToInteger(&'static str),
    CheckedI32,
}

impl Coercion {
    pub fn cpp(self, input: &str) -> String {
        match self {
            Self::Identity => input.to_owned(),
            Self::StaticCast(ty) => format!("static_cast<{ty}>({input})"),
            Self::BoolToInteger(ty) => format!("static_cast<{ty}>(static_cast<bool>({input}))"),
            Self::CheckedI32 => format!("::kuma_rt::checked_integral_cast<int>({input})"),
        }
    }

    pub fn preserves_constant(self) -> bool {
        !matches!(
            self,
            Self::BoolToInteger(_) | Self::StaticCast("long double" | "bool") | Self::CheckedI32
        )
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Context {
    /// Regular coercion, also used by assignments outside pure Kuma.
    Implicit,
    PureScalarAssignment,
}

pub fn coerce(
    source: &Type,
    target: &Type,
    constant: Option<i128>,
    context: Context,
) -> Result<Coercion, Diagnostic> {
    use Coercion::*;
    if source == target {
        return Ok(Identity);
    }
    let pure = context == Context::PureScalarAssignment;
    let cast = match (source.name.as_str(), target.name.as_str()) {
        ("bool", "i32") if pure => BoolToInteger("int"),
        ("bool", "i64") if pure => BoolToInteger("long long"),
        ("i32" | "i64", "bool") if pure => StaticCast("bool"),
        ("i32", "i64") => StaticCast("long long"),
        ("i32" | "i64" | "u32" | "u64", "i128") => StaticCast("::i128"),
        ("u32", "u64") => StaticCast("unsigned long long"),
        ("u32" | "u64", "u128") => StaticCast("::u128"),
        ("i32" | "i64", "f64") => StaticCast("double"),
        (_, "ld") if source.is_integer() || source.name == "f64" => StaticCast("long double"),
        ("i64", "i32") if constant.is_some_and(|n| i32::try_from(n).is_ok()) => StaticCast("int"),
        ("i64", "i32") if pure && constant.is_none() => CheckedI32,
        ("i64", "i32") if pure => return Err(Diagnostic::new("i64 の値が i32 の範囲外です")),
        _ => {
            let numeric = |t: &Type| t.is_integer() || t.name == "f64";
            let hint = if numeric(source) && numeric(target) {
                format!("必要なら {target}(...) で範囲を検査して明示変換してください。")
            } else {
                "代入元と代入先の型を揃えてください。".into()
            };
            return Err(
                Diagnostic::new(format!("{source} から {target} へ暗黙変換できません"))
                    .with_hint(hint),
            );
        }
    };
    Ok(cast)
}

pub fn condition(ty: &Type) -> Result<(), Diagnostic> {
    if ty.is_numeric() || ty.name == "bool" {
        Ok(())
    } else {
        Err(Diagnostic::new("条件は bool または数値にしてください"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrema {
    Min,
    Max,
    MinMax,
}

impl Extrema {
    /// Return type of the two-scalar overload, after arity and ownership checks.
    pub fn result(self, types: &[Type; 2]) -> Result<Type, Diagnostic> {
        let target =
            match common_type(types) {
                Err(_) if self == Self::MinMax => return Err(Diagnostic::new(format!(
                    "minmax の引数の型を揃えられません: {}, {}",
                    types[0], types[1]
                ))
                .with_hint(
                    "min/max と同じく、共通の数値型に変換できる値2つか文字列2つを渡してください。",
                )),
                result => result?,
            };
        if !target.is_numeric() && target.name != "string" {
            let label = if self == Self::MinMax {
                "minmax"
            } else {
                "min/max"
            };
            return Err(Diagnostic::new(format!(
                "{label} は数値または文字列に対応しています"
            )));
        }
        Ok(if self == Self::MinMax {
            Type::new("pair", vec![target; 2])
        } else {
            target
        })
    }
}
