//! Half-open range operands shared by the checked prefix implementations.
use std::fmt::Write;

pub(crate) fn integer_cpp(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "i32" => "int",
        "i64" => "long long",
        "i128" => "::i128",
        "u32" => "unsigned int",
        "u64" => "unsigned long long",
        "u128" => "::u128",
        _ => return None,
    })
}

pub(crate) struct Ordered<const N: usize> {
    pub code: String,
    pub seq: String,
    pub checks: String,
    pub names: [String; N],
}

pub(crate) fn ordered<const N: usize>(
    source: &str,
    bounds: [(&str, &str); N],
    stem: &str,
    qualifier: &str,
    fresh: &mut impl FnMut(&str) -> String,
) -> Option<Ordered<N>> {
    if source.is_empty()
        || bounds
            .iter()
            .any(|(kind, value)| integer_cpp(kind).is_none() || value.is_empty())
    {
        return None;
    }
    let seq = fresh(stem);
    let mut names = bounds.map(|_| fresh("tmp"));
    let mut code = format!("([&]() {{ {qualifier} {seq} = {source}; return ([&]() {{ ");
    // Snapshot every argument before the first possibly failing conversion.
    for ((kind, value), name) in bounds.iter().zip(&names) {
        write!(code, "{} {name} = {value}; ", integer_cpp(kind)?).unwrap();
    }
    let mut checks = String::new();
    for ((kind, _), name) in bounds.into_iter().zip(&mut names) {
        if !matches!(kind, "i32" | "i64") {
            let checked = fresh("prefix_endpoint");
            write!(
                checks,
                "const long long {checked} = ::kuma_rt::checked_prefix_endpoint({name}); "
            )
            .unwrap();
            *name = checked;
        }
    }

    Some(Ordered {
        code,
        seq,
        checks,
        names,
    })
}
