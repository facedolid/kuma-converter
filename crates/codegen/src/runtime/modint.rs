//! Generation checks and I/O for the private checked modint runtime.
use super::{any, Headers, Names, ENTRY};

pub(super) const FIXED_READ: &str = r#"#ifdef AC_HAS_ACL
template<int Modulus> struct kuma_gen_input<::atcoder::static_modint<Modulus>> {
    static ::atcoder::static_modint<Modulus> run() {
        const long long value = read<long long>();
        // Formatted extraction accepts a prefix; fixed modint requires the whole token.
        const auto next = std::cin.rdbuf()->sgetc();
        using Traits = std::char_traits<char>;
        if (!Traits::eq_int_type(next, Traits::eof()) &&
            !std::use_facet<std::ctype<char>>(std::cin.getloc()).is(
                std::ctype_base::space, Traits::to_char_type(next))) {
            std::cin.setstate(std::ios::failbit);
            throw std::runtime_error("input failed: invalid value, out-of-range value, or unexpected EOF");
        }
        return ::atcoder::static_modint<Modulus>(value);
    }
};
#endif
"#;

// ACL dynamic input shares the native token check. Its storage and
// modulus are independent of the checked DynamicModint<Id> specialization.
pub(super) fn acl_dynamic_read(body: &mut String) {
    body.push_str(
        &FIXED_READ
            .replace("static_modint", "dynamic_modint")
            .replace("Modulus", "Id")
            .replace("fixed modint", "native modint"),
    );
}

pub(super) const DYNAMIC_READ: &str = r#"template<int Id> struct kuma_gen_input<DynamicModint<Id>> {
    static DynamicModint<Id> run() { return DynamicModint<Id>(read<long long>()); }
};
"#;

pub(super) fn adapt(checked: &mut String, needed: &Names, headers: &Headers) -> Result<(), String> {
    if needed.contains("take_sequence_element") {
        *checked = checked.replace(
            "::ac_detail::io::is_modint_v<T>",
            "requires (T x) { x.val(); T::mod(); }",
        );
    }
    if needed.contains("validate_current_modints") {
        *checked = checked.replace(
            "ac_detail::io::is_range_v<T>",
            "!std::same_as<T, std::string> && requires { std::begin(value); std::end(value); }",
        );
    }

    // Several helpers share this trait and forward declaration. Emit it once.
    const TRAIT: &str = "template<class T> struct is_checked_dynamic_modint";
    if !any(
        needed,
        "Prefix2D checked_mint_raw take_sequence_element validate_current_modints",
    ) {
        return Ok(());
    }
    let entry = headers
        .get(ENTRY)
        .ok_or_else(|| format!("未確認のヘッダです {ENTRY}"))?;
    let missing = "固定したヘッダと一致しません";
    let start = entry.find(TRAIT).ok_or(missing)?;
    let (traits, _) = entry[start..]
        .split_once("template<class T>\nclass Prefix2D")
        .ok_or(missing)?;
    checked.insert_str(0, traits);
    Ok(())
}
