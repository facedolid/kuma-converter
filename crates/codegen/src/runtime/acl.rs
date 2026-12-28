//! Private ACL providers for the checked v2 runtime.
use super::{any, declarations, qualified, word, Headers, Names, ACL_STRING};
use std::fmt::Write;

pub(crate) const NUMBER_ONLY: &str =
    "#define kuma_gen_number_only\n#include \"ac_math.hpp\"\n#undef kuma_gen_number_only\n";

pub(super) struct Plan {
    integer_ntt: bool,
    wide_power: bool,
    math: bool,
    modint: bool,
}

// Only the checked inverse emitter needs these two uses of ac.hpp's ll.
// code_mask preserves scalar counts, but a non-ASCII literal changes byte
// offsets. Keep independent indices into the original and masked strings.
fn expand_inverse_alias(generated: &str, masked: &str) -> String {
    let mut out = String::with_capacity(generated.len());
    let mut copied = 0;
    for ((at, _), (pos, c)) in generated.char_indices().zip(masked.char_indices()) {
        if c != 'l' {
            continue;
        }
        let before = &masked[..pos];
        let after = &masked[pos..];
        if (before.ends_with("static_cast<") && after.starts_with("ll>"))
            || (!before.ends_with(word) && after.starts_with("ll r = "))
        {
            out.push_str(&generated[copied..at]);
            out.push_str("long long");
            copied = at + 2;
        }
    }
    out.push_str(&generated[copied..]);
    out
}

pub(super) fn prepare(
    generated: &mut String,
    masked: &str,
    needed: &mut Names,
    external: &Names,
) -> Option<Plan> {
    let mut inverse = false;
    let mut power = false;
    let mut floor_sum = false;
    let mut modint = needed.contains("DynamicModint");
    for name in qualified(masked, "atcoder::") {
        match name {
            "floor_sum" => floor_sum = true,
            "inv_mod" => inverse = true,
            "pow_mod" => power = true,
            "static_modint" | "dynamic_modint" | "modint998244353" | "modint1000000007"
            | "modint" => modint = true,
            // Qualified calls request these exact pinned providers at link time.
            "dsu" | "convolution" | "convolution_ll" => {}
            _ => return None,
        }
    }
    if inverse {
        *generated = expand_inverse_alias(generated, masked);
    }
    let integer_ntt = needed.remove("convolution998");
    if external.is_empty() && (integer_ntt || power || inverse) {
        *generated = generated.replace(NUMBER_ONLY, "");
    }
    if floor_sum {
        // The emitter supplies the signed range checks after the runtime.
        needed.remove("checked_floor_sum");
    }
    Some(Plan {
        integer_ntt,
        wide_power: needed.remove("pow_mod_u64"),
        math: inverse || power || floor_sum,
        modint,
    })
}

impl Plan {
    pub(super) fn providers(
        &self,
        headers: &Headers,
        selected: &mut Names,
    ) -> Result<String, String> {
        if !self.integer_ntt && !self.wide_power {
            return Ok(String::new());
        }
        let math = headers
            .get("ac_math.hpp")
            .ok_or("未確認のヘッダです ac_math.hpp")?;
        // Retain the pinned result length limit and the i32-to-i64 promotions.
        let mut body = String::new();
        let units = declarations(math, false)?;
        if self.integer_ntt {
            for unit in &units {
                if unit.names.contains("convolution998") {
                    body.push_str(&unit.text);
                }
            }
            selected.insert("convolution998".into());
        }
        if self.wide_power {
            // The larger modulus branch uses verified unsigned arithmetic.
            for unit in &units {
                if any(&unit.names, "mul_mod_u64 pow_mod_u64") {
                    body.push_str(&super::prefix::qualify(&unit.text, false, true));
                }
            }
            selected.extend(["mul_mod_u64".into(), "pow_mod_u64".into()]);
        }
        Ok(body)
    }

    pub(super) fn includes(&self, needed: &Names, header: &mut String) {
        let convolution = self.integer_ntt
            || any(
                needed,
                "convolution_mod_crt checked_convolution_ll checked_convolution998_mint",
            );
        // The oracle sorts include names and lets convolution supply modint.
        let start = header.len();
        for (family, include) in [
            ("convolution", convolution),
            ("math", self.math || needed.contains("checked_crt")),
            ("modint", self.modint && !convolution),
            ("scc", needed.contains("CheckedSccGraph")),
            ("string", any(needed, ACL_STRING)),
            ("twosat", needed.contains("CheckedTwoSat")),
        ] {
            if include {
                writeln!(header, "#include <atcoder/{family}>").unwrap();
            }
        }
        if header.len() != start {
            header.push_str("#ifndef AC_HAS_ACL\n#define AC_HAS_ACL 1\n#endif\n");
        }
    }
}
