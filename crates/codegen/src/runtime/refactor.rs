//! Provider selection for pure Kuma, following the cbcc10def converter.
//! Mixed C++ must keep the original overload sets and binding helpers.
use super::{any, prefix, qualified, CHECKED};
use crate::declarations::{declarations, Unit};
use crate::providers::Headers;
use crate::select::Names;

// These names may be requested by the emitter, never by lexical references
// inside other helpers. In particular a local variable called sum is common.
pub(super) const DIRECT_CHECKED: &str = "string_repeat vector_repeat sum";
pub(super) const PURE_RENAME: &[(&str, &str)] = &[
    ("::base_convert", "::kuma_rt::radix::base_convert"),
    (
        "::ac_detail::radix::checked_digit_map_convert",
        "::kuma_rt::radix::checked_digit_map_convert",
    ),
];

pub(super) fn checked_unit(unit: &mut Unit) -> bool {
    if any(&unit.names, DIRECT_CHECKED) {
        if unit.names.contains("sum") && !unit.text.contains("sum(const Range&") {
            return false;
        }
        // Here count is a local variable or parameter, not a rep loop bound.
        unit.uses.remove("count");
        true
    } else if unit.names.contains("DynamicModint") {
        unit.uses.remove("checked_mint_raw");
        true
    } else {
        any(&unit.names, CHECKED)
    }
}

/// None requests the full provider path. Some(empty) needs no radix provider.
pub(super) fn radix_calls(
    pure: bool,
    features: &Names,
    needed: &mut Names,
    masked: &str,
) -> Option<Names> {
    if (!pure && (any(needed, DIRECT_CHECKED) || needed.contains("radix")))
        || (needed.contains("sum") && !features.contains("INTEGER_RANGE"))
    {
        return None;
    }
    Some(if needed.remove("radix") {
        qualified(masked, "kuma_rt::radix::")
            .map(str::to_owned)
            .collect()
    } else {
        Names::new()
    })
}

pub(super) fn radix(headers: &Headers, calls: &Names) -> Result<String, String> {
    if calls.is_empty() {
        return Ok(String::new());
    }
    let header = headers.get("ac.hpp").ok_or("未確認のヘッダです ac.hpp")?;
    let mapped = calls.contains("checked_digit_map_convert");
    let mut body = String::from(
        "namespace radix {\nusing str = std::string;\nusing std::string_view, std::map, std::vector, std::size_t, std::numeric_limits, std::invalid_argument;\n",
    );
    if mapped {
        body.push_str("using std::set;\n");
    }
    for unit in declarations(header, true)? {
        let keep = if unit.names.contains("base_convert") {
            if unit.uses.contains("mapped_base") {
                mapped
            } else {
                calls.contains("base_convert")
            }
        } else {
            any(&unit.names, "digit_value digit_char convert")
                || (mapped && any(&unit.names, "mapped_base checked_digit_map_convert"))
        };
        if keep {
            body.push_str(
                &unit
                    .text
                    .replace("ac_detail::radix::", "")
                    .replace("::base_convert(", "base_convert("),
            );
        }
    }
    body.push_str("}\n");
    Ok(prefix::qualify(&body, false, false))
}

pub(super) fn window_header(header: &str, needed: &Names) -> Result<String, String> {
    let mut omit = Names::from([
        "window_binding_values".into(),
        "window_binding_element".into(),
        "validate_window_binding_range".into(),
        "is_stock_windows_view".into(),
    ]);
    if !needed.contains("check_window_binding") {
        omit.insert("check_window_binding".into());
        omit.insert("StockWindowRow".into());
    }
    if !needed.contains("checked_window_binding_width") {
        omit.insert("checked_window_binding_width".into());
    }
    let mut body = String::new();
    for unit in declarations(header, false)? {
        // An unnamed specialization has no indexed name, so use its tokens.
        let keys = if unit.names.is_empty() {
            &unit.uses
        } else {
            &unit.names
        };
        if keys.is_disjoint(&omit) {
            body.push_str(&unit.text);
        }
    }
    Ok(body)
}
