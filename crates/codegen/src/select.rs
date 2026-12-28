//! Provider selection for already lowered code. Native fragments are opaque
//! slots, used only to conservatively preserve C++ lookup.
use crate::declarations::{declarations, Unit};
use crate::lex::{code_mask, identifiers};
use crate::providers::{Headers, ENTRY};
use std::collections::{BTreeMap, BTreeSet};

pub type Names = BTreeSet<String>;
const ACL_EXPORTS: &[(&str, &str)] = &[
    ("convolution", "convolution convolution_ll"), ("dsu", "dsu"), ("fenwicktree", "fenwick_tree"),
    ("lazysegtree", "lazy_segtree"), ("math", "crt floor_sum inv_mod pow_mod"),
    ("maxflow","mf_graph"), ("mincostflow","mcf_graph"),
    ("modint", "modint static_modint dynamic_modint modint998244353 modint1000000007 is_static_modint barrett inv_gcd is_prime is_prime_constexpr"),
    ("scc", "scc_graph"), ("segtree","segtree"), ("twosat","two_sat"),
    ("string","lcp_array suffix_array z_algorithm"),
];
const OPTIONAL: &str = "chmin chmax ::print println print_fixed map_if map_vec filter_vec sum_by all_equal typed_in I32 LL UI32 ULL DB LD STR CHAR BOOL GETLINE MINT1000000007 MINT998244353";

pub(crate) fn include(line: &str) -> Option<&str> {
    Some(
        line.trim_matches([' ', '\t'])
            .strip_prefix('#')?
            .trim_start_matches([' ', '\t'])
            .strip_prefix("include")?
            .trim_start_matches([' ', '\t']),
    )
}

pub(crate) fn quoted(line: &str) -> Option<&str> {
    let name = include(line)?.strip_prefix('"')?.strip_suffix('"')?;
    (!name.is_empty() && !name.contains('"')).then_some(name)
}

pub(crate) fn acl_include(line: &str) -> Option<&str> {
    let name = include(line)?
        .strip_prefix(['<', '"'])?
        .strip_prefix("atcoder/")?
        .strip_suffix(['>', '"'])?;
    (!name.is_empty() && !name.contains(['>', '"'])).then_some(name)
}

fn pending(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split('\n').filter_map(quoted).map(str::to_owned)
}

fn filtered_header(
    name: &str,
    text: &str,
    trace: bool,
    visual: bool,
    complete: bool,
) -> Result<String, String> {
    if name == "ac.hpp" && !trace {
        let (head, tail) = text
            .split_once("#if defined(LOCAL) && __has_include(\"trace.hpp\")")
            .ok_or("固定したヘッダと一致しません")?;
        let rest = tail
            .find("#include <algorithm>")
            .ok_or("固定したヘッダと一致しません")?;
        let extra = if complete {
            "#ifdef LOCAL\n#include <cstddef>\n#include <variant>\n#endif\n"
        } else {
            ""
        };
        return Ok(format!("{head}{extra}{}", &tail[rest..]));
    }
    if !visual
        && matches!(
            name,
            "ac_graph_value.hpp" | "ac_graph_algorithms.hpp" | "ac_geometry.hpp"
        )
    {
        // The matched regions of the verified bundle are flat.
        let mut out = String::new();
        let mut skip = false;
        for line in text.split_inclusive('\n') {
            if matches!(
                line,
                "#if defined(LOCAL) && defined(AC_VISUAL_HPP)\n"
                    | "#if defined(LOCAL) && !defined(AC_VISUAL_HPP)\n"
            ) {
                skip = true;
            }
            if !skip {
                out.push_str(line);
            }
            if line == "#endif\n" {
                skip = false;
            }
        }
        if skip {
            return Err("前処理の条件が閉じていません".into());
        }
        return Ok(out);
    }
    Ok(text.to_owned())
}

fn header_units(
    name: &str,
    text: &str,
    native: &Names,
    complete: bool,
) -> Result<Vec<Unit>, String> {
    if matches!(
        name,
        "trace.hpp" | "kuma_v2_trace.hpp" | "ac_visual.hpp" | "kuma_struct_format.hpp"
    ) {
        return Ok(vec![Unit {
            names: Names::new(),
            uses: identifiers(text),
            text: text.to_owned(),
        }]);
    }
    let convenience = matches!(name, "ac.hpp" | "ac_io.hpp");
    let mut units = declarations(text, convenience)?;
    if convenience {
        units.retain(|unit| {
            !unit.text.starts_with("#define ")
                || !unit.names.is_disjoint(native)
                || if name == "ac_io.hpp" {
                    unit.text.starts_with("#define AC_INPUT_")
                } else {
                    !unit.names.contains("print") && !unit.names.contains("println")
                }
        });
    }
    if complete
        || (name != ENTRY
            && !native.is_empty()
            && units.iter().any(|u| !u.names.is_disjoint(native)))
    {
        for unit in &mut units {
            if !(convenience
                && (unit.text.starts_with("#define ")
                    || OPTIONAL
                        .split_ascii_whitespace()
                        .any(|n| unit.names.contains(n))))
            {
                unit.names.clear();
            }
        }
    }
    Ok(units)
}

// A spelling can have multiple definitions. Visit every overload, even if
// only one of them contributes new dependencies. Emit in declaration order.
pub(crate) fn follow<'a>(required: &mut Names, units: impl Iterator<Item = &'a Unit>) -> Names {
    let mut defs: BTreeMap<&str, Vec<&Names>> = BTreeMap::new();
    for unit in units {
        if unit.names.is_empty() {
            required.extend(unit.uses.iter().cloned());
        }
        for name in &unit.names {
            defs.entry(name).or_default().push(&unit.uses);
        }
    }
    let mut queue: Vec<_> = required.iter().cloned().collect();
    while let Some(name) = queue.pop() {
        if let Some(overloads) = defs.get(name.as_str()) {
            for uses in overloads {
                for used in *uses {
                    if required.insert(used.clone()) {
                        queue.push(used.clone());
                    }
                }
            }
        }
    }
    defs.keys().map(|s| (*s).to_owned()).collect()
}

fn live(units: Vec<Unit>, required: &Names) -> String {
    units
        .into_iter()
        .filter(|u| u.names.is_empty() || !u.names.is_disjoint(required))
        .map(|u| u.text)
        .collect()
}

/// Select from the digest-checked provider map. Pass the preamble together
/// with the generated body, before rendering user C++ slots.
pub fn select(
    generated: &str,
    headers: &Headers,
    roots: &Names,
    native: &[String],
    supplied: &Headers,
) -> Result<Headers, String> {
    let mut todo: Vec<_> = pending(generated).collect();
    let mut complete = Names::new();
    let native_code = if !roots.is_empty() && !native.is_empty() {
        complete.clone_from(roots);
        complete.insert("ac.hpp".into());
        code_mask(&native.join("\n"))
    } else {
        String::new()
    };
    let native_names = identifiers(&native_code);
    let indirect = native_code.contains("##") || native_names.contains("debug");
    let keep = |header: &str, prefixes: &[&str]| {
        indirect
            || todo.iter().any(|s| s == header)
            || native_names
                .iter()
                .any(|s| prefixes.iter().any(|p| s.starts_with(p)))
    };
    let trace = keep("trace.hpp", &["trace", "TRACE_"]);
    let visual = keep("ac_visual.hpp", &["graphical", "braille_", "AC_VISUAL"]);
    let mut required = identifiers(&code_mask(generated));
    required.extend(native_names.iter().cloned());
    if native_names.contains("print") {
        required.insert("::print".into());
    }
    let mut owners = BTreeMap::new();
    while let Some(name) = todo.pop() {
        if owners.contains_key(&name) || supplied.contains_key(&name) {
            continue;
        }
        let data = headers
            .get(&name)
            .ok_or_else(|| format!("未確認のヘッダです {name}"))?;
        if name == "ac_point.hpp" {
            required.extend(
                ["tuple_size", "tuple_element", "get", "hash", "kuma_fields"].map(str::to_owned),
            );
        }
        let text = filtered_header(&name, data, trace, visual, !complete.is_empty())?;
        todo.extend(pending(&text));
        let units = header_units(&name, &text, &native_names, complete.contains(&name))?;
        owners.insert(name, units);
    }
    follow(&mut required, owners.values().flatten());
    let mut selected: Headers = owners
        .into_iter()
        .map(|(name, units)| (name, live(units, &required)))
        .collect();
    if !complete.contains("ac.hpp") {
        if let Some(ac) = selected.get_mut("ac.hpp") {
            let acl = ACL_EXPORTS
                .iter()
                .filter(|(_, exports)| {
                    exports
                        .split_ascii_whitespace()
                        .any(|n| required.contains(n))
                })
                .map(|(name, _)| format!("#include <atcoder/{name}>"))
                .collect::<Vec<_>>()
                .join("\n");
            *ac = ac.replace("#include <atcoder/all>", &acl);
        }
    }
    Ok(selected)
}

/// Narrow only independent pinned ACL families. Preserve the original text
/// if the exports or licensing markers change.
pub fn acl_subset(data: &str, family: &str, consumers: &Names) -> Result<String, String> {
    if !matches!(family, "string" | "math" | "convolution") {
        return Ok(data.to_owned());
    }
    let exports: Names = ACL_EXPORTS
        .iter()
        .find(|(name, _)| *name == family)
        .unwrap()
        .1
        .split_ascii_whitespace()
        .map(str::to_owned)
        .collect();
    let mut required: Names = consumers.intersection(&exports).cloned().collect();
    if required.is_empty() || required == exports {
        return Ok(data.to_owned());
    }
    let lower = data.to_ascii_lowercase();
    if [
        "http://",
        "https://",
        "copyright",
        "license",
        "licence",
        "spdx",
        "permission",
        "attribution",
        "warranty",
    ]
    .iter()
    .any(|s| lower.contains(s))
    {
        return Ok(data.to_owned());
    }
    let units = declarations(data, false)?;
    if !exports.is_subset(&follow(&mut required, units.iter())) {
        return Ok(data.to_owned());
    }
    Ok(live(units, &required))
}
