//! Connect the checked emitter to provider selection and final expansion.
use crate::{
    compact,
    frame::{Candidate, Profile},
    inline::{inline, render_mapped_slots},
    lex::{code_mask, identifiers},
    providers::{Headers, Providers, ENTRY},
    runtime::{standalone, Context},
    select::{acl_include, acl_subset, select, Names},
    trace::{named_trace, private_trace_calls},
};

/// Evidence from a single checked lowering. Do not carry a previous
/// attempt's observations into the next profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckedEffects {
    /// Select the complete I/O runtime *after* emitting local declarations.
    pub full_io: bool,
    /// Only true when the checked lowering actually used this optimization.
    pub used_sequence_refinements: bool,
    pub rolling_windows: bool,
}

#[derive(Default, Debug)]
pub struct Lowered {
    pub generated: String,
    /// Frozen includes and macro guards, before the generated program.
    pub preamble: String,
    /// Include GNU's aggregate header only for explicit standard C++.
    /// This dependency must not switch the checked runtime to mixed lookup.
    pub gnu_standard: bool,
    /// Known standard headers for toolchains without the GNU aggregate header.
    pub portable_standard: std::collections::BTreeSet<&'static str>,
    /// Only pinned ACL families explicitly requested by checked source.
    pub qualified_acl: Names,
    pub roots: Names,
    pub fragments: Vec<String>,
    /// Byte ranges in the slot are relative to its start. Each slice must
    /// be an exact copy. Neither @ substitutions nor macro glue are editable.
    pub fragment_spans: std::collections::BTreeMap<usize, Vec<crate::source_map::Mapping>>,
    /// Set by projection for regions, globals or local/ACL includes.
    pub explicit_lookup: bool,
    /// None selects the full checked runtime.
    pub runtime_features: Option<Names>,
    pub print_kinds: Names,
    pub stream_ops: Names,
    pub rolling_windows: bool,
    pub used_sequence_refinements: bool,
}

#[derive(Debug)]
pub struct Linked {
    pub candidate: Candidate,
    pub ac_headers: Names,
    pub ac_helpers: Names,
    pub acl_headers: Names,
    /// True when the standalone provider was selected for this lowering.
    pub standalone: bool,
}

fn add_standard(preamble: &mut String, portable: &std::collections::BTreeSet<&'static str>) {
    const BITS: &str = "#include <bits/stdc++.h>\n";
    if preamble.lines().any(|line| line == BITS.trim_end()) {
        return;
    }
    if portable.is_empty() {
        preamble.insert_str(0, BITS);
        return;
    }
    let mut includes = format!("#if __has_include(<bits/stdc++.h>)\n{BITS}#else\n");
    for header in portable {
        includes.push_str(&format!("#include <{header}>\n"));
    }
    includes.push_str("#endif\n");
    preamble.insert_str(0, &includes);
}

fn simple_includes(generated: &str, entry: &mut String) {
    const KNOWN: &str = "begin cerr cin conditional_t cout end exception forward integral ios is_floating_point_v is_same_v length_error noboolalpha numeric_limits ostream out_of_range overflow_error runtime_error same_as setprecision size_t string tuple vector";
    let code = code_mask(&format!("{generated}{entry}"));
    for (i, _) in code.match_indices("std::") {
        let word = |c: char| c == '_' || c.is_alphanumeric();
        if code[..i].chars().next_back().is_some_and(word) {
            continue;
        }
        let name = code[i + 5..].split(|c| !word(c)).next().unwrap_or_default();
        if !name.is_empty() && !KNOWN.split_ascii_whitespace().any(|s| s == name) {
            return;
        }
    }
    for name in ["algorithm", "bit", "cmath", "functional", "numeric"] {
        *entry = entry.replacen(&format!("#include <{name}>\n"), "", 1);
    }
}

fn compact_runtime(
    generated: &str,
    selected: &mut Headers,
    acl: &mut std::borrow::Cow<'_, Headers>,
    checked_only: bool,
    simple: bool,
) -> Result<(), String> {
    let entry = selected
        .get(ENTRY)
        .ok_or("純Kumaの実行時ライブラリを特定できません")?;
    if checked_only {
        let families: Vec<_> = entry
            .split('\n')
            .filter_map(acl_include)
            .filter(|s| matches!(*s, "string" | "math" | "convolution"))
            .collect();
        if !families.is_empty() {
            let mut all = generated.to_owned();
            for header in selected.values() {
                all.push('\n');
                all.push_str(header);
            }
            let consumers = identifiers(&code_mask(&all));
            for family in families {
                if let Some(body) = acl.to_mut().get_mut(&format!("{family}.hpp")) {
                    *body = acl_subset(body, family, &consumers)?;
                }
            }
        }
        if simple
            && !entry.contains("<atcoder/")
            && selected
                .keys()
                .all(|n| matches!(n.as_str(), ENTRY | "ac_fenwick.hpp"))
        {
            simple_includes(generated, selected.get_mut(ENTRY).unwrap());
        }
    }
    Ok(())
}

// Keep C++ lookup stable for sequence adapters that previously used all
// providers. The generated slots have not yet been restored here.
fn keep_lookup(generated: &str, implicit: bool) -> bool {
    if implicit
        && !generated.contains("kuma_rt::sequence_as_vector")
        && !generated.contains("kuma_rt::acl_sequence_length")
    {
        return false;
    }
    let masked = code_mask(generated);
    let mut sequence = false;
    let mut adapter = false;
    let word = |c: char| c == '_' || c.is_alphanumeric();
    for (idx, _) in masked.match_indices("kuma_rt::") {
        if masked[..idx].chars().next_back().is_some_and(word) {
            continue;
        }
        let name = masked[idx + "kuma_rt::".len()..]
            .split(|c| !word(c))
            .next()
            .unwrap_or_default();
        sequence |= matches!(
            name,
            "suffix_array_ints"
                | "z_algorithm_ints"
                | "lcp_array_ints"
                | "checked_suffix_upper"
                | "checked_lcp_offsets"
        );
        adapter |= matches!(name, "acl_sequence_length" | "sequence_as_vector");
    }
    if sequence {
        !implicit
    } else {
        adapter
    }
}

impl Lowered {
    /// Apply post-emission requirements before linking. Keep local iterator
    /// definitions and input switches even if another statement needs full
    /// I/O. Preserve optimizations already recorded by the emitter.
    #[must_use]
    pub fn with_checked_effects(mut self, effects: CheckedEffects) -> Self {
        if effects.full_io {
            self.runtime_features = None;
        }
        self.used_sequence_refinements |= effects.used_sequence_refinements;
        self.rolling_windows |= effects.rolling_windows;
        self
    }

    /// Attach CheckedUnit::includes in source order, preserving duplicate
    /// directives. ACL, quoted and local headers need the full projection.
    pub fn with_standard_includes(mut self, literals: &[String]) -> Result<Self, String> {
        if !self.preamble.is_empty() || !self.fragments.is_empty() || !self.roots.is_empty() {
            return Err("ヘッダの指定が重複しています".into());
        }
        for literal in literals {
            if !matches!(
                literal.as_str(),
                "<algorithm>"
                    | "<numeric>"
                    | "<vector>"
                    | "<array>"
                    | "<deque>"
                    | "<string>"
                    | "<utility>"
                    | "<tuple>"
                    | "<map>"
                    | "<set>"
                    | "<stdexcept>"
                    | "<exception>"
            ) {
                return Err(format!("未確認の標準ヘッダです {literal}"));
            }
            self.preamble.push_str("#include ");
            self.preamble.push_str(literal);
            self.preamble.push('\n');
        }
        Ok(self)
    }

    /// Link a single profile. The mutable fragment table belongs to this
    /// attempt. The caller rebuilds it from frozen source on each size retry.
    pub fn link(self, providers: &Providers, profile: Profile) -> Result<Linked, String> {
        let mut generated = self.generated;
        let trace = generated.contains("#include \"trace.hpp\"\n");
        if trace {
            generated = generated.replace(
                "#include \"trace.hpp\"\n",
                "#include \"kuma_v2_trace.hpp\"\n",
            );
        }
        let implicit = !self.explicit_lookup
            && self.stream_ops.is_empty()
            && self.roots.is_empty()
            && self.fragments.is_empty();
        let checked_only = implicit && self.preamble.is_empty();
        let mut headers = std::borrow::Cow::Borrowed(providers.headers());
        compact::refactor::graph_headers(&generated, &mut headers, checked_only)?;
        let mut libraries = crate::libraries::libraries(&generated, &self.roots);
        let use_checked = !keep_lookup(&generated, implicit)
            && libraries
                .iter()
                .all(|s| s.starts_with("ac.") || s.starts_with("ac_"));
        let mut original_modint = None;
        let mut supplied = Headers::new();
        let mut ac_helpers = Names::new();
        if let Some(features) = self.runtime_features.filter(|_| use_checked) {
            if let Some((code, headers, helpers)) = standalone(
                &generated,
                &features,
                &self.print_kinds,
                &headers,
                if !libraries.is_empty() {
                    Context::Libraries
                } else if checked_only {
                    Context::Pure
                } else {
                    Context::Mixed
                },
            )? {
                if headers
                    .get(ENTRY)
                    .is_some_and(|entry| entry.contains("class DynamicModint {"))
                {
                    original_modint = Some(generated);
                }
                generated = code;
                // Private ACL providers can remove the number-only ac_math import.
                libraries = crate::libraries::libraries(&generated, &self.roots);
                supplied = headers;
                ac_helpers = helpers;
            }
        }
        let mut shared_wide = supplied
            .get(ENTRY)
            .is_some_and(|s| s.contains("void write_wide("));
        if trace {
            let data = named_trace(
                &headers["trace.hpp"],
                generated.contains("#define kuma_gen_struct_format"),
                shared_wide,
            )?;
            headers.to_mut().insert("kuma_v2_trace.hpp".into(), data);
        }
        let linked = if !supplied.is_empty() && !libraries.is_empty() && self.roots.is_empty() {
            crate::libraries::bind(
                &generated,
                &libraries,
                &supplied,
                &headers,
                &ac_helpers,
                &self.fragments,
                checked_only,
            )?
        } else {
            None
        };
        if !libraries.is_empty() && linked.is_none() {
            // A public algorithm can rely on the global modint trait. Never
            // mix private checked storage with that declaration set.
            if let Some(original) = original_modint {
                generated = original;
                supplied.clear();
                ac_helpers.clear();
                shared_wide = false;
                if trace {
                    let data = named_trace(
                        &headers["trace.hpp"],
                        generated.contains("#define kuma_gen_struct_format"),
                        false,
                    )?;
                    headers.to_mut().insert("kuma_v2_trace.hpp".into(), data);
                }
            }
        }
        let supplied_names: Names = supplied.keys().cloned().collect();
        let standalone = !supplied.is_empty();
        let compact = implicit && standalone && (libraries.is_empty() || linked.is_some());
        let mut selected = if let Some((body, selected, helpers)) = linked {
            generated = body;
            ac_helpers.extend(helpers);
            selected
        } else {
            let mut selected = select(
                &format!("{}{generated}", self.preamble),
                &headers,
                &self.roots,
                &self.fragments,
                &supplied,
            )?;
            selected.extend(supplied);
            selected
        };
        if trace {
            generated = private_trace_calls(&generated);
        }
        if !self.stream_ops.is_empty() {
            let (stream, helpers) =
                crate::stream::stream_provider(&headers["ac.hpp"], &self.stream_ops, shared_wide)?;
            ac_helpers.extend(helpers);
            let entry = format!("#include \"{ENTRY}\"\n");
            generated = generated.replacen(&entry, &format!("{entry}{stream}"), 1);
        }
        let mut acl = std::borrow::Cow::Borrowed(providers.acl());
        if compact {
            compact_runtime(
                &generated,
                &mut selected,
                &mut acl,
                self.preamble.is_empty(),
                !trace && ac_helpers.is_empty(),
            )?;
        }
        compact::refactor::compact_headers(
            &mut selected,
            &supplied_names,
            compact,
            self.rolling_windows,
        );
        if profile == Profile::CompactLayout {
            if let Some(ac) = selected.get_mut("ac.hpp") {
                *ac = compact::range_wrappers(ac);
            } else if implicit {
                generated = compact::line_names(&generated);
            }
        }
        let mut preamble = self.preamble;
        if self.gnu_standard {
            add_standard(&mut preamble, &self.portable_standard);
        }
        for header in &self.qualified_acl {
            let known = matches!(header.as_str(), "dsu" | "convolution" | "modint")
                || kuma_core::CPP23_ACL.iter().any(|&(_, key)| key == header);
            if !known || !acl.contains_key(header) {
                return Err("未確認のACLヘッダです".into());
            }
            if !preamble
                .lines()
                .filter_map(acl_include)
                .any(|h| h == header)
            {
                preamble.push_str(&format!("#include <atcoder/{header}>\n"));
            }
        }
        let mut expanded = inline(&generated, &selected, &acl, &preamble, compact)?;
        if !self.roots.is_empty() {
            expanded.text = compact::header_indent(&expanded.text);
        }
        let (text, mappings) =
            render_mapped_slots(&expanded.text, &self.fragments, &self.fragment_spans)?;
        Ok(Linked {
            candidate: Candidate {
                text,
                mappings,
                implicit,
                used_sequence_refinements: self.used_sequence_refinements,
                has_ac_header: selected.contains_key("ac.hpp"),
            },
            ac_headers: selected
                .into_keys()
                .filter(|s| s.starts_with("ac.") || s.starts_with("ac_"))
                .collect(),
            ac_helpers,
            acl_headers: expanded.acl_headers,
            standalone,
        })
    }
}
