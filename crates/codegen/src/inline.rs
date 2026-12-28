//! Two separate include passes, matching the v2 converter. Expand only the
//! trusted provider stream. Original C++ slots are restored afterwards.
use crate::compact;
use crate::providers::Headers;
use crate::select::{acl_include, include, quoted, Names};
use crate::source_map::Mapping;
use kuma_core::Span;
use std::collections::BTreeMap;

const REFERENCE: &str = "// Library: https://github.com/facedolid/atcoder-headers";

#[derive(Debug)]
pub struct Expanded {
    pub text: String,
    /// Only direct ACL references, before expanding nested ACL includes.
    pub acl_headers: Names,
}

fn expand_selected(
    text: &str,
    selected: &Headers,
    seen: &mut Names,
    compact: bool,
    provider: bool,
    out: &mut String,
) -> Result<(), String> {
    // A conditional copy is not sufficient evidence of an active include in
    // another arm. The generated guard handles joins and recursive includes.
    let mut branches = Vec::new();
    for line in text.split_inclusive('\n') {
        if line.starts_with("#if") {
            branches.push(seen.clone());
        } else if line.starts_with("#else") || line.starts_with("#elif") {
            seen.clone_from(branches.last().ok_or("前処理の条件が閉じていません")?);
        } else if line.starts_with("#endif") {
            *seen = branches.pop().ok_or("前処理の条件が閉じていません")?;
        }
        if compact && provider && compact::refactor::duplicate_standard(line, seen) {
            out.push('\n');
            continue;
        }
        let Some(name) = quoted(line.trim_end_matches('\n')) else {
            out.push_str(line);
            continue;
        };
        if !seen.insert(name.into()) {
            continue;
        }
        let header = selected
            .get(name)
            .ok_or_else(|| format!("未解決のヘッダです {name}"))?;
        let mut child = header.strip_prefix("#pragma once\n").unwrap_or(header);
        if compact
            && child
                .strip_prefix(REFERENCE)
                .is_some_and(|tail| tail.starts_with('\n'))
        {
            child = &child[REFERENCE.len()..];
        }
        let replaced;
        if name == "ac.hpp" {
            replaced = child
                .replace(
                    "#if defined(LOCAL) && __has_include(\"trace.hpp\")",
                    "#ifdef LOCAL",
                )
                .replace(
                    "#elif defined(LOCAL) && __has_include(<trace.hpp>)\n#include <trace.hpp>\n",
                    "",
                )
                .replace("#if __has_include(<atcoder/all>)", "#if 1");
            child = &replaced;
        }
        let guard = format!("kuma_v2_seen_{}", name.replace('.', "_"));
        out.push_str(&format!("#ifndef {guard}\n#define {guard}\n"));
        expand_selected(child, selected, seen, compact, true, out)?;
        out.push_str("\n#endif\n");
    }
    if !branches.is_empty() {
        return Err("前処理の条件が閉じていません".into());
    }
    Ok(())
}

fn expand_acl(
    text: &str,
    acl: &Headers,
    seen: &mut Names,
    compact: bool,
    out: &mut String,
) -> Result<(), String> {
    for line in text.split_inclusive('\n') {
        let Some(name) = acl_include(line.trim_end_matches('\n')) else {
            out.push_str(line);
            continue;
        };
        if seen.insert(name.into()) {
            let data = acl
                .get(name)
                .ok_or_else(|| format!("固定ACLにないヘッダです atcoder/{name}"))?;
            let stripped;
            let body = if compact {
                stripped = compact::header_indent(data);
                &stripped
            } else {
                data
            };
            expand_acl(body, acl, seen, compact, out)?;
        }
        // Python's whole-line replacement excludes the trailing newline.
        if line.ends_with('\n') {
            out.push('\n');
        }
    }
    Ok(())
}

pub fn inline(
    generated: &str,
    selected: &Headers,
    acl: &Headers,
    preamble: &str,
    compact: bool,
) -> Result<Expanded, String> {
    let mut top = String::new();
    expand_selected(
        &format!("{preamble}{generated}"),
        selected,
        &mut Names::new(),
        compact,
        false,
        &mut top,
    )?;
    let acl_headers = top
        .split('\n')
        .filter_map(acl_include)
        .map(str::to_owned)
        .collect();
    let mut text = String::with_capacity(top.len());
    expand_acl(&top, acl, &mut Names::new(), compact, &mut text)?;
    if text
        .split('\n')
        .filter_map(include)
        .any(|s| s.starts_with('"') || s.starts_with("<atcoder/") || s.starts_with("<trace.hpp"))
    {
        return Err("ヘッダを展開できません".into());
    }
    Ok(Expanded { text, acl_headers })
}

pub fn render_slots(text: &str, slots: &[String]) -> Result<String, String> {
    render_mapped_slots(text, slots, &BTreeMap::new()).map(|(text, _)| text)
}

pub(crate) fn render_mapped_slots(
    text: &str,
    slots: &[String],
    origins: &BTreeMap<usize, Vec<Mapping>>,
) -> Result<(String, Vec<Mapping>), String> {
    let mut mappings = Vec::new();
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((head, tail)) = rest.split_once('\0') {
        out.push_str(head);
        let error = "C++の挿入位置が一致しません";
        let (number, next) = tail.split_once('\0').ok_or(error)?;
        let index: usize = number.parse().map_err(|_| error)?;
        let start = out.len();
        let slot = slots.get(index).ok_or(error)?;
        out.push_str(slot);
        if let Some(parts) = origins.get(&index) {
            for part in parts {
                let range = part.generated;
                range.slice(slot).ok_or(error)?;
                mappings.push(Mapping {
                    original: part.original,
                    generated: Span::new(start + range.start, start + range.end),
                });
            }
        }
        rest = next;
    }
    out.push_str(rest);
    Ok((out, mappings))
}
