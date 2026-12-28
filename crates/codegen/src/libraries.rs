//! Bind compiler-owned library declarations to a private namespace. Fixed
//! user imports retain normal C++ lookup and never enter this path.
mod namespace;
mod narrow;
mod sections;

use crate::lex::code_mask;
use crate::providers::{Headers, ENTRY};
use crate::select::{quoted, select, Names};
use std::borrow::Cow;

fn imports(code: &str) -> impl Iterator<Item = &str> {
    code.split('\n').filter_map(quoted)
}

pub(crate) fn libraries(code: &str, roots: &Names) -> Names {
    imports(code)
        .chain(roots.iter().map(String::as_str))
        .filter(|s| !matches!(*s, ENTRY | "trace.hpp" | "kuma_v2_trace.hpp"))
        .map(str::to_owned)
        .collect()
}

// Helpers supplied by ac.hpp in the public namespace are absent from a
// narrowed provider. Only rewrite the pinned macro call sites.
fn adapt(name: &str, mut source: String) -> String {
    if matches!(
        name,
        "ac_union_find.hpp"
            | "ac_fenwick.hpp"
            | "ac_range.hpp"
            | "ac_ordered_subsequences.hpp"
            | "ac_coordinate_compressor.hpp"
    ) {
        for expr in [
            "parent_or_size_",
            "values",
            "tails",
            "a",
            "increasing_tails",
            "table_[0]",
        ] {
            source = source.replace(
                &format!("sz({expr})"),
                &format!("static_cast<int>({expr}.size())"),
            );
        }
        for expr in ["result", "values_"] {
            source = source.replace(
                &format!("ALL({expr})"),
                &format!("{expr}.begin(), {expr}.end()"),
            );
        }
    }
    if name == "ac_text.hpp" {
        for expr in ["s", "text", "pattern", "nodes_"] {
            source = source.replace(
                &format!("sz({expr})"),
                &format!("static_cast<int>({expr}.size())"),
            );
        }
    }
    if name == "ac_range.hpp" {
        source = source.replace(
            "::ac_detail::validate_ordered_finite",
            "::kuma_rt::validate_ordered_finite",
        );
    }
    source
}

// Preserve transitive dependencies when the declaration selector leaves a
// split header with nothing except empty namespaces and include directives.
fn reexport(source: &str) -> Option<String> {
    let mut code = String::new();
    let mut children = String::new();
    for line in source.split_inclusive('\n') {
        if let Some(child) = quoted(line.trim_end()) {
            children.push_str(&format!("#include \"{child}\"\n"));
        } else {
            code.push_str(line);
        }
    }
    let masked = code_mask(&code.replace("#pragma once", ""));
    let mut tail = masked.trim();
    while !tail.is_empty() {
        tail = tail.strip_prefix("namespace")?;
        if !tail.starts_with(char::is_whitespace) {
            return None;
        }
        let (name, rest) = tail.split_once('{')?;
        let name = name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c == ':' || c == '_' || c.is_alphanumeric())
        {
            return None;
        }
        tail = rest.trim_start().strip_prefix('}')?.trim_start();
    }
    Some(children)
}

pub(crate) fn bind(
    generated: &str,
    libs: &Names,
    supplied: &Headers,
    headers: &Headers,
    shared: &Names,
    native: &[String],
    checked_only: bool,
) -> Result<Option<(String, Headers, Names)>, String> {
    let Some(narrowed) = narrow::narrow(generated, libs) else {
        return Ok(None);
    };
    let mut headers = Cow::Borrowed(headers);
    if !sections::specialize(generated, &narrowed, libs, checked_only, &mut headers)? {
        return Ok(None);
    }
    let omitted = ["ac.hpp", "ac_visual.hpp"];
    let provided = supplied
        .keys()
        .map(String::as_str)
        .chain(omitted)
        .map(|key| (key.into(), String::new()))
        .collect();
    let mut selected = select(&narrowed, &headers, &Names::new(), &[], &provided)?;
    let mut linked = Headers::new();
    let mut standard = Names::new();
    let mut specializations = Headers::new();
    for (name, data) in &selected {
        if !name.starts_with("ac_") {
            continue;
        }
        let mut source = String::new();
        for line in data.split_inclusive('\n') {
            if omitted
                .iter()
                .any(|dep| line == format!("#include \"{dep}\"\n"))
            {
                continue;
            }
            if line.starts_with("#include <")
                && line.ends_with(">\n")
                && !line[10..line.len() - 2].contains('>')
            {
                standard.insert(line.into());
            } else {
                source.push_str(line);
            }
        }
        source = adapt(name, source);
        if name == "ac_graph_path.hpp" {
            source = source.replace(
                "chmin(dist_[from]",
                "::kuma_rt::checked_integer_extreme_update<false>(dist_[from]",
            );
            if code_mask(&source).contains("chmin(") {
                return Ok(None);
            }
        }
        source = narrow::qualify_all(&source);
        if name == "ac_point.hpp" {
            if let Some(at) = source.find("namespace std {") {
                specializations.insert(name.clone(), source.split_off(at));
            }
            source.push_str(&sections::point_writer(&supplied[ENTRY]));
        }
        linked.insert(name.clone(), source);
    }
    if linked.is_empty() {
        return Ok(None);
    }
    let indirect: Vec<_> = linked
        .iter()
        .filter(|(name, _)| !imports(&narrowed).any(|s| s == *name))
        .filter_map(|(name, body)| Some((name.clone(), reexport(body)?)))
        .collect();
    for (name, children) in indirect {
        linked.remove(&name);
        selected.remove(&name);
        let line = format!("#include \"{name}\"\n");
        for parent in linked.values_mut() {
            *parent = parent.replace(&line, &children);
        }
    }
    namespace::finish(
        narrowed,
        selected,
        linked,
        specializations,
        &headers,
        supplied,
        shared,
        native,
        checked_only,
        standard,
    )
}
