//! Private provider reductions from the checked v2 packager at cbcc10def.
use super::header_indent;
use crate::providers::Headers;
use crate::select::{quoted, Names};
use std::borrow::Cow;

/// Track exact directives in the current conditional arm. ACL has its own
/// expansion pass and cassert may be included again after changing NDEBUG.
pub(crate) fn duplicate_standard(line: &str, seen: &mut Names) -> bool {
    let Some(name) = line
        .strip_prefix("#include <")
        .and_then(|s| s.strip_suffix(">\n"))
    else {
        return false;
    };
    !name.is_empty()
        && name != "cassert"
        && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
        && !seen.insert(line.to_owned())
}

/// Pinned graph providers end these sections with the guard name and have
/// no else arm. Nested build or formatting conditions remain opaque.
fn omit_guard(text: &str, guard: &str) -> String {
    let open = format!("#ifndef {guard}\n");
    let close = format!("#endif // {guard}\n");
    let mut result = String::with_capacity(text.len());
    let mut pending = None;
    for line in text.split_inclusive('\n') {
        match pending {
            None if line == open => pending = Some(result.len()),
            Some(start) if line == close => {
                result.truncate(start);
                pending = None;
                continue;
            }
            _ => {}
        }
        result.push_str(line);
    }
    result
}

pub(crate) fn graph_headers(
    generated: &str,
    headers: &mut Cow<'_, Headers>,
    checked_only: bool,
) -> Result<(), String> {
    if !checked_only
        || !generated
            .split('\n')
            .any(|line| quoted(line) == Some("ac_graph_path.hpp"))
    {
        return Ok(());
    }
    for (name, options) in [
        ("ac_graph_path.hpp", &["graph_output", "negative_paths"][..]),
        ("ac_graph_algorithms.hpp", &["functional_graph"][..]),
    ] {
        let include = format!("#include \"{name}\"\n");
        let Some((before, after)) = generated.split_once(&include) else {
            continue;
        };
        if after.contains(&include) {
            continue;
        }
        for option in options {
            let guard = format!("kuma_gen_without_{option}");
            if before.contains(&format!("#define {guard}\n"))
                && after.contains(&format!("#undef {guard}\n"))
            {
                let header = headers
                    .to_mut()
                    .get_mut(name)
                    .ok_or_else(|| format!("未解決のヘッダです {name}"))?;
                *header = omit_guard(header, &guard);
            }
        }
    }
    Ok(())
}

pub(crate) fn compact_headers(
    selected: &mut Headers,
    supplied_names: &Names,
    compact: bool,
    rolling_windows: bool,
) {
    for (name, body) in selected {
        // Keep the rolling-only saving even when the full runtime is needed.
        let strip = if name == "kuma_windows.hpp" {
            rolling_windows
        } else {
            compact && (supplied_names.contains(name) || name.starts_with("ac_"))
        };
        if strip {
            *body = header_indent(body);
        }
    }
}
