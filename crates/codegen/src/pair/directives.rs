//! Post-expansion checks for well-formed v2 C++ with preserved source lines.
//! Lexical validity and proof of origin are separate caller obligations.
use crate::lex::code_mask;
use crate::providers::{Headers, ENTRY};

fn space(s: &str) -> Option<&str> {
    let mut current = s.trim_start_matches([' ', '\t']);
    while let Some(rest) = current.strip_prefix("/*") {
        current = rest.split_once("*/")?.1.trim_start_matches([' ', '\t']);
    }
    Some(current)
}

fn local_header(directive: &str) -> Option<&str> {
    let operand = space(space(directive.strip_prefix('#')?)?.strip_prefix("include")?)?;
    let delim = match operand.as_bytes().first()? {
        b'<' => '>',
        b'"' => '"',
        _ => return None,
    };
    let (name, rest) = operand[1..].split_once(delim)?;
    let rest = space(rest)?;
    (rest.is_empty() || rest.starts_with("//")).then_some(name)
}

fn known(name: &str, headers: &Headers) -> bool {
    // submit.py recognizes the legacy split headers but omits these newer
    // development-only names from SUPPORTED_HEADER_NAMES.
    (!matches!(
        name,
        ENTRY | "ac_imos.hpp" | "ac_range_add_sum.hpp" | "ac_swag.hpp"
    ) && headers.contains_key(name))
        || matches!(
            name,
            "ac.hpp"
                | "kuma.hpp"
                | "ac_tree.hpp"
                | "ac_wavelet.hpp"
                | "ac_exact_sum.hpp"
                | "ac_k_smallest.hpp"
                | "kuma_runtime.hpp"
        )
}

// The historical ACL guard scans physical lines, including comments and
// literals. Local includes and #line checks apply only to real directives.
fn acl(line: &str) -> bool {
    line.match_indices('#').any(|(i, _)| {
        let Some(tail) = line[i + 1..].trim_start().strip_prefix("include") else {
            return false;
        };
        tail.trim_start()
            .strip_prefix(['"', '<'])
            .and_then(|s| s.strip_prefix("atcoder/"))
            .is_some_and(|name| !name.is_empty() && !name.starts_with(['"', '>']))
    })
}

fn named_line(directive: &str) -> bool {
    let Some(tail) = directive
        .strip_prefix('#')
        .and_then(|s| s.trim_start().strip_prefix("line"))
    else {
        return false;
    };
    if tail.starts_with(|c: char| c == '_' || c.is_alphanumeric()) {
        return false;
    }
    !directive
        .strip_prefix("#line ")
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Check the normalized body, before adding the archive or attribution.
/// Requires the frozen header set and a lexically valid native projection.
pub fn verify_expansion(cpp: &str, headers: &Headers) -> Result<(), String> {
    let mask = code_mask(cpp);
    let lines: Vec<_> = cpp.lines().collect();
    let mut bad = Vec::new();
    let mut last = None;
    for (i, masked) in mask.lines().enumerate() {
        let mut report =
            |reason: &str| bad.push(format!("L{}: {reason}: {}", i + 1, lines[i].trim()));
        if acl(lines[i]) {
            report("unresolved ACL include");
        }
        if !last.is_some_and(|end| i <= end)
            && masked.trim_start().starts_with('#')
            && lines[i].trim_start().starts_with('#')
        {
            let mut end = i;
            let mut directive = String::new();
            let mut part = lines[i].trim_start();
            while let Some(prefix) = part.trim_end_matches([' ', '\t']).strip_suffix('\\') {
                if end + 1 == lines.len() {
                    break;
                }
                directive.push_str(prefix);
                end += 1;
                part = lines[end];
            }
            directive.push_str(part);
            last = Some(end);
            if local_header(&directive).is_some_and(|n| known(n, headers)) {
                report("local header left");
            }
            if named_line(&directive) {
                report("#line left");
            }
        }
        if bad.len() >= 20 {
            bad.truncate(20);
            break;
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!("bundle not expand-safe:\n  {}", bad.join("\n  ")))
    }
}
