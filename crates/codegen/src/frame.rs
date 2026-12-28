//! Development converter framing. Public pair previews have a different
//! attribution contract and must not use this private disclosure.
use crate::{
    sha256,
    source_map::{Mapping, SourceMap},
};
use std::fmt::Write;
use unicode_general_category::{get_general_category, GeneralCategory as Category};

pub const LIMIT: usize = 512 * 1024;
pub const TARGET: usize = 516_096;
pub(crate) const DISCLOSURE: &str =
    "// Private Kuma v2 rehearsal only. No public revision or contest provenance.\n";
/// Driver identity in the pinned development manifest. Driver verification
/// belongs to the caller, before lowering any program.
pub const GNU_DIGEST: &str = "ae8655cd69a8cc24fa3816f3f2bb907789050ae9338c267ea6df215a91ee74d8";

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Profile {
    Optimized,
    Unoptimized,
    BaseSequences,
    Original,
    PreviousSequences,
    CompactLayout,
}

impl Profile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Optimized => "optimized",
            Self::Unoptimized => "unoptimized",
            Self::BaseSequences => "base_sequences",
            Self::Original => "original",
            Self::PreviousSequences => "previous_sequences",
            Self::CompactLayout => "compact_layout",
        }
    }
}

#[derive(Debug, Default)]
pub struct Candidate {
    pub text: String,
    pub mappings: Vec<Mapping>,
    pub used_sequence_refinements: bool,
    pub implicit: bool,
    pub has_ac_header: bool,
}

#[derive(Debug)]
pub struct Frame {
    pub cpp: String,
    pub mappings: Vec<Mapping>,
    pub profile: Profile,
    pub disclosure_bytes: usize,
    pub original_source_bytes: usize,
    pub body_bytes: usize,
    pub checked_bytes: usize,
    pub within_target: bool,
    pub private_size_guard_passed: bool,
    pub size_fallback: bool,
    pub optimized_bytes: Option<usize>,
    pub unoptimized_bytes: Option<usize>,
    pub fallback_profile: Option<Profile>,
    pub source_sha256: String,
    pub framed_sha256: String,
    pub headers_sha256: String,
    pub converter_sha256: String,
    pub acl_sha256: String,
    pub gnu_sha256: &'static str,
}

// Match json.dumps(Path(filename).name, ensure_ascii=True). A non-BMP
// character contributes two JSON escapes even though it is one Rust char.
fn quoted_filename(filename: &str) -> String {
    let name = filename
        .rsplit('/')
        .find(|s| !s.is_empty() && *s != ".")
        .unwrap_or("");
    let mut json = String::from("\"");
    for unit in name.encode_utf16() {
        match unit {
            8 => json.push_str("\\b"),
            9 => json.push_str("\\t"),
            10 => json.push_str("\\n"),
            12 => json.push_str("\\f"),
            13 => json.push_str("\\r"),
            34 => json.push_str("\\\""),
            92 => json.push_str("\\\\"),
            32..=126 => json.push(unit as u8 as char),
            _ => write!(&mut json, "\\u{unit:04x}").unwrap(),
        }
    }
    json.push('"');
    json
}

fn printable(c: char) -> bool {
    matches!(c, ' ' | '\t')
        || !matches!(
            get_general_category(c),
            Category::Control
                | Category::Format
                | Category::PrivateUse
                | Category::Unassigned
                | Category::SpaceSeparator
                | Category::LineSeparator
                | Category::ParagraphSeparator
        )
}

/// Preserve the trailing empty line and close each payload with a non-splice
/// character. The archive digest covers LF-normalized source, unlike the report.
pub fn original_source_comment(source: &str, filename: &str) -> String {
    let source = source.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = format!(
        "// Kuma original source: {}\n\
         // Converter: https://github.com/facedolid/kuma-converter\n\
         // Normalized UTF-8 source SHA-256: {}\n\
         // Lines below are original source, between the first \"| \" and final \" |\".\n",
        quoted_filename(filename),
        sha256(source.as_bytes())
    );
    for (i, line) in source.split('\n').enumerate() {
        write!(&mut out, "// {:04} | ", i + 1).unwrap();
        for c in line.chars() {
            if printable(c) {
                out.push(c);
            } else {
                write!(&mut out, "\\u{:04x}", c as u32).unwrap();
            }
        }
        out.push_str(" |\n");
    }
    out.push_str("// End Kuma original source. Generated GNU C++23 follows.\n\n");
    out
}

// This is only an upper bound on savings. The compact renderer must still
// preserve filename changes at preprocessing boundaries and in raw literals.
fn can_retry_layout(candidate: &Candidate, excess: usize) -> bool {
    if candidate.has_ac_header {
        return true;
    }
    if !candidate.implicit {
        return false;
    }
    let mut names = 0;
    let mut bytes = 0;
    for line in candidate.text.split('\n') {
        let Some((number, quoted)) = line.strip_prefix("#line ").and_then(|s| s.split_once(' '))
        else {
            continue;
        };
        if !number.is_empty()
            && number.bytes().all(|b| b.is_ascii_digit())
            && quoted.len() >= 2
            && quoted.starts_with('"')
            && quoted.ends_with('"')
        {
            names += 1;
            bytes += quoted.len() + 1;
            if names > 1 && bytes >= excess {
                return true;
            }
        }
    }
    false
}

/// The caller must freeze inputs and rebuild mutable lowering state for each
/// attempt. Only a fully framed size overflow is eligible for a retry.
pub fn assemble(
    source: &str,
    filename: &str,
    converter: &str,
    headers: &str,
    acl: &str,
    mut lower: impl FnMut(Profile) -> Result<Candidate, String>,
) -> Result<Frame, String> {
    use Profile::*;
    let archive = original_source_comment(source, filename);
    let attribution = format!(
        "// Library: https://github.com/facedolid/atcoder-headers\n\
         // Local v2 converter SHA-256: {converter}\n\
         // Local v2 headers SHA-256: {headers}\n\
         // AtCoder Library: https://github.com/atcoder/ac-library SHA-256: {acl}\n"
    );
    let mut refined = false;
    let mut retry_layout = false;
    let mut sizes = [0; 6];
    let profiles = [
        Optimized,
        Unoptimized,
        BaseSequences,
        Original,
        PreviousSequences,
        CompactLayout,
    ];
    for profile in profiles {
        if (profile == PreviousSequences && !refined) || (profile == CompactLayout && !retry_layout)
        {
            continue;
        }
        let mut candidate = lower(profile)?;
        if !candidate.mappings.is_empty() {
            SourceMap::new(source, &candidate.text, &candidate.mappings)
                .map_err(|e| e.to_string())?;
        }
        if filename.contains('/') || !filename.ends_with(".kuma") {
            return Err("basic core cannot attest this operation; supported scopes are signed core, owning slice, and checked indexed prefix-window patterns".into());
        }
        let body_bytes = attribution.len() + candidate.text.len();
        let checked_bytes = DISCLOSURE.len() + archive.len() + body_bytes;
        if checked_bytes > LIMIT {
            sizes[profile as usize] = checked_bytes;
            if profile == Optimized {
                refined = candidate.used_sequence_refinements;
                retry_layout = can_retry_layout(&candidate, checked_bytes - LIMIT);
            }
            continue;
        }
        let mut cpp = String::with_capacity(checked_bytes);
        cpp.push_str(DISCLOSURE);
        cpp.push_str(&archive);
        cpp.push_str(&attribution);
        // The archive also contains the native spelling. Only the actual
        // generated occurrence is editable, even after a profile retry.
        for m in &mut candidate.mappings {
            m.generated.start += cpp.len();
            m.generated.end += cpp.len();
        }
        cpp.push_str(&candidate.text);
        // The first fallback records optimized_bytes only. Later fallbacks
        // also report the rejected unoptimized size and the winning profile.
        let size_fallback = profile != Optimized;
        let later = sizes[Unoptimized as usize] != 0;
        return Ok(Frame {
            mappings: candidate.mappings,
            source_sha256: sha256(source.as_bytes()),
            framed_sha256: sha256(cpp.as_bytes()),
            cpp,
            profile,
            disclosure_bytes: DISCLOSURE.len(),
            original_source_bytes: archive.len(),
            body_bytes,
            checked_bytes,
            within_target: checked_bytes <= TARGET,
            private_size_guard_passed: true,
            size_fallback,
            optimized_bytes: size_fallback.then_some(sizes[Optimized as usize]),
            unoptimized_bytes: later.then_some(sizes[Unoptimized as usize]),
            fallback_profile: later.then_some(profile),
            headers_sha256: headers.into(),
            converter_sha256: converter.into(),
            acl_sha256: acl.into(),
            gnu_sha256: GNU_DIGEST,
        });
    }
    let [optimized, unoptimized, base, original, previous, compact] = sizes;
    let mut error = format!(
        "原文と出典を含めて{optimized}バイトです。最適化なしでは{unoptimized}バイト、\
         従来の列最適化では{base}バイト、列最適化の導入前は{original}バイトです。"
    );
    if refined {
        write!(&mut error, "整列情報の伝播前は{previous}バイトです。").unwrap();
    }
    if retry_layout {
        write!(&mut error, "配置を圧縮すると{compact}バイトです。").unwrap();
    }
    write!(&mut error, "上限は{LIMIT}バイトです").unwrap();
    Err(error)
}
