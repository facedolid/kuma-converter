//! Projection for an unfinished editor buffer. Synthetic text belongs only to
//! the returned view. Keep the original diagnostic and text for publication.
use crate::{code_mask, project, KumaError, Projection};
use kuma_core::LineIndex;

pub fn project_editor(
    source: &str,
    max_bytes: usize,
) -> Result<(Projection, Option<KumaError>), KumaError> {
    let error = match project(source, true) {
        Ok(view) => return Ok((view, None)),
        Err(error) => error,
    };
    let Some(token) = error
        .token
        .as_ref()
        .filter(|t| t.kind == "CPP" && t.text == "cpp")
    else {
        return Err(error);
    };
    let Some(start) = LineIndex::new(source).byte_at(token.position()) else {
        return Err(error);
    };
    let tail = code_mask(&source[start..], Default::default()).text;
    let depth = tail
        .matches('{')
        .count()
        .saturating_sub(tail.matches('}').count());
    if depth == 0 || source.len().saturating_add(2).saturating_add(depth) > max_bytes {
        return Err(error);
    }
    let mut probe = String::with_capacity(source.len() + depth + 2);
    probe.push_str(source);
    probe.push_str("\n0");
    probe.extend(std::iter::repeat_n('}', depth));
    if let Ok(view) = project(&probe, true) {
        let span = (source[..start].chars().count(), probe.chars().count());
        if view.spans.last() == Some(&span) {
            return Ok((view, Some(error)));
        }
    }
    Err(error)
}
