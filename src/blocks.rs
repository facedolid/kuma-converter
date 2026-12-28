use kuma_syntax::Projection;

pub fn projection_spans<'a>(
    source: &str,
    view: &'a Projection,
) -> Option<kuma_syntax::ProjectionSpans<'a>> {
    let spans = view.native_spans(source)?;
    if !spans.globals.is_empty()
        || spans
            .includes
            .iter()
            .any(|(name, _)| !name.starts_with('<'))
    {
        return None;
    }
    Some(spans)
}
