//! Assemble sema's checked definitions and body with explicit statement
//! offsets. No parsing, rewriting or renumbering of the checked expressions.
use super::{helpers, quote, Diagnostic, Emitter, LineIndex, Lowered, Names, Profile, Span};
use std::fmt::Write;

#[derive(Debug, Default)]
pub struct Section<'a> {
    pub cpp: &'a str,
    /// Each entry identifies the start of a generated statement in bytes,
    /// and the original Kuma token or statement span. Omit synthetic lines.
    pub statements: Vec<(usize, Span)>,
}

#[derive(Debug, Default)]
pub struct CheckedProgram<'a> {
    pub prototypes: &'a [String],
    /// Preserve sema's order, including callee-first inferred definitions.
    pub definitions: Vec<Section<'a>>,
    pub body: Section<'a>,
    /// Pass all recorded features, including iterator and input helpers.
    /// Select full I/O afterwards via [Lowered::with_checked_effects]. None
    /// is only sufficient when no local declarations need to be emitted.
    pub runtime_features: Option<Names>,
    pub print_kinds: Names,
    pub uses_power: bool,
    pub uses_exceptions: bool,
    pub uses_finally: bool,
}

/// Header requests recorded while checking the whole program, including
/// definitions and unused annotations. No inference from user identifiers.
#[derive(Debug, Default)]
pub struct ProgramRequirements {
    pub uses_math: bool,
    pub uses_acl_floor_sum: bool,
    pub uses_convolution998: bool,
    pub acl_modints: Names,
}

/// Additional library flags from sema. Keep the existing ProgramRequirements
/// literal compatible with the first CLI integration. Never parse lowered C++
/// to decide whether a graph, set or range operation was requested.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LibraryRequirements {
    pub uses_point: bool,
    pub uses_matrix_value: bool,
    pub uses_graph_path: bool,
    pub uses_graph: bool,
    pub uses_graph_grid: bool,
    pub uses_text: bool,
    pub uses_set: bool,
    pub uses_range: bool,
    pub uses_ordered_subsequences: bool,
}

/// Projection inputs and local headers belong to the caller's immutable
/// snapshot. Fragments keep sema order, including unused overload previews.
pub struct CheckedProjection<'a> {
    pub native: super::NativeProjection<'a>,
    pub fragments: &'a [super::CheckedFragment<'a>],
    pub providers: &'a crate::providers::Providers,
    pub local_headers: &'a crate::providers::Headers,
}

fn invalid_slot() -> Diagnostic {
    Diagnostic::error(
        "KUMA_CODEGEN_INVALID_SLOT",
        "生成する文に未解決のC++断片があります",
        None,
    )
}

/// Remap sema-local slot IDs into the provider table *after* inserting line
/// directives at the original byte offsets. Globals and imports may have
/// reserved slots first. Only canonical decimal references are accepted.
fn remap_slots(cpp: String, slots: &[String]) -> Result<String, Diagnostic> {
    if !cpp.contains('\0') {
        return Ok(cpp);
    }
    let mut output = String::with_capacity(cpp.len());
    let mut remaining = cpp.as_str();
    while let Some((head, tail)) = remaining.split_once('\0') {
        let (name, rest) = tail.split_once('\0').ok_or_else(invalid_slot)?;
        if !name.bytes().all(|b| b.is_ascii_digit()) || (name.starts_with('0') && name.len() != 1) {
            return Err(invalid_slot());
        }
        let id: usize = name.parse().map_err(|_| invalid_slot())?;
        output.push_str(head);
        output.push_str(slots.get(id).ok_or_else(invalid_slot)?);
        remaining = rest;
    }
    output.push_str(remaining);
    Ok(output)
}

impl Section<'_> {
    fn render(
        &self,
        source: &str,
        index: &LineIndex<'_>,
        file: &str,
    ) -> Result<String, Diagnostic> {
        let mut out = String::with_capacity(self.cpp.len());
        let mut cursor = 0;
        for (i, &(offset, span)) in self.statements.iter().enumerate() {
            let Some(position) = span.slice(source).and_then(|_| index.position(span.start)) else {
                return Err(Diagnostic::error(
                    "KUMA_CODEGEN_INVALID_SPAN",
                    "生成する文の範囲が原文と一致しません",
                    None,
                ));
            };
            if offset >= self.cpp.len()
                || (i > 0 && offset <= cursor)
                || (offset > 0 && self.cpp.as_bytes()[offset - 1] != b'\n')
            {
                return Err(Diagnostic::error(
                    "KUMA_CODEGEN_INVALID_OFFSET",
                    "生成する文の開始位置がC++の行頭と一致しません",
                    Some(span),
                ));
            }
            out.push_str(&self.cpp[cursor..offset]);
            writeln!(out, "#line {} {file}", position.line).unwrap();
            cursor = offset;
        }
        out.push_str(&self.cpp[cursor..]);
        Ok(out)
    }
}

pub fn checked_program(
    filename: &str,
    profile: Profile,
    source: &str,
    program: CheckedProgram<'_>,
) -> Result<Lowered, Diagnostic> {
    checked_program_with_requirements(
        filename,
        profile,
        source,
        program,
        &ProgramRequirements::default(),
    )
}

pub fn checked_program_with_requirements(
    filename: &str,
    profile: Profile,
    source: &str,
    program: CheckedProgram<'_>,
    requirements: &ProgramRequirements,
) -> Result<Lowered, Diagnostic> {
    checked_program_with_libraries(
        filename,
        profile,
        source,
        program,
        requirements,
        LibraryRequirements::default(),
        None,
    )
}

pub fn checked_projected_program(
    filename: &str,
    profile: Profile,
    source: &str,
    program: CheckedProgram<'_>,
    requirements: &ProgramRequirements,
    projection: CheckedProjection<'_>,
) -> Result<Lowered, Diagnostic> {
    checked_program_with_libraries(
        filename,
        profile,
        source,
        program,
        requirements,
        LibraryRequirements::default(),
        Some(projection),
    )
}

/// Both variants require sema's checked fragments, including previews.
pub enum ProjectionInput<'a> {
    Direct(CheckedProjection<'a>),
    Prepared(super::PreparedNative<'a>, &'a [super::CheckedFragment<'a>]),
}

fn prepare_projection(
    e: &mut Emitter<'_>,
    source: &str,
    projection: ProjectionInput<'_>,
) -> Result<Vec<String>, Diagnostic> {
    let (spans, fragments) = match projection {
        ProjectionInput::Direct(input) => {
            let spans = input.native.regions;
            e.native_preamble(source, input.providers, input.local_headers, input.native)?;
            (spans, input.fragments)
        }
        ProjectionInput::Prepared(prepared, fragments) => {
            if source != prepared.source {
                return Err(invalid_slot());
            }
            let spans = prepared.projection.regions;
            prepared.apply(e)?;
            (spans, fragments)
        }
    };
    // A region may appear several times during overload resolution.
    // Require an exact set match, not a distinct syntax span per preview.
    let mut regions: std::collections::BTreeMap<_, _> =
        spans.iter().map(|s| ((s.start, s.end), false)).collect();
    let lines = LineIndex::new(source);
    let mut slots = Vec::with_capacity(fragments.len());
    for fragment in fragments {
        let span = fragment.source;
        let seen = regions
            .get_mut(&(span.start, span.end))
            .ok_or_else(invalid_slot)?;
        if fragment.line == 0
            || !lines
                .position(span.start)
                .is_some_and(|p| p.line >= fragment.line)
        {
            return Err(invalid_slot());
        }
        fragment.validate(source)?;
        *seen = true;
        slots.push(e.checked_region(
            fragment.line,
            source,
            span,
            fragment.bindings.iter().copied(),
        )?);
    }
    if regions.values().any(|&seen| !seen) {
        return Err(invalid_slot());
    }
    Ok(slots)
}

/// Assemble a checked unit, including library requests from unused parameter
/// types. A mixed unit must supply the same frozen projection used in sema.
pub fn checked_program_with_libraries(
    filename: &str,
    profile: Profile,
    source: &str,
    program: CheckedProgram<'_>,
    requirements: &ProgramRequirements,
    libraries: LibraryRequirements,
    projection: Option<CheckedProjection<'_>>,
) -> Result<Lowered, Diagnostic> {
    program.emit(
        filename,
        profile,
        source,
        CheckedOptions {
            requirements: Some(requirements),
            libraries,
            projection: projection.map(ProjectionInput::Direct),
            ..Default::default()
        },
    )
}

/// Additional facts of the checked translation unit, independent of the
/// source layout. Preserve literal construction of the original IR structs.
#[derive(Default)]
pub struct CheckedOptions<'a> {
    pub requirements: Option<&'a ProgramRequirements>,
    pub libraries: LibraryRequirements,
    /// From checked effects, including unused argument annotations.
    pub uses_union_find: bool,
    pub uses_fenwick: bool,
    pub projection: Option<ProjectionInput<'a>>,
    /// Checked definitions from [super::record_definition], in source order.
    pub records: &'a [String],
    pub struct_format: super::StructFormat,
    /// A checked trace operation requires the LOCAL trace provider.
    pub trace: bool,
}

impl CheckedProgram<'_> {
    pub fn emit(
        self,
        filename: &str,
        profile: Profile,
        source: &str,
        options: CheckedOptions<'_>,
    ) -> Result<Lowered, Diagnostic> {
        self.emit_with_headers(filename, profile, source, options, &[])
    }

    /// Include typed header facts independent of syntax and raw C++.
    /// Empty additional facts give exactly the same result as [Self::emit].
    pub fn emit_with_headers(
        mut self,
        filename: &str,
        profile: Profile,
        source: &str,
        mut options: CheckedOptions<'_>,
        extra: &[super::HeaderFeature],
    ) -> Result<Lowered, Diagnostic> {
        let projection = options.projection.take();
        let mut e = Emitter::with_projection(filename, profile, projection.is_some());
        let slots = if let Some(projection) = projection {
            prepare_projection(&mut e, source, projection)?
        } else {
            Vec::new()
        };
        let index = LineIndex::new(source);
        let file = quote(filename);
        if self.uses_finally {
            e.definitions.push(helpers::CPP_FINALLY.into());
        }
        if self.print_kinds.remove("cpp23_argument") {
            e.definitions.push(helpers::CPP_PRINT_ARG.into());
        }
        e.struct_format = options.struct_format;
        e.trace = options.trace;
        for decl in options.records.iter().chain(self.prototypes) {
            e.definitions.push(remap_slots(decl.clone(), &[])?);
        }
        for section in self.definitions {
            let mut code = remap_slots(section.render(source, &index, &file)?, &slots)?;
            if !e.native.using_functions.is_empty() && code.contains('\0') {
                // The checked definition contract wraps its statements in
                // one signature line and a final closing brace. Native code
                // is still an opaque slot, including any nested braces.
                let (signature, rest) = code.split_once(" {\n").ok_or_else(invalid_slot)?;
                let body = rest.strip_suffix("\n}").ok_or_else(invalid_slot)?;
                let scoped = e.scope_native_body(body).ok_or_else(invalid_slot)?;
                code = format!("{signature} {{\n{scoped}\n}}");
            }
            e.definitions.push(code);
        }
        e.statements.push(remap_slots(
            self.body.render(source, &index, &file)?,
            &slots,
        )?);
        let full_io = self.runtime_features.is_none()
            || options.struct_format == super::StructFormat::Always
            || extra.contains(&super::HeaderFeature::GraphOutput);
        e.features = self.runtime_features.unwrap_or_default();
        let mut lowered = e.finish_with(
            self.uses_power,
            self.uses_exceptions || self.uses_finally,
            &options
                .requirements
                .unwrap_or(&ProgramRequirements::default())
                .render_headers(&options, extra)?,
        );
        // Checked stream aliases use a distinct overload provider. Keep those
        // requests out of the stock print set, even for full-I/O programs.
        for kind in self.print_kinds {
            if let Some(stream) = kind.strip_prefix("stream:") {
                lowered.stream_ops.insert(stream.to_owned());
            } else {
                lowered.print_kinds.insert(kind);
            }
        }
        if full_io {
            lowered.runtime_features = None;
        } else if let Some(features) = &mut lowered.runtime_features {
            crate::runtime::complete_checked_features(&lowered.generated, features);
            if self.uses_power {
                features.insert("POWER".into());
            }
        }
        Ok(lowered)
    }
}
