//! Preserve sema's checked source offsets and whole-program header requirements.
use kuma_codegen::{
    emit::{
        record_definition, CheckedFragment, CheckedOperand, CheckedOptions, CheckedProgram,
        LibraryRequirements, LocalHeaders, NativeProjection, PreparedNative, ProgramRequirements,
        ProjectionInput, Section, StructFormat,
    },
    frame::Profile,
    link::{CheckedEffects, Lowered},
    providers::Providers,
};
use kuma_sema::{
    check::{CheckedStatement, CheckedUnit, Effects, HeaderFeature, NativeAccess},
    Diagnostic,
};
use kuma_syntax::{Node, Projection, ProjectionSpans};

// Keep this exhaustive. A new semantic dependency must be reviewed before linking.
fn header_feature(feature: &HeaderFeature) -> kuma_codegen::emit::HeaderFeature {
    use kuma_codegen::emit::HeaderFeature as Out;
    match feature {
        HeaderFeature::GraphOutput => Out::GraphOutput,
        HeaderFeature::NegativePaths => Out::NegativePaths,
        HeaderFeature::TreeQueries => Out::TreeQueries,
        HeaderFeature::Kruskal => Out::Kruskal,
        HeaderFeature::AdjacencyTreeCheck => Out::AdjacencyTreeCheck,
        HeaderFeature::Rerooting => Out::Rerooting,
        HeaderFeature::FunctionalGraph => Out::FunctionalGraph,
        HeaderFeature::Dfs => Out::Dfs,
        HeaderFeature::Matrix => Out::Matrix,
        HeaderFeature::MatrixElimination => Out::MatrixElimination,
        HeaderFeature::UnsignedElimination => Out::UnsignedElimination,
        HeaderFeature::Enumeration => Out::Enumeration,
        HeaderFeature::Hash => Out::Hash,
        HeaderFeature::SegmentTree => Out::SegmentTree,
        HeaderFeature::Dp => Out::Dp,
        HeaderFeature::CoordinateCompressor => Out::CoordinateCompressor,
        HeaderFeature::Advanced => Out::Advanced,
        HeaderFeature::RangeAddRangeSum => Out::RangeAddRangeSum,
        HeaderFeature::RangeAddRangeMax => Out::RangeAddRangeMax,
        HeaderFeature::RangeAddRangeMin => Out::RangeAddRangeMin,
        HeaderFeature::RangeAssignRangeMin => Out::RangeAssignRangeMin,
        HeaderFeature::RangeAssignRangeSum => Out::RangeAssignRangeSum,
        HeaderFeature::LazySegmentTree => Out::LazySegmentTree,
        HeaderFeature::TwoSat => Out::TwoSat,
        HeaderFeature::SccGraph => Out::SccGraph,
        HeaderFeature::MaxFlow => Out::MaxFlow,
        HeaderFeature::MinCostFlow => Out::MinCostFlow,
    }
}

fn unsupported(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message.into()).with_code("KUMA_UNSUPPORTED")
}

// The checked interface exposes codegen failures as file-wide unsupported
// diagnostics. A semantic error keeps its original location and hint.
fn codegen_error(error: kuma_core::Diagnostic) -> Diagnostic {
    unsupported(error.message)
}

fn span_mismatch() -> Diagnostic {
    unsupported("C++断片と原文範囲が一致しません")
}

fn section<'a>(cpp: &'a str, marks: &[CheckedStatement]) -> Result<Section<'a>, Diagnostic> {
    let mut section = Section {
        cpp,
        ..Section::default()
    };
    for mark in marks {
        if let Some(offset) = mark.directive_at {
            let span = mark
                .source
                .ok_or_else(|| unsupported("行指令に必要な原文位置がありません"))?;
            section.statements.push((offset, span));
        }
    }
    section
        .statements
        .sort_unstable_by_key(|&(offset, _)| offset);
    Ok(section)
}

pub fn lower(
    nodes: &[Node],
    filename: &str,
    source: &str,
    profile: Profile,
) -> Result<Lowered, Diagnostic> {
    lower_projected(&Projection::default(), nodes, filename, source, profile)
}

/// The CLI validates and attaches the exact original header spans after lowering.
/// A projection containing C++ code needs the provider-aware entry below.
pub fn lower_projected(
    view: &Projection,
    nodes: &[Node],
    filename: &str,
    source: &str,
    profile: Profile,
) -> Result<Lowered, Diagnostic> {
    lower_with_providers(view, nodes, filename, source, profile, None)
}

/// Fixed converter, including legacy header projections. The caller validates
/// the include allowlist. No directory provider can be selected in this lane.
pub fn lower_fixed(
    view: &Projection,
    nodes: &[Node],
    filename: &str,
    source: &str,
    profile: Profile,
    providers: &Providers,
) -> Result<Lowered, Diagnostic> {
    if view.spans.is_empty() {
        return lower(nodes, filename, source, profile);
    }
    let spans = view.native_spans(source).ok_or_else(span_mismatch)?;
    // The fixed lane reports a bad native projection before type checking.
    let prepared = prepare_frozen(source, view, &spans, providers)?;
    let unit = crate::semantic::check_projected(view, nodes, filename, source, profile)?;
    render(
        &unit,
        view,
        filename,
        source,
        profile,
        Some((&spans, &prepared)),
    )
}

pub(crate) fn lower_with_providers(
    view: &Projection,
    nodes: &[Node],
    filename: &str,
    source: &str,
    profile: Profile,
    providers: Option<&Providers>,
) -> Result<Lowered, Diagnostic> {
    if view.regions.is_empty() != providers.is_none() {
        return Err(unsupported("未処理のC++断片があります"));
    }
    if !view.spans.is_empty() && view.native_spans(source).is_none() {
        return Err(span_mismatch());
    }
    let unit = crate::semantic::check_projected(view, nodes, filename, source, profile)?;
    if let Some(providers) = providers {
        let spans = crate::blocks::projection_spans(source, view).ok_or_else(span_mismatch)?;
        // The provider-aware CLI checks semantics before resolving native operands.
        let prepared = prepare_frozen(source, view, &spans, providers)?;
        render(
            &unit,
            view,
            filename,
            source,
            profile,
            Some((&spans, &prepared)),
        )
    } else {
        render(&unit, view, filename, source, profile, None)
    }
}

pub(crate) fn prepare<'a>(
    source: &'a str,
    view: &Projection,
    spans: &'a ProjectionSpans<'a>,
    providers: &'a Providers,
    local: LocalHeaders<'_>,
) -> Result<PreparedNative<'a>, kuma_core::Diagnostic> {
    NativeProjection {
        includes: &spans.includes,
        globals: &spans.globals,
        regions: &spans.regions,
        user_macros: view.user_macros.clone(),
        ..Default::default()
    }
    .prepare(source, providers, local, kuma_syntax::global_functions)
}

// The public and private checked paths share this conversion. Their callers
// choose the order of native preparation and semantic diagnostics.
fn prepare_frozen<'a>(
    source: &'a str,
    view: &Projection,
    spans: &'a ProjectionSpans<'a>,
    providers: &'a Providers,
) -> Result<PreparedNative<'a>, Diagnostic> {
    prepare(
        source,
        view,
        spans,
        providers,
        LocalHeaders::Frozen(&Default::default()),
    )
    .map_err(codegen_error)
}

fn requirements(effects: &Effects) -> (ProgramRequirements, LibraryRequirements) {
    let requirements = ProgramRequirements {
        uses_math: effects.uses_math,
        uses_acl_floor_sum: effects.uses_acl_floor_sum,
        uses_convolution998: effects.uses_convolution998,
        acl_modints: effects.acl_modints.clone(),
    };
    let libraries = LibraryRequirements {
        uses_point: effects.uses_point,
        uses_matrix_value: effects.uses_matrix_value,
        uses_graph_path: effects.uses_graph_path,
        uses_graph: effects.uses_graph,
        uses_graph_grid: effects.uses_graph_grid,
        uses_text: effects.uses_text,
        uses_set: effects.uses_set,
        uses_range: effects.uses_range,
        uses_ordered_subsequences: effects.uses_ordered_subsequences,
    };
    (requirements, libraries)
}

fn checked_program<'a>(
    unit: &'a CheckedUnit,
    view: &Projection,
) -> Result<(CheckedProgram<'a>, Vec<String>), Diagnostic> {
    if !unit
        .includes()
        .iter()
        .eq(view.includes.iter().map(|(name, _)| name))
    {
        return Err(unsupported("検証済みのヘッダが原文と一致しません"));
    }
    if unit.definitions().len() != unit.definition_info().len() {
        return Err(unsupported("関数本体と行指令情報の個数が一致しません"));
    }
    let effects = unit.effects();
    let definitions = unit
        .definitions()
        .iter()
        .zip(unit.definition_info())
        .map(|(cpp, info)| section(cpp, &info.statements))
        .collect::<Result<_, _>>()?;
    // In non-compact sema output, each distinct bitset input width owns
    // one leading reader specialization. It must be visible to record readers.
    // Keep the checker's order for widths and leave ordinary prototypes last.
    let reader_count = if unit.records().is_empty() {
        0
    } else {
        effects.bitset_inputs.len()
    };
    let (readers, prototypes) = unit
        .prototypes()
        .split_at_checked(reader_count)
        .ok_or_else(|| unsupported("ビット列の読み取り関数が不足しています"))?;
    let program = CheckedProgram {
        prototypes,
        definitions,
        body: section(unit.body(), unit.statements())?,
        // Full I/O can still need iterator declarations and numeric guards.
        runtime_features: Some(effects.features.iter().map(|s| s.to_string()).collect()),
        print_kinds: effects.print_kinds.clone(),
        uses_power: unit.uses_power(),
        uses_exceptions: unit.uses_exceptions(),
        uses_finally: unit.uses_finally(),
    };
    let mut records = Vec::with_capacity(readers.len() + unit.records().len());
    records.extend_from_slice(readers);
    for record in unit.records() {
        if record.cpp != format!("kuma_gen_type_{}", record.name)
            || record
                .fields
                .iter()
                .any(|f| f.cpp != format!("kuma_field_{}", f.name))
        {
            return Err(unsupported("レコードの生成名が一致しません"));
        }
        let fields = record
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.cpp_type.as_str()))
            .collect::<Vec<_>>();
        records.push(record_definition(&record.name, &fields));
    }
    Ok((program, records))
}

// Overload previews can produce several slots for one physical region.
// Check each slot and its operand order against the original projection.
fn checked_fragments<'a>(
    unit: &'a CheckedUnit,
    spans: Option<&ProjectionSpans<'_>>,
) -> Result<Vec<CheckedFragment<'a>>, Diagnostic> {
    let Some(spans) = spans else {
        if !unit.globals().is_empty() || !unit.fragments().is_empty() {
            return Err(unsupported("未処理のC++断片があります"));
        }
        return Ok(Vec::new());
    };
    if unit.globals() != spans.globals {
        return Err(unsupported("グローバル宣言の範囲が一致しません"));
    }
    unit.fragments()
        .iter()
        .map(|fragment| {
            let i = spans
                .regions
                .binary_search_by_key(&fragment.source.start, |s| s.start)
                .map_err(|_| unsupported("C++断片の位置が一致しません"))?;
            let matches_operands = spans.bindings.get(i).is_some_and(|bindings| {
                fragment
                    .bindings
                    .iter()
                    .map(|b| b.source)
                    .eq(bindings.iter().copied())
            });
            if fragment.source != spans.regions[i] || !matches_operands {
                return Err(unsupported("C++断片の参照範囲が一致しません"));
            }
            Ok(CheckedFragment {
                line: fragment.site.line,
                source: fragment.source,
                bindings: fragment
                    .bindings
                    .iter()
                    .map(|binding| {
                        let code = &binding.code;
                        (
                            binding.source,
                            match binding.access {
                                NativeAccess::Writable => CheckedOperand::Writable(code),
                                NativeAccess::ReadOnly => CheckedOperand::ReadOnly(code),
                                NativeAccess::Function => CheckedOperand::Function(code),
                            },
                        )
                    })
                    .collect(),
            })
        })
        .collect()
}

// A std call inside an interpolated string is visible to sema. Types and
// native regions may only be visible in the original source. Never infer
// this dependency from the runtime's own std:: calls.
fn qualified_headers(source: &str, unit: &CheckedUnit, output: &mut Lowered) {
    // Both checked calls and native fragments can trigger the implicit GNU
    // header. Use the same known alternatives for both on other libraries.
    let mut observe = |name: &str| {
        kuma_syntax::standard::portable_headers(name, &mut output.portable_standard);
    };
    let (standard, acl) = kuma_syntax::standard::observe_headers(source, &mut observe);
    output.gnu_standard = standard;
    output
        .qualified_acl
        .extend(acl.into_iter().map(str::to_owned));
    for callee in unit
        .expressions()
        .iter()
        .filter_map(|e| e.callee.as_deref())
    {
        if let Some(name) = callee.strip_prefix("std::") {
            output.gnu_standard = true;
            observe(name.split("::").next().unwrap_or_default());
        }
        if let Some(header) = callee
            .strip_prefix("atcoder::")
            .and_then(kuma_syntax::acl::header)
        {
            output.qualified_acl.insert(header.to_owned());
        }
    }
    // A using-directive can mention std without naming any facility.
    // Keep the GNU umbrella optional even when the only name is unknown,
    // so libc++ can diagnose the actual using-declaration.
    if output.gnu_standard && output.portable_standard.is_empty() {
        output.portable_standard.insert("cstddef");
    }
}

pub(crate) fn render(
    unit: &CheckedUnit,
    view: &Projection,
    filename: &str,
    source: &str,
    profile: Profile,
    native: Option<(&ProjectionSpans<'_>, &PreparedNative<'_>)>,
) -> Result<Lowered, Diagnostic> {
    let (program, records) = checked_program(unit, view)?;
    let effects = unit.effects();
    let (requirements, libraries) = requirements(effects);
    let headers = effects
        .header_features
        .iter()
        .map(header_feature)
        .collect::<Vec<_>>();
    let fragments = checked_fragments(unit, native.map(|(spans, _)| spans))?;
    let options = CheckedOptions {
        requirements: Some(&requirements),
        libraries,
        records: &records,
        trace: effects.uses_trace,
        struct_format: if effects.uses_struct_format {
            StructFormat::Always
        } else if effects.uses_trace_struct_format {
            StructFormat::Local
        } else {
            StructFormat::None
        },
        uses_union_find: effects.uses_union_find,
        uses_fenwick: effects.uses_fenwick,
        projection: native
            .map(|(_, snapshot)| ProjectionInput::Prepared(snapshot.clone(), &fragments)),
    };
    let mut output = program
        .emit_with_headers(filename, profile, source, options, &headers)
        .map_err(codegen_error)?;
    qualified_headers(source, unit, &mut output);
    // A retry may change the checked program. Record actual use on this attempt only.
    Ok(output.with_checked_effects(CheckedEffects {
        full_io: effects.full_io,
        used_sequence_refinements: unit.used_sequence_refinements(),
        rolling_windows: effects.rolling_windows,
    }))
}
