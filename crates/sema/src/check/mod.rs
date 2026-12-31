//! Pure Kuma semantic entry point. Syntax adapters supply borrowed nodes;
//! no caller can obtain a partially checked unit after an error.
use crate::{
    Diagnostic, Location, Type,
    functions::{Mode, Signature},
    program::{Statement, StatementKind as S},
    scope::Scope,
    value::unsupported,
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) mod editor;
pub use editor::{Inspection, Occurrence, inspect};
mod cpp23;
mod effects;
pub use effects::{Effects, HeaderFeature};
pub(crate) mod geometry;
mod grid_rect;
mod ir;
mod iterator;
mod linear;
mod local_templates;
mod math_call;
mod math_extra;
mod math_fold;
mod math_geometry;
mod optional;
mod order_indices;
mod order_queries;
mod ordered_set;
mod point_math;
mod range_tables;
mod recursion;
mod sequence_dp;
mod sequence_index;
mod sequence_math;
mod sequence_order;
mod sequence_text;
use ir::Chunk;
pub use ir::{CheckedDefinition, CheckedStatement};
mod acl;
mod acl_container;
mod adaptors;
mod aggregate;
pub(crate) mod api_diagnostic;
mod array;
mod automaton;
mod bitset;
mod capture;
mod closures;
mod collect_values;
mod comprehension;
pub(crate) mod coordinates;
mod delta_ops;
mod dictionary;
mod dispatch_graph;
mod dispatch_imos;
mod dispatch_library;
mod dispatch_matrix;
mod dispatch_predicate;
mod dispatch_rank;
mod dispatch_rectangles;
mod dispatch_sequence;
mod dispatch_split;
mod dispatch_steps;
mod dispatch_strings;
mod dispatch_views;
mod eager;
mod edit;
mod exception;
mod expression;
mod extra_acl;
mod facts;
mod graph;
mod graph_analysis;
mod graph_conversion;
mod graph_edges;
mod graph_fold;
mod graph_functional;
mod graph_hld;
mod graph_paths;
mod graph_queries;
pub(crate) mod graph_reader;
mod graph_reroot;
mod graph_tree;
pub(crate) mod graph_walk;
mod group_values;
mod interval_ops;
mod list_transfer;
mod pair_counts;
mod printing;
mod projections;
mod qualified_acl;
mod random_ops;
pub use facts::SequenceMode;
mod map;
mod map_sum;
mod matrix;
pub(crate) mod matrix_ops;
mod modint;
pub(crate) mod native;
pub use native::{NativeAccess, NativeBinding, NativeFragment};
mod compare_values;
mod compressor;
mod deque_ends;
mod distinct;
mod lookup_extra;
mod map_entries;
mod pair_pipeline;
mod partition;
mod predicate_index;
mod prefix;
mod prefix_lower;
mod rank_value;
pub(crate) mod read_extra;
mod reads;
mod receiver;
mod records;
mod reduce_extra;
mod removal;
mod reorder;
mod storage;
mod swag;
pub use records::{CheckedField, CheckedRecord};
pub mod recovery;
mod reference;
mod search;
mod segment;
mod sequence_write;
mod sets;
mod slice;
mod sort_keys;
mod sorted_key;
mod sorted_list;
mod sorted_query;
mod spread;
pub(crate) use sets::input_set_validator;
mod spread_args;
mod standard;
mod statement;
mod target;
mod threshold;
mod two_sequences;
mod update;
mod utility;
mod vec_method;
mod vector;
mod windows;
mod zip;

#[derive(Debug, Clone, Copy)]
pub struct Options<'a> {
    pub filename: &'a str,
    pub compact_names: bool,
    pub optimize: bool,
}

#[derive(Debug)]
pub struct ExpressionInfo {
    pub site: Location,
    pub ty: Type,
    pub lvalue: bool,
    pub readonly: bool,
    pub origins: BTreeSet<String>,
    pub callee: Option<String>,
}

#[derive(Debug)]
pub struct CheckedUnit {
    records: Vec<CheckedRecord>,
    used_sequence_refinements: bool,
    globals: Vec<(usize, kuma_core::Span)>,
    fragments: Vec<NativeFragment>,
    includes: Vec<String>,
    body: String,
    statements: Vec<CheckedStatement>,
    effects: Effects,
    prototypes: Vec<String>,
    definitions: Vec<String>,
    definition_info: Vec<CheckedDefinition>,
    signatures: BTreeMap<String, Signature>,
    expressions: Vec<ExpressionInfo>,
    uses_power: bool,
    uses_exceptions: bool,
    uses_finally: bool,
}

impl CheckedUnit {
    /// Owning records in source order. Emit before all function prototypes.
    pub fn records(&self) -> &[CheckedRecord] {
        &self.records
    }

    /// Forward to Lowered before linking: the size guard retries the previous
    /// sequence profile only when refined lowering was considered.
    pub fn used_sequence_refinements(&self) -> bool {
        self.used_sequence_refinements
    }

    /// Ordered cpp global bodies, without braces. The first value is the
    /// one-based line of the marker. Spans are UTF-8 bytes in the input.
    /// Forward to NativeProjection before resolving the local fragment slots.
    pub fn globals(&self) -> &[(usize, kuma_core::Span)] {
        &self.globals
    }

    /// Local C++ islands, indexed by NUL-delimited decimal slots in body()
    /// and definitions(). Keep all entries, including overload previews.
    pub fn fragments(&self) -> &[NativeFragment] {
        &self.fragments
    }

    /// Explicit angle-bracket and quoted operands, with delimiters, in source order.
    /// The packager emits these before expanding runtime providers.
    pub fn includes(&self) -> &[String] {
        &self.includes
    }

    /// Includes statements inside control blocks. Use depth zero to emit each
    /// main statement exactly once. Do not split the generated code on lines.
    pub fn statements(&self) -> &[CheckedStatement] {
        &self.statements
    }
    /// Same order as definitions(), which may differ from prototype order.
    pub fn definition_info(&self) -> &[CheckedDefinition] {
        &self.definition_info
    }
    /// Runtime requirements of all user functions and main together.
    pub fn effects(&self) -> &Effects {
        &self.effects
    }

    pub(crate) fn attach_source(
        &mut self,
        index: &kuma_core::LineIndex<'_>,
        spans: &crate::adapter::Extents<'_>,
    ) -> Option<()> {
        for item in &mut self.statements {
            item.source = Some(item.source_span(index)?);
            item.source_extent = spans.get(item.kind, item.site);
        }
        for def in &mut self.definition_info {
            def.source = Some(ir::anchor(def.site, index)?);
            if !def.generated_helper {
                def.source_extent = spans.get("function", def.site);
            }
            for item in &mut def.statements {
                item.source = Some(item.source_span(index)?);
                item.source_extent = spans.get(item.kind, item.site);
            }
        }
        Some(())
    }

    /// The runtime must provide power_m8 after the common headers.
    pub fn uses_power(&self) -> bool {
        self.uses_power
    }
    pub fn uses_exceptions(&self) -> bool {
        self.uses_exceptions
    }
    pub fn uses_finally(&self) -> bool {
        self.uses_finally
    }
    pub fn body(&self) -> &str {
        &self.body
    }
    pub fn prototypes(&self) -> &[String] {
        &self.prototypes
    }
    pub fn definitions(&self) -> &[String] {
        &self.definitions
    }
    pub fn signatures(&self) -> &BTreeMap<String, Signature> {
        &self.signatures
    }
    /// Expression results in checking order, preserving each occurrence.
    pub fn expressions(&self) -> &[ExpressionInfo] {
        &self.expressions
    }
}

struct Function<'a> {
    site: Location,
    body: &'a [Statement<'a>],
    infer_input: bool,
    signature: Signature,
}

struct Checker<'a> {
    records: records::Records<'a>,
    native: native::Regions,
    standard_headers: BTreeSet<String>,
    options: Options<'a>,
    functions: BTreeMap<&'a str, Function<'a>>,
    inline: ir::Inlines,
    closures: closures::Closures<'a>,
    probing: bool,
    facts: facts::Facts,
    graph_fold: Option<graph_fold::Site<'a>>,
    projection_sites: Vec<String>,
    share_projection: bool,
    resolving: BTreeSet<String>,
    definitions: Vec<String>,
    definition_info: Vec<CheckedDefinition>,
    expressions: Vec<ExpressionInfo>,
    uses_exceptions: bool,
    uses_finally: bool,
}

#[derive(Default)]
struct Context {
    function: Option<Signature>,
    infer_input: bool,
    returns: Vec<Type>,
    loop_depth: usize,
    switch_depth: usize,
    in_finally: bool,
    /// Loop and switch depths of the innermost outstanding allocation.
    pending_delete: Option<(usize, usize)>,
    protected: BTreeSet<String>,
}

type Result<T> = std::result::Result<T, Diagnostic>;

fn parameters(sig: &Signature, locals: Option<&Scope>) -> Result<String> {
    let args = sig
        .params
        .iter()
        .map(|p| {
            let (prefix, suffix) = match p.mode {
                Mode::Value => ("", ""),
                Mode::Const => ("const ", "&"),
                Mode::Ref => ("", "&"),
            };
            let ty = p.ty.cpp().ok_or_else(|| unsupported(&p.ty.to_string()))?;
            let mut text = format!("{prefix}{ty}{suffix}");
            if let Some(scope) = locals {
                text.push(' ');
                text.push_str(&scope.lookup(&p.name)?.code);
            }
            Ok(text)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(args.join(", "))
}

impl Checker<'_> {
    fn resolve(&mut self, scope: &mut Scope, name: &str) -> Result<()> {
        let function = &self.functions[name];
        if function.signature.result.is_some() {
            return Ok(());
        }
        if !self.resolving.insert(name.to_owned()) {
            return Err(function
                .signature
                .recursive_result()
                .unwrap_err()
                .at(function.site));
        }
        let result = self.lower_named(scope, name);
        self.resolving.remove(name);
        result
    }

    fn lower_named(&mut self, scope: &mut Scope, name: &str) -> Result<()> {
        let function = &self.functions[name];
        let site = function.site;
        let signature = function.signature.clone();
        let statements = function.body;
        let mut ctx = Context {
            function: Some(signature.clone()),
            infer_input: function.infer_input,
            ..Context::default()
        };
        // A forward callee may be lowered in the middle of a caller's
        // expression. Its effects belong to its own definition.
        let caller = std::mem::take(&mut scope.effects);
        for p in &signature.params {
            scope.effects.annotation(&p.ty);
        }
        if let Some(t) = &signature.result {
            scope.effects.annotation(t);
        }
        let (result, definition) = scope
            .at_site(site, |scope| {
                scope.with_globals(|scope| {
                    signature.with_parameters(scope, |scope| {
                        let params = parameters(&signature, Some(scope))?;
                        let (body, flow) = self.block(scope, statements, &mut ctx, false)?;
                        let result = signature.finish(&ctx.returns, flow)?;
                        let ty = result
                            .cpp()
                            .ok_or_else(|| unsupported(&result.to_string()))?;
                        Ok((
                            result,
                            body.wrap(format!("{ty} {}({params}) {{\n", signature.code), "\n}"),
                        ))
                    })
                })
            })
            .map_err(|e| e.at(site))?;
        self.functions.get_mut(name).unwrap().signature.result = Some(result);
        let effects = std::mem::replace(&mut scope.effects, caller);
        self.definition_info.push(CheckedDefinition {
            generated_helper: false,
            name: name.to_owned(),
            site,
            source: None,
            source_extent: None,
            statements: definition.marks,
            effects,
        });
        self.definitions.push(definition.code);
        Ok(())
    }
}

/// Check all signatures before bodies. Inferred definitions are emitted on
/// demand, then explicit definitions, then main-local executable statements.
pub fn analyze<'a>(nodes: &'a [Statement<'a>], options: Options<'a>) -> Result<CheckedUnit> {
    analyze_with_sequences(nodes, options, SequenceMode::Refined)
}

pub fn analyze_with_sequences<'a>(
    nodes: &'a [Statement<'a>],
    options: Options<'a>,
    mode: SequenceMode,
) -> Result<CheckedUnit> {
    analyze_with_includes(nodes, options, mode, vec![], Default::default())
}

pub(crate) fn analyze_with_includes<'a>(
    nodes: &'a [Statement<'a>],
    options: Options<'a>,
    mode: SequenceMode,
    includes: Vec<String>,
    regions: native::Regions,
) -> Result<CheckedUnit> {
    // The release layout profiles use ordinary checked names. The legacy
    // compact-name probe bypasses v2's observed optimizations.
    let observe = options.optimize
        && !options.compact_names
        && !nodes
            .iter()
            .any(|stmt| matches!(stmt.kind, S::Function { .. } | S::Record { .. }));
    if !observe {
        return lower_unit(nodes, options, mode, includes, regions, None, false).map(|(u, _, _)| u);
    }
    let mut site = graph_fold::Site::find(nodes);
    let (first, fold, share) = lower_unit(
        nodes,
        options,
        mode,
        includes.clone(),
        regions.clone(),
        site.clone(),
        false,
    )?;
    if fold || share {
        if let Some(s) = &mut site {
            s.emit = fold;
        }
        // Renumber temporaries and locations by rechecking the source AST.
        // Optimizations must leave all runtime feature selections intact.
        if let Ok((second, verified, shared)) =
            lower_unit(nodes, options, mode, includes, regions, site, share)
            && (!fold || verified)
            && (!share || shared)
            && second.effects == first.effects
        {
            return Ok(second);
        }
    }
    Ok(first)
}

fn lower_unit<'a>(
    nodes: &'a [Statement<'a>],
    options: Options<'a>,
    mode: SequenceMode,
    includes: Vec<String>,
    regions: native::Regions,
    site: Option<graph_fold::Site<'a>>,
    share_projection: bool,
) -> Result<(CheckedUnit, bool, bool)> {
    let mut checker = Checker::new(options);
    checker.graph_fold = site;
    checker.share_projection = share_projection;
    checker.native = regions;
    checker.standard_headers =
        kuma_syntax::Projection::checked_headers(includes.iter().map(String::as_str));
    if options.optimize && !options.compact_names {
        checker.facts.mode = mode;
    }
    let mut scope = Scope::new(true, options.compact_names);
    let (body, mut prototypes) = run(&mut checker, &mut scope, nodes)?;
    let signatures = checker
        .functions
        .into_iter()
        .map(|(name, f)| (name.to_owned(), f.signature))
        .collect();
    let mut effects = Effects::default();
    for info in &checker.definition_info {
        effects.merge(&info.effects);
    }
    effects.merge(&scope.effects);
    if !options.compact_names
        && effects.uses_grid_bounds
        && (effects.uses_struct_format || effects.uses_trace_struct_format)
    {
        prototypes.insert(0, grid_rect::DESCRIPTOR.into());
    }
    if !options.compact_names && !effects.geometry_sections.is_empty() {
        prototypes.insert(0, geometry::render(&effects.geometry_sections));
    }
    if !options.compact_names {
        prototypes.splice(0..0, effects::bitset_readers(&effects.bitset_inputs));
    }
    let confirmed = checker
        .graph_fold
        .as_ref()
        .is_some_and(graph_fold::Site::confirmed);
    // Only share distinct typed projections that actually survive in main.
    // An unused closure or discarded receiver can otherwise leave orphan sites.
    let sites = &checker.projection_sites;
    let repeated = sites.len() > 1
        && sites.iter().collect::<BTreeSet<_>>().len() == sites.len()
        && sites
            .iter()
            .all(|call| body.code.matches(call).count() == 1);
    let unit = CheckedUnit {
        records: checker.records.info,
        used_sequence_refinements: checker.facts.used_refinements,
        globals: std::mem::take(&mut checker.native.globals),
        fragments: checker.native.finish()?,
        includes,
        body: body.code,
        statements: body.marks,
        effects,
        definition_info: checker.definition_info,
        prototypes,
        definitions: checker.definitions,
        signatures,
        expressions: checker.expressions,
        uses_power: scope.uses_power,
        uses_exceptions: checker.uses_exceptions,
        uses_finally: checker.uses_finally,
    };
    Ok((unit, confirmed, repeated))
}

impl<'a> Checker<'a> {
    fn new(options: Options<'a>) -> Self {
        Self {
            options,
            standard_headers: BTreeSet::new(),
            native: native::Regions::default(),
            functions: BTreeMap::new(),
            records: Default::default(),
            inline: Default::default(),
            closures: Default::default(),
            probing: false,
            facts: facts::Facts::new(options.optimize && !options.compact_names),
            graph_fold: None,
            projection_sites: Vec::new(),
            share_projection: false,
            resolving: BTreeSet::new(),
            definitions: Vec::new(),
            definition_info: Vec::new(),
            expressions: Vec::new(),
            uses_exceptions: false,
            uses_finally: false,
        }
    }
}

fn run<'a>(
    checker: &mut Checker<'a>,
    scope: &mut Scope,
    nodes: &'a [Statement<'a>],
) -> Result<(Chunk, Vec<String>)> {
    scope.ac_header = checker.standard_headers.contains("ac.hpp");
    checker.closures.sources = capture::sources(nodes);
    let mut entries = nodes.iter().filter(|s| matches!(s.kind, S::Main(_)));
    if entries.next().is_some() {
        if let Some(duplicate) = entries.next() {
            return Err(Diagnostic::new("main: は1つだけ書いてください").at(duplicate.site));
        }
        for n in nodes {
            match n.kind {
                S::Function { name: "main", .. } => {
                    return Err(
                        Diagnostic::new("main という関数と main: は併用できません").at(n.site)
                    );
                }
                S::Function { .. } | S::Main(_) | S::Record { .. } => {}
                S::Cpp23 { part, .. } if part.form() == kuma_syntax::cpp23::Form::Definition => {}
                S::Unsupported(what) => return Err(unsupported(what).at(n.site)),
                _ => {
                    return Err(Diagnostic::new(
                        "main: があるとき、他のトップレベルの実行文は書けません",
                    )
                    .at(n.site));
                }
            }
        }
    }
    // Python enables sequence refinements only after prepare(), which
    // lowers both inferred and explicit functions. Suspending statement
    // facts alone still allows integer vec specialization in nested blocks.
    let sequence_mode = std::mem::take(&mut checker.facts.mode);
    checker.records.prepare(scope, nodes)?;
    let mut order = Vec::new();
    for node in nodes {
        if let S::Function {
            name,
            params,
            result,
            fn_syntax,
            body,
        } = &node.kind
        {
            let signature = scope
                .at_site(node.site, |scope| {
                    Signature::declare(scope, checker.records.names(), name, params, *result)
                })
                .map_err(|e| e.at(node.site))?;
            let infer_input =
                *fn_syntax && matches!(result, Some("i32" | "int" | "u64" | "str" | "string"));
            checker
                .closures
                .named
                .insert(scope.lookup(name)?.code.clone(), name);
            checker.functions.insert(
                name,
                Function {
                    site: node.site,
                    body,
                    infer_input,
                    signature,
                },
            );
            order.push((*name, result.is_some()));
        }
    }
    for &(name, _) in &order {
        checker.resolve(scope, name)?;
    }
    let mut prototypes = nodes
        .iter()
        .filter_map(|stmt| {
            if let S::Cpp23 { part, .. } = &stmt.kind
                && part.form() == kuma_syntax::cpp23::Form::Definition
            {
                Some(cpp23::definition(part))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    for &(name, _) in &order {
        let f = &checker.functions[name];
        let ty = f
            .signature
            .result
            .as_ref()
            .and_then(Type::cpp)
            .ok_or_else(|| unsupported(name).at(f.site))?;
        let args = parameters(&f.signature, None).map_err(|e| e.at(f.site))?;
        prototypes.push(format!("{ty} {}({args});", f.signature.code));
    }
    for &(name, explicit) in &order {
        if explicit {
            checker.lower_named(scope, name)?;
        }
    }
    checker
        .records
        .trace(scope, nodes, checker.closures.sources.values().copied());
    checker.facts.mode = sequence_mode;
    let (body, _) =
        scope.with_block(|scope| checker.block(scope, nodes, &mut Context::default(), true))?;
    Ok((body, prototypes))
}
