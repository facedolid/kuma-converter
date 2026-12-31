//! Top-level owning records. Signatures see all records, but a field can
//! only refer to records completed earlier in source order.
use super::{
    Checker, Result,
    editor::{Occurrence, Trace},
};
use crate::{
    Diagnostic, Location, Type,
    annotation::parse_type_with_records,
    infer::Context,
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    scope::{RESERVED, Scope},
    value::{Value, ordered, unsupported},
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub struct CheckedRecord {
    pub site: Location,
    pub name: String,
    pub cpp: String,
    pub fields: Vec<CheckedField>,
    graph_fields: bool,
}

#[derive(Debug)]
pub struct CheckedField {
    // Only editor inspection retains the individual tokens of a field group.
    definition: Option<Location>,
    pub name: String,
    pub cpp: String,
    pub ty: Type,
    pub cpp_type: String,
}

#[derive(Default)]
pub(super) struct Records<'a> {
    names: Vec<&'a str>,
    index: BTreeMap<&'a str, usize>,
    pub(super) info: Vec<CheckedRecord>,
}

impl<'a> Records<'a> {
    pub(super) fn names(&self) -> &[&'a str] {
        &self.names
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub(super) fn describes(&self, ty: &Type, records: bool) -> bool {
        if matches!(
            ty.name.as_str(),
            "graph"
                | "shortest_path_result"
                | "strongly_connected_components_result"
                | "connected_components_result"
                | "dfs_result"
                | "grid_bounds_result"
        ) {
            return true;
        }
        if let Some(name) = ty.name.strip_prefix("record:") {
            return records || self.get(name).is_ok_and(|record| record.graph_fields);
        }
        ty.args.iter().any(|arg| self.describes(arg, records))
    }

    pub(super) fn get(&self, name: &str) -> Result<&CheckedRecord> {
        self.index
            .get(name)
            .map(|&i| &self.info[i])
            .ok_or_else(|| unsupported(name))
    }

    pub(super) fn prepare(&mut self, scope: &mut Scope, nodes: &'a [Statement<'a>]) -> Result<()> {
        for node in nodes {
            let S::Record { name, fields } = &node.kind else {
                continue;
            };
            if self.contains(name)
                || RESERVED.binary_search(name).is_ok()
                || name.starts_with("kuma_gen_")
            {
                return Err(Diagnostic::new(format!(
                    "構造体名が重複しているか予約されています: {name}"
                ))
                .at(node.site));
            }
            let mut seen = BTreeSet::new();
            let mut members = Vec::new();
            for (site, spelling, names) in fields {
                let ty =
                    parse_type_with_records(spelling, self.names()).map_err(|e| e.at(*site))?;
                if ty.name == "void" {
                    return Err(Diagnostic::new("構造体のフィールドにvoidは使えません").at(*site));
                }
                ty.check_hash_containers().map_err(|e| e.at(*site))?;
                scope.effects.annotation(&ty);
                let cpp_type = ty.cpp().ok_or_else(|| unsupported(spelling).at(*site))?;
                let mut tokens = scope.trace.as_ref().map(|t| starting_at(t, *site));
                if let Some(cursor) = tokens.as_mut() {
                    // Skip the entire type, including any nested record names.
                    let parts = identifiers(spelling).count();
                    *cursor = cursor.get(parts..).unwrap_or_default();
                }
                for &field in names {
                    if !seen.insert(field) {
                        return Err(Diagnostic::new(format!(
                            "フィールド名が重複しています: {field}"
                        ))
                        .at(*site));
                    }
                    let field_site = tokens.as_mut().and_then(|cursor| take_ident(cursor, field));
                    members.push(CheckedField {
                        definition: field_site,
                        name: field.to_owned(),
                        cpp: format!("kuma_field_{field}"),
                        ty: ty.clone(),
                        cpp_type: cpp_type.clone(),
                    });
                }
            }
            if members.is_empty() {
                return Err(
                    Diagnostic::new("構造体には1つ以上のフィールドが必要です").at(node.site)
                );
            }
            self.names.push(name);
            self.index.insert(name, self.info.len());
            self.info.push(CheckedRecord {
                site: node.site,
                name: (*name).to_owned(),
                cpp: format!("kuma_gen_type_{name}"),
                graph_fields: members.iter().any(|f| self.describes(&f.ty, false)),
                fields: members,
            });
        }
        Ok(())
    }
}

impl Checker<'_> {
    pub(super) fn construct_record(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        direct: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if matches!(&node.kind, E::KeywordCall { keywords, .. } if !keywords.is_empty()) {
            let count = self.records.get(name)?.fields.len();
            return Err(Diagnostic::new(format!(
                "{name}には宣言順に{count}個の値が必要です"
            )));
        }
        self.record_init(
            scope,
            &node.args,
            name,
            (!direct).then_some(node.site),
            protected,
        )
    }

    // A direct initializer has no explicit constructor reference.
    pub(super) fn record_init(
        &mut self,
        scope: &mut Scope,
        args: &[Expr<'_>],
        name: &str,
        reference: Option<Location>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let direct = reference.is_none();
        let record = self.records.get(name)?;
        let count = record.fields.len();
        if direct && args.len() > count {
            return Err(Diagnostic::new(format!(
                "{name}の初期値は宣言順に{count}個まで指定できます"
            )));
        }
        if !direct && args.len() != count {
            return Err(Diagnostic::new(format!(
                "{name}には宣言順に{count}個の値が必要です"
            )));
        }
        let ty = Type::named(format!("record:{name}"));
        let cpp = record.cpp.clone();
        let definition = record.site;
        if direct && args.is_empty() {
            return Ok(Value::new(format!("std::type_identity_t<{cpp}>{{}}"), ty));
        }
        let copy_type = (direct && args.len() == 1).then_some(&ty);
        let mut values = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let target = self.records.get(name)?.fields[i].ty.clone();
            let value = self.expr_with_copy(scope, arg, Some(&target), copy_type, protected)?;
            if copy_type == Some(&value.ty) {
                value.ty.owned(false)?;
                return Ok(value);
            }
            let value = value
                .convert(&target, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            value.ty.owned(false)?;
            values.push(value);
        }
        if direct {
            for field in &self.records.get(name)?.fields[values.len()..] {
                self.check_stored_default(&field.ty)?;
            }
            let fields = values
                .iter()
                .map(|v| v.code.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Ok(Value::new(format!("{cpp}{{{fields}}}"), ty));
        }
        if let (Some(trace), Some(site)) = (&mut scope.trace, reference) {
            trace.occurrences.push(Occurrence {
                site,
                definition,
                ty: ty.clone(),
            });
        }
        ordered(scope, &values, ty, |names| {
            format!("{cpp}{{{}}}", names.join(", "))
        })
    }

    pub(super) fn record_member(
        &self,
        scope: &mut Scope,
        site: Location,
        owner: Value,
        name: &str,
    ) -> Result<Value> {
        let record = owner
            .ty
            .name
            .strip_prefix("record:")
            .ok_or_else(|| unsupported(name))?;
        let field = self
            .records
            .get(record)?
            .fields
            .iter()
            .find(|f| f.name == name)
            .ok_or_else(|| Diagnostic::new(format!("構造体のフィールドがありません: {name}")))?;
        if let (Some(trace), Some(definition)) = (&mut scope.trace, field.definition) {
            trace.occurrences.push(Occurrence {
                site,
                definition,
                ty: field.ty.clone(),
            });
        }
        let access = format!("({}).{}", owner.code, field.cpp);
        // Copy out of temporaries. An lvalue projection alone may carry
        // storage origins, so a borrowed field cannot outlive its owner.
        let code = if owner.lvalue {
            access
        } else {
            format!("([&]() -> {} {{ return {access}; }}())", field.cpp_type)
        };
        let mut value = Value::new(code, field.ty.clone());
        value.lvalue = owner.lvalue;
        value.readonly = owner.readonly;
        if owner.lvalue {
            value.origins = owner.origins;
            value.iterator_owner = owner.iterator_owner;
        }
        Ok(value)
    }
}

// V2HoverParser keeps individual name tokens, while the normal parser only
// stores the first type site on a group of comma-separated field names.
type Tokens<'a> = &'a [(Location, String)];
fn starting_at(trace: &Trace, site: Location) -> Tokens<'_> {
    let i = trace
        .tokens
        .partition_point(|(at, _)| (at.line, at.column) < (site.line, site.column));
    &trace.tokens[i..]
}

fn take_ident(tokens: &mut Tokens<'_>, name: &str) -> Option<Location> {
    let i = tokens
        .iter()
        .take_while(|(_, s)| !matches!(s.as_str(), "=" | ":=" | "=>"))
        .position(|(_, text)| text == name)?;
    let site = tokens[i].0;
    *tokens = &tokens[i + 1..];
    Some(site)
}

fn identifiers(spelling: &str) -> impl Iterator<Item = &str> {
    spelling
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| s.starts_with(|c: char| c.is_alphabetic() || c == '_'))
}

impl Records<'_> {
    /// The editor reports function-body occurrences first. Definitions and
    /// annotation uses are only published after all functions check successfully.
    pub(super) fn trace<'n>(
        &self,
        scope: &mut Scope,
        nodes: &[Statement<'_>],
        arrows: impl Iterator<Item = &'n Expr<'n>>,
    ) {
        let Some(trace) = &mut scope.trace else {
            return;
        };
        if self.info.is_empty() {
            return;
        }
        for record in &self.info {
            let site = record.site;
            trace.occurrences.push(Occurrence {
                site,
                definition: site,
                ty: Type::named(format!("record:{}", record.name)),
            });
            for field in &record.fields {
                let Some(site) = field.definition else {
                    continue;
                };
                trace.occurrences.push(Occurrence {
                    site,
                    definition: site,
                    ty: field.ty.clone(),
                });
            }
        }
        let begin = trace.occurrences.len();
        self.trace_annotations(trace, nodes);
        for call in super::capture::typed_calls(nodes) {
            let (E::Call { types, .. }
            | E::TypedOptions { types, .. }
            | E::InputOptions { types, .. }) = &call.kind
            else {
                continue;
            };
            let mut tokens = starting_at(trace, call.site);
            let mut uses = Vec::new();
            for name in types.iter().flat_map(|s| identifiers(s)) {
                if let Some(&index) = self.index.get(name)
                    && let Some(site) = take_ident(&mut tokens, name)
                {
                    uses.push(Occurrence {
                        site,
                        definition: self.info[index].site,
                        ty: Type::named(format!("record:{name}")),
                    });
                }
            }
            trace.occurrences.extend(uses);
        }
        // The editor links annotation tokens once, in parse order, even
        // when a local arrow is never called or is specialized repeatedly.
        for arrow in arrows {
            let mut tokens = starting_at(trace, arrow.site);
            let mut uses = Vec::new();
            for (name, ty) in arrow.arrow().unwrap_or_default() {
                if let Some(ty) = ty {
                    for record in identifiers(ty) {
                        if let Some(&index) = self.index.get(record)
                            && let Some(site) = take_ident(&mut tokens, record)
                        {
                            uses.push(Occurrence {
                                site,
                                definition: self.info[index].site,
                                ty: Type::named(format!("record:{record}")),
                            });
                        }
                    }
                }
                take_ident(&mut tokens, name);
            }
            trace.occurrences.extend(uses);
            if let E::BlockLambda { body, .. }
            | E::PatternLambda {
                body: Some(body), ..
            } = &arrow.kind
            {
                self.trace_annotations(trace, body);
            }
        }
        trace.occurrences[begin..].sort_by_key(|x| (x.site.line, x.site.column));
    }

    fn trace_annotations(&self, trace: &mut Trace, nodes: &[Statement<'_>]) {
        for node in nodes {
            let mut uses = Vec::new();
            let mut annotation = |tokens: &mut Tokens<'_>, spelling: &str| {
                for name in identifiers(spelling) {
                    if let Some(&index) = self.index.get(name)
                        && let Some(site) = take_ident(tokens, name)
                    {
                        uses.push(Occurrence {
                            site,
                            definition: self.info[index].site,
                            ty: Type::named(format!("record:{name}")),
                        });
                    }
                }
            };
            match &node.kind {
                S::Record { fields, .. } => {
                    for (site, spelling, _) in fields {
                        annotation(&mut starting_at(trace, *site), spelling);
                    }
                }
                S::Declare {
                    annotation: Some(ty),
                    ..
                }
                | S::Reference {
                    annotation: Some(ty),
                    ..
                } => {
                    annotation(&mut starting_at(trace, node.site), ty);
                }
                S::Function {
                    params,
                    result,
                    body,
                    ..
                } => {
                    let mut tokens = starting_at(trace, node.site);
                    let before = trace.tokens.len() - tokens.len();
                    let prefix_result = result.filter(|_| {
                        before > 0 && !matches!(trace.tokens[before - 1].1.as_str(), "def" | "fn")
                    });
                    if let Some(ty) = prefix_result {
                        let start = before.saturating_sub(identifiers(ty).count());
                        annotation(&mut &trace.tokens[start..before], ty);
                    }
                    for &(name, ty) in params {
                        annotation(&mut tokens, ty);
                        take_ident(&mut tokens, name);
                    }
                    if let Some(ty) = result.filter(|_| prefix_result.is_none()) {
                        annotation(&mut tokens, ty);
                    }
                    trace.occurrences.extend(uses);
                    self.trace_annotations(trace, body);
                    continue;
                }
                S::For {
                    annotation: ty,
                    body,
                    ..
                }
                | S::ReferenceFor {
                    annotation: ty,
                    body,
                    ..
                } => {
                    if let Some(ty) = ty {
                        annotation(&mut starting_at(trace, node.site), ty);
                    }
                    trace.occurrences.extend(uses);
                    self.trace_annotations(trace, body);
                    continue;
                }
                S::CountedFor {
                    initializers,
                    condition_declaration,
                    body,
                    ..
                } => {
                    self.trace_annotations(trace, initializers);
                    if let Some(declaration) = condition_declaration {
                        self.trace_annotations(trace, std::slice::from_ref(declaration));
                    }
                    self.trace_annotations(trace, body);
                }
                S::While {
                    initializer, body, ..
                }
                | S::If {
                    initializer, body, ..
                } => {
                    if let Some(init) = initializer {
                        self.trace_annotations(trace, std::slice::from_ref(init));
                    }
                    self.trace_annotations(trace, body);
                    if let S::If { otherwise, .. } = &node.kind {
                        self.trace_annotations(trace, otherwise);
                    }
                }
                S::Main(body) | S::Rep { body, .. } | S::CaseBlock(body) => {
                    self.trace_annotations(trace, body)
                }
                S::Try {
                    body,
                    handlers,
                    cleanup,
                } => {
                    self.trace_annotations(trace, body);
                    for handler in handlers {
                        self.trace_annotations(trace, &handler.body);
                    }
                    if let Some((_, body)) = cleanup {
                        self.trace_annotations(trace, body);
                    }
                }
                S::Switch {
                    initializer,
                    labels,
                    ..
                } => {
                    if let Some(init) = initializer {
                        self.trace_annotations(trace, std::slice::from_ref(init));
                    }
                    for label in labels {
                        self.trace_annotations(trace, &label.body);
                    }
                }
                _ => {}
            }
            trace.occurrences.extend(uses);
        }
    }
}
