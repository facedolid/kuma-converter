//! References follow stable storage, while copied patterns and const-bound
//! temporaries own their initializer. A projection must evaluate its base once.
use super::{Checker, Chunk, Context, Result};
use crate::{
    Diagnostic, Location, Type,
    annotation::parse_type_with_records,
    binding::Pattern,
    program::{Expr, ExprKind as E, Resolved, Statement, StatementKind as S},
    scope::Scope,
    value::{Value, unsupported},
};
use std::collections::BTreeSet;

fn borrow(message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(message).with_code("KUMA_BORROW")
}

pub(super) fn resolved(site: Location, value: Value) -> Expr<'static> {
    Expr {
        site,
        kind: E::Resolved(Resolved(Box::new(value))),
        args: vec![],
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Projection {
    Read,
    Bind,
    Update,
}

struct Source {
    value: Value,
    // A borrowed map entry projects a read-only key and a regular value.
    entry: bool,
}

impl Source {
    fn plain(value: Value) -> Self {
        Self {
            value,
            entry: false,
        }
    }
}

impl Checker<'_> {
    pub(super) fn reference(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<String> {
        let S::Reference {
            pattern,
            annotation,
            reference,
            readonly,
            init,
            ..
        } = &n.kind
        else {
            return Err(unsupported("reference declaration"));
        };
        let expected = annotation
            .map(|ty| parse_type_with_records(ty, self.records.names()))
            .transpose()?;
        if let Some(ty) = &expected {
            scope.effects.annotation(ty);
        }
        let (source, temporary) = if !reference {
            let value = self.expr(scope, init, None, protected)?;
            value.ty.owned(false).map_err(|e| e.at(init.site))?;
            (Source::plain(value), true)
        } else if *readonly {
            self.reference_or_owned(scope, init, expected.as_ref(), protected)?
        } else {
            (self.reference_source(scope, init, protected, false)?, false)
        };
        let Source { value, entry } = source;
        if let Some(ty) = expected {
            if entry {
                return Err(borrow(
                    "辞書の要素全体を参照するときは auto& または const auto& を使ってください",
                )
                .at(init.site));
            }
            if value.ty != ty {
                return Err(borrow(format!(
                    "参照元の型は {ty} と一致させてください（実際は {}）",
                    value.ty
                ))
                .at(init.site));
            }
            if !readonly && value.readonly {
                return Err(
                    borrow("読み取り専用の値には const を付けた参照を使ってください").at(init.site),
                );
            }
        }

        if !reference && matches!(pattern, Pattern::Unpack(..)) {
            let owner = scope.fresh("unpack_source");
            let bindings = scope.unpack(pattern, &value.ty, &owner, *readonly)?;
            return Ok(format!("const auto& {owner} = {}; {bindings}", value.code));
        }
        let mut qualifier = if temporary {
            value.ty.cpp().ok_or_else(|| unsupported(&value.ty.name))?
        } else {
            "auto&".to_owned()
        };
        if *readonly {
            qualifier.insert_str(0, "const ");
        }
        let binding = Binding {
            records: &self.records,
            owner: (!temporary).then_some(&value),
            readonly: *readonly || (*reference && value.readonly),
            entry,
        };
        if matches!(pattern, Pattern::Name(..)) {
            return binding.declare(scope, pattern, &value.ty, &value.code, &qualifier);
        }
        let root = scope.fresh("ref_source");
        let children = binding.declare(scope, pattern, &value.ty, &root, "auto&")?;
        Ok(format!("{qualifier} {root} = {}; {children}", value.code))
    }

    pub(super) fn reference_loop(
        &mut self,
        scope: &mut Scope,
        n: &Statement<'_>,
        ctx: &mut Context,
    ) -> Result<Chunk> {
        let S::ReferenceFor {
            pattern,
            readonly,
            allow_temporary,
            annotation,
            source,
            body,
        } = &n.kind
        else {
            return Err(unsupported("reference loop"));
        };
        let (operand, temporary) = if *allow_temporary {
            self.reference_or_owned(scope, source, None, &ctx.protected)?
        } else {
            (
                self.reference_source(scope, source, &ctx.protected, false)?,
                false,
            )
        };
        let value = operand.value;
        let kind = value.ty.name.as_str();
        let mapped = dictionary(kind);
        let immutable = matches!(
            kind,
            "set" | "multiset" | "unordered_set" | "unordered_multiset"
        );
        if kind == "vec" && value.ty.args.first().is_some_and(|ty| ty.name == "bool") {
            return Err(borrow("vec<bool> の範囲forでは要素を参照に束縛できません").at(source.site));
        }
        if kind == "matrix" && !readonly && !value.readonly {
            return Err(borrow("行列の行を参照するときは const を付けてください").at(source.site));
        }
        if !mapped
            && !immutable
            && !matches!(
                kind,
                "array" | "vec" | "deque" | "list" | "string" | "matrix" | "Point"
            )
        {
            return Err(borrow("参照付きの範囲forには所有する配列・文字列・deque・list・set・dict・行列・Pointを指定してください").at(source.site));
        }
        let element = value.ty.loop_element()?;
        if let Some(annotation) = annotation {
            let at = match pattern {
                Pattern::Name(_, at)
                | Pattern::Tuple(_, at)
                | Pattern::Rest(at)
                | Pattern::Unpack(_, _, at) => *at,
            };
            if mapped {
                return Err(borrow(
                    "辞書の項目全体を参照するときは auto& または const auto& を使ってください",
                )
                .at(at));
            }
            let expected =
                parse_type_with_records(annotation, self.records.names()).map_err(|e| e.at(at))?;
            scope.effects.annotation(&expected);
            if expected != element {
                return Err(borrow(format!(
                    "参照する要素の型は {expected} と一致させてください（実際は {element}）"
                ))
                .at(at));
            }
            if !readonly && (value.readonly || immutable) {
                return Err(
                    borrow("読み取り専用の要素には const を付けた参照を使ってください").at(at),
                );
            }
        }
        let item = scope.fresh("ref_item");
        let qualifier = if *readonly { "const " } else { "" };
        let range = if temporary {
            let name = scope.fresh("ref_range");
            let ty = value.ty.cpp().ok_or_else(|| unsupported(kind))?;
            format!(
                "{qualifier}{ty} {name} = {}; {qualifier}auto& {item} : {name}",
                value.code
            )
        } else {
            format!("{qualifier}auto& {item} : {}", value.code)
        };
        scope.with_block(|scope| {
            // The element is a writable binding distinct from the range.
            // Protect the latter only while checking the body of this loop.
            let binding = Binding {
                records: &self.records,
                owner: None,
                readonly: *readonly || value.readonly || immutable,
                entry: mapped,
            };
            let aliases = binding.declare(scope, pattern, &element, &item, "auto&")?;
            let saved = ctx.protected.clone();
            if !temporary {
                ctx.protected.extend(value.origins);
            }
            ctx.loop_depth += 1;
            let checked = self.block(scope, body, ctx, false);
            ctx.loop_depth -= 1;
            ctx.protected = saved;
            let (code, _) = checked?;
            Ok(code.wrap(format!("for ({range}) {{\n{aliases}\n"), "\n}"))
        })
    }

    fn reference_or_owned(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        hint: Option<&Type>,
        protected: &BTreeSet<String>,
    ) -> Result<(Source, bool)> {
        let mut root = node;
        while matches!(root.kind, E::Member(_) | E::Index) {
            root = root
                .args
                .first()
                .ok_or_else(|| unsupported("reference source"))?;
        }
        if matches!(root.kind, E::Name(_) | E::Unary("*")) {
            return Ok((self.reference_source(scope, node, protected, false)?, false));
        }
        if let E::Call {
            name,
            method: false,
            ..
        } = node.kind
            && let Some(symbol) = scope.find(name)
            && symbol.ty.name == "matrix"
        {
            if symbol.ty.args[0].name != "bool" {
                return Ok((self.reference_source(scope, node, protected, false)?, false));
            }
            // The failed reference probe also sees the matrix name. A bool
            // proxy binds a const reference to a snapshot instead.
            scope.record_use(name, node.site);
        }
        if let (
            E::Invoke { .. }
            | E::Call {
                name: "at",
                method: true,
                ..
            },
            [base, ..],
        ) = (&node.kind, node.args.as_slice())
        {
            match self.reference_source(scope, base, protected, false) {
                Ok(source)
                    if source.value.ty.name == "matrix"
                        && source.value.ty.args[0].name != "bool" =>
                {
                    let cell = self.matrix_cell(scope, node, source.value, protected, true)?;
                    self.record(node, &cell);
                    return Ok((Source::plain(cell), false));
                }
                Err(err) if err.code != "KUMA_BORROW" => return Err(err),
                _ => {}
            }
        }
        let value = if matches!(node.kind, E::Member(_) | E::Index) {
            self.temporary_projection(scope, node, protected, false, Projection::Bind)?
        } else {
            self.expr(scope, node, hint, protected)?
        };
        owned_source(value, node.site)
    }

    // Only a direct dereference or its immediate member is a writable
    // iterator target. Nested reads keep the normal materialized value.
    pub(super) fn update_operand(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (base, member) = match (&node.kind, node.args.as_slice()) {
            (E::Member(name), [owner]) => (owner, Some(*name)),
            _ => (node, None),
        };
        let (E::Unary("*"), [operand]) = (&base.kind, base.args.as_slice()) else {
            return self.temporary_projection(scope, node, protected, true, Projection::Update);
        };
        let position = self.iterator_operand(scope, operand, protected)?;
        let Source { value, entry } =
            element(scope, position, operand.site, node.site, Projection::Update)
                .map_err(|e| e.at(base.site))?;
        if entry && member != Some("second") {
            return Err(borrow(
                "辞書のイテレータは組を分割して束縛するか、.second で値を指定してください",
            )
            .at(node.site));
        }
        self.record(base, &value);
        let Some(name) = member else { return Ok(value) };
        let field = self
            .member_at(
                scope,
                &resolved(base.site, value),
                name,
                protected,
                node.site,
            )
            .map_err(|e| e.at(node.site))?;
        self.record(node, &field);
        Ok(field)
    }

    // A temporary checked position can still yield a stable element. Keep
    // that reference through further member access, but preserve ordinary
    // value semantics for subscripts of temporary vectors and tuples.
    fn temporary_projection(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow_iterator: bool,
        access: Projection,
    ) -> Result<Value> {
        let value = match (&node.kind, node.args.as_slice()) {
            // Preserve the key/value mutability of named dictionary entries.
            (E::Member(_) | E::Index, [base, ..])
                if access == Projection::Update
                    && matches!(base.kind,E::Name(key) if scope.find(key).is_some_and(|s| s.dictionary_entry)) =>
            {
                return self.expr(scope, node, None, protected);
            }
            (E::Index, [base, index]) => {
                let owner = self.temporary_projection(scope, base, protected, true, access)?;
                self.subscript(
                    scope,
                    &resolved(base.site, owner),
                    index,
                    protected,
                    node.site,
                    access,
                )
                .map_err(|e| e.at(node.site))?
                .value
            }
            (E::Member(name), [base]) => {
                let owner = self.temporary_projection(scope, base, protected, false, access)?;
                self.member_at(
                    scope,
                    &resolved(base.site, owner),
                    name,
                    protected,
                    node.site,
                )
                .map_err(|e| e.at(node.site))?
            }
            _ if allow_iterator => return self.iterator_operand(scope, node, protected),
            _ => return self.expr(scope, node, None, protected),
        };
        self.record(node, &value);
        Ok(value)
    }

    pub(super) fn arrow_reference(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        Ok(self.reference_source(scope, node, protected, false)?.value)
    }

    // These aliases live on the iteration-local copy. They share neither
    // storage nor iterator protection with the container being traversed.
    pub(super) fn copied_loop_bindings(
        &self,
        scope: &mut Scope,
        pattern: &Pattern<'_>,
        ty: &Type,
        item: &str,
        readonly: bool,
    ) -> Result<String> {
        if ty.name == "window_row"
            && let Pattern::Tuple(_, site) = pattern
        {
            return Err(Diagnostic::new(
                "windows の行を分けるには for (x, y) in a.windows(k) を使ってください",
            )
            .at(*site));
        }
        Binding {
            owner: None,
            entry: false,
            readonly,
            records: &self.records,
        }
        .declare(scope, pattern, ty, item, "auto&")
    }

    pub(super) fn bind_arrow_reference(
        &self,
        scope: &mut Scope,
        pattern: &Pattern<'_>,
        value: &Value,
        code: &str,
    ) -> Result<String> {
        Binding {
            owner: Some(value),
            entry: false,
            readonly: value.readonly,
            records: &self.records,
        }
        .declare(scope, pattern, &value.ty, code, "auto&")
    }

    fn reference_source(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow_iterator: bool,
    ) -> Result<Source> {
        let source = self
            .reference_path(scope, node, protected, allow_iterator)
            .map_err(|e| e.at(node.site))?;
        if !source.value.lvalue && !(allow_iterator && source.value.ty.is_iterator()) {
            return Err(borrow(
                "ref の参照元には実体のある変数・要素・フィールドを指定してください",
            )
            .at(node.site));
        }
        if matches!(
            node.kind,
            E::Index | E::Member(_) | E::Unary("*") | E::Call { .. } | E::Invoke { .. }
        ) {
            self.record(node, &source.value);
        }
        Ok(source)
    }

    fn reference_path(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        protected: &BTreeSet<String>,
        allow_iterator: bool,
    ) -> Result<Source> {
        match (&node.kind, node.args.as_slice()) {
            (
                E::Call {
                    name,
                    method: false,
                    ..
                },
                _,
            ) if scope.find(name).is_some_and(|s| s.ty.name == "matrix") => {
                scope.record_use(name, node.site);
                let owner = Value::name(scope, name)?;
                self.matrix_cell(scope, node, owner, protected, true)
                    .map(Source::plain)
            }
            (E::Name(name), []) => {
                if scope.find(name).is_some_and(|s| s.dictionary_entry) {
                    scope.record_use(name, node.site);
                    let sym = scope.lookup(name)?;
                    let value = Value {
                        lvalue: true,
                        readonly: sym.readonly,
                        origins: sym.origins.clone(),
                        iterator_owner: sym.iterator_owner.clone(),
                        ..Value::new(&sym.code, sym.ty.clone())
                    };
                    self.record(node, &value);
                    return Ok(Source { value, entry: true });
                }
                let value = if allow_iterator {
                    self.iterator_operand(scope, node, protected)?
                } else {
                    self.expr(scope, node, None, protected)?
                };
                Ok(Source::plain(value))
            }
            (E::Unary("*"), [operand]) => {
                let position = self.iterator_operand(scope, operand, protected)?;
                element(scope, position, operand.site, node.site, Projection::Bind)
            }
            (
                E::Invoke { .. }
                | E::Call {
                    name: "at",
                    method: true,
                    ..
                },
                [base, ..],
            ) => {
                let owner = self.reference_source(scope, base, protected, false)?;
                if owner.value.ty.name == "matrix" {
                    return self
                        .matrix_cell(scope, node, owner.value, protected, true)
                        .map(Source::plain);
                }
                Err(borrow("ref の .at() には行列を指定してください"))
            }
            (E::Member(name), [base]) => {
                let Source { value, entry } =
                    if let (E::Unary("*"), [operand]) = (&base.kind, base.args.as_slice()) {
                        let position = self.iterator_operand(scope, operand, protected)?;
                        let source =
                            element(scope, position, operand.site, node.site, Projection::Bind)
                                .map_err(|e| e.at(base.site))?;
                        self.record(base, &source.value);
                        source
                    } else {
                        self.reference_source(scope, base, protected, false)?
                    };
                if !value.ty.name.starts_with("record:")
                    && !matches!(value.ty.name.as_str(), "tuple" | "pair")
                    && !matches!(base.kind, E::Unary("*"))
                {
                    return Err(borrow(
                        "ref のフィールド指定には構造体・pair・tupleを使ってください",
                    ));
                }
                if entry
                    && matches!(base.kind, E::Unary("*"))
                    && !matches!(*name, "first" | "second")
                {
                    return Err(borrow(
                        "辞書のイテレータは組を分割して束縛するか、.second で値を指定してください",
                    ));
                }
                if value.ty.is_numeric() || matches!(value.ty.name.as_str(), "bool" | "char") {
                    return Err(Diagnostic::new(format!(
                        "構造体のフィールドがありません: {name}"
                    )));
                }
                let mut field = self.member_at(
                    scope,
                    &resolved(base.site, value),
                    name,
                    protected,
                    node.site,
                )?;
                field.readonly |= entry && *name == "first";
                Ok(Source::plain(field))
            }
            (E::Index, [base, index]) => {
                let Source { value, entry } =
                    self.reference_source(scope, base, protected, true)?;
                let kind = value.ty.name.as_str();
                if matches!(kind, "pair" | "tuple") {
                    let offset = self.expr(scope, index, None, protected)?;
                    let mut field = value.tuple_index(scope, &offset, true)?;
                    field.readonly |= entry && offset.integer == Some(0);
                    return Ok(Source::plain(field));
                }
                if value.ty.is_iterator() {
                    return self
                        .position_subscript(
                            scope,
                            node.site,
                            value,
                            index,
                            protected,
                            Projection::Bind,
                        )
                        .map(Source::plain);
                }
                if !matches!(kind, "array" | "vec" | "deque" | "Point" | "matrix") {
                    return Err(borrow(
                        "ref の添字指定には配列・固定長配列・deque・pair・tuple・Point・matrixを使ってください",
                    ));
                }
                if kind == "vec" && value.ty.args.first().is_some_and(|ty| ty.name == "bool") {
                    return Err(borrow("vec<bool> の要素は参照に束縛できません"));
                }
                let parent = if matches!(kind, "vec" | "deque" | "matrix") {
                    Some(value.iterator_origin())
                } else {
                    value.iterator_owner.clone()
                };
                let storage = if kind == "matrix" {
                    let row = Type::new("vec", value.ty.args);
                    Value {
                        code: format!("::std::as_const({}).values", value.code),
                        ty: Type::new("vec", vec![row]),
                        readonly: true,
                        ..value
                    }
                } else {
                    value
                };
                let mut field = self
                    .subscript(
                        scope,
                        &resolved(base.site, storage),
                        index,
                        protected,
                        node.site,
                        Projection::Bind,
                    )?
                    .value;
                field.iterator_owner = parent;
                Ok(Source::plain(field))
            }
            _ => {
                if allow_iterator {
                    let value = self.iterator_operand(scope, node, protected)?;
                    if value.ty.is_iterator() {
                        return Ok(Source::plain(value));
                    }
                }
                Err(borrow(
                    "ref の参照元には宣言済み変数か、そこからたどる要素・フィールドを指定してください",
                ))
            }
        }
    }

    pub(super) fn position_subscript(
        &mut self,
        scope: &mut Scope,
        site: Location,
        position: Value,
        index: &Expr<'_>,
        protected: &BTreeSet<String>,
        access: Projection,
    ) -> Result<Value> {
        // Evaluate the displacement as an ordinary expression before performing
        // iterator arithmetic. It cannot itself yield an escaping iterator.
        let mut guarded = protected.clone();
        guarded.extend(position.origins.iter().cloned());
        let offset = self.expr(scope, index, None, &guarded)?;
        let shifted = Expr {
            site,
            kind: E::Binary("+"),
            args: vec![resolved(site, position), resolved(index.site, offset)],
        };
        let position = self.iterator_binary(scope, &shifted, protected, true)?;
        if access == Projection::Read {
            super::iterator::read_position(position, site)
        } else {
            element(scope, position, site, site, access).map(|source| source.value)
        }
    }
}

fn owned_source(value: Value, site: Location) -> Result<(Source, bool)> {
    value.ty.owned(false).map_err(|e| e.at(site))?;
    let temporary = !value.lvalue;
    if !temporary && value.iterator_owner.is_none() {
        return Err(borrow("参照には固定した参照元か所有する一時値を指定してください").at(site));
    }
    Ok((Source::plain(value), temporary))
}

fn dictionary(kind: &str) -> bool {
    matches!(
        kind,
        "dict" | "multimap" | "unordered_map" | "unordered_multimap"
    )
}

fn element(
    scope: &mut Scope,
    position: Value,
    site: Location,
    target: Location,
    access: Projection,
) -> Result<Source> {
    if !position.ty.is_iterator() {
        return Err(Diagnostic::new(
            "* の逆参照にはイテレータを指定してください",
        ));
    }
    let container = &position.ty.args[0];
    let ty = container.loop_element().map_err(|e| e.at(site))?;
    ty.owned(false)?;
    if access == Projection::Bind && container.name == "vec" && ty.name == "bool" {
        return Err(borrow("vec<bool> のイテレータ要素は参照変数に束縛できません").at(target));
    }
    let entry = dictionary(&container.name);
    scope.effects.add("ITERATOR_REFERENCE");
    Ok(Source {
        value: Value {
            lvalue: true,
            readonly: position.ty.name.starts_with("const_"),
            origins: position.origins,
            iterator_owner: position.iterator_owner,
            ..Value::new(format!("({}).element()", position.code), ty)
        },
        entry,
    })
}

#[derive(Clone, Copy)]
struct Binding<'a> {
    records: &'a super::records::Records<'a>,
    owner: Option<&'a Value>,
    readonly: bool,
    entry: bool,
}

impl Binding<'_> {
    /// Unlike by-value loop patterns, aliases replace their fresh origin.
    /// Install leaves from left to right so a late failure preserves the trace
    /// of the already bound names without introducing the remaining ones.
    fn declare(
        self,
        scope: &mut Scope,
        pattern: &Pattern<'_>,
        ty: &Type,
        code: &str,
        qualifier: &str,
    ) -> Result<String> {
        match pattern {
            Pattern::Rest(at) | Pattern::Unpack(_, _, at) => {
                Err(unsupported("rest reference").at(*at))
            }
            Pattern::Name(name, at) => scope.at_site(*at, |scope| {
                let position = self.owner.and_then(|owner| owner.iterator_owner.clone());
                let sym = scope
                    .bind_reference(name, ty.clone(), position)
                    .map_err(|e| e.at(*at))?;
                sym.readonly = self.readonly;
                sym.dictionary_entry = self.entry;
                if let Some(owner) = self.owner {
                    sym.origins.clone_from(&owner.origins);
                }
                Ok(format!("{qualifier} {} = {code};", sym.code))
            }),
            Pattern::Tuple(children, at) => {
                if let Some(name) = ty.name.strip_prefix("record:") {
                    let record = self.records.get(name)?;
                    if record.fields.len() != children.len() {
                        return Err(
                            borrow("分割束縛は要素・フィールドの数と形に揃えてください").at(*at)
                        );
                    }
                    let mut lines = Vec::new();
                    for (child, field) in children.iter().zip(&record.fields) {
                        let access = format!("({code}).{}", field.cpp);
                        lines.push(self.declare(scope, child, &field.ty, &access, "auto&")?);
                    }
                    return Ok(lines.join(" "));
                }
                let fields = match (ty.name.as_str(), ty.args.as_slice()) {
                    ("array", [ty, size])
                        if size.name.parse::<usize>().ok() == Some(children.len()) =>
                    {
                        vec![ty.clone(); children.len()]
                    }
                    _ => ty.binding_fields(),
                };
                if fields.len() != children.len() {
                    return Err(
                        borrow("分割束縛は要素・フィールドの数と形に揃えてください").at(*at)
                    );
                }
                let mut lines = Vec::with_capacity(children.len());
                for (i, (child, field)) in children.iter().zip(fields).enumerate() {
                    let access = if ty.name == "Point" {
                        format!("({code})[{i}]")
                    } else {
                        format!("std::get<{i}>({code})")
                    };
                    let part = Self {
                        readonly: self.readonly || (self.entry && i == 0),
                        entry: false,
                        ..self
                    };
                    lines.push(part.declare(scope, child, &field, &access, "auto&")?);
                }
                Ok(lines.join(" "))
            }
        }
    }
}
