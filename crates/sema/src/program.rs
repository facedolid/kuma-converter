//! Borrowed syntax accepted by the semantic checker. The syntax adapter keeps
//! source spellings until the corresponding expression is actually checked.
use crate::{Location, binding::Pattern};

#[derive(Debug)]
pub struct Expr<'a> {
    pub site: Location,
    pub kind: ExprKind<'a>,
    pub args: Vec<Expr<'a>>,
}

/// A checked snapshot internal to a rewrite. External AST producers cannot
/// supply arbitrary generated text as a resolved expression.
#[derive(Debug)]
pub struct Resolved(pub(crate) Box<crate::value::Value>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Collection {
    Vector,
    Set,
    Dict,
}

/// A comprehension retains clause order and the keyword locations.
/// Each source is checked before introducing its pattern.
#[derive(Debug)]
pub enum Clause<'a> {
    For {
        site: Location,
        pattern: Pattern<'a>,
        source: Expr<'a>,
    },
    If {
        site: Location,
        condition: Expr<'a>,
    },
}

#[derive(Debug)]
pub enum ExprKind<'a> {
    Literal {
        ty: &'a str,
        raw: &'a str,
    },
    Interpolated(crate::literal::Interpolation<'a>),
    Name(&'a str),
    AclVectorList,
    Acl {
        name: &'a str,
        types: Vec<&'a str>,
    },
    StandardInit {
        ty: &'a str,
        braced: bool,
    },
    Standard(&'a str),
    StandardTemplate {
        name: &'a str,
        types: Vec<&'a str>,
    },
    /// Invocation of a computed value. The first operand is the callee.
    Invoke {
        named: bool,
    },
    /// Preserve the delimiter until the expected type is known, including
    /// direct initializers nested in records or other containers.
    DirectInit {
        braced: bool,
    },
    DefaultInit,
    /// A println statement that can instead reference a local value.
    ContextualPrintln {
        bound: Box<Expr<'a>>,
        parenthesized: bool,
    },
    Native(Option<&'a str>),
    NativeInteger(&'a kuma_syntax::cpp23::Fragment),
    /// Original argument spellings, in source order, for the LOCAL diagnostic.
    Trace(Vec<&'a str>),
    ExceptionValue(&'a str),
    ScalarUpdate {
        decrement: bool,
        postfix: bool,
    },
    Unary(&'a str),
    Binary(&'a str),
    /// One operator and diagnostic location for each adjacent pair.
    CompareChain(Vec<(&'a str, Location)>),
    Index,
    /// Present start, stop and step operands follow the receiver in order.
    Slice([bool; 3]),
    RangeSum {
        edges: Vec<bool>,
        method: bool,
        kwargs: bool,
    },
    Resolved(Resolved),
    Conditional,
    Array,
    ArraySpread,
    DictSpread,
    SpreadElement,
    SpreadEntry,
    Comprehension {
        collection: Collection,
        clauses: Vec<Clause<'a>>,
    },
    Tuple,
    Member(&'a str),
    Lambda {
        params: Vec<&'a str>,
    },
    TypedLambda {
        params: Vec<(&'a str, Option<&'a str>)>,
    },
    /// A block arrow has no expression operands. Its statements retain
    /// their original locations, including returns nested inside branches.
    BlockLambda {
        params: Vec<(&'a str, Option<&'a str>)>,
        body: Vec<Statement<'a>>,
    },
    /// Patterns are indexed by argument slot. A destructured slot has an
    /// empty parameter name and carries its own reference flag. An expression
    /// body stays in args[0], as for an ordinary expression arrow.
    PatternLambda {
        params: Vec<(&'a str, Option<&'a str>)>,
        patterns: Vec<Option<(Pattern<'a>, bool)>>,
        body: Option<Vec<Statement<'a>>>,
    },
    Call {
        name: &'a str,
        method: bool,
        types: Vec<&'a str>,
    },
    /// Keep named arguments apart from positional arguments for APIs that
    /// validate names and arity before evaluating any operands.
    KeywordCall {
        name: &'a str,
        method: bool,
        keywords: Vec<(&'a str, Expr<'a>)>,
    },
    CallSpread {
        name: &'a str,
        callee: Location,
        keywords: Vec<(&'a str, Expr<'a>)>,
    },
    /// Keep both type arguments and source-ordered options for line/EOF input.
    InputOptions {
        types: Vec<&'a str>,
        keywords: Vec<(&'a str, Expr<'a>)>,
    },
    /// For typed calls with options, the keyword names describe the final
    /// operands in args. Capture analysis therefore sees every argument.
    TypedOptions {
        name: &'a str,
        method: bool,
        types: Vec<&'a str>,
        keywords: Vec<&'a str>,
    },
    Unsupported(&'a str),
}

impl<'a> Expr<'a> {
    pub(crate) fn arrow(&self) -> Option<Vec<(&'a str, Option<&'a str>)>> {
        match &self.kind {
            ExprKind::Lambda { params } => Some(params.iter().map(|name| (*name, None)).collect()),
            ExprKind::TypedLambda { params }
            | ExprKind::BlockLambda { params, .. }
            | ExprKind::PatternLambda { params, .. } => Some(params.clone()),
            _ => None,
        }
    }

    /// Names visible inside the arrow, in binding order. A destructured
    /// parameter contributes one slot to arrow(), but several names here.
    pub(crate) fn arrow_names(&self) -> Vec<&'a str> {
        fn append<'a>(pattern: &Pattern<'a>, names: &mut Vec<&'a str>) {
            match pattern {
                Pattern::Name(name, _) => names.push(name),
                Pattern::Tuple(fields, _) | Pattern::Unpack(fields, _, _) => {
                    for field in fields {
                        append(field, names);
                    }
                }
                Pattern::Rest(_) => {}
            }
        }
        match &self.kind {
            ExprKind::Lambda { params } => params.clone(),
            ExprKind::TypedLambda { params } | ExprKind::BlockLambda { params, .. } => {
                params.iter().map(|p| p.0).collect()
            }
            ExprKind::PatternLambda {
                params, patterns, ..
            } => {
                let mut names = Vec::with_capacity(params.len());
                for ((name, _), pattern) in params.iter().zip(patterns) {
                    match pattern {
                        Some((binding, _)) => append(binding, &mut names),
                        None => names.push(name),
                    }
                }
                names
            }
            _ => Vec::new(),
        }
    }

    pub(crate) fn is_print_call(&self) -> bool {
        matches!(
            self.kind,
            ExprKind::Call {
                name: "print",
                method: false,
                ..
            } | ExprKind::KeywordCall {
                name: "print",
                method: false,
                ..
            }
        )
    }

    pub(crate) fn is_arrow(&self) -> bool {
        matches!(
            self.kind,
            ExprKind::Lambda { .. }
                | ExprKind::TypedLambda { .. }
                | ExprKind::BlockLambda { .. }
                | ExprKind::PatternLambda { .. }
        )
    }

    /// The conservative proof used by pipelines.py for print borrowing.
    pub fn pure(&self) -> bool {
        !matches!(
            self.kind,
            ExprKind::Binary("**")
                | ExprKind::CompareChain(_)
                | ExprKind::ScalarUpdate { .. }
                | ExprKind::ExceptionValue(_)
                | ExprKind::ArraySpread
                | ExprKind::DictSpread
                | ExprKind::SpreadElement
                | ExprKind::SpreadEntry
                | ExprKind::Comprehension { .. }
                | ExprKind::Lambda { .. }
                | ExprKind::TypedLambda { .. }
                | ExprKind::BlockLambda { .. }
                | ExprKind::PatternLambda { .. }
                | ExprKind::RangeSum { .. }
                | ExprKind::Resolved(_)
                | ExprKind::Interpolated(_)
                | ExprKind::Index
                | ExprKind::Slice(_)
                | ExprKind::Native(_)
                | ExprKind::NativeInteger(_)
                | ExprKind::Trace(_)
                | ExprKind::Invoke { .. }
                | ExprKind::DirectInit { .. }
                | ExprKind::DefaultInit
                | ExprKind::ContextualPrintln { .. }
                | ExprKind::Acl { .. }
                | ExprKind::AclVectorList
                | ExprKind::StandardInit { .. }
                | ExprKind::Standard(_)
                | ExprKind::StandardTemplate { .. }
                | ExprKind::Call { .. }
                | ExprKind::KeywordCall { .. }
                | ExprKind::TypedOptions { .. }
                | ExprKind::CallSpread { .. }
                | ExprKind::InputOptions { .. }
                | ExprKind::Unsupported(_)
        ) && self.args.iter().all(Self::pure)
    }
}

#[derive(Debug)]
pub struct Statement<'a> {
    pub site: Location,
    pub kind: StatementKind<'a>,
}

#[derive(Debug)]
pub struct SwitchLabel<'a> {
    pub site: Location,
    pub operand: Option<Expr<'a>>,
    pub body: Vec<Statement<'a>>,
}

#[derive(Debug)]
pub struct Handler<'a> {
    pub ty: Option<(&'a str, Location)>,
    pub name: Option<(&'a str, Location)>,
    pub readonly: bool,
    pub reference: bool,
    pub body: Vec<Statement<'a>>,
}

#[derive(Debug)]
pub enum StatementKind<'a> {
    Cpp23 {
        part: &'a kuma_syntax::cpp23::Fragment,
        args: Vec<Expr<'a>>,
        body: Vec<Statement<'a>>,
        otherwise: Vec<Statement<'a>>,
    },
    Record {
        name: &'a str,
        fields: Vec<(Location, &'a str, Vec<&'a str>)>,
    },
    Function {
        name: &'a str,
        params: Vec<(&'a str, &'a str)>,
        result: Option<&'a str>,
        fn_syntax: bool,
        body: Vec<Statement<'a>>,
    },
    Main(Vec<Statement<'a>>),
    Reference {
        structured: bool,
        pattern: Pattern<'a>,
        annotation: Option<&'a str>,
        reference: bool,
        readonly: bool,
        init: Expr<'a>,
    },
    /// Multiple declarations with a shared type, in the surrounding scope.
    DeclareGroup(Vec<Statement<'a>>),
    /// Independently typed initializers share only the control statement's scope.
    ControlInitializers(Vec<Statement<'a>>),
    Declare {
        names: Vec<&'a str>,
        annotation: Option<&'a str>,
        readonly: bool,
        init: Expr<'a>,
    },
    Assign {
        name: &'a str,
        op: &'a str,
        rhs: Expr<'a>,
    },
    AssignTarget {
        lhs: Expr<'a>,
        op: &'a str,
        operator: Location,
        rhs: Expr<'a>,
    },
    Read {
        targets: Vec<Expr<'a>>,
        index1: bool,
    },
    Write(Vec<Expr<'a>>),
    Expression(Expr<'a>),
    EntryReturn(Option<Expr<'a>>),
    Return {
        value: Option<Expr<'a>>,
        direct_input: bool,
    },
    If {
        initializer: Option<Box<Statement<'a>>>,
        test: Expr<'a>,
        body: Vec<Statement<'a>>,
        otherwise: Vec<Statement<'a>>,
    },
    While {
        post_test: bool,
        initializer: Option<Box<Statement<'a>>>,
        test: Expr<'a>,
        body: Vec<Statement<'a>>,
    },
    CountedFor {
        initializers: Vec<Statement<'a>>,
        condition_declaration: Option<Box<Statement<'a>>>,
        test: Option<Expr<'a>>,
        updates: Vec<Statement<'a>>,
        body: Vec<Statement<'a>>,
    },
    Rep {
        name: &'a str,
        count: Expr<'a>,
        body: Vec<Statement<'a>>,
    },
    ReferenceFor {
        pattern: Pattern<'a>,
        readonly: bool,
        allow_temporary: bool,
        annotation: Option<&'a str>,
        source: Expr<'a>,
        body: Vec<Statement<'a>>,
    },
    For {
        pattern: Pattern<'a>,
        structured: bool,
        readonly: bool,
        annotation: Option<&'a str>,
        source: Expr<'a>,
        body: Vec<Statement<'a>>,
    },
    Throw(Option<Expr<'a>>),
    Try {
        body: Vec<Statement<'a>>,
        handlers: Vec<Handler<'a>>,
        cleanup: Option<(Location, Vec<Statement<'a>>)>,
    },
    Switch {
        initializer: Option<Box<Statement<'a>>>,
        subject: Expr<'a>,
        labels: Vec<SwitchLabel<'a>>,
    },
    CaseBlock(Vec<Statement<'a>>),
    Break,
    Continue,
    Unsupported(&'a str),
}
