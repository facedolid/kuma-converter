//! Local, non-escaping arrows. Names resolve in the definition environment.
//! Each call specializes the body afresh, sharing counters and runtime effects.
use super::{Checker, Context, Result, capture};
use crate::{
    Diagnostic, Location, Type,
    binding::Pattern,
    call,
    functions::{Mode, Parameter, Signature},
    infer::{self, Context as Conversion},
    program::{Expr, ExprKind as E},
    scope::{RESERVED, Scope, Symbol},
    value::{Value, unsupported},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Clone)]
pub(super) struct Closure<'a> {
    pub(super) node: &'a Expr<'a>,
    pub(super) captures: BTreeMap<String, Symbol>,
    pub(super) capture_order: Vec<String>,
    pub(super) annotations: Vec<Option<Parameter>>,
    expected_result: Option<Type>,
    pub(super) capture_list: Option<String>,
}

impl<'a> Closure<'a> {
    // The result constraint belongs to this specialization, never the
    // binding. A later call through the same alias must infer independently.
    pub(super) fn with_result(mut self: Arc<Self>, ty: &Type) -> Arc<Self> {
        Arc::make_mut(&mut self).expected_result = Some(ty.clone());
        self
    }

    fn pattern(&self, i: usize) -> Option<&'a (Pattern<'a>, bool)> {
        match &self.node.kind {
            E::PatternLambda { patterns, .. } => patterns.get(i)?.as_ref(),
            _ => None,
        }
    }
    fn is_ref(&self, i: usize) -> bool {
        self.pattern(i).is_some_and(|(_, by_ref)| *by_ref)
    }
}

#[derive(Default)]
pub(super) struct Closures<'a> {
    pub(super) sources: BTreeMap<(usize, usize), &'a Expr<'a>>,
    // Keys are fresh symbol IDs, never source spellings. Shadowed names
    // therefore cannot redirect a previously captured call.
    pub(super) named: BTreeMap<String, &'a str>,
    bindings: BTreeMap<String, Arc<Closure<'a>>>,
    active: BTreeSet<(usize, usize)>,
    expansions: usize,
}

impl<'a> Closures<'a> {
    pub(super) fn get(&self, code: &str) -> Option<Arc<Closure<'a>>> {
        self.bindings.get(code).cloned()
    }
}

// flat_map consumes a returned range before it can escape the callback.
// Keep this permission on the call, never on the reusable closure.
#[derive(Clone, Copy, Default)]
struct CallbackMode {
    observe_from: Option<usize>,
    observe_to: Option<usize>,
    allow_range: bool,
}
impl CallbackMode {
    fn validate(self, ty: &Type) -> Result<()> {
        if self.allow_range && ty.name == "range" {
            Ok(())
        } else {
            ty.owned(true)
        }
    }
}

struct Actual<'a> {
    param: Parameter,
    value: Value,
    direct: bool,
    callable: Option<Arc<Closure<'a>>>,
}

impl<'a> Checker<'a> {
    pub(super) fn is_local_arrow(&self, scope: &Scope, node: &Expr<'_>) -> bool {
        node.is_arrow()
            || matches!(node.kind,E::Name(name) if scope.find(name).is_some_and(|s| self.closures.bindings.contains_key(&s.code)))
    }

    pub(super) fn validate_arrow(
        &self,
        scope: &mut Scope,
        expr: &Expr<'_>,
    ) -> Result<Arc<Closure<'a>>> {
        let node = *self
            .closures
            .sources
            .get(&(expr.site.line, expr.site.column))
            .ok_or_else(|| unsupported("arrow source").at(expr.site))?;
        let params = node.arrow().ok_or_else(|| unsupported("arrow signature"))?;
        let names = node.arrow_names();
        if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
            return Err(Diagnostic::new("アロー関数の引数名が重複しています").at(node.site));
        }
        for name in &names {
            if RESERVED.binary_search(name).is_ok() || name.starts_with("kuma_gen_") {
                return Err(
                    Diagnostic::new(format!("引数名 {name} は予約されています")).at(node.site)
                );
            }
        }
        let mut annotations = Vec::new();
        for (name, ty) in params {
            let p = ty
                .map(|s| Parameter::parse_with_records(name, s, self.records.names()))
                .transpose()
                .map_err(|e| e.at(node.site))?;
            if let Some(ref p) = p {
                scope.effects.annotation(&p.ty);
            }
            annotations.push(p);
        }
        let (captures, capture_order) =
            capture::ordered_captures(scope, node, self.records.names())?;
        Ok(Arc::new(Closure {
            node,
            captures,
            capture_order,
            annotations,
            expected_result: None,
            capture_list: None,
        }))
    }

    pub(super) fn local_value(
        &self,
        scope: &mut Scope,
        expr: &Expr<'_>,
        value: &Value,
    ) -> Result<Arc<Closure<'a>>> {
        if expr.is_arrow() {
            self.validate_arrow(scope, expr)
        } else {
            self.closures
                .get(&value.code)
                .ok_or_else(|| Diagnostic::new("渡せるのはローカルアローだけです").at(expr.site))
        }
    }

    pub(super) fn bind_arrow(
        &mut self,
        scope: &mut Scope,
        name: &str,
        expr: &Expr<'_>,
        value: &Value,
    ) -> Result<String> {
        let alias = self.closures.named.get(&value.code).copied();
        let closure = if alias.is_none() {
            Some(self.local_value(scope, expr, value)?)
        } else {
            None
        };
        let code = scope.bind(name, Type::named("function"))?.code.clone();
        if let Some(function) = alias {
            self.closures.named.insert(code, function);
        } else if let Some(closure) = closure {
            self.closures.bindings.insert(code, closure);
        }
        Ok(format!("; // Local non-escaping arrow binding: {name}"))
    }

    pub(super) fn invoke_closure(
        &mut self,
        scope: &mut Scope,
        site: Location,
        args: &[Expr<'_>],
        closure: Arc<Closure<'a>>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let mut callables = BTreeMap::new();
        let values = call::checked_arguments(
            scope,
            closure
                .annotations
                .iter()
                .enumerate()
                .map(|(i, ty)| (ty.as_ref(), closure.is_ref(i))),
            args.len(),
            site,
            protected,
            |scope, i, hint, guarded| {
                let arg = &args[i];
                let value = if closure.is_ref(i) {
                    self.arrow_reference(scope, arg, guarded)?
                } else {
                    self.expr(scope, arg, hint, guarded)?
                };
                if hint.is_none() && value.ty.name == "function" {
                    let f = self.local_value(scope, arg, &value)?;
                    if f.annotations.iter().any(Option::is_some) {
                        return Err(Diagnostic::new("型注釈付きのアローは引数として渡せません")
                            .at(arg.site));
                    }
                    callables.insert(i, f);
                }
                Ok(call::Argument {
                    value,
                    location: arg.site,
                    is_name: matches!(arg.kind, E::Name(_)),
                })
            },
        )?;
        let mut guarded = protected.clone();
        let mut actuals = Vec::new();
        for (i, (name, _)) in closure.node.arrow().unwrap().iter().enumerate() {
            let value = &values[i];
            let param = closure.annotations[i].clone().unwrap_or_else(|| Parameter {
                name: (*name).into(),
                ty: value.ty.clone(),
                mode: if closure.is_ref(i) {
                    call::reference_mode(value)
                } else {
                    Mode::Value
                },
            });
            if param.mode == Mode::Const {
                guarded.extend(value.origins.iter().cloned());
            }
            actuals.push(Actual {
                param,
                value: value.clone(),
                direct: true,
                callable: callables.remove(&i),
            });
        }
        let (code, result) = self.lower_arrow(
            scope,
            &closure,
            &actuals,
            &guarded,
            CallbackMode::default(),
            None,
        )?;
        let signature = Signature {
            code,
            result: Some(result),
            params: actuals.into_iter().map(|x| x.param).collect(),
        };
        call::emit(scope, &signature, values, site)
    }

    pub(super) fn arrow_callback(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        elements: &[Type],
        protected: &BTreeSet<String>,
        observe: bool,
    ) -> Result<(String, Type)> {
        let closure = self.local_callback(scope, callback, protected)?;
        self.apply_callback(scope, &closure, elements, protected, observe.then_some(0))
    }

    pub(super) fn local_callback(
        &mut self,
        scope: &mut Scope,
        callback: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Arc<Closure<'a>>> {
        if callback.is_arrow() {
            let c = self.validate_arrow(scope, callback)?;
            self.record(callback, &Value::new("", Type::named("function")));
            Ok(c)
        } else {
            let value = self.expr(scope, callback, None, protected)?;
            self.local_value(scope, callback, &value)
        }
    }

    /// Some adapters borrow every item. Window folds keep the accumulator
    /// writable and observe only the coordinates that follow it.
    pub(super) fn apply_callback(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        elements: &[Type],
        protected: &BTreeSet<String>,
        observe_from: Option<usize>,
    ) -> Result<(String, Type)> {
        self.specialize_callback(
            scope,
            closure,
            elements,
            protected,
            CallbackMode {
                observe_from,
                observe_to: None,
                allow_range: false,
            },
        )
    }

    /// A right fold borrows its first parameter and owns its accumulator.
    pub(super) fn apply_right_callback(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        elements: &[Type],
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        self.specialize_callback(
            scope,
            closure,
            elements,
            protected,
            CallbackMode {
                observe_from: Some(0),
                observe_to: Some(1),
                allow_range: false,
            },
        )
    }

    /// Mutable for_each receives a fresh alias of the current element.
    /// Keep its origin separate from the protected collection.
    pub(super) fn mutable_callback(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        value: Value,
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        let [Some(param)] = closure.annotations.as_slice() else {
            return Err(unsupported("mutable callback parameter"));
        };
        let actual = Actual {
            param: param.clone(),
            value,
            direct: true,
            callable: None,
        };
        self.lower_arrow(
            scope,
            closure,
            &[actual],
            protected,
            CallbackMode::default(),
            None,
        )
    }

    pub(super) fn apply_flat_callback(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        elements: &[Type],
        protected: &BTreeSet<String>,
    ) -> Result<(String, Type)> {
        self.specialize_callback(
            scope,
            closure,
            elements,
            protected,
            CallbackMode {
                observe_from: Some(0),
                observe_to: None,
                allow_range: true,
            },
        )
    }

    fn specialize_callback(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        elements: &[Type],
        protected: &BTreeSet<String>,
        mode: CallbackMode,
    ) -> Result<(String, Type)> {
        let node = closure.node;
        let params = node.arrow().unwrap();
        if let [element] = elements
            && !matches!(node.kind, E::PatternLambda { .. })
            && params.len() >= 2
            && closure.annotations.iter().all(Option::is_none)
            && params.len() == element.binding_fields().len()
        {
            return self.lower_arrow(scope, closure, &[], protected, mode, Some(element));
        }
        if params.len() != elements.len() {
            return Err(Diagnostic::new(format!(
                "引数は {} 個必要です（指定は {} 個）",
                params.len(),
                elements.len()
            ))
            .at(node.site));
        }
        let mut actuals = Vec::new();
        for (i, (name, _)) in params.iter().enumerate() {
            let element = &elements[i];
            let param = closure.annotations[i].clone().unwrap_or_else(|| Parameter {
                name: (*name).into(),
                ty: element.clone(),
                mode: Mode::Value,
            });
            actuals.push(Actual {
                param,
                value: Value::new("", element.clone()),
                direct: false,
                callable: None,
            });
        }
        self.lower_arrow(scope, closure, &actuals, protected, mode, None)
    }

    fn lower_arrow(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        actuals: &[Actual<'a>],
        protected: &BTreeSet<String>,
        mode: CallbackMode,
        split: Option<&Type>,
    ) -> Result<(String, Type)> {
        let node = closure.node;
        let key = (node.site.line, node.site.column);
        if !self.closures.active.insert(key) {
            return Err(Diagnostic::new("再帰するアロー関数はまだ未対応です").at(node.site));
        }
        // Acyclic chains can be very deep even when the parsed syntax is
        // shallow. Split the stack, not the environment: each child runs
        // synchronously with the same bindings, diagnostics and counters.
        let depth = self.closures.active.len();
        self.closures.expansions += 1;
        let checked = if depth > 256 || self.closures.expansions > 65536 {
            Err(unsupported("arrow expansion limit"))
        } else if depth % 64 == 8 {
            std::thread::scope(|threads| {
                let task = std::thread::Builder::new()
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(threads, || {
                        self.arrow_body(scope, closure, actuals, protected, mode, split)
                    })
                    .map_err(|_| unsupported("arrow expansion stack"))?;
                task.join()
                    .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
            })
        } else {
            self.arrow_body(scope, closure, actuals, protected, mode, split)
        };
        self.closures.active.remove(&key);
        checked.map_err(|e| e.at(node.site))
    }

    fn arrow_body(
        &mut self,
        scope: &mut Scope,
        closure: &Closure<'a>,
        actuals: &[Actual<'a>],
        protected: &BTreeSet<String>,
        mode: CallbackMode,
        split: Option<&Type>,
    ) -> Result<(String, Type)> {
        let node = closure.node;
        let observe_from = mode.observe_from;
        scope.at_site(node.site, |scope| {
            scope.with_captures(&closure.captures, |scope| -> Result<_> {
                let mut declarations = Vec::new();
                let mut bindings=Vec::new();
                if let Some(element) = split {
                    let observe=observe_from==Some(0);
                    let name = scope.fresh("arrow_tuple");
                    let fields = node
                        .arrow()
                        .unwrap()
                        .iter()
                        .map(|(p, _)| Pattern::Name(p, node.site))
                        .collect();
                    scope.bind_pattern(
                        &Pattern::Tuple(fields, node.site),
                        element,
                        &name,
                        observe,
                        &BTreeSet::new(),
                    )?;
                    let ty = if observe {
                        "const auto&".into()
                    } else {
                        cpp(element)?
                    };
                    declarations.push(format!("{ty} {name}"));
                }
                for (i,actual) in actuals.iter().enumerate() {
                    let observe=observe_from.is_some_and(|first|i>=first) && mode.observe_to.is_none_or(|end|i<end);
                    let p = &actual.param;
                    let value = &actual.value;
                    if let Some((pattern,reference))=closure.pattern(i) {
                        let Pattern::Tuple(children,site)=pattern else{return Err(unsupported("arrow pattern"));};
                        if *reference {
                            if !actual.direct {
                                return Err(Diagnostic::new("ref の分割引数を持つアローは直接呼び出してください").with_code("KUMA_BORROW").at(*site));
                            }
                            let arg=scope.fresh("arrow_ref");
                            let qualifier=if value.readonly {"const auto&"}else{"auto&"};
                            declarations.push(format!("{qualifier} {arg}"));
                            bindings.push(self.bind_arrow_reference(scope, pattern,value,&arg)?);
                        }else{
                            if value.ty.binding_fields().len()!=children.len(){
                                return Err(Diagnostic::new("アロー関数の分割引数の名前と tuple・pair・Point の要素数を一致させてください").at(*site));
                            }
                            let arg=scope.fresh("arrow_tuple");
                            scope.bind_pattern(pattern,&value.ty,&arg,observe,&BTreeSet::new())?;
                            let ty=if observe {"const auto&".into()}else{cpp(&value.ty)?};
                            declarations.push(format!("{ty} {arg}"));
                        }
                        continue;
                    }
                    if let Some(f) = &actual.callable {
                        let code = scope.bind(&p.name, Type::named("function"))?.code.clone();
                        self.closures.bindings.insert(code, Arc::clone(f));
                        continue;
                    }
                    let recursive_self = matches!(p.ty.name.as_str(), "recursive_self" | "memoized_self");
                    if !recursive_self {
                        value.ty.owned(false)?;
                    }
                    if p.mode != Mode::Value && p.ty != value.ty {
                        return Err(Diagnostic::new("参照引数の型は完全に一致させてください"));
                    }
                    if !actual.direct && p.mode == Mode::Ref {
                        return Err(Diagnostic::new(
                            "コールバックには値またはconst参照引数を使ってください",
                        ));
                    }
                    infer::coerce(&value.ty, &p.ty, None, Conversion::Implicit)?;
                    let symbol = scope.bind(&p.name, p.ty.clone())?;
                    symbol.readonly = observe || p.mode == Mode::Const || recursive_self;
                    if p.mode != Mode::Value && actual.direct {
                        symbol.origins = value.origins.clone();
                        symbol.iterator_owner = value.iterator_owner.clone();
                    }
                    let ty = if observe && p.ty == value.ty {
                        "const auto&".into()
                    } else {
                        let ty = cpp(&p.ty)?;
                        match p.mode {
                            Mode::Const => format!("const {ty}&"),
                            Mode::Ref => format!("{ty}&"),
                            Mode::Value => ty,
                        }
                    };
                    declarations.push(format!("{ty} {}", symbol.code));
                }
                let (body, result) = if let E::BlockLambda { body, .. } | E::PatternLambda{body:Some(body),..} = &node.kind {
                    let mut ctx = Context {
                        function: Some(Signature {
                            code: "[&]".into(),
                            params: vec![],
                            result: closure.expected_result.clone(),
                        }),
                        protected: protected.clone(),
                        ..Default::default()
                    };
                    let (body, flow) = self.block(scope, body, &mut ctx, false)?;
                    let result = if ctx.returns.is_empty() {
                        Type::named("void")
                    } else {
                        if ctx.returns.iter().any(|t| t.name == "void")
                            && ctx.returns.iter().any(|t| t.name != "void")
                        {
                            return Err(Diagnostic::new(
                                "returnで値を返す分岐と、値を返さない分岐を混在させないでください",
                            ));
                        }
                        infer::common_type(&ctx.returns)?
                    };
                    mode.validate(&result)?;
                    if result.name != "void" && !flow.definitely_returns(false) {
                        return Err(Diagnostic::new(
                            "値を返すアロー関数はすべての分岐でreturnしてください",
                        ));
                    }
                    if let Some(expected) = &closure.expected_result
                        && expected != &result
                    {
                        return Err(Diagnostic::new(format!("再帰関数は {expected} を返してください")));
                    }
                    (self.inline.insert(body), result)
                } else {
                    let [body] = node.args.as_slice() else {
                        return Err(unsupported("arrow expression"));
                    };
                    let expected = closure.expected_result.as_ref();
                    let result = self.expr(scope, body, expected, protected)?;
                    mode.validate(&result.ty)?;
                    let result = match expected {
                        Some(ty) => result.convert(ty, Conversion::Implicit)?,
                        None => result,
                    };
                    (format!("return {};", result.code), result.ty)
                };
                bindings.push(body);
                let body=bindings.join("\n");
                // Recursive factories copy their environment. Ordinary local
                // arrows retain the reference semantics of the enclosing scope.
                let capture = if let Some(captures) = closure.capture_list.as_deref() { captures } else if actuals.first().is_some_and(|a|
                    matches!(a.param.ty.name.as_str(), "recursive_self" | "memoized_self"))
                { "[=]" } else { "[&]" };
                let code = format!(
                    "{capture}({}) -> {} {{\n{body}\n}}",
                    declarations.join(", "),
                    cpp(&result)?
                );
                Ok((code, result))
            })
        })
    }
}

fn cpp(ty: &Type) -> Result<String> {
    ty.cpp().ok_or_else(|| unsupported(&ty.to_string()))
}
