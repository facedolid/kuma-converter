//! Explicit C++ islands. Keep C++ outside the generated body, just as the
//! v2 packager does. Only @ operands are subject to Kuma name resolution.
use super::{Checker, Result};
use crate::{
    Diagnostic, Location, Type, parse_type,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, unsupported},
};
use kuma_core::{LineIndex, Span};
use kuma_syntax::Projection;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NativeAccess {
    Writable,
    ReadOnly,
    Function,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeBinding {
    /// Original UTF-8 byte range of the complete @name.
    pub source: Span,
    pub access: NativeAccess,
    /// Resolved C++ identifier, without punctuation or wrappers.
    pub code: String,
    pub ty: Type,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeFragment {
    pub site: Location,
    /// Original UTF-8 byte range inside the braces, including whitespace.
    pub source: Span,
    pub bindings: Vec<NativeBinding>,
    /// None for a statement. Expression results are checked by value.
    pub result: Option<Type>,
}

#[derive(Clone, Default)]
pub(crate) struct Regions {
    pub(super) globals: Vec<(usize, Span)>,
    regions: BTreeMap<(usize, usize), Region>,
    pub(super) slots: Vec<NativeFragment>,
}
#[derive(Clone)]
struct Region {
    source: Span,
    operands: Vec<(Span, String, Location)>,
}

fn invalid() -> Diagnostic {
    Diagnostic::new("C++の範囲と変数の対応を確認できません").with_code("KUMA_V2_CPP")
}

impl Regions {
    pub(crate) fn new(source: &str, view: &Projection, prefix: usize) -> Result<Self> {
        if view.regions.is_empty() && view.globals.is_empty() && view.includes.is_empty() {
            return Ok(Self::default());
        }
        let lines = LineIndex::new(source);
        let offsets: Vec<_> = source
            .char_indices()
            .map(|(i, _)| i)
            .chain([source.len()])
            .collect();
        let byte = |i: usize| offsets.get(i).copied().ok_or_else(invalid);
        let mut regions = BTreeMap::new();
        let mut globals = Vec::with_capacity(view.globals.len());
        let head = prefix + view.includes.len();
        let mut last = 0;
        for ((literal, token), &(a, b)) in view.includes.iter().zip(&view.spans[prefix..head]) {
            let start = byte(a)?;
            let end = byte(b)?;
            let directive = source.get(start..end).ok_or_else(invalid)?;
            if a < last
                || token.span(&lines).map(|s| s.start) != Some(start)
                || !directive.starts_with('#')
                || directive.contains(['\r', '\n', '\0'])
                || source
                    .as_bytes()
                    .get(end)
                    .is_some_and(|c| !matches!(c, b'\r' | b'\n'))
            {
                return Err(invalid());
            }
            // A valid directive with a different projected operand belongs to
            // another source snapshot. Preserve the bridge's unsupported code.
            if kuma_syntax::cpp_include_operand(directive).as_ref() != Some(literal) {
                return Err(unsupported("C++ projection"));
            }
            last = b;
        }
        for (i, &(start, stop)) in view.spans.iter().skip(head).enumerate() {
            if start < last || start >= stop {
                return Err(invalid());
            }
            last = stop;
            let anchor = byte(start)?;
            let at = lines.position(anchor).ok_or_else(invalid)?;
            let key = (at.line, at.column);
            let global = view.globals.get(i);
            let (body, refs) = if let Some((line, body)) = global {
                if key != (*line, 1) {
                    return Err(invalid());
                }
                (body, None)
            } else {
                let (body, refs) = view.regions.get(&key).ok_or_else(invalid)?;
                (body, Some(refs))
            };
            let end = byte(stop - 1)?;
            let begin = end.checked_sub(body.len()).ok_or_else(invalid)?;
            let span = Span::new(begin, end);
            if begin <= anchor
                || span.slice(source) != Some(body)
                || body.contains('\0')
                || source.get(anchor..anchor + 3) != Some("cpp")
                || source.as_bytes().get(begin - 1) != Some(&b'{')
                || source.as_bytes().get(end) != Some(&b'}')
            {
                return Err(invalid());
            }
            let Some(refs) = refs else {
                let header = source.get(anchor..begin - 1).ok_or_else(invalid)?;
                if !header.split_whitespace().eq(["cpp", "global"]) {
                    return Err(invalid());
                }
                globals.push((at.line, span));
                continue;
            };
            let base = offsets.binary_search(&begin).map_err(|_| invalid())?;
            let mut cursor = base;
            let mut operands = Vec::with_capacity(refs.len());
            for &(a, b) in refs {
                let left = base.checked_add(a).ok_or_else(invalid)?;
                let right = base.checked_add(b).ok_or_else(invalid)?;
                if left < cursor || left >= right || right >= stop {
                    return Err(invalid());
                }
                let original = Span::new(byte(left)?, byte(right)?);
                let name = original
                    .slice(source)
                    .and_then(|s| s.strip_prefix('@'))
                    .ok_or_else(invalid)?;
                let pos = lines.position(original.start + 1).ok_or_else(invalid)?;
                operands.push((
                    original,
                    name.to_owned(),
                    Location::token(pos.line, pos.column, name),
                ));
                cursor = right;
            }
            regions.insert(
                key,
                Region {
                    source: span,
                    operands,
                },
            );
        }
        if globals.len() != view.globals.len() || regions.len() != view.regions.len() {
            return Err(invalid());
        }
        Ok(Self {
            globals,
            regions,
            slots: Vec::new(),
        })
    }

    pub(super) fn finish(self) -> Result<Vec<NativeFragment>> {
        if self
            .slots
            .iter()
            .map(|s| (s.site.line, s.site.column))
            .collect::<BTreeSet<_>>()
            .len()
            != self.regions.len()
        {
            return Err(unsupported("unmatched C++ projection"));
        }
        Ok(self.slots)
    }
}

pub(super) fn transferable(ty: &Type) -> bool {
    if ty.modulus().is_some() || ty.is_acl_dynamic() || ty.is_numeric() {
        return true;
    }
    match ty.name.as_str() {
        "char" | "bool" | "string" | "bitset" => true,
        "array" => ty.args.first().is_some_and(transferable),
        "vec" | "deque" | "list" | "pair" | "tuple" | "optional" | "set" | "multiset" | "dict"
        | "multimap" | "unordered_map" | "unordered_multimap" | "unordered_set"
        | "unordered_multiset" => ty.args.iter().all(transferable),
        _ => false,
    }
}

impl Checker<'_> {
    pub(super) fn native_callback(
        &mut self,
        scope: &mut Scope,
        name: &str,
        site: Location,
    ) -> Result<&str> {
        if !self.functions.contains_key(name) {
            return Err(unsupported("C++ callback"));
        }
        self.resolve(scope, name)?;
        let sig = &self.functions[name].signature;
        if sig.code.is_empty()
            || !sig
                .result
                .as_ref()
                .is_some_and(|ty| ty.name == "void" || transferable(ty))
            || !sig.params.iter().all(|p| transferable(&p.ty))
        {
            return Err(Diagnostic::new(
                "C++へ渡す関数は標準型の引数と戻り値を持つ fn で定義してください",
            )
            .with_code("KUMA_V2_CPP")
            .at(site));
        }
        Ok(&sig.code)
    }

    pub(super) fn native(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        annotation: Option<&str>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let result = annotation.map(parse_type).transpose()?;
        if let Some(ty) = &result {
            scope.effects.annotation(ty);
            if !transferable(ty) {
                return Err(Diagnostic::new("cpp<T> の結果には数値、文字、文字列、組、標準コンテナなどの値型を指定してください").with_code("KUMA_V2_CPP"));
            }
        }
        if self.native.slots.len() >= 65536 {
            return Err(unsupported("C++ slot replay limit"));
        }
        let key = (node.site.line, node.site.column);
        let mut bindings = Vec::new();
        for (i, child) in node.args.iter().enumerate() {
            let E::Name(name) = child.kind else {
                return Err(invalid());
            };
            let value = self.expr(scope, child, None, protected)?;
            let access = if value.ty.name == "function" {
                self.native_callback(scope, name, child.site)?;
                NativeAccess::Function
            } else if !transferable(&value.ty) || !value.lvalue {
                return Err(
                    Diagnostic::new("C++へ渡す変数には標準型で表せる値を指定してください")
                        .with_code("KUMA_V2_CPP")
                        .at(child.site),
                );
            } else if value.readonly {
                NativeAccess::ReadOnly
            } else {
                value
                    .writable_in(scope, protected)
                    .map_err(|err| err.at(child.site))?;
                NativeAccess::Writable
            };
            if scope.trace.is_none() {
                let (source, expected, site) = self
                    .native
                    .regions
                    .get(&key)
                    .and_then(|r| r.operands.get(i))
                    .ok_or_else(invalid)?;
                if child.site != *site || name != expected {
                    return Err(invalid());
                }
                bindings.push(NativeBinding {
                    source: *source,
                    access,
                    code: if access == NativeAccess::Function {
                        self.functions[name].signature.code.clone()
                    } else {
                        value.code
                    },
                    ty: value.ty,
                });
            }
        }
        let ty = result.clone().unwrap_or_else(|| Type::named("void"));
        if scope.trace.is_some() {
            let code = if result.is_some() {
                format!("::std::declval<{}>()", ty.cpp().ok_or_else(invalid)?)
            } else {
                String::new()
            };
            return Ok(Value::new(code, ty));
        }
        let region = self
            .native
            .regions
            .get(&key)
            .ok_or_else(|| unsupported("C++ projection required"))?;
        if region.operands.len() != bindings.len() {
            return Err(invalid());
        }
        let slot = format!("\0{}\0", self.native.slots.len());
        let code = if result.is_none() {
            format!("{slot}\n;")
        } else {
            let cpp = ty.cpp().ok_or_else(invalid)?;
            format!(
                "([]<class T>(T value) {{ static_assert(::std::is_same_v<T, {cpp}>, \"Kuma cpp<T>: result type mismatch\"); return value; }}(({slot})))"
            )
        };
        self.native.slots.push(NativeFragment {
            site: node.site,
            source: region.source,
            bindings,
            result,
        });
        Ok(Value::new(code, ty))
    }
}
