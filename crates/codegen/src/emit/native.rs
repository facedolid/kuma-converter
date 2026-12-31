//! Already projected C++ blocks. All spans are absolute UTF-8 byte offsets
//! in one source snapshot. Name resolution and borrow checks belong to sema.
use super::{includes, macros, quote, Emitter, Names, Value};
use crate::lex::code_mask;
use crate::providers::{Headers, Providers};
use crate::source_map::Mapping;
use kuma_core::{Diagnostic, Span};
use std::fmt::Write;
use unicode_general_category::{get_general_category, GeneralCategory as Category};

/// The syntax projection supplies literal includes (with delimiters), global
/// bodies and region spans in one immutable source. It also supplies the set
/// of unconditional free function definitions from globals and local headers
/// (empty for a file-scope using-namespace directive). Never import members.
#[derive(Clone, Default)]
pub struct NativeProjection<'a> {
    pub includes: &'a [(&'a str, Span)],
    pub globals: &'a [(usize, Span)],
    pub regions: &'a [Span],
    pub user_macros: Names,
    pub free_functions: Names,
}

/// Read-only, reusable result of include expansion and C++ name lookup.
/// Preparing once also gives header errors priority over later parser errors.
/// Clone it for another size profile without re-reading local files.
#[derive(Clone)]
pub struct PreparedNative<'a> {
    pub(super) source: &'a str,
    providers: &'a Providers,
    pub(super) projection: NativeProjection<'a>,
    resolved: includes::Resolved,
}

impl<'a> NativeProjection<'a> {
    /// Accept the projection of this exact source. Supply syntax's
    /// `kuma_syntax::global_functions` as the lookup callback. File-scope
    /// directives affect every fragment, so do not union per-file results.
    pub fn prepare(
        mut self,
        source: &'a str,
        providers: &'a Providers,
        local: super::LocalHeaders<'_>,
        lookup: impl FnOnce(&str) -> Names,
    ) -> Result<PreparedNative<'a>, Diagnostic> {
        let mut end = 0;
        for &(literal, span) in self.includes {
            let directive = check(source, span)?;
            if span.start < end
                || includes::include_operand(directive).map(|p| p.0) != Some(literal)
            {
                return Err(invalid(span));
            }
            end = span.end;
        }
        let resolved =
            includes::resolve(self.includes, providers.headers(), providers.acl(), local)?;
        let mut prefix: Vec<_> = resolved.fragments.iter().map(String::as_str).collect();
        let mut body = |span: Span| {
            let text = check(source, span)?;
            if span.start <= end
                || source.as_bytes()[span.start - 1] != b'{'
                || source.as_bytes().get(span.end) != Some(&b'}')
            {
                return Err(invalid(span));
            }
            end = span.end + 1;
            Ok(text)
        };
        for &(line, span) in self.globals {
            if line == 0 {
                return Err(invalid(span));
            }
            prefix.push(body(span)?);
        }
        for &span in self.regions {
            body(span)?;
        }
        self.free_functions =
            if self.regions.is_empty() || resolved.roots.iter().any(|s| s.starts_with("ac")) {
                Names::new()
            } else {
                lookup(&prefix.join("\n"))
            };
        Ok(PreparedNative {
            source,
            providers,
            projection: self,
            resolved,
        })
    }
}

impl PreparedNative<'_> {
    /// Attach a preamble to a fresh emitter before any statement slots.
    pub fn apply(self, emitter: &mut Emitter<'_>) -> Result<(), Diagnostic> {
        emitter.apply_projection(
            self.source,
            self.projection,
            self.resolved,
            Some(self.providers),
        )
    }
}

#[derive(Default)]
pub(super) struct Scope {
    configured: bool,
    names: Names,
    implicit_only: bool,
    pub(super) after_headers: String,
    pub(super) using_functions: String,
}

pub enum NativeOperand<'a> {
    Writable(&'a Value),
    ReadOnly(&'a Value),
    /// Resolved C++ symbol of a transferable function.
    Function(&'a str),
}

pub struct NativeBinding<'a> {
    /// Includes the original @ sign and the identifier.
    pub span: Span,
    pub operand: NativeOperand<'a>,
}

/// Resolved by sema. A value can be a reference to a destructured element.
#[derive(Clone, Copy, Debug)]
pub enum CheckedOperand<'a> {
    Writable(&'a str),
    ReadOnly(&'a str),
    Function(&'a str),
}

#[derive(Debug)]
pub struct CheckedFragment<'a> {
    pub line: usize,
    pub source: Span,
    pub bindings: Vec<(Span, CheckedOperand<'a>)>,
}

impl CheckedFragment<'_> {
    /// Confirm that the authorized body still contains the same operand
    /// boundaries. Preserve literal and comment bytes even when they contain
    /// apparent @names. code_mask preserves scalar counts, not UTF-8 lengths.
    pub(super) fn validate(&self, source: &str) -> Result<(), Diagnostic> {
        let span = self.source;
        let body = check(source, span)?;
        if !source[..span.start].ends_with('{') || !source[span.end..].starts_with('}') {
            return Err(invalid(span));
        }
        if !body.contains('@') && self.bindings.is_empty() {
            return Ok(());
        }
        let mask = code_mask(body);
        let starts = body
            .char_indices()
            .zip(mask.chars())
            .filter_map(|((i, _), c)| (c == '@').then_some(span.start + i));
        if !starts.eq(self.bindings.iter().map(|(at, _)| at.start)) {
            return Err(invalid(span));
        }
        Ok(())
    }
}

/// Keep the generated variable or the exact tuple projection. Do not accept
/// arbitrary C++ expressions through the binding substitution interface.
fn checked_value(mut code: &str) -> bool {
    while let Some(rest) = code.strip_prefix("std::get<") {
        let Some((index, access)) = rest.split_once(">(") else {
            return false;
        };
        if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let Some(value) = access.strip_suffix(')') else {
            return false;
        };
        code = value;
    }
    identifier(code) && code.starts_with("kuma_gen_")
}

fn identifier(name: &str) -> bool {
    name.as_bytes()
        .first()
        .is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

// Python's Unicode 16 \w includes letters and numbers, but not Rust's
// additional Alphabetic marks. These boundaries apply to both searches.
fn native_words(masked: &str) -> impl Iterator<Item = &str> {
    masked.split(|c: char| {
        if c.is_ascii() {
            return c != '_' && !c.is_ascii_alphanumeric();
        }
        !matches!(
            get_general_category(c),
            Category::UppercaseLetter
                | Category::LowercaseLetter
                | Category::TitlecaseLetter
                | Category::ModifierLetter
                | Category::OtherLetter
                | Category::DecimalNumber
                | Category::LetterNumber
                | Category::OtherNumber
        )
    })
}

// Same contract as kuma_syntax::native_lookup_names, on an already masked
// region. [a-zA-Z_]\w* starts inside 1.0f and 日f but consumes all of f日.
fn lookup_names(masked: &str) -> impl Iterator<Item = String> + '_ {
    native_words(masked).filter_map(|word| {
        let start = word.find(|c: char| c == '_' || c.is_ascii_alphabetic())?;
        Some(word[start..].to_owned())
    })
}

// Implicit ac.hpp macro replay instead requires a complete word.
fn print_macros(masked: &str) -> impl Iterator<Item = String> + '_ {
    native_words(masked)
        .filter(|word| matches!(*word, "print" | "println"))
        .map(str::to_owned)
}

fn invalid(span: Span) -> Diagnostic {
    Diagnostic::error(
        "KUMA_V2_CPP",
        "C++の範囲と変数の対応を確認できません",
        Some(span),
    )
}

fn check(source: &str, span: Span) -> Result<&str, Diagnostic> {
    span.slice(source)
        .filter(|s| !s.contains('\0'))
        .ok_or_else(|| {
            Diagnostic::error(
                "KUMA_CODEGEN_INVALID_SPAN",
                "C++断片の範囲が原文と一致しません",
                None,
            )
        })
}

impl Emitter<'_> {
    /// Import global overloads only in blocks with a checked native slot.
    /// Each definition and main own an independent lookup scope.
    pub(super) fn scope_native_body(&mut self, body: &str) -> Option<String> {
        if self.native.using_functions.is_empty() || !body.contains('\0') {
            return None;
        }
        let slot = self.native_slot(self.native.using_functions.clone(), vec![]);
        Some(format!("{slot}\n{{\n{body}\n}}"))
    }

    pub(super) fn native_slot(&mut self, text: String, parts: Vec<Mapping>) -> String {
        self.invalidate_prefix();
        let index = self.lowered.fragments.len();
        self.lowered.fragments.push(text);
        if !parts.is_empty() {
            self.lowered.fragment_spans.insert(index, parts);
        }
        format!("\0{index}\0")
    }

    /// Resolve only in the caller's frozen, UTF-8 local header namespace.
    /// No filesystem or public provider is changed.
    pub fn native_preamble(
        &mut self,
        source: &str,
        providers: &Providers,
        local: &Headers,
        projection: NativeProjection<'_>,
    ) -> Result<(), Diagnostic> {
        for &(_, span) in projection.includes {
            check(source, span)?;
        }
        let resolved = includes::resolve(
            projection.includes,
            providers.headers(),
            providers.acl(),
            local,
        )?;
        self.apply_projection(source, projection, resolved, Some(providers))
    }

    /// Convenience path for an isolated global block with no includes or
    /// lookup imports. Supply all macro names, including indirect references.
    pub fn native_globals(
        &mut self,
        source: &str,
        globals: &[(usize, Span)],
        names: Names,
    ) -> Result<(), Diagnostic> {
        self.apply_projection(
            source,
            NativeProjection {
                globals,
                user_macros: names,
                ..Default::default()
            },
            Default::default(),
            None,
        )
    }

    fn apply_projection(
        &mut self,
        source: &str,
        projection: NativeProjection<'_>,
        mut resolved: includes::Resolved,
        providers: Option<&Providers>,
    ) -> Result<(), Diagnostic> {
        let NativeProjection {
            globals,
            regions,
            user_macros,
            free_functions,
            ..
        } = projection;
        if self.native.configured
            || user_macros
                .iter()
                .chain(&free_functions)
                .any(|s| !identifier(s))
            || !self.lowered.fragments.is_empty()
            || !self.statements.is_empty()
        {
            return Err(Diagnostic::error(
                "KUMA_V2_CPP",
                "C++の宣言とマクロの範囲を確認できません",
                None,
            ));
        }
        for &(_, span) in globals {
            check(source, span)?;
        }
        let ac = resolved.roots.iter().any(|root| root.starts_with("ac"));
        let mut used = Names::new();
        let mut implicit = Names::new();
        for &span in regions {
            let masked = code_mask(check(source, span)?);
            used.extend(lookup_names(&masked));
            if ac {
                implicit.extend(print_macros(&masked));
            }
        }
        // Commit only after every caller-supplied span has been validated.
        self.native.configured = true;
        self.optimization.mark_mixed();
        self.facts.clear();
        self.lowered.preamble = resolved.preamble;
        self.lowered.roots = resolved.roots;
        self.lowered.fragments = resolved.fragments;
        self.lowered.explicit_lookup =
            resolved.explicit_lookup || !globals.is_empty() || !regions.is_empty();
        for &(line, span) in globals {
            let body = &source[span.start..span.end];
            let slot = self.native_slot(
                body.into(),
                vec![Mapping {
                    original: span,
                    generated: Span::new(0, body.len()),
                }],
            );
            writeln!(
                self.lowered.preamble,
                "#line {line} {}\n{slot}",
                quote(self.filename)
            )
            .unwrap();
        }
        if !globals.is_empty() || resolved.local_bytes > 0 {
            self.lowered
                .preamble
                .push_str("#line 1 \"kuma-v2-generated.cpp\"\n");
        }
        resolved.user_macros.extend(user_macros);
        self.native.implicit_only = resolved.user_macros.is_empty();
        if ac {
            implicit.extend(print_macros(&code_mask(&self.lowered.fragments.join("\n"))));
            resolved.user_macros.extend(implicit);
        }
        self.native.names = resolved.user_macros;
        macros::preamble(&mut self.lowered.preamble, &self.native.names);
        if let Some(providers) = providers.filter(|_| !regions.is_empty()) {
            let collisions: Names = providers
                .headers()
                .values()
                .chain(providers.acl().values())
                .flat_map(|data| includes::provider_macros(data))
                .filter(|&s| used.contains(s) && !self.native.names.contains(s))
                .map(str::to_owned)
                .collect();
            for name in &collisions {
                writeln!(self.lowered.preamble, "#pragma push_macro(\"{name}\")").unwrap();
            }
            for name in collisions.iter().rev() {
                writeln!(self.native.after_headers, "#pragma pop_macro(\"{name}\")").unwrap();
            }
        }
        if !ac && !free_functions.is_disjoint(&used) {
            let mut imports = String::from("namespace kuma_gen_native_lookup {\n");
            for name in free_functions.intersection(&used) {
                writeln!(imports, "using ::{name};").unwrap();
                writeln!(
                    self.native.using_functions,
                    "using kuma_gen_native_lookup::{name};"
                )
                .unwrap();
            }
            imports.push_str("}\n");
            let slot = self.native_slot(imports, vec![]);
            writeln!(self.lowered.preamble, "{slot}").unwrap();
        }
        Ok(())
    }

    fn region(
        &mut self,
        line: usize,
        source: &str,
        span: Span,
        bindings: &[NativeBinding<'_>],
    ) -> Result<String, Diagnostic> {
        let bindings = bindings.iter().map(|b| {
            let code = match b.operand {
                NativeOperand::Function(name) => CheckedOperand::Function(name),
                NativeOperand::ReadOnly(value) => CheckedOperand::ReadOnly(&value.code),
                NativeOperand::Writable(value) => CheckedOperand::Writable(&value.code),
            };
            (b.span, code)
        });
        self.checked_region(line, source, span, bindings)
    }

    pub(super) fn checked_region<'b>(
        &mut self,
        line: usize,
        source: &str,
        span: Span,
        bindings: impl IntoIterator<Item = (Span, CheckedOperand<'b>)>,
    ) -> Result<String, Diagnostic> {
        let original = check(source, span)?;
        let region_names;
        let names = if self.native.implicit_only && !self.native.names.is_empty() {
            region_names = print_macros(&code_mask(original))
                .filter(|name| self.native.names.contains(name))
                .collect();
            &region_names
        } else {
            &self.native.names
        };
        let (mut text, after) = macros::shield(line, names);
        let mut parts = Vec::new();
        let mut cursor = span.start;
        let mut copy = |text: &mut String, start, end| {
            if start < end {
                let offset = text.len();
                text.push_str(&source[start..end]);
                parts.push(Mapping {
                    original: Span::new(start, end),
                    generated: Span::new(offset, text.len()),
                });
            }
        };
        for (at, operand) in bindings {
            if at.start < cursor
                || at.end > span.end
                || !check(source, at)?.strip_prefix('@').is_some_and(identifier)
                || source
                    .as_bytes()
                    .get(at.end)
                    .is_some_and(|&b| b == b'_' || b.is_ascii_alphanumeric())
            {
                return Err(invalid(span));
            }
            copy(&mut text, cursor, at.start);
            match operand {
                CheckedOperand::Function(name) if identifier(name) => {
                    write!(text, " (::{name})").unwrap()
                }
                CheckedOperand::ReadOnly(code) if checked_value(code) => {
                    // Do not combine a range or conditional ':' with '::'.
                    if text.ends_with(':') {
                        text.push(' ');
                    }
                    write!(text, "::std::as_const({code})").unwrap();
                }
                CheckedOperand::Writable(code) if checked_value(code) => text.push_str(code),
                _ => return Err(invalid(span)),
            }
            cursor = at.end;
        }
        copy(&mut text, cursor, span.end);
        text.push_str(&after);
        Ok(self.native_slot(text, parts))
    }

    pub fn native_span(&mut self, line: usize, source: &str, span: Span) -> Result<(), Diagnostic> {
        self.native_block(line, source, span, &[])
    }

    pub fn native_block(
        &mut self,
        line: usize,
        source: &str,
        span: Span,
        bindings: &[NativeBinding<'_>],
    ) -> Result<(), Diagnostic> {
        let slot = self.region(line, source, span, bindings)?;
        self.statement(line, format!("{slot}\n;"));
        Ok(())
    }

    /// Deduce by value and enforce the exact declared type. The C++
    /// expression appears just once, including when it returns an lvalue.
    pub fn native_i64(
        &mut self,
        line: usize,
        source: &str,
        span: Span,
        bindings: &[NativeBinding<'_>],
    ) -> Result<Value, Diagnostic> {
        let slot = self.region(line, source, span, bindings)?;
        Ok(Value {
            code: format!("([]<class T>(T value) {{ static_assert(::std::is_same_v<T, long long>, \"Kuma cpp<T>: result type mismatch\"); return value; }}(({slot})))"),
            cpp_type: "long long", kind: "i64", pure: false,
        })
    }
}
