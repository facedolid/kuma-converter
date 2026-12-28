//! Statement and expression emission for the checked scalar path.
//! The frontend resolves names, overloads, types and ownership. This module
//! owns generated identifiers and evaluation order, not source parsing.
use crate::frame::Profile;
use crate::link::Lowered;
use crate::optimization::{for_profile, Optimization};
use crate::providers::ENTRY;
use crate::rolling::Rolling;

mod checked_templates;
mod headers;
pub use headers::HeaderFeature;
mod helpers;
mod includes;
pub(crate) mod iterator;
mod local;
pub use local::LocalHeaders;
mod macros;
mod program;
pub use program::{
    checked_program, checked_program_with_libraries, checked_program_with_requirements,
    checked_projected_program, CheckedOptions, CheckedProgram, CheckedProjection,
    LibraryRequirements, ProgramRequirements, ProjectionInput, Section,
};
mod native;
mod prefix;
mod records;
pub use records::{record_definition, StructFormat};
mod spans;
pub use spans::NativeSpans;
mod wide;
mod windows;
use crate::select::Names;
use kuma_core::{Diagnostic, LineIndex, Span};
pub use native::{
    CheckedFragment, CheckedOperand, NativeBinding, NativeOperand, NativeProjection, PreparedNative,
};
pub use prefix::PrefixBuilder;
use std::fmt::Write;
pub use windows::{WindowOp, WindowProof};

pub fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '\\' | '"' => {
                out.push('\\');
                out.push(c);
            }
            '\0'..='\x1f' | '\x7f' => write!(out, "\\{:03o}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Debug, Clone)]
pub struct Value {
    code: String,
    cpp_type: &'static str,
    kind: &'static str,
    pure: bool,
}

impl Value {
    pub fn i64(n: i64) -> Self {
        Self {
            code: match n {
                i64::MIN => "(-9223372036854775807LL - 1LL)".into(),
                _ if n < 0 => format!("(-({}LL))", n.unsigned_abs()),
                _ => format!("{n}LL"),
            },
            cpp_type: "long long",
            kind: "i64",
            pure: true,
        }
    }
    pub fn boolean(b: bool) -> Self {
        Self {
            code: b.to_string(),
            cpp_type: "bool",
            kind: "bool",
            pure: true,
        }
    }
    pub fn string(s: &str) -> Self {
        Self {
            code: format!("std::string({}, {})", quote(s), s.len()),
            cpp_type: "std::string",
            kind: "string",
            pure: true,
        }
    }
    pub fn character(c: u8) -> Self {
        Self {
            code: format!("static_cast<char>({c})"),
            cpp_type: "char",
            kind: "char",
            pure: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Binary {
    Add,
    Subtract,
    Multiply,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Equal,
    NotEqual,
    And,
    Or,
}

impl Binary {
    fn token(self) -> &'static str {
        use Binary::*;
        match self {
            Add => "+",
            Subtract => "-",
            Multiply => "*",
            Less => "<",
            LessEqual => "<=",
            Greater => ">",
            GreaterEqual => ">=",
            Equal => "==",
            NotEqual => "!=",
            And => "&&",
            Or => "||",
        }
    }
}

/// Transitional entry for statement bodies already lowered by sema. All
/// generated names must come from the same semantic scope. Never allocate
/// additional local temporaries in this path or interpret a C++ string as IR.
pub fn checked_statements(
    filename: &str,
    profile: Profile,
    source: &str,
    statements: &[(Span, String)],
    features: Option<Names>,
    print_kinds: Names,
) -> Result<Lowered, Diagnostic> {
    let positions = LineIndex::new(source);
    let mut emitter = Emitter::new(filename, profile);
    for (span, body) in statements {
        let Some(position) = span
            .slice(source)
            .and_then(|_| positions.position(span.start))
        else {
            return Err(Diagnostic::error(
                "KUMA_CODEGEN_INVALID_SPAN",
                "生成する文の範囲が原文と一致しません",
                None,
            ));
        };
        if body.contains('\0') {
            return Err(Diagnostic::error(
                "KUMA_CODEGEN_INVALID_SLOT",
                "生成する文に未解決のC++断片があります",
                Some(*span),
            ));
        }
        emitter.statement(position.line, body.clone());
    }
    let full_io = features.is_none();
    emitter.features = features.unwrap_or_default();
    let mut lowered = emitter.finish();
    if full_io {
        lowered.runtime_features = None;
    }
    lowered.print_kinds = print_kinds;
    Ok(lowered)
}

pub struct Emitter<'a> {
    filename: &'a str,
    optimization: Optimization,
    rolling: Rolling,
    definitions: Vec<String>,
    facts: crate::facts::Facts,
    native: native::Scope,
    box_helper: Option<String>,
    counter: usize,
    features: Names,
    statements: Vec<String>,
    trace: bool,
    struct_format: StructFormat,
    lowered: Lowered,
}

impl<'a> Emitter<'a> {
    pub fn new(filename: &'a str, profile: Profile) -> Self {
        // Without projection information we cannot prove absence of C++.
        Self::with_projection(filename, profile, true)
    }

    pub fn with_projection(filename: &'a str, profile: Profile, has_cpp: bool) -> Self {
        Self {
            filename,
            optimization: for_profile(profile, has_cpp),
            rolling: Rolling::default(),
            definitions: Vec::new(),
            facts: Default::default(),
            native: Default::default(),
            box_helper: None,
            counter: 0,
            features: Names::new(),
            statements: Vec::new(),
            trace: false,
            struct_format: StructFormat::default(),
            lowered: Lowered::default(),
        }
    }
    fn fresh(&mut self, suffix: &str) -> String {
        Self::numbered(&mut self.counter, suffix)
    }
    fn numbered(counter: &mut usize, suffix: &str) -> String {
        *counter += 1;
        format!("kuma_gen_{suffix}_{counter}")
    }
    fn statement(&mut self, line: usize, body: String) {
        self.statements
            .push(format!("#line {line} {}\n{body}", quote(self.filename)));
    }
    fn ordered(
        &mut self,
        args: &[Value],
        borrow: bool,
        returns: bool,
        expr: impl FnOnce(&[String]) -> String,
    ) -> String {
        self.ordered_with(args, borrow, returns, |_, names| expr(names))
    }

    fn ordered_with(
        &mut self,
        args: &[Value],
        borrow: bool,
        returns: bool,
        expr: impl FnOnce(&mut Self, &[String]) -> String,
    ) -> String {
        let mut code = String::from("([&]() { ");
        let mut names = Vec::with_capacity(args.len());
        for value in args {
            let name = self.fresh("tmp");
            let qualifier = if borrow { "auto&&" } else { value.cpp_type };
            write!(code, "{qualifier} {name} = {}; ", value.code).unwrap();
            names.push(name);
        }
        if returns {
            code.push_str("return ");
        }
        code.push_str(&expr(self, &names));
        code.push_str("; }())");
        code
    }

    pub fn read_i64(&mut self, line: usize, column: usize) -> Value {
        self.features.insert("STOCK_READ".into());
        let code = self.input_location(
            line,
            column,
            "([&]() { return kuma_rt::read<long long>(); }())",
        );
        Value {
            code,
            cpp_type: "long long",
            kind: "i64",
            pure: false,
        }
    }

    fn input_location(&self, line: usize, column: usize, call: &str) -> String {
        let location = quote(&format!("{}:{line}:{column}: input: ", self.filename));
        format!("([&]() {{ try {{ return {call}; }} catch (const std::exception& kuma_gen_error) {{ throw std::runtime_error({location} + std::string(kuma_gen_error.what())); }} }}())")
    }

    pub fn read_vec_i64(
        &mut self,
        line: usize,
        column: usize,
        size: Value,
    ) -> Result<Value, String> {
        if size.kind != "i64" {
            return Err("codegen: expected an i64 input dimension".into());
        }
        self.features
            .extend(["STOCK_READ", "STOCK_VECTOR", "STOCK_INPUT_DIMENSION"].map(String::from));
        let call = self.ordered(&[size], false, true, |n| {
            format!(
                "kuma_rt::read_vec<long long>(::kuma_rt::checked_input_dimension({}))",
                n[0]
            )
        });
        Ok(Value {
            code: self.input_location(line, column, &call),
            cpp_type: "std::vector<long long>",
            kind: "vec",
            pure: false,
        })
    }

    /// The binding name is the ASCII identifier of an already checked declaration.
    fn local_name(&mut self, name: &str) -> Result<String, String> {
        if name.is_empty()
            || name.as_bytes()[0].is_ascii_digit()
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err("codegen: expected a checked identifier".into());
        }
        Ok(self.fresh(&format!("v_{name}")))
    }

    /// Record effects at their checked evaluation point, including loop boundaries.
    pub fn sequence_event(&mut self, event: crate::facts::Event<'_>) {
        self.facts.apply(event, &mut self.optimization);
    }

    pub fn bind(&mut self, line: usize, name: &str, value: Value) -> Result<Value, String> {
        let code = self.local_name(name)?;
        self.statement(line, format!("{} {code} = {};", value.cpp_type, value.code));
        Ok(Value {
            code,
            pure: true,
            ..value
        })
    }

    pub fn binary(&mut self, op: Binary, left: Value, right: Value) -> Result<Value, String> {
        use Binary::*;
        let short = matches!(op, And | Or);
        let kind = if short { "bool" } else { "i64" };
        if left.kind != kind || right.kind != kind {
            return Err("codegen: unsupported operand types for checked scalar emitter".into());
        }
        let token = op.token();
        let pure = left.pure && right.pure;
        let code = if short {
            // The right expression must remain inside the C++ short-circuit.
            format!("(({}) {token} ({}))", left.code, right.code)
        } else {
            self.ordered(&[left, right], false, true, |n| {
                format!("({} {token} {})", n[0], n[1])
            })
        };
        let (cpp_type, kind) = if matches!(op, Add | Subtract | Multiply) {
            ("long long", "i64")
        } else {
            ("bool", "bool")
        };
        Ok(Value {
            code,
            cpp_type,
            kind,
            pure,
        })
    }

    pub fn vec_i64(&mut self, elements: &[Value]) -> Result<Value, String> {
        if elements.is_empty() || elements.iter().any(|v| v.kind != "i64") {
            return Err("codegen: expected a nonempty i64 vector literal".into());
        }
        self.vector_literal(elements, "std::vector<long long>")
    }

    fn vector_literal(
        &mut self,
        elements: &[Value],
        cpp_type: &'static str,
    ) -> Result<Value, String> {
        let code = self.ordered(elements, false, true, |n| {
            format!("{cpp_type}{{{}}}", n.join(", "))
        });
        Ok(Value {
            code,
            cpp_type,
            kind: "vec",
            pure: elements.iter().all(|v| v.pure),
        })
    }

    pub fn z_algorithm_bytes(&mut self, string: Value) -> Result<Value, String> {
        if string.kind != "string" {
            return Err("codegen: expected string for z_algorithm_bytes".into());
        }
        let code = self.ordered(&[string], true, true, |n| {
            format!("(::kuma_rt::z_algorithm_bytes)({})", n[0])
        });
        Ok(Value {
            code,
            cpp_type: "std::vector<int>",
            kind: "vec",
            pure: false,
        })
    }

    /// Statement forms after the frontend has checked the stream overload.
    pub fn stream(&mut self, line: usize, op: &str, args: &[Value]) -> Result<(), String> {
        let fixed = op == "print_fixed";
        if !matches!(op, "pr" | "println" | "print_fixed")
            || (fixed && args.first().is_none_or(|v| v.kind != "i64"))
        {
            return Err("codegen: unsupported checked stream operation".into());
        }
        self.lowered.stream_ops.insert(op.into());
        for v in args {
            self.lowered.stream_ops.insert(v.kind.into());
            if v.kind == "vec" {
                self.lowered.stream_ops.insert(
                    if v.cpp_type == "std::vector<int>" {
                        "i32"
                    } else {
                        "i64"
                    }
                    .into(),
                );
            }
        }
        let code = self.ordered(args,false,true,|names| {
            let mut actual = names.to_vec();
            let call = format!("kuma_gen_stream::emit_{op}");
            if fixed {
                let p = &names[0];
                actual[0] = format!("static_cast<int>({p})");
                return format!("([&]() {{ if ({p} < 0 || {p} > std::numeric_limits<int>::max()) throw std::out_of_range(\"print_fixed: invalid precision\"); return {call}({}); }}())",actual.join(", "));
            }
            let separator = args.len()==2 || (op=="println" && args.len()==3 && args[2].kind=="bool");
            if separator && args[0].kind=="vec" && args[1].kind=="string" {
                actual[1] = format!("std::string_view({})",names[1]);
            }
            format!("({call})({})",actual.join(", "))
        });
        self.statement(line, format!("{code};"));
        Ok(())
    }

    pub fn trace(&mut self, line: usize, args: &[(&str, Value)]) {
        self.trace = true;
        let labels = args
            .iter()
            .map(|(label, _)| quote(label))
            .collect::<Vec<_>>()
            .join(", ");
        let values = args.iter().map(|(_, v)| v.clone()).collect::<Vec<_>>();
        let file = quote(self.filename.rsplit('/').next().unwrap_or(self.filename));
        let code = self.ordered(&values, values.iter().all(|v| v.pure), false, |names| {
            let params = if names.is_empty() {
                String::new()
            } else {
                format!(", {}", names.join(", "))
            };
            format!("::debug::trace_impl_named({file}, {line}, {{{labels}}}{params})")
        });
        self.statement(
            line,
            format!("([&]() {{\n#ifdef LOCAL\n{code};\n#endif\n}}());"),
        );
    }

    pub fn print(&mut self, line: usize, values: &[Value]) {
        self.features.insert("STOCK_PRINT".into());
        self.lowered
            .print_kinds
            .extend(values.iter().map(|v| v.kind.to_owned()));
        let borrow = self.optimization.optimize && values.iter().all(|v| v.pure);
        let code = self.ordered(values, borrow, false, |n| {
            let args = if n.is_empty() {
                String::new()
            } else {
                format!(", {}", n.join(", "))
            };
            format!("kuma_rt::print(kuma_rt::PrintOptions{{}}{args})")
        });
        self.statement(line, format!("{code};"));
    }

    /// Only for checked, already projected native fragments without bindings.
    pub fn native_statement(&mut self, line: usize, fragment: String) {
        self.invalidate_prefix();
        let index = self.lowered.fragments.len();
        self.lowered.fragments.push(fragment);
        self.statement(line, format!("\0{index}\0\n;"));
    }

    pub fn finish(self) -> Lowered {
        self.finish_with(false, false, "")
    }

    fn finish_with(
        mut self,
        uses_power: bool,
        uses_exceptions: bool,
        requirements: &str,
    ) -> Lowered {
        let power = if uses_power { helpers::CPP_POWER } else { "" };
        let rectangles = if self.features.contains("RECTANGLES") {
            checked_templates::RECTANGLES
        } else {
            ""
        };
        let uncaught = if uses_exceptions {
            helpers::UNCAUGHT_EXCEPTION
        } else {
            ""
        };
        let mut body = self.statements.join("\n");
        if let Some(scoped) = self.scope_native_body(&body) {
            body = scoped;
        }
        let mut graphical = String::new();
        let mut graph_drawing = "";
        if self.features.remove("GRAPHICAL_PRINT") {
            // A drawing can be the first use of ac.hpp. If another library
            // also needs it, emit the shared base unconditionally so its
            // inlined ACL dependencies survive a build without LOCAL.
            if requirements.contains("#include \"ac_") {
                graphical.push_str("#include \"ac.hpp\"\n");
            }
            graphical
                .push_str("#ifdef LOCAL // kuma graphical headers\n#include \"ac_visual.hpp\"\n");
            if self.features.remove("GRAPHICAL_POINT") {
                graphical.push_str("#include \"ac_geometry.hpp\"\n");
            }
            let graph = self.features.remove("GRAPHICAL_GRAPH");
            if graph && !requirements.contains("#include \"ac_graph_path.hpp\"") {
                graphical.push_str("#include \"ac_graph_path.hpp\"\n");
            }
            graphical.push_str("#endif\n");
            if graph && !requirements.contains("#include \"ac_graph_algorithms.hpp\"") {
                graph_drawing = "#ifdef LOCAL // kuma graphical headers\n#include \"ac_graph_algorithms.hpp\"\n#endif\n";
            }
        }
        let trace = if self.trace {
            "#ifdef LOCAL\n#include \"trace.hpp\"\n#endif\n"
        } else {
            ""
        };
        self.lowered.rolling_windows = self.rolling.used();
        self.lowered.used_sequence_refinements = self.optimization.used_sequence_refinements;
        let structs = self.struct_format.directive();
        let unsigned = if self.features.contains("STOCK_UNSIGNED_READ") {
            "#define kuma_gen_check_unsigned_input\n"
        } else {
            ""
        };
        let long_double = if self.features.contains("STOCK_LD_READ") {
            "#define kuma_gen_check_ld_input\n"
        } else {
            ""
        };
        let iterator = iterator::methods(&self.features);
        if !iterator.is_empty() {
            self.definitions.insert(0, iterator);
        }
        self.definitions
            .splice(..0, checked_templates::declarations(&self.features));
        let definitions = self.definitions.join("\n");
        let after_headers = self.native.after_headers;
        self.lowered.generated = format!(
            r#"// Generated by Kuma M5. Edit the .kuma source, not this file.
{structs}{unsigned}{long_double}#define kuma_gen_without_mixed_dict_spread
#include "{ENTRY}"
#undef kuma_gen_without_mixed_dict_spread
{graphical}{requirements}{graph_drawing}{power}{rectangles}
{trace}{after_headers}{definitions}
int main() {{
try {{
kuma_rt::init();
{body}
return 0;
}} catch (const std::exception& kuma_gen_error) {{
std::cerr << "Kuma runtime error: " << kuma_gen_error.what() << "\n";
return 1;
}}
{uncaught}}}
"#
        );
        self.lowered.runtime_features = Some(self.features);
        self.lowered
    }
}
