use std::fmt::Write;

/// Typed formatter use is independent of declaring a record. Only the
/// unconditional form requires the full runtime for non-LOCAL builds.
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub enum StructFormat {
    #[default]
    None,
    Local,
    Always,
}

impl StructFormat {
    pub(super) fn directive(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Local => "#ifdef LOCAL\n#define kuma_gen_struct_format\n#endif\n",
            Self::Always => "#define kuma_gen_struct_format\n",
        }
    }
}

/// Emit one checked Kuma record before the function prototypes.
///
/// Pass the original identifier and a nonempty list of unique field names
/// paired with their resolved C++ types, in declaration order. The caller
/// validates the identifiers and types and selects the formatting macro.
pub fn record_definition(name: &str, fields: &[(&str, &str)]) -> String {
    let cpp = format!("kuma_gen_type_{name}");
    let mut out = format!("struct {cpp} {{\n");
    let mut types = String::new();
    let mut members = String::new();
    let mut names = String::new();
    let mut descriptions = String::new();
    for (i, &(field, ty)) in fields.iter().enumerate() {
        let member = format!("kuma_field_{field}");
        writeln!(out, "{ty} {member}{{}};").unwrap();
        if i != 0 {
            types.push_str(", ");
            members.push_str(", ");
            names.push_str(", ");
            descriptions.push(' ');
        }
        write!(types, "decltype({member})").unwrap();
        members.push_str(&member);
        write!(names, "v.{member}").unwrap();
        write!(descriptions, "field(\"{field}\", v.{member});").unwrap();
    }
    write!(
        out,
        r#"using kuma_gen_owned_record = void;
using kuma_gen_value_types = std::tuple<{types}>;
auto kuma_gen_value_fields() const {{ return std::tie({members}); }}
friend auto kuma_fields({cpp}& v) {{ return std::tie({names}); }}
friend auto kuma_fields(const {cpp}& v) {{ return std::tie({names}); }}
#ifdef kuma_gen_struct_format
template<class F> friend void kuma_describe(const {cpp}& v, F&& visit) {{
visit("{name}", [&](auto field) {{ {descriptions} }});
}}
#endif
bool operator==(const {cpp}&) const = default;
auto operator<=>(const {cpp}&) const = default;
}};"#
    )
    .unwrap();
    out
}
