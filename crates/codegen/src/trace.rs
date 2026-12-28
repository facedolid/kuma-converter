//! Private LOCAL trace. The public C++ macros and user fragment lookup remain
//! independent of the checked formatter.
use crate::lex::non_code;

pub(crate) fn named_trace(header: &str, structures: bool, wide: bool) -> Result<String, String> {
    let invalid = "固定したヘッダと一致しません";
    let begin = header
        .find("inline std::vector<std::string> trace_split_names(")
        .ok_or(invalid)?;
    let rest = &header[begin..];
    let suffix = &rest[rest
        .find("template <typename T>\nconcept StringLike")
        .ok_or(invalid)?..];
    let function = suffix.find("void trace_impl_named(").ok_or(invalid)?;
    let end = function + suffix[function..].find("\n}\n").ok_or(invalid)? + 3;
    let text = format!("{}{}{}\n", &header[..begin], &suffix[..end], "}");
    let mut out = String::new();
    let mut skip = false;
    for line in text.split_inclusive('\n') {
        if !structures && line == "#ifdef kuma_gen_struct_format\n" {
            skip = true;
        }
        if !skip && !line.trim().is_empty() && !line.trim_start().starts_with("//") {
            out.push_str(line);
        }
        if line == "#endif\n" {
            skip = false;
        }
    }
    if wide {
        let branch = "if constexpr (std::is_same_v<U, std::nullptr_t>) {";
        out = out.replace(branch,&format!("if constexpr (std::same_as<U, __int128> || std::same_as<U, unsigned __int128>) {{\n        ::kuma_rt::write_wide(os, value);\n    }} else {branch}"));
    }
    Ok(out.replace("namespace debug {", "namespace kuma_gen_trace {"))
}

pub(crate) fn private_trace_calls(generated: &str) -> String {
    let mut out = String::with_capacity(generated.len());
    let mut last = 0;
    let mut copy = |start, end| {
        out.push_str(&generated[last..start].replace(
            "::debug::trace_impl_named(",
            "::kuma_gen_trace::trace_impl_named(",
        ));
        out.push_str(&generated[start..end]);
        last = end;
    };
    non_code(generated, &mut copy);
    copy(generated.len(), generated.len());
    out
}
