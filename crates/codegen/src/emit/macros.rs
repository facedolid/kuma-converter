//! Keep authored macros active only in native code. Build flags for generated
//! Kuma operations come from the compiler command, before any authored headers.
use crate::select::Names;
use std::fmt::Write;

fn build_flag(name: &str) -> bool {
    matches!(name, "LOCAL" | "NDEBUG")
}

fn restore(code: &mut String, name: &str) {
    writeln!(code, "#undef {name}").unwrap();
    if build_flag(name) {
        writeln!(
            code,
            "#ifdef kuma_gen_build_{name}\n#define {name} 1\n#endif"
        )
        .unwrap();
    }
}

pub(super) fn preamble(code: &mut String, names: &Names) {
    for name in names {
        if build_flag(name) {
            // The reference prepends each flag, so NDEBUG precedes LOCAL.
            code.insert_str(
                0,
                &format!("#ifdef {name}\n#define kuma_gen_build_{name}\n#endif\n"),
            );
        }
        writeln!(code, "#pragma push_macro(\"{name}\")").unwrap();
        restore(code, name);
    }
}

/// The caller chooses the applicable names for this region. Keep the native
/// body separate from its synthetic directives for exact source mapping.
pub(super) fn shield(line: usize, names: &Names) -> (String, String) {
    let mut before = String::new();
    let mut after = String::new();
    for name in names {
        writeln!(
            before,
            "\n#pragma pop_macro(\"{name}\")\n#pragma push_macro(\"{name}\")"
        )
        .unwrap();
    }
    if !names.is_empty() {
        writeln!(before, "#line {line}").unwrap();
    }
    for name in names.iter().rev() {
        after.push('\n');
        restore(&mut after, name);
    }
    (before, after)
}
