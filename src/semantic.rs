//! Pass the original parsed nodes to sema without duplicating its AST adapter.
use kuma_codegen::{frame::Profile, optimization::for_profile};
use kuma_core::LineIndex;
use kuma_sema::{
    check::{CheckedUnit, Options, SequenceMode},
    frontend::analyze_projected,
    Diagnostic,
};
use kuma_syntax::{Node, Projection};

pub fn check_projected(
    view: &Projection,
    nodes: &[Node],
    filename: &str,
    source: &str,
    profile: Profile,
) -> Result<CheckedUnit, Diagnostic> {
    let projected = !view.includes.is_empty();
    let flags = for_profile(profile, projected);
    let mode = SequenceMode::from_flags(
        flags.tracks_sequences(),
        flags.base_sequences,
        flags.refine_sequences,
        projected,
    );
    let options = Options {
        filename,
        compact_names: false,
        optimize: flags.optimize,
    };
    analyze_projected(source, view, nodes, options, mode).map_err(|mut error| {
        if error.code == "KUMA_SEMA_UNSUPPORTED" {
            error.code = "KUMA_UNSUPPORTED";
        }
        if let Some(site) = error.location {
            if LineIndex::new(source)
                .ranges_from_version1(site.into())
                .is_none()
            {
                return Diagnostic::new("意味解析の診断位置がソースと一致しません")
                    .with_code("KUMA_UNSUPPORTED");
            }
        }
        error
    })
}
