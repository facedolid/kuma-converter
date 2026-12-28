//! Standalone provider order and feature guards from kuma_v2_runtime._headers.
use crate::providers::Headers;
use crate::select::Names;

// The checked runtime emits these includes in declaration order.
const DIRECT: &[(&str, &str)] = &[
    ("INTEGER_RANGE", "kuma_integer_range.hpp"),
    ("WINDOWS_VIEW", "kuma_windows.hpp"),
    ("INTEGRAL_CAST", "kuma_integral_cast.hpp"),
    ("STOCK_LD_READ", "kuma_ld_input.hpp"),
    (
        "STOCK_LINEAR_CONTAINER_READ",
        "kuma_linear_container_input.hpp",
    ),
    ("HEAP_ORDER", "kuma_heap_order.hpp"),
    ("HEAP_BATCH", "kuma_heap_batch.hpp"),
];

const VIEWS: &[(&str, &str)] = &[
    ("ENUMERATE_VIEW", "enumerate_view"),
    ("ZIP_VIEW", "zip_view"),
    ("PRODUCT_VIEW", "product_view"),
    ("ENUMERATE_START", "enumerate_start"),
    ("EAGER_ENUMERATE", "eager_enumerate"),
    ("EAGER_ZIP", "eager_zip"),
    ("ZIP_LONGEST", "zip_longest"),
];

const SLICES: &[(&str, &str)] = &[
    ("SLICE_COPY", "slice_copy"),
    ("SLICE_ASSIGNMENT", "slice_assignment"),
    ("RANGE_SLICE", "range_slice"),
    ("VIEW_SLICE", "view_slice"),
    ("MIXED_SLICE_COPY", "mixed_slice"),
    ("SORTED_LIST_SLICE", "sorted_list_slice"),
];

pub(super) fn supports(feature: &str) -> bool {
    matches!(feature, "VIEW_LENGTH" | "SLICE_BOUNDS")
        || DIRECT
            .iter()
            .chain(VIEWS)
            .chain(SLICES)
            .any(|(f, _)| *f == feature)
}

fn guarded_header(body: &str, guards: &[(&str, &str)], features: &Names) -> Result<String, String> {
    let mut output = String::with_capacity(body.len());
    let mut parents = Vec::new();
    let mut enabled = true;
    for line in body.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("#ifndef kuma_gen_without_") {
            parents.push(enabled);
            let key = rest.split_whitespace().next().unwrap_or_default();
            // Some enclosing guards (mixed_sequence_adapters) have no feature
            // entry. They inherit their parent's state, as in the pinned oracle.
            if let Some((feature, _)) = guards.iter().find(|(_, guard)| *guard == key) {
                enabled &= features.contains(*feature);
            }
        } else if line.starts_with("#endif") {
            enabled = parents.pop().ok_or("前処理の条件が閉じていません")?;
        } else if enabled {
            output.push_str(line);
        }
    }
    if !parents.is_empty() {
        return Err("前処理の条件が閉じていません".into());
    }
    Ok(output)
}

pub(super) fn select(features: &Names, headers: &Headers) -> Result<Vec<(String, String)>, String> {
    let header = |name: &str| {
        headers
            .get(name)
            .ok_or_else(|| format!("未確認のヘッダです {name}"))
    };
    let mut selected = Vec::new();
    for &(feature, name) in DIRECT {
        if features.contains(feature) {
            selected.push((name.into(), header(name)?.clone()));
        }
    }
    let views = features.contains("VIEW_LENGTH") || features.contains("VIEW_SLICE");
    let slices = features.contains("SLICE_BOUNDS");
    for (name, guards, base) in [
        ("kuma_sequence_views.hpp", VIEWS, views),
        ("kuma_slice.hpp", SLICES, slices),
    ] {
        if base || guards.iter().any(|(f, _)| features.contains(*f)) {
            selected.push((
                name.into(),
                guarded_header(header(name)?, guards, features)?,
            ));
        }
    }
    Ok(selected)
}
