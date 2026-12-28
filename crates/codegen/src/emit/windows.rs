//! Direct windows with checked i64 elements and scalar or vector results.
use super::{Emitter, Value};
use crate::rolling::{Callback, Reduction};

/// The caller resolves builtins, rejects window bindings, and proves the
/// vector is an independent named owner and width an observed literal or
/// name. In all other cases keep the original traversal.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum WindowProof {
    Ordinary,
    IndependentDirect,
}

pub enum WindowOp<'a> {
    SumAll,
    CountAll(Value),
    MapSumAll { row: &'a str },
    MapCountLiteral { row: &'a str, key: i64 },
}

fn checked_sum(source: &str) -> String {
    format!("::ac_detail::nested_sum::kuma_reduce<false, long long>({source}, std::identity{{}}, \"sum_all\")")
}

impl Emitter<'_> {
    /// Evaluate the vector, width and optional count key exactly once, in
    /// that order. WindowsView validates the width before any helper runs.
    pub fn windows_i64(
        &mut self,
        source: Value,
        width: Value,
        op: WindowOp<'_>,
        proof: WindowProof,
    ) -> Result<Value, String> {
        if source.cpp_type != "std::vector<long long>"
            || width.kind != "i64"
            || matches!(&op, WindowOp::CountAll(key) if key.kind != "i64")
        {
            return Err("codegen: expected i64 vector, width and key".into());
        }
        let direct = proof == WindowProof::IndependentDirect && source.pure && width.pure;
        self.features.insert("WINDOWS_VIEW".into());
        let windows = Value {
            code: self.ordered(&[source, width], true, true, |n| {
                format!(
                    "::kuma_rt::WindowsView<std::vector<long long>>({}, {})",
                    n[0], n[1]
                )
            }),
            cpp_type: "::kuma_rt::WindowsView<std::vector<long long>>",
            kind: "windows",
            pure: false,
        };
        let value = match op {
            WindowOp::MapSumAll { row } => self.map_windows(windows, row, None, direct),
            WindowOp::MapCountLiteral { row, key } => {
                self.map_windows(windows, row, Some(Value::i64(key)), direct && key >= 0)
            }
            WindowOp::SumAll | WindowOp::CountAll(_) => {
                let mut args = vec![windows];
                if let WindowOp::CountAll(key) = op {
                    args.push(key);
                }
                let code = self.ordered_with(&args, true, true, |e, n| {
                    if direct && e.optimization.extended_sequences() {
                        let reduction = match n.get(1) {
                            Some(key) => Reduction::CountAll(key),
                            None => Reduction::SumAll,
                        };
                        let counter = &mut e.counter;
                        if let Some(code) =
                            e.rolling
                                .window_reduction(&n[0], "i64", reduction, &mut |s| {
                                    Self::numbered(counter, s)
                                })
                        {
                            return code;
                        }
                    }
                    match n.get(1) {
                        Some(key) => format!("::count_all({}, {key})", n[0]),
                        None => checked_sum(&n[0]),
                    }
                });
                Ok(Value {
                    code,
                    cpp_type: "long long",
                    kind: "i64",
                    pure: false,
                })
            }
        };
        self.definitions.append(&mut self.rolling.definitions);
        value
    }

    fn map_windows(
        &mut self,
        windows: Value,
        row: &str,
        key: Option<Value>,
        direct: bool,
    ) -> Result<Value, String> {
        // Allocate the ordinary lambda first, even if its implementation is
        // shared. The following temporary numbers are observable in v2.
        let row = self.local_name(row)?;
        let body = if let Some(key) = &key {
            let agg = self.fresh("aggregate_source");
            let target = self.fresh("needle");
            format!("([&]() {{ auto&& {agg} = {row}; long long {target} = {}; return kuma_rt::count_matching<long long>({agg}, [&](long long value) {{ return value == {target}; }}); }}())", key.code)
        } else {
            let tmp = self.fresh("tmp");
            format!(
                "([&]() {{ auto&& {tmp} = {row}; return {}; }}())",
                checked_sum(&tmp)
            )
        };
        let checked = format!("[&](const auto& {row}) -> long long {{\nreturn {body};\n}}");
        let name = self.fresh("source");
        let callback = if direct && self.optimization.tracks_sequences() {
            let site = match &key {
                Some(key) => Callback::Count {
                    needle: &key.code,
                    key_type: key.kind,
                },
                None => Callback::SumAll(&checked),
            };
            let counter = &mut self.counter;
            self.rolling
                .rolling_callback("i64", "i64", site, &mut |s| Self::numbered(counter, s))
        } else {
            None
        };
        let callback = callback.as_deref().unwrap_or(&checked);
        let code = format!(
            "([&]() {{ auto&& {name} = {}; return {name}.map({callback}); }}())",
            windows.code
        );
        Ok(Value {
            code,
            cpp_type: "std::vector<long long>",
            kind: "vec",
            pure: false,
        })
    }
}
