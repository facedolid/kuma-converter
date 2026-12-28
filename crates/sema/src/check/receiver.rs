//! Pure v2's collection overload probes consume temporary names and report
//! references, even for candidates that do not match. Never emit probe code.
use super::{Checker, Result};
use crate::{
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::Value,
};
use std::collections::BTreeSet;

// Number of earlier candidates tested before a supported overload matches.
// Global functions and sorted-index lookups have no extra receiver probes.
pub(super) fn probes(call: &Expr<'_>) -> u64 {
    let E::Call {
        method: true, name, ..
    } = call.kind
    else {
        return 0;
    };
    match name {
        "pop_back" | "assign" | "reversed" | "any" | "find" => 1,
        "push" | "push_back" | "reserve" | "all" => 2,
        "sum" | "contains" | "at" => 3,
        "erase" | "insert" => 4,
        "clear" | "get" => 5,
        "count" => 6,
        "empty" => 10,
        "size" => 24,
        _ => 0,
    }
}

impl Checker<'_> {
    pub(super) fn receiver(
        &mut self,
        scope: &mut Scope,
        call: &Expr<'_>,
        source: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        self.receiver_with_probes(scope, call, source, protected, probes(call))
    }

    pub(super) fn receiver_with_probes(
        &mut self,
        scope: &mut Scope,
        call: &Expr<'_>,
        source: &Expr<'_>,
        protected: &BTreeSet<String>,
        extra: u64,
    ) -> Result<Value> {
        // A heap can be reached after queue/stack candidates even when
        // the generic fallback would not normally require a preview.
        let adaptive = matches!(
            call.kind,
            E::Call {
                method: true,
                name: "top" | "front" | "back" | "pop" | "popv" | "emplace" | "reset",
                ..
            } | E::KeywordCall {
                name: "push" | "emplace" | "reset",
                method: true,
                ..
            }
        );
        let adaptive = adaptive || matches!(super::bitset::method(call), Some(("set", _)));
        if (extra == 0 && !adaptive) || (scope.trace.is_none() && matches!(source.kind, E::Name(_)))
        {
            return self.expr(scope, source, None, protected);
        }
        // Measure one preview. Nested previews account for their repeated
        // visits by advancing the allocator instead of recursive re-lowering.
        let first_slot = self.native.slots.len();
        let mut before = scope.probe_start();
        let first_definition = self.definition_info.len();
        let nested = std::mem::replace(&mut self.probing, true);
        let effects = std::mem::take(&mut scope.effects);
        let preview = self.expr(scope, source, None, protected);
        self.probing = nested;
        let preview_effects = std::mem::replace(&mut scope.effects, effects);
        let preview = preview?;
        let kind = preview.ty.name.as_str();
        let extra = match call.kind {
            // reset probes optional and bitset before the positional fallback.
            E::Call {
                name: "reset",
                method: true,
                ..
            }
            | E::KeywordCall {
                name: "reset",
                method: true,
                ..
            } if kind != "optional" => {
                1 + u64::from(kind != "bitset" && matches!(call.kind, E::Call { .. }))
            }

            E::Call {
                name, method: true, ..
            }
            | E::KeywordCall {
                name, method: true, ..
            } if kind == "setpq" => match name {
                "push" | "top" | "pop" | "popv" => 0,
                "emplace" => 1,
                "size" | "empty" => 2,
                _ => extra,
            },
            E::Call {
                name, method: true, ..
            }
            | E::KeywordCall {
                name, method: true, ..
            } if kind == "dynamic_bitset" => match name {
                "size" => 15,
                "count" => 4,
                "set" => 2,
                "test" => 1,
                _ => extra,
            },
            E::Call {
                name: "count_if",
                method: true,
                ..
            } if extra == 2 && matches!(kind, "vec" | "deque" | "string") => 1,
            E::Call {
                name: "size" | "empty" | "at",
                method: true,
                ..
            } if matches!(kind, "multimap" | "unordered_map" | "unordered_multimap") => 1,
            E::Call {
                name: "clear" | "insert" | "erase" | "erase_one" | "values" | "get" | "reserve",
                method: true,
                ..
            } if matches!(kind, "multimap" | "unordered_map" | "unordered_multimap") => 0,
            E::Call {
                name: "count" | "contains",
                method: true,
                ..
            } if matches!(
                kind,
                "multiset"
                    | "unordered_set"
                    | "unordered_multiset"
                    | "multimap"
                    | "unordered_map"
                    | "unordered_multimap"
            ) =>
            {
                0
            }
            E::Call {
                name: "unique" | "remove" | "remove_if",
                method: true,
                ..
            }
            | E::KeywordCall {
                name: "unique" | "remove" | "remove_if",
                method: true,
                ..
            } if kind == "list" => 0,
            E::Call {
                name: "front" | "back" | "popv",
                ..
            }
            | E::KeywordCall {
                name: "front" | "back" | "popv",
                ..
            } if kind == "list" => 1,
            E::Call {
                name: "pop_back", ..
            } if matches!(kind, "list" | "deque") => 0,
            E::Call {
                name: "clear",
                method: true,
                ..
            } if matches!(kind, "list" | "deque") => 3,
            E::Call {
                name: "push_back", ..
            } if matches!(kind, "list" | "deque") => 0,
            E::Call {
                name, method: true, ..
            }
            | E::KeywordCall {
                name, method: true, ..
            } if matches!(kind, "queue" | "stack") => match name {
                "push" | "top" | "front" | "back" | "pop" | "popv" => 0,
                "emplace" => 1,
                "size" | "empty" => 2,
                _ => extra,
            },
            E::Call {
                name, method: true, ..
            }
            | E::KeywordCall {
                name, method: true, ..
            } if matches!(kind, "min_heap" | "max_heap") => match name {
                "push" | "top" | "pop" | "popv" => 1,
                "emplace" => 2,
                "front" | "back" => 3,
                "size" => 17,
                "empty" => 7,
                _ => extra,
            },
            E::Call { name: "size", .. }
                if matches!(
                    preview.ty.name.as_str(),
                    "unordered_set" | "unordered_multiset" | "multiset"
                ) =>
            {
                1
            }
            E::Call { name: "size", .. }
                if matches!(preview.ty.name.as_str(), "list" | "deque") =>
            {
                16
            }
            E::Call { name: "empty", .. }
                if matches!(preview.ty.name.as_str(), "list" | "deque") =>
            {
                6
            }
            E::Call { name: "size", .. } if preview.ty.name == "coordinate_compressor" => 18,
            E::Call {
                name: "transform",
                method: true,
                ..
            } if kind == "optional" => 0,
            E::Call {
                name: "emplace",
                method: true,
                ..
            } if kind != "optional" => 3,
            E::KeywordCall {
                name: "emplace",
                method: true,
                ..
            } if kind != "optional" => 2,
            E::Call { name: "size", .. } if preview.ty.name == "aho_corasick" => 8,
            _ if kind == "bitset" => super::bitset::method(call).map_or(extra, |(_, n)| n),
            E::Call { name: "count", .. } if super::graph::component(&preview.ty.name) => 5,
            E::Call { name: "count", .. } if call.args.len() != 2 => 5,
            _ => extra,
        };
        if extra == 0 {
            scope.effects.merge(&preview_effects);
            return Ok(preview);
        }
        // A fresh lambda parameter can occur in each native fragment.
        // Rebind actual operands rather than copying the first C++ slot.
        if first_slot != self.native.slots.len() {
            for _ in 1..extra {
                self.probing = true;
                let effects = std::mem::take(&mut scope.effects);
                let repeat = self.expr(scope, source, None, protected);
                self.probing = nested;
                scope.effects = effects;
                repeat?;
            }
            return self.expr(scope, source, None, protected);
        }
        // Lowering helpers have a single name per definition. Repeated
        // overload previews reuse it, even when the receiver is nested.
        before.0 += self
            .definition_info
            .iter()
            .skip(first_definition)
            .filter(|def| def.generated_helper)
            .count() as u64;
        scope.repeat_probes(before, if nested { extra } else { extra - 1 })?;
        if nested {
            return Ok(preview);
        }
        self.expr(scope, source, None, protected)
    }
}
