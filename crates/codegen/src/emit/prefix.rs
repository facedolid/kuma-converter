//! Checked prefix builders and range_sum on i64 arrays.
use super::{Emitter, Value};
use crate::facts::{Event, Fact, Owner};
use crate::rectangle::{self, Table};
use crate::volume;

const VECTOR: &str = "std::vector<long long>";
const MATRIX: &str = "std::vector<std::vector<long long>>";
const VOLUME: &str = "std::vector<std::vector<std::vector<long long>>>";
const OWNED: &str = "kuma_rt::Prefix2D<long long>";

/// The caller has resolved the builtin. Independent means an inferred,
/// single-name declaration with an observed input and no alias or escape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixBuilder {
    Ordinary,
    Independent,
    Owned2D,
}

impl Emitter<'_> {
    pub fn read_matrix_i64(
        &mut self,
        line: usize,
        column: usize,
        dimensions: [Value; 2],
    ) -> Result<Value, String> {
        if dimensions.iter().any(|n| n.kind != "i64") {
            return Err("codegen: expected i64 matrix dimensions".into());
        }
        self.features.extend(
            [
                "STOCK_READ",
                "STOCK_VECTOR",
                "STOCK_MATRIX",
                "STOCK_INPUT_DIMENSION",
            ]
            .map(String::from),
        );
        let call = self.ordered(&dimensions, false, true, |n| {
            format!("kuma_rt::read_mat<long long>(::kuma_rt::checked_input_dimension({}), ::kuma_rt::checked_input_dimension({}))", n[0], n[1])
        });
        Ok(Value {
            code: self.input_location(line, column, &call),
            cpp_type: MATRIX,
            kind: "vec",
            pure: false,
        })
    }

    pub fn nested_i64(&mut self, elements: &[Value]) -> Result<Value, String> {
        let inner = elements.first().map(|v| v.cpp_type);
        let outer = match inner {
            Some(VECTOR) => MATRIX,
            Some(MATRIX) => VOLUME,
            _ => return Err("codegen: expected i64 rows or planes".into()),
        };
        if elements.iter().any(|v| Some(v.cpp_type) != inner) {
            return Err("codegen: inconsistent array rank".into());
        }
        self.vector_literal(elements, outer)
    }

    /// A mutation, unknown call, alias, branch or exit from a loop kills
    /// the live fact. The sema adapter must report barriers before lowering
    /// their expressions. A new prefix builder also kills the previous fact.
    pub fn invalidate_prefix(&mut self) {
        self.sequence_event(Event::Barrier);
    }

    pub fn bind_prefix_i64(
        &mut self,
        line: usize,
        name: &str,
        source: Value,
        builder: PrefixBuilder,
    ) -> Result<Value, String> {
        self.invalidate_prefix();
        let (code, cpp_type, kind) = match (source.cpp_type, builder) {
            (MATRIX, PrefixBuilder::Owned2D) => (
                self.ordered(&[source], true, true, |n| format!("{OWNED}({})", n[0])),
                OWNED,
                "prefix2d",
            ),
            (_, PrefixBuilder::Owned2D) => return Err("codegen: prefix2d requires a matrix".into()),
            (VECTOR, _) => (
                self.ordered(&[source], true, true, |n| {
                    format!("::kuma_rt::checked_prefix_sum({})", n[0])
                }),
                VECTOR,
                "vec",
            ),
            (MATRIX, _) => (
                format!("::kuma_rt::checked_prefix_sum2d({})", source.code),
                MATRIX,
                "vec",
            ),
            (VOLUME, _) => (
                format!("::kuma_rt::checked_prefix_sum3d({})", source.code),
                VOLUME,
                "vec",
            ),
            _ => return Err("codegen: expected i64 prefix source".into()),
        };
        let bound = self.bind(
            line,
            name,
            Value {
                code,
                cpp_type,
                kind,
                pure: false,
            },
        )?;
        if builder == PrefixBuilder::Independent && matches!(cpp_type, MATRIX | VOLUME) {
            self.sequence_event(Event::Produce {
                owner: Owner {
                    name,
                    code: &bound.code,
                    cpp_type,
                    independent: true,
                },
                fact: if cpp_type == MATRIX {
                    Fact::Prefix2d
                } else {
                    Fact::Prefix3d
                },
                source: None,
            });
        }
        Ok(bound)
    }

    fn box_sum_name(&mut self, suffix: &str) -> String {
        if suffix != "box_sum" {
            return self.fresh(suffix);
        }
        if let Some(name) = &self.box_helper {
            return name.clone();
        }
        let name = self.fresh(suffix);
        self.definitions
            .push(volume::BOX_SUM.replace("HELPER", &name));
        self.box_helper = Some(name.clone());
        name
    }

    /// Retains all shape and border checks for raw tables and copies.
    pub fn range_sum_i64(&mut self, source: &Value, bounds: &[Value]) -> Result<Value, String> {
        if bounds.iter().any(|value| value.kind != "i64") {
            return Err("codegen: expected i64 bounds".into());
        }
        // Only independent bindings are registered. The caller reports
        // aliases and writes before lowering any affected expression.
        let fact = self
            .facts
            .get_generated(&source.code, source.cpp_type, true);
        let endpoints: Vec<_> = bounds.iter().map(|v| (v.kind, v.code.as_str())).collect();
        let code = match (source.cpp_type, endpoints.as_slice()) {
            (VECTOR, &[_, _]) => {
                let seq = self.fresh("prefix");
                let body = self.ordered(bounds, false, true, |n| {
                    let (l, r) = (&n[0], &n[1]);
                    format!("([&]() -> long long {{ if ({l} < 0 || {l} > {r} || static_cast<unsigned long long>({r}) >= {seq}.size()) throw std::out_of_range(\"range_sum: require 0 <= l <= r < prefix size\"); if ({l} == {r}) return {{}}; return ::kuma_rt::checked_prefix_value<true>({seq}[{r}], {seq}[{l}]); }}())")
                });
                Some(format!("([&]() {{ auto&& {seq} = {}; return {body}; }}())", source.code))
            }
            (MATRIX | OWNED, &[y0,x0,y1,x1]) => {
                let table = if source.cpp_type == OWNED { Table::Owned } else { Table::Integer };
                let plan = self.optimization.prefix_plan(fact, "i64", 2);
                rectangle::range_sum(&source.code, table, [y0,x0,y1,x1], plan, &mut |s| self.fresh(s))
            }
            (VOLUME, &[z0,y0,x0,z1,y1,x1]) => {
                let plan = self.optimization.prefix_plan(fact, "i64", 3);
                volume::range_sum(&source.code, "i64", [z0,y0,x0,z1,y1,x1], plan, &mut |s| self.box_sum_name(s))
            }
            _ => None,
        }.ok_or("codegen: inconsistent prefix rank or endpoints")?;
        Ok(Value {
            code,
            cpp_type: "long long",
            kind: "i64",
            pure: false,
        })
    }
}
