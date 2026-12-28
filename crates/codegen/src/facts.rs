//! Bounded facts for resolved, independent owners in one lowering.
//! Events describe already checked statements. No syntax is inferred here.
use crate::optimization::Optimization;

const MAX_OWNERS: usize = 4;

/// The generated code uniquely identifies the resolved binding. Independence
/// must be rechecked on lookup, including outstanding aliases and iterators.
#[derive(Debug, Clone, Copy)]
pub struct Owner<'a> {
    pub name: &'a str,
    pub code: &'a str,
    pub cpp_type: &'a str,
    pub independent: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fact {
    Less,
    Greater,
    Prefix2d,
    Prefix3d,
    Bfs,
}

impl Fact {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Less => "less",
            Self::Greater => "greater",
            Self::Prefix2d => "prefix_sum2d",
            Self::Prefix3d => "prefix_sum3d",
            Self::Bfs => "bfs",
        }
    }

    fn reversed(self) -> Option<Self> {
        match self {
            Self::Less => Some(Self::Greater),
            Self::Greater => Some(Self::Less),
            _ => None,
        }
    }

    fn accepts(self, mut ty: &str) -> bool {
        let rank = match self {
            Self::Less | Self::Greater => 1,
            Self::Prefix2d => 2,
            Self::Prefix3d => 3,
            Self::Bfs => return ty == "::ac_graph_detail::CheckedShortestPath",
        };
        for _ in 0..rank {
            let Some(inner) = ty
                .strip_prefix("std::vector<")
                .and_then(|t| t.strip_suffix('>'))
            else {
                return false;
            };
            ty = inner;
        }
        matches!(
            ty,
            "int" | "long long" | "::i128" | "unsigned int" | "unsigned long long" | "::u128"
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {
    Read,
    /// Mutation, alias, unknown call, branch, exception or other barrier.
    /// Invalidate before lowering, and do not track inside opaque statements.
    Barrier,
    /// True only for an observed loop source and a proven read-only *entire*
    /// body. A write in one iteration precedes the first read of the next.
    EnterLoop {
        read_only: bool,
    },
    ExitLoop,
    /// Commit a recognized producer after lowering it without using facts.
    /// For full sorts, source is the independent named vector, if any.
    /// In-place sorts use the same owner twice. Other producers use None.
    Produce {
        owner: Owner<'a>,
        fact: Fact,
        source: Option<Owner<'a>>,
    },
    /// Full in-place reverse with no additional arguments.
    Reverse(Owner<'a>),
    /// Single inferred value declaration, proven to preserve or reverse order.
    Inherit {
        source: Owner<'a>,
        target: Owner<'a>,
        reverse: bool,
    },
}

#[derive(Debug)]
struct Entry {
    name: String,
    code: String,
    cpp_type: String,
    fact: Fact,
}

#[derive(Debug, Default)]
pub struct Facts {
    // Establishment order, not access order. At most four entries.
    entries: Vec<Entry>,
}

impl Facts {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn known(&self, owner: Owner<'_>) -> Option<Fact> {
        self.entries
            .iter()
            .find(|e| {
                owner.independent
                    && e.name == owner.name
                    && e.code == owner.code
                    && e.cpp_type == owner.cpp_type
            })
            .map(|e| e.fact)
    }

    pub fn get(&self, owner: Owner<'_>) -> Option<&'static str> {
        self.known(owner).map(Fact::as_str)
    }

    /// For already resolved emitter values whose generated names are unique
    /// within this translation unit. Never pass an unresolved source name.
    pub fn get_generated(
        &self,
        code: &str,
        cpp_type: &str,
        independent: bool,
    ) -> Option<&'static str> {
        self.entries
            .iter()
            .find(|e| independent && e.code == code && e.cpp_type == cpp_type)
            .map(|e| e.fact.as_str())
    }

    fn establish(&mut self, owner: Owner<'_>, fact: Fact) {
        if !owner.independent
            || owner.name.is_empty()
            || owner.code.is_empty()
            || !fact.accepts(owner.cpp_type)
        {
            return;
        }
        self.entries.retain(|e| e.name != owner.name);
        if self.entries.len() == MAX_OWNERS {
            self.entries.remove(0);
        }
        self.entries.push(Entry {
            name: owner.name.to_owned(),
            code: owner.code.to_owned(),
            cpp_type: owner.cpp_type.to_owned(),
            fact,
        });
    }

    pub fn apply(&mut self, event: Event<'_>, optimization: &mut Optimization) {
        if !optimization.tracks_sequences() {
            self.clear();
            return;
        }
        let extended = optimization.extended_sequences();
        match event {
            Event::Read | Event::EnterLoop { read_only: true } => {}
            Event::Barrier | Event::ExitLoop | Event::EnterLoop { read_only: false } => {
                self.clear()
            }
            Event::Produce {
                owner,
                fact,
                source,
            } => {
                let local_sort = extended
                    && matches!(fact, Fact::Less | Fact::Greater)
                    && source.is_some_and(|s| s.independent && fact.accepts(s.cpp_type));
                if !local_sort {
                    self.clear();
                }
                if extended || !matches!(fact, Fact::Prefix3d | Fact::Bfs) {
                    self.establish(owner, fact);
                }
            }
            Event::Reverse(owner) => {
                let Some(order) = self.known(owner).and_then(Fact::reversed) else {
                    self.clear();
                    return;
                };
                if !extended {
                    self.clear();
                }
                self.establish(owner, order);
            }
            Event::Inherit {
                source,
                target,
                reverse,
            } => {
                // The observation of reversed() itself uses a refinement,
                // even when there is no known order to transfer.
                if !optimization.allow_sequence_refinements() {
                    if reverse {
                        self.clear();
                    }
                    return;
                }
                if reverse {
                    optimization.used_sequence_refinements = true;
                    if !source.independent || !Fact::Less.accepts(source.cpp_type) {
                        self.clear();
                        return;
                    }
                }
                // A derived order never evicts an explicitly established fact.
                if self.entries.len() == MAX_OWNERS
                    || source.code == target.code
                    || source.cpp_type != target.cpp_type
                    || !target.independent
                    || !Fact::Less.accepts(source.cpp_type)
                {
                    return;
                }
                let order = self.known(source);
                if let Some(order) = if reverse {
                    order.and_then(Fact::reversed)
                } else {
                    order
                } {
                    optimization.used_sequence_refinements = true;
                    self.establish(target, order);
                }
            }
        }
    }
}
