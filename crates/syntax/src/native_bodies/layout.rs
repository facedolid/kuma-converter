//! Shared delimiter and member analysis for legacy mixed source. Indices refer
//! to the full token array (including NEWLINE). The analysis owns no parser
//! borrow, so expression trials can split '>>' and roll back independently.
use super::*;

#[derive(Debug, PartialEq, Eq)]
pub struct NativeLayout {
    pub pairs: BTreeMap<usize, usize>,
    pub functions: BTreeMap<usize, usize>,
    pub lambdas: BTreeMap<usize, usize>,
    pub bodies: BTreeSet<usize>,
    pub requirements: BTreeSet<usize>,
    pub initializers: BTreeSet<usize>,
    pub initializer_arguments: BTreeMap<usize, usize>,
    pub opaque: BTreeSet<usize>,
    pub macro_calls: BTreeMap<usize, usize>,
    pub members: BTreeMap<usize, MemberRange>,
    /// Opening delimiter to half-open token ranges of individual arguments.
    /// The last range can be empty, e.g. an initializer with a trailing comma.
    pub arguments: BTreeMap<usize, Vec<(usize, usize)>>,
}

impl NativeLayout {
    pub fn new(tokens: &[Token], macros: &BTreeSet<String>) -> Self {
        let mut layout = NativeBodies::new(tokens, macros);
        let mut members = BTreeMap::new();
        layout.members(&mut members);
        let arguments = layout
            .initializer_arguments
            .iter()
            .map(|(&open, &close)| (open, layout.split_arguments(open, close)))
            .collect();
        Self {
            members,
            arguments,
            pairs: layout
                .pairs
                .into_iter()
                .enumerate()
                .filter_map(|(i, pair)| pair.map(|j| (i, j)))
                .collect(),
            functions: layout.functions,
            lambdas: layout.lambdas,
            bodies: layout.bodies,
            requirements: layout.requirements,
            initializers: layout.initializers,
            initializer_arguments: layout.initializer_arguments,
            opaque: layout
                .opaque
                .into_iter()
                .enumerate()
                .filter_map(|(i, hidden)| hidden.then_some(i))
                .collect(),
            macro_calls: layout.macro_calls,
        }
    }
}

impl NativeBodies<'_> {
    fn split_arguments(&self, open: usize, close: usize) -> Vec<(usize, usize)> {
        let mut first = self.following[open];
        let mut cursor = first;
        let mut ranges = Vec::new();
        while cursor < close {
            let text = self.text(cursor);
            if matches!(text, "(" | "[" | "{") {
                if let Some(end) = self.pairs[cursor] {
                    cursor = self.following[end];
                    continue;
                }
            }
            if text == "<" {
                if let Some(end) = self.angles(cursor) {
                    cursor = end;
                    continue;
                }
            }
            if text == "," {
                ranges.push((first, cursor));
                first = self.following[cursor];
            }
            cursor = self.following[cursor];
        }
        ranges.push((first, close));
        ranges
    }
}
