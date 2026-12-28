//! Replace the checked conversion of a small literal matrix only when it is
//! the sole conversion observed by the checker. Count semantic visits, not
//! spellings: a closure can be unused or specialized more than once.
use crate::{
    program::{Expr, ExprKind as E, Statement, StatementKind as S},
    scope::Scope,
    value::Value,
};

#[derive(Clone)]
pub(super) struct Site<'a> {
    call: &'a Expr<'a>,
    name: &'a str,
    size: usize,
    edges: Vec<(usize, usize)>,
    visits: usize,
    matched: bool,
    pub(super) emit: bool,
}

impl<'a> Site<'a> {
    pub(super) fn find(nodes: &'a [Statement<'a>]) -> Option<Self> {
        let site = nodes
            .windows(2)
            .find_map(|pair| Self::pair(&pair[0], &pair[1]))?;
        if nodes
            .iter()
            .any(|stmt| matches!(stmt.kind, S::Function { .. } | S::Record { .. }))
        {
            return None;
        }
        Some(site)
    }

    fn pair(first: &'a Statement<'a>, second: &'a Statement<'a>) -> Option<Self> {
        let S::Declare {
            names, init: call, ..
        } = &second.kind
        else {
            return None;
        };
        let E::KeywordCall {
            name: "to_graph_from_matrix",
            method: true,
            keywords,
        } = &call.kind
        else {
            return None;
        };
        let ([owner], [("directed", flag)]) = (call.args.as_slice(), keywords.as_slice()) else {
            return None;
        };
        if names.len() != 1
            || !matches!(
                flag.kind,
                E::Literal {
                    ty: "bool",
                    raw: "true"
                }
            )
        {
            return None;
        }
        let S::Declare {
            names,
            annotation: None,
            init,
            ..
        } = &first.kind
        else {
            return None;
        };
        let ([name], E::Name(receiver), E::Array) = (names.as_slice(), &owner.kind, &init.kind)
        else {
            return None;
        };
        let size = init.args.len();
        if name != receiver || !(1..=4).contains(&size) {
            return None;
        }
        let mut edges = Vec::new();
        for (i, row) in init.args.iter().enumerate() {
            if !matches!(row.kind, E::Array) || row.args.len() != size {
                return None;
            }
            for (j, cell) in row.args.iter().enumerate() {
                match cell.kind {
                    E::Literal {
                        ty: "i64",
                        raw: "0",
                    } => {}
                    E::Literal {
                        ty: "i64",
                        raw: "1",
                    } if edges.len() < 4 => edges.push((i, j)),
                    _ => return None,
                }
            }
        }
        Some(Self {
            call,
            name,
            size,
            edges,
            visits: 0,
            matched: false,
            emit: false,
        })
    }

    pub(super) fn confirmed(&self) -> bool {
        self.visits == 1 && self.matched
    }

    pub(super) fn observe(
        &mut self,
        scope: &Scope,
        node: &Expr<'_>,
        matrix: &Value,
    ) -> Option<String> {
        self.visits += 1;
        if !std::ptr::eq(self.call, node)
            || !scope.find(self.name).is_some_and(|s| s.code == matrix.code)
            || matrix.ty.name != "vec"
            || !matches!(matrix.ty.args.as_slice(), [row] if row.name == "vec"
                && matches!(row.args.as_slice(), [item] if item.name == "i64"))
        {
            return None;
        }
        self.matched = true;
        if !self.emit {
            return None;
        }
        let adds = self
            .edges
            .iter()
            .map(|(i, j)| format!("g.add_edge({i},{j},1LL);"))
            .collect::<Vec<_>>()
            .join(" ");
        Some(format!(
            "([]() {{ ::ac_graph_detail::CheckedGraph g({},true); {adds} return g; }}())",
            self.size
        ))
    }
}
