//! Non-void return checks from `Compiler.definitely_returns`.
//!
//! Summarize each block once. Its answer as a function of whether the
//! following statements return can only be true, the input, or false.
//! Loops are conservatively `Next`, even if their bodies always return.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Flow {
    /// A return or throw on every path.
    Exit,
    /// Some path needs the following statements to return.
    #[default]
    Next,
    /// Some path breaks or continues, bypassing the following statements.
    Jump,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Case {
    pub is_default: bool,
    pub body: Flow,
}

impl Flow {
    /// Use false at function boundaries.
    pub fn definitely_returns(self, fallthrough: bool) -> bool {
        match self {
            Self::Exit => true,
            Self::Next => fallthrough,
            Self::Jump => false,
        }
    }

    /// Compose two consecutive statements in source order.
    pub fn then(self, next: Self) -> Self {
        match self {
            Self::Next => next,
            _ => self,
        }
    }

    pub fn block(statements: impl IntoIterator<Item = Self>) -> Self {
        statements.into_iter().fold(Self::Next, Self::then)
    }

    /// Combine alternatives, using Next for an absent else.
    pub fn branch(self, other: Self) -> Self {
        match (self, other) {
            (Self::Exit, Self::Exit) => Self::Exit,
            (Self::Jump, _) | (_, Self::Jump) => Self::Jump,
            _ => Self::Next,
        }
    }

    /// The cleanup supplies the continuation for both the body and handlers.
    pub fn try_catch(self, handlers: impl IntoIterator<Item = Self>, cleanup: Self) -> Self {
        handlers.into_iter().fold(self, Self::branch).then(cleanup)
    }

    /// Every label is an entry point. A missing default or a break can
    /// reach the statements after the switch.
    pub fn switch(cases: &[Case]) -> Self {
        let mut has_default = false;
        let mut next_returns = false;
        for case in cases.iter().rev() {
            has_default |= case.is_default;
            next_returns = case.body.definitely_returns(next_returns);
            if !next_returns {
                return Self::Next;
            }
        }
        if has_default { Self::Exit } else { Self::Next }
    }
}
