//! Temporary delimiter and control-flow suffixes for completion queries.
use crate::{lex, KumaError};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Paren,
    Bracket,
    Brace,
    If,
    While,
    For,
    Switch,
    SwitchBody,
}

struct Frame {
    group: Group,
    separators: usize,
    initialized: bool,
}

impl Frame {
    fn close(self, output: &mut String) {
        let counted = self.group == Group::For && (self.initialized || self.separators > 0);
        if counted {
            for _ in self.separators..2 {
                output.push(';');
            }
        }
        if self.initialized && self.separators == 0 {
            match self.group {
                Group::If => output.push_str("; true"),
                Group::Switch => output.push_str("; 0"),
                _ => {}
            }
        }
        output.push_str(match self.group {
            Group::Brace | Group::SwitchBody => "\n}",
            Group::Bracket => "]",
            _ => ")",
        });
        if counted || matches!(self.group, Group::If | Group::While | Group::Switch) {
            output.push_str(" {}");
        }
    }
}

/// Append missing closers and a final newline to a temporary editor probe.
/// When requested, also finish control headers and pending switch labels.
/// Keep the original buffer for diagnostics and source positions.
pub fn close_completion_probe(
    probe: &str,
    finish_control_headers: bool,
) -> Result<String, KumaError> {
    let tokens = if probe.is_ascii() {
        lex(probe, true)?
    } else {
        crate::lex_native(probe)?
    };
    let mut stack: Vec<Frame> = Vec::new();
    let mut previous = "";
    let mut switch_body = false;
    let mut case_depth = None;
    for token in &tokens {
        let word = token.text.as_str();
        let prior = std::mem::replace(&mut previous, word);
        // A newline can separate a completed switch header from its body,
        // but it interrupts the keyword immediately preceding an open '('.
        if token.kind == "NEWLINE" {
            continue;
        }
        let opens_switch = std::mem::take(&mut switch_body);
        match word {
            "(" | "[" | "{" => {
                let group = match word {
                    "[" => Group::Bracket,
                    "{" if opens_switch => Group::SwitchBody,
                    "{" => Group::Brace,
                    _ if finish_control_headers => match prior {
                        "if" => Group::If,
                        "while" => Group::While,
                        "for" => Group::For,
                        "switch" => Group::Switch,
                        _ => Group::Paren,
                    },
                    _ => Group::Paren,
                };
                stack.push(Frame {
                    group,
                    separators: 0,
                    initialized: false,
                });
            }
            ")" | "]" | "}" => {
                // Like the reference probe, even a mismatched closer consumes
                // one frame. The real parser still reports invalid nesting.
                if case_depth == Some(stack.len()) {
                    case_depth = None;
                }
                if let Some(frame) = stack.pop() {
                    switch_body = frame.group == Group::Switch;
                }
            }
            "case" if stack.last().is_some_and(|f| f.group == Group::SwitchBody) => {
                case_depth = Some(stack.len());
            }
            ":" if case_depth == Some(stack.len()) => case_depth = None,
            ";" | "=" | ":=" => {
                if let Some(frame) = stack.last_mut() {
                    if word == ";" {
                        frame.separators += 1;
                    } else {
                        frame.initialized = true;
                    }
                }
            }
            _ => {}
        }
    }
    let mut output = probe.to_owned();
    while let Some(frame) = stack.pop() {
        if case_depth == Some(stack.len() + 1) {
            output.push(':');
        }
        frame.close(&mut output);
    }
    output.push('\n');
    Ok(output)
}
