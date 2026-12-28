//! Decoded pieces of an interpolated literal, before UTF-8 emission.
use crate::Value;
use std::fmt;

/// Offsets are Unicode code points within one decoded literal piece. The
/// end of the first consecutive run is exclusive. This is not a source span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InterpolationTextError {
    Surrogate {
        first: u16,
        start: usize,
        end: usize,
    },
    InvalidSegment,
}

impl fmt::Display for InterpolationTextError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self::Surrogate { first, start, end } = self else {
            return out.write_str("invalid interpolated text segment");
        };
        out.write_str("'utf-8' codec can't encode ")?;
        if end.saturating_sub(*start) == 1 {
            write!(out, "character '\\u{first:04x}' in position {start}")?;
        } else {
            write!(
                out,
                "characters in position {start}-{}",
                end.saturating_sub(1)
            )?;
        }
        out.write_str(": surrogates not allowed")
    }
}
impl std::error::Error for InterpolationTextError {}

impl Value {
    /// Convert one entry of an interpolated node's extra["texts"] for emission,
    /// **after** checking the embedded expressions. Ordinary entries are Str.
    /// An unencodable entry is a Tuple of nonempty Str runs and Int surrogate
    /// values, in order. In particular two adjacent escaped surrogate values
    /// remain two code points, unlike a UTF-16 pair on the JSON wire.
    pub fn interpolation_text(&self) -> Result<&str, InterpolationTextError> {
        use InterpolationTextError::{InvalidSegment, Surrogate};
        let parts = match self {
            Value::Str(s) => return Ok(s),
            Value::Tuple(parts) => parts,
            _ => return Err(InvalidSegment),
        };
        let mut index = 0usize;
        let mut error = None;
        let mut previous_text = false;
        for part in parts {
            match part {
                Value::Str(s) if !s.is_empty() && !previous_text => {
                    previous_text = true;
                    index = index.checked_add(s.chars().count()).ok_or(InvalidSegment)?;
                }
                Value::Int(code @ 0xd800..=0xdfff) => {
                    previous_text = false;
                    let next = index.checked_add(1).ok_or(InvalidSegment)?;
                    match &mut error {
                        None => {
                            error = Some(Surrogate {
                                first: *code as u16,
                                start: index,
                                end: next,
                            })
                        }
                        Some(Surrogate { end, .. }) if *end == index => *end = next,
                        _ => {}
                    }
                    index = next;
                }
                _ => return Err(InvalidSegment),
            }
        }
        Err(error.unwrap_or(InvalidSegment))
    }
}
