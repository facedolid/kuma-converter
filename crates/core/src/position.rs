/// Half-open UTF-8 byte offsets into the unmodified input, including its line endings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Reject reversed, out-of-bounds and split-codepoint spans.
    pub fn slice(self, source: &str) -> Option<&str> {
        source.get(self.start..self.end)
    }
}

/// One-based line and Unicode scalar column for Kuma diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    pub line: usize,
    pub column: usize,
}

/// Zero-based LSP line and UTF-16 code unit offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf16Position {
    pub line: usize,
    pub character: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf16Range {
    pub start: Utf16Position,
    pub end: Utf16Position,
}

/// Version 1 JSON uses an exclusive end, even at EOF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Version1Range {
    pub start: Position,
    pub end: Position,
}

/// A file-wide diagnostic has no JSON location and a zero LSP range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticRanges {
    pub version1: Option<Version1Range>,
    pub lsp: Utf16Range,
}

/// One index per immutable buffer. CRLF, CR and LF are line breaks.
#[derive(Debug)]
pub struct LineIndex<'a> {
    source: &'a str,
    starts: Vec<usize>,
}

impl<'a> LineIndex<'a> {
    pub fn new(source: &'a str) -> Self {
        let mut starts = vec![0];
        let bytes = source.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'\n' || (b == b'\r' && bytes.get(i + 1) != Some(&b'\n')) {
                starts.push(i + 1);
            }
        }
        Self { source, starts }
    }

    fn line(&self, row: usize) -> &'a str {
        let end = self
            .starts
            .get(row + 1)
            .copied()
            .unwrap_or(self.source.len());
        self.source[self.starts[row]..end].trim_end_matches(['\r', '\n'])
    }

    // Both bytes of a CRLF map to the end of the same physical line.
    fn prefix(&self, byte: usize) -> Option<(usize, &'a str)> {
        if !self.source.is_char_boundary(byte) {
            return None;
        }
        let row = self.starts.partition_point(|&start| start <= byte) - 1;
        let line = self.line(row);
        Some((row, &line[..(byte - self.starts[row]).min(line.len())]))
    }

    pub fn position(&self, byte: usize) -> Option<Position> {
        let (row, prefix) = self.prefix(byte)?;
        Some(Position {
            line: row + 1,
            column: prefix.chars().count() + 1,
        })
    }

    /// Strict inverse for valid one-based scalar coordinates. An exclusive
    /// diagnostic end beyond EOL is not a valid source coordinate.
    pub fn byte_at(&self, position: Position) -> Option<usize> {
        let row = position.line.checked_sub(1)?;
        let &start = self.starts.get(row)?;
        let column = position.column.checked_sub(1)?;
        let line = self.line(row);
        line.char_indices()
            .map(|(i, _)| start + i)
            .chain(std::iter::once(start + line.len()))
            .nth(column)
    }

    /// Adapt a lexer token with a one-based start and LF-normalized text.
    /// Reject mismatches rather than attaching a fabricated source span.
    pub fn token_span(&self, position: Position, text: &str) -> Option<Span> {
        if text.contains('\r') {
            return None;
        }
        let start = self.byte_at(position)?;
        let mut tail = &self.source[start..];
        for part in text.split_inclusive('\n') {
            if let Some(body) = part.strip_suffix('\n') {
                let rest = tail.strip_prefix(body)?;
                tail = rest
                    .strip_prefix("\r\n")
                    .or_else(|| rest.strip_prefix(['\r', '\n']))?;
            } else {
                tail = tail.strip_prefix(part)?;
            }
        }
        Some(Span::new(start, self.source.len() - tail.len()))
    }

    pub fn utf16_position(&self, byte: usize) -> Option<Utf16Position> {
        let (line, prefix) = self.prefix(byte)?;
        Some(Utf16Position {
            line,
            character: prefix.encode_utf16().count(),
        })
    }

    pub fn utf16_range(&self, span: Span) -> Option<Utf16Range> {
        span.slice(self.source)?;
        Some(Utf16Range {
            start: self.utf16_position(span.start)?,
            end: self.utf16_position(span.end)?,
        })
    }

    /// For an ordinary source token, use only its first physical line.
    /// A bad span is distinct from a valid file-wide diagnostic.
    pub fn diagnostic_ranges(&self, span: Option<Span>) -> Option<DiagnosticRanges> {
        let Some(span) = span else {
            let origin = Utf16Position {
                line: 0,
                character: 0,
            };
            return Some(DiagnosticRanges {
                version1: None,
                lsp: Utf16Range {
                    start: origin,
                    end: origin,
                },
            });
        };
        let spelling = span.slice(self.source)?.split('\r').next()?;
        self.ranges_for_spelling(span.start, spelling)
    }

    /// Parser-generated tokens can have a spelling different from the
    /// original slice. Match model.KumaError and kuma_lsp.token_range.
    /// Pass these ranges alongside the diagnostic if the spelling differs.
    pub fn ranges_for_spelling(&self, byte: usize, spelling: &str) -> Option<DiagnosticRanges> {
        let width = spelling.split('\n').next()?.chars().count().max(1);
        let start = self.position(byte)?;
        let end = Position {
            line: start.line,
            column: start.column.checked_add(width)?,
        };
        let lsp = self.highlight(byte, width)?;
        Some(DiagnosticRanges {
            version1: Some(Version1Range { start, end }),
            lsp,
        })
    }

    /// Accept a same-line semantic diagnostic with an exclusive end.
    /// Preserve the scalar width even when it extends beyond EOL.
    pub fn ranges_from_version1(&self, range: Version1Range) -> Option<DiagnosticRanges> {
        if range.end.line != range.start.line || range.end.column <= range.start.column {
            return None;
        }
        let byte = self.byte_at(range.start)?;
        let lsp = self.highlight(byte, range.end.column - range.start.column)?;
        Some(DiagnosticRanges {
            version1: Some(range),
            lsp,
        })
    }

    fn highlight(&self, byte: usize, width: usize) -> Option<Utf16Range> {
        let (row, prefix) = self.prefix(byte)?;
        let lsp_start = Utf16Position {
            line: row,
            character: prefix.encode_utf16().count(),
        };
        let suffix = &self.line(row)[prefix.len()..];
        let units: usize = suffix.chars().take(width).map(char::len_utf16).sum();
        let lsp_end = Utf16Position {
            line: row,
            character: lsp_start.character + units,
        };
        Some(Utf16Range {
            start: lsp_start,
            end: lsp_end,
        })
    }

    /// Match kuma_lsp.offset_at. Clamp beyond the line or file, and round
    /// a position between surrogate halves down to the character start.
    pub fn byte_offset(&self, position: Utf16Position) -> usize {
        let Some(&start) = self.starts.get(position.line) else {
            return self.source.len();
        };
        let line = self.line(position.line);
        let mut remaining = position.character;
        for (i, ch) in line.char_indices() {
            let Some(next) = remaining.checked_sub(ch.len_utf16()) else {
                return start + i;
            };
            remaining = next;
        }
        start + line.len()
    }
}
