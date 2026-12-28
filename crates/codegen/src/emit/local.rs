//! Resolve quoted includes in a caller-owned snapshot or a stable source tree.
//! Only reached files are opened. Retain their bytes for repeated includes.
use crate::{frame::LIMIT, providers::Headers};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::rc::Rc;

/// A complete editor snapshot or the absolute directory of a saved source.
/// The CLI must use a stable directory while preparing the snapshot. In
/// particular, metadata checks are not a sandbox for concurrent filesystem
/// changes. No files are read after [super::NativeProjection::prepare].
#[derive(Clone, Copy)]
pub enum LocalHeaders<'a> {
    Frozen(&'a Headers),
    Directory(&'a Path),
}

impl<'a> From<&'a Headers> for LocalHeaders<'a> {
    fn from(headers: &'a Headers) -> Self {
        Self::Frozen(headers)
    }
}

pub(super) struct Reader<'a> {
    source: LocalHeaders<'a>,
    cache: BTreeMap<String, Rc<str>>,
}

impl<'a> Reader<'a> {
    pub(super) fn new(source: LocalHeaders<'a>) -> Self {
        Self {
            source,
            cache: BTreeMap::new(),
        }
    }

    /// The caller has already rejected absolute paths and parent traversals.
    /// Check fixed-provider collisions even for files we must never read.
    pub(super) fn get(
        &mut self,
        relative: &str,
        fixed: bool,
        remaining: usize,
        origin: &str,
    ) -> Result<Option<Rc<str>>, String> {
        if let Some(body) = self.cache.get(relative) {
            return Ok(Some(body.clone()));
        }
        let too_large = || format!("自作ヘッダのサイズか参照の深さが上限を超えました {relative}");
        let invalid = || format!("ヘッダをUTF-8で読めません {origin}");
        let body: Rc<str> = match self.source {
            LocalHeaders::Frozen(headers) => {
                let Some(text) = headers.get(relative) else {
                    return Ok(None);
                };
                if fixed {
                    return Ok(Some("".into()));
                }
                if text.len() >= remaining {
                    return Err(too_large());
                }
                text.as_str().into()
            }
            LocalHeaders::Directory(root) => {
                if !root.is_absolute() {
                    return Err(invalid());
                }
                let mut path = root.to_owned();
                let mut file = false;
                for component in std::iter::once("").chain(relative.split('/')) {
                    if !component.is_empty() {
                        path.push(component);
                    }
                    match fs::symlink_metadata(&path) {
                        Ok(m) if m.is_symlink() => {
                            return Err(format!("リンク先のヘッダは展開できません {relative}"));
                        }
                        Ok(m) => file = m.is_file(),
                        Err(e)
                            if matches!(
                                e.kind(),
                                ErrorKind::NotFound | ErrorKind::NotADirectory
                            ) =>
                        {
                            return Ok(None);
                        }
                        Err(_) => return Err(invalid()),
                    }
                }
                if fixed {
                    return Ok(Some("".into()));
                }
                if !file {
                    return Ok(None);
                }
                let mut bytes = Vec::new();
                File::open(path)
                    .and_then(|f| f.take(remaining.min(LIMIT) as u64).read_to_end(&mut bytes))
                    .map_err(|_| invalid())?;
                if bytes.len() >= remaining {
                    return Err(too_large());
                }
                std::str::from_utf8(&bytes).map_err(|_| invalid())?.into()
            }
        };
        self.cache.insert(relative.into(), body.clone());
        Ok(Some(body))
    }
}
