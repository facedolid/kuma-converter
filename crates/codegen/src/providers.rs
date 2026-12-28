//! Read and freeze the exact provider files before lowering. No network or
//! executable discovery. The caller owns the verified compiler invocation.
use crate::sha256;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;

pub const ENTRY: &str = "kuma_v2_checked_runtime.hpp";
pub const HEADERS_SHA256: &str = "ff7d89f7005889150ad3b3fb47dc67dda0844f3904d4cf0506010bf7b534753c";
pub const ACL_SHA256: &str = "44fe114159113d9472f3b71a0b6e87577306e323ac653ba2815d796bec05603c";
pub type Headers = BTreeMap<String, String>;

#[derive(Debug)]
pub struct Providers {
    pub(crate) headers: Headers,
    pub(crate) acl: Headers,
}

fn read_files(directory: &Path, acl: bool) -> Result<Headers, String> {
    let directory = std::path::absolute(directory).map_err(|e| e.to_string())?;
    if directory.ancestors().any(Path::is_symlink) {
        return Err("ACL path must not contain symlinks".into());
    }
    let invalid = "ACL file set does not match the known provider";
    let mut files = Headers::new();
    for entry in fs::read_dir(directory).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().into_string().map_err(|_| invalid)?;
        if !acl && !name.ends_with(".hpp") {
            continue;
        }
        if !entry.file_type().map_err(|e| e.to_string())?.is_file()
            || !name.is_ascii()
            || name.contains(['\\', '"'])
            || name.chars().any(char::is_control)
        {
            return Err(invalid.into());
        }
        let mut data = Vec::new();
        fs::File::open(entry.path())
            .and_then(|f| f.take(2_000_001).read_to_end(&mut data))
            .map_err(|e| e.to_string())?;
        if data.len() > 2_000_000 {
            return Err("ACL file is too large".into());
        }
        files.insert(name, String::from_utf8(data).map_err(|_| invalid)?);
    }
    if files.len() != if acl { 37 } else { 52 } {
        return Err(invalid.into());
    }
    Ok(files)
}

fn header_digest(headers: &Headers) -> String {
    // The fixed manifest is Python json.dumps(..., sort_keys=True) with
    // default spaces and only printable ASCII keys, validated at load time.
    let pairs = headers
        .iter()
        .map(|(name, data)| format!("\"{name}\": \"{}\"", sha256(data.as_bytes())))
        .collect::<Vec<_>>();
    sha256(format!("{{{}}}", pairs.join(", ")).as_bytes())
}

fn acl_digest(acl: &Headers) -> String {
    let mut digest = Sha256::new();
    for (name, data) in acl {
        digest.update((name.len() as u32).to_be_bytes());
        digest.update(name.as_bytes());
        digest.update((data.len() as u64).to_be_bytes());
        digest.update(data.as_bytes());
    }
    format!("{:x}", digest.finalize())
}

impl Providers {
    /// Paths are the v2 include directory and ACL root (parent of atcoder/).
    pub fn load(include: &Path, acl_root: &Path) -> Result<Self, String> {
        let invalid = "固定したヘッダと一致しません";
        let mut headers = read_files(include, false).map_err(|_| invalid)?;
        if header_digest(&headers) != HEADERS_SHA256 {
            return Err(invalid.into());
        }
        let runtime = headers.remove("kuma.hpp").ok_or(invalid)?;
        headers.insert(ENTRY.into(), runtime);
        let acl = read_files(&acl_root.join("atcoder"), true)?;
        if acl_digest(&acl) != ACL_SHA256 {
            return Err("ACL bytes do not match the known provider".into());
        }
        Ok(Self { headers, acl })
    }
    pub fn headers(&self) -> &Headers {
        &self.headers
    }
    pub fn acl(&self) -> &Headers {
        &self.acl
    }
}
