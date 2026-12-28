//! Checked C++23 backend for Kuma v2.
#![forbid(unsafe_code)]

mod bounds;
mod lex;

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

pub mod compact;
mod declarations;
pub mod emit;
pub mod facts;
pub mod frame;
pub mod inline;
mod libraries;
pub mod link;
pub mod optimization;
pub mod pair;
pub mod providers;
pub mod rectangle;
pub mod rolling;
mod runtime;
pub mod select;
pub mod source_map;
mod stream;
mod trace;
pub mod volume;
