//! SHA-256 lives in `lev-digest` so the catalog and Forge share one
//! implementation; re-exported here for existing callers.

pub use lev_digest::{sha256, sha256_hex};
