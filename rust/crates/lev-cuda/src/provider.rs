//! Catalog provider declaration for the CUDA dp4a Q4 matvec slice.
//!
//! `lev-catalog` has zero dependencies, so the dependency direction
//! `lev-cuda -> lev-catalog` is acyclic and clean. Because
//! `feat/catalog-provider-interface` is not yet merged onto this branch,
//! [`ProviderDecl`] mirrors the exact field layout and `validate`/`covers`
//! semantics of `lev_catalog::ProviderDecl` over `lev_catalog::{Op, Bucket,
//! Program}` so switching to `pub use lev_catalog::ProviderDecl` on merge is a
//! drop-in change.

use lev_catalog::{
    BatchLayout, Bucket, Dtype, Node, Numerics, Op, Program, Tolerance, WeightLayout,
};

/// Stable provider name used in manifests and coverage checks.
pub const PROVIDER_NAME: &str = "cuda";
/// Provider emitter/kernel version; bump whenever PTX or layout semantics change.
pub const PROVIDER_VERSION: &str = "0.1.0";
/// Default single-column decode context bound declared by the first CUDA slice.
pub const DEFAULT_MAX_PAST: u32 = 4096;

/// Numerics profile implemented by [`crate::MatvecQ4`]: per-group-32 int8
/// activations accumulated in fp32 under the quantized tolerance gate.
pub const MATVEC_Q4_NUMERICS: Numerics = Numerics {
    activation: Dtype::Int8Grouped,
    accumulation: Dtype::F32,
    tolerance: Tolerance::Quantized,
};

/// What a provider declares about itself (`name`, `version`, supported `ops`,
/// and finite `buckets`). Mirrors `lev_catalog::ProviderDecl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderDecl {
    pub name: String,
    pub version: String,
    pub ops: Vec<Op>,
    pub buckets: Vec<Bucket>,
}

impl ProviderDecl {
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() || self.version.is_empty() {
            return Err("provider name and version must be non-empty".into());
        }
        if self.ops.is_empty() || self.buckets.is_empty() {
            return Err(format!("provider {} declares no ops or no buckets", self.name));
        }
        let mut ops: Vec<&str> = self.ops.iter().map(|o| o.name()).collect();
        ops.sort_unstable();
        ops.dedup();
        if ops.len() != self.ops.len() {
            return Err(format!("provider {} declares an op twice", self.name));
        }
        self.buckets.iter().try_for_each(Bucket::validate)?;
        let mut buckets = self.buckets.clone();
        buckets.sort_by_key(|b| (b.columns, b.max_past, format!("{:?}", b.layout)));
        buckets.dedup();
        if buckets.len() != self.buckets.len() {
            return Err(format!("provider {} declares a bucket twice", self.name));
        }
        Ok(())
    }

    /// Whether this provider may be qualified for `program`: every op in
    /// `program` is declared, and `program.bucket` is declared.
    pub fn covers(&self, program: &Program) -> Result<(), String> {
        self.validate()?;
        program.validate()?;
        for node in &program.nodes {
            if !self.ops.contains(&node.op) {
                return Err(format!(
                    "provider {} does not declare op {}",
                    self.name,
                    node.op.name()
                ));
            }
        }
        if !self.buckets.contains(&program.bucket) {
            return Err(format!(
                "provider {} does not declare bucket {:?}",
                self.name, program.bucket
            ));
        }
        Ok(())
    }
}

/// Returns the default `ProviderDecl` for this CUDA first slice:
/// `Op::Matvec` on the single-column decode bucket (`columns = 1`,
/// `BatchLayout::Single`, `max_past = 4096`).
pub fn provider_decl() -> ProviderDecl {
    ProviderDecl {
        name: PROVIDER_NAME.into(),
        version: PROVIDER_VERSION.into(),
        ops: vec![Op::Matvec],
        buckets: vec![Bucket {
            columns: 1,
            layout: BatchLayout::Single,
            max_past: DEFAULT_MAX_PAST,
        }],
    }
}

/// Returns a `ProviderDecl` for a caller-specified `max_past` single-column
/// decode bucket.
pub fn provider_decl_for_max_past(max_past: u32) -> Result<ProviderDecl, String> {
    let decl = ProviderDecl {
        name: PROVIDER_NAME.into(),
        version: PROVIDER_VERSION.into(),
        ops: vec![Op::Matvec],
        buckets: vec![Bucket { columns: 1, layout: BatchLayout::Single, max_past }],
    };
    decl.validate()?;
    Ok(decl)
}

/// Checks whether a catalog `Node` matches the exact numerics and weight layout
/// (`ProviderTiled` / `cuda-q4-g32-u4off8-v1`) executed by [`crate::MatvecQ4`].
pub fn check_matvec_node(node: &Node) -> Result<(), String> {
    node.validate()?;
    if node.op != Op::Matvec {
        return Err(format!("cuda first slice only executes matvec, got {}", node.op.name()));
    }
    if node.numerics != Some(MATVEC_Q4_NUMERICS) {
        return Err(format!(
            "cuda dp4a Q4 matvec requires numerics {:?}, got {:?}",
            MATVEC_Q4_NUMERICS, node.numerics
        ));
    }
    for w in &node.weights {
        if w.layout != WeightLayout::ProviderTiled {
            return Err(format!(
                "cuda dp4a Q4 matvec requires WeightLayout::ProviderTiled ({}), got {:?}",
                crate::WEIGHT_LAYOUT_ID,
                w.layout
            ));
        }
    }
    Ok(())
}

/// Checks both `ProviderDecl::covers` and per-node numerics/layout compatibility.
pub fn check_program(decl: &ProviderDecl, program: &Program) -> Result<(), String> {
    decl.covers(program)?;
    for node in &program.nodes {
        check_matvec_node(node)?;
    }
    Ok(())
}
