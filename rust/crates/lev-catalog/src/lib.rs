//! Backend-neutral catalog for Leviathan Forge providers (`lev-catalog-1`).
//!
//! The Vulkan lowering (`lev-model::lower::KOp`) already is a catalog, but a
//! Vulkan-shaped one: its matvec is defined as int8 activation x GGUF
//! weight and its operands are named GPU buffers. This crate separates the
//! three axes that were fused there, so Metal, Vulkan, CUDA and TPU
//! providers can be qualified under one gate:
//!
//! 1. **Op semantics** ([`Op`]): what is computed, including state effects.
//! 2. **Numerics profile** ([`Numerics`]): activation/accumulation dtypes
//!    and the tolerance class the correctness gate enforces.
//! 3. **Weight layout** ([`WeightLayout`]): how weights are materialized
//!    for a provider. Materialization is per-provider work and its output
//!    is hashed into artifact identity; it is not part of op semantics.
//!
//! A [`Bucket`] is a finite shape domain a provider is qualified for.
//! Buckets are provider-declared: CUDA loops over past length, TPU pads to
//! a static program. Serving selects a sealed program by bucket; a request
//! outside every sealed bucket is an error or a declared, qualified eager
//! path, never a silent substitution.
//!
//! This crate is types, validation, and canonical serialization. Emitters, candidate derivation
//! and the gate stay in the provider crates (`lev-forge` for Vulkan).

pub mod canonical;
pub mod provider;

/// Catalog format identifier, versioned like `lev-model-ir-1`.
pub const FORMAT: &str = "lev-catalog-1";

/// One catalog operation: semantics only, no numerics or layout baked in.
///
/// Names are stable strings in the serialized program; renaming a variant
/// is a format change. Fused forms (e.g. norm+quantize) are lowering
/// results, visible to every provider; a provider may additionally fuse
/// internally under the same input/output/state contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// Token embedding into the residual stream.
    Embed,
    /// Optional residual add, then RMS norm. Produces the normalized
    /// hidden state; quantization for a following matvec is a numerics
    /// choice of the consumer, not part of this op.
    RmsNorm,
    /// `out = W * x` for one weight tensor. Weight encoding is
    /// [`WeightLayout`]; activation encoding is [`Numerics`].
    Matvec,
    /// SwiGLU gating of gate/up projections.
    Swiglu,
    /// Causal depthwise convolution over recurrent state (SSM layers).
    SsmConv,
    /// L2 normalization (and scaling) of q/k heads after convolution.
    SsmQkNorm,
    /// Gated delta rule step with decay/beta gates and gated RMS norm.
    /// Mutates recurrent state.
    SsmDelta,
    /// q/k norms, RoPE, and the KV cache write. Mutates KV state.
    AttnPrep,
    /// Attention over KV state followed by the output gate.
    AttnDecode,
    /// Greedy token and margin of the logits (serving epilogue).
    Argmax,
}

impl Op {
    /// Stable serialized name.
    pub fn name(self) -> &'static str {
        match self {
            Op::Embed => "embed",
            Op::RmsNorm => "rmsnorm",
            Op::Matvec => "matvec",
            Op::Swiglu => "swiglu",
            Op::SsmConv => "ssm_conv",
            Op::SsmQkNorm => "ssm_qk_norm",
            Op::SsmDelta => "ssm_delta",
            Op::AttnPrep => "attn_prep",
            Op::AttnDecode => "attn_decode",
            Op::Argmax => "argmax",
        }
    }

    /// Whether the op mutates serving state (KV cache or recurrent state).
    /// State-mutating ops need aliasing/mutation order in their contract
    /// and whole-program qualification, not only op fixtures.
    pub fn mutates_state(self) -> bool {
        matches!(self, Op::SsmConv | Op::SsmDelta | Op::AttnPrep)
    }

    /// Every op, for inventory/conformance checks.
    pub const ALL: [Op; 10] = [
        Op::Embed,
        Op::RmsNorm,
        Op::Matvec,
        Op::Swiglu,
        Op::SsmConv,
        Op::SsmQkNorm,
        Op::SsmDelta,
        Op::AttnPrep,
        Op::AttnDecode,
        Op::Argmax,
    ];
}

/// How a batch of columns is laid out for stateful ops. This is part of
/// the bucket, not the op: the same `attn_decode` semantics run over a
/// single sequence, a ragged multi-sequence batch, a paged KV pool, or a
/// padded static program (TPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BatchLayout {
    Single,
    Ragged,
    Paged,
    /// Static padded shapes with masks (TPU step programs).
    PaddedStatic,
}

/// Activation/accumulation numerics and the gate tolerance class.
///
/// The tolerance class is named, not a bare float, so a gate change is a
/// versioned decision recorded in the qualification manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Numerics {
    pub activation: Dtype,
    pub accumulation: Dtype,
    pub tolerance: Tolerance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    /// Per-group int8 activation quantization (the current Vulkan path).
    Int8Grouped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tolerance {
    /// Bitwise or near-bitwise against the CPU oracle.
    Exact,
    /// One ULP of the activation dtype (e.g. bf16 1-ULP atol).
    OneUlp,
    /// Bounded relative error, for quantized paths.
    Quantized,
}

/// How weights are materialized for a provider. The materialized bytes are
/// hashed; two providers sharing an op do not share a layout by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightLayout {
    /// GGUF block formats as stored (Q4_K, Q6_K, Q8_0, ...). The exact
    /// block type is part of the weight identity, not this enum.
    GgufBlocks,
    /// Plain f32 tensor as stored (norm weights, SSM parameters).
    F32,
    /// Dequantized bf16, row-major.
    Bf16RowMajor,
    /// Int8 weight-only with per-channel/group scales.
    Int8WeightOnly,
    /// Provider-specific tiled layout; the provider names and versions it
    /// in its manifest.
    ProviderTiled,
}

/// A finite shape domain a provider is qualified for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Bucket {
    /// Column count (tokens per step: batch x speculative width).
    pub columns: u32,
    pub layout: BatchLayout,
    /// Largest past length the program is valid for. Mandatory for every
    /// layout: existing providers bake the context length into kernels
    /// and cache allocation, so an unbounded bucket would misrepresent
    /// the program and collide in sealed identity.
    pub max_past: u32,
}

impl Bucket {
    pub fn validate(&self) -> Result<(), String> {
        if self.columns == 0 {
            return Err("bucket columns must be positive".into());
        }
        if self.max_past == 0 {
            return Err("bucket max_past (context bound) must be positive".into());
        }
        Ok(())
    }

    /// Whether a request with `columns` and `past` fits this bucket.
    /// Column count must match exactly: programs are shape-specialized.
    pub fn contains(&self, columns: u32, past: u32) -> bool {
        self.columns == columns && past <= self.max_past
    }
}

/// A named weight input of a catalog node. Roles are op-specific
/// (`"weight"`, `"q_norm"`, `"dt_bias"`, ...): several ops take more than
/// one tensor, and role names keep that contract explicit instead of
/// positional.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightRef {
    pub role: String,
    pub name: String,
    pub layout: WeightLayout,
}

/// One node of a catalog program: an op under a numerics profile, reading
/// named weights in declared layouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub op: Op,
    /// Numerics profile; `None` only where numerics are meaningless
    /// (`embed`, `argmax`), so equivalent programs hash identically.
    pub numerics: Option<Numerics>,
    pub weights: Vec<WeightRef>,
    /// Named value operands (backend-neutral buffer roles, e.g. the
    /// residual addend of a norm or the output slot of a matvec).
    /// Values persist until overwritten; this is not SSA.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Required for layer ops (ssm_*, attn_*); `None` elsewhere.
    pub layer: Option<usize>,
}

impl Op {
    /// Weight roles this op requires. Extra roles are rejected: a
    /// misspelled role is a lowering bug, not an extension point.
    pub fn weight_roles(self) -> &'static [&'static str] {
        match self {
            Op::Embed | Op::RmsNorm | Op::Matvec | Op::SsmConv => &["weight"],
            Op::SsmDelta => &["dt_bias", "a", "norm"],
            Op::AttnPrep => &["q_norm", "k_norm"],
            Op::Swiglu | Op::SsmQkNorm | Op::AttnDecode | Op::Argmax => &[],
        }
    }
}

impl Op {
    fn needs_layer(self) -> bool {
        matches!(self, Op::SsmConv | Op::SsmQkNorm | Op::SsmDelta | Op::AttnPrep | Op::AttnDecode)
    }
    fn needs_numerics(self) -> bool {
        !matches!(self, Op::Embed | Op::Argmax)
    }
}

impl Node {
    pub fn validate(&self) -> Result<(), String> {
        if self.op.needs_layer() && self.layer.is_none() {
            return Err(format!("catalog op {} requires a layer", self.op.name()));
        }
        if !self.op.needs_layer() && self.layer.is_some() {
            return Err(format!("catalog op {} must not carry a layer", self.op.name()));
        }
        if self.op.needs_numerics() && self.numerics.is_none() {
            return Err(format!("catalog op {} requires a numerics profile", self.op.name()));
        }
        if !self.op.needs_numerics() && self.numerics.is_some() {
            return Err(format!("catalog op {} must not carry numerics", self.op.name()));
        }
        if self.inputs.iter().chain(&self.outputs).any(|i| i.is_empty()) {
            return Err(format!("catalog op {} has an empty operand name", self.op.name()));
        }
        let required = self.op.weight_roles();
        for role in required {
            match self.weights.iter().filter(|w| &w.role == role).count() {
                1 => {}
                0 => return Err(format!("catalog op {} is missing weight role {role}", self.op.name())),
                _ => return Err(format!("catalog op {} repeats weight role {role}", self.op.name())),
            }
        }
        for w in &self.weights {
            if !required.contains(&w.role.as_str()) {
                return Err(format!("catalog op {} has unknown weight role {}", self.op.name(), w.role));
            }
            if w.name.is_empty() {
                return Err(format!("catalog op {} role {} has an empty weight name", self.op.name(), w.role));
            }
        }
        Ok(())
    }
}

/// A catalog program for one bucket. Canonical serialization and the
/// program digest live in [`canonical`]; this type is the in-memory
/// contract providers and the gate agree on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub bucket: Bucket,
    pub nodes: Vec<Node>,
}

impl Program {
    pub fn validate(&self) -> Result<(), String> {
        self.bucket.validate()?;
        if self.nodes.is_empty() {
            return Err("catalog program has no nodes".into());
        }
        self.nodes.iter().try_for_each(Node::validate)?;
        // Dataflow: every input must be produced by an earlier node or
        // be the external token input. Values persist until overwritten.
        let mut produced: std::collections::HashSet<&str> = ["token"].into_iter().collect();
        for (i, n) in self.nodes.iter().enumerate() {
            for input in &n.inputs {
                if !produced.contains(input.as_str()) {
                    return Err(format!("node {i} ({}) reads unproduced value {input}", n.op.name()));
                }
            }
            produced.extend(n.outputs.iter().map(String::as_str));
        }
        Ok(())
    }

    /// Ops used, sorted by name, for provider coverage checks: a provider
    /// must declare every op here or the program is not qualified on it.
    pub fn op_inventory(&self) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = self.nodes.iter().map(|n| n.op.name()).collect();
        names.sort_unstable();
        names.dedup();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numerics() -> Numerics {
        Numerics { activation: Dtype::Int8Grouped, accumulation: Dtype::F32, tolerance: Tolerance::Quantized }
    }

    #[test]
    fn op_names_are_unique_and_stable() {
        let mut names: Vec<&str> = Op::ALL.iter().map(|o| o.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Op::ALL.len());
    }

    #[test]
    fn op_all_covers_every_variant() {
        // Exhaustive match: adding a variant without extending ALL
        // still compiles here, so count via the match arms instead.
        fn counted(op: Op) -> usize {
            match op {
                Op::Embed | Op::RmsNorm | Op::Matvec | Op::Swiglu | Op::SsmConv | Op::SsmQkNorm
                | Op::SsmDelta | Op::AttnPrep | Op::AttnDecode | Op::Argmax => 1,
            }
        }
        assert_eq!(Op::ALL.iter().map(|o| counted(*o)).sum::<usize>(), 10);
        assert_eq!(Op::ALL.len(), 10);
    }

    #[test]
    fn layer_and_numerics_rules() {
        let mut n = Node {
            op: Op::AttnDecode,
            numerics: Some(numerics()),
            weights: vec![],
            inputs: vec![],
            outputs: vec![],
            layer: None,
        };
        assert!(n.validate().is_err(), "attn_decode requires a layer");
        n.layer = Some(0);
        assert!(n.validate().is_ok());
        n.numerics = None;
        assert!(n.validate().is_err(), "attn_decode requires numerics");
    }

    #[test]
    fn bucket_is_a_finite_shape_domain() {
        let b = Bucket { columns: 8, layout: BatchLayout::PaddedStatic, max_past: 4096 };
        assert!(b.validate().is_ok());
        assert!(b.contains(8, 4096));
        assert!(!b.contains(8, 4097));
        assert!(!b.contains(4, 128));
        let zero = Bucket { max_past: 0, ..b };
        assert!(zero.validate().is_err());
    }

    fn wref(role: &str, name: &str) -> WeightRef {
        WeightRef { role: role.into(), name: name.into(), layout: WeightLayout::GgufBlocks }
    }

    #[test]
    fn weightless_matvec_is_rejected() {
        let n = Node { op: Op::Matvec, numerics: Some(numerics()), weights: vec![], layer: Some(0), inputs: vec![], outputs: vec![] };
        assert!(n.validate().is_err());
    }

    #[test]
    fn multi_weight_ops_require_every_role() {
        let mut n = Node {
            op: Op::SsmDelta,
            numerics: Some(numerics()),
            weights: vec![wref("dt_bias", "blk.0.ssm_dt.bias"), wref("a", "blk.0.ssm_a")],
            inputs: vec![],
            outputs: vec![],
            layer: Some(0),
        };
        assert!(n.validate().is_err(), "missing norm role");
        n.weights.push(wref("norm", "blk.0.ssm_norm"));
        assert!(n.validate().is_ok());
        n.weights.push(wref("bogus", "x"));
        assert!(n.validate().is_err(), "unknown role");
    }

    #[test]
    fn program_inventory_dedups() {
        let w = |s: &str| vec![wref("weight", s)];
        let p = Program {
            bucket: Bucket { columns: 1, layout: BatchLayout::Single, max_past: 4096 },
            nodes: vec![
                Node { op: Op::Embed, numerics: None, weights: w("token_embd"), layer: None, inputs: vec![], outputs: vec![] },
                Node { op: Op::RmsNorm, numerics: Some(numerics()), weights: w("blk.0.attn_norm"), layer: None, inputs: vec![], outputs: vec![] },
                Node { op: Op::Matvec, numerics: Some(numerics()), weights: w("blk.0.attn_q"), layer: None, inputs: vec![], outputs: vec![] },
                Node { op: Op::Matvec, numerics: Some(numerics()), weights: w("blk.0.attn_k"), layer: None, inputs: vec![], outputs: vec![] },
                Node { op: Op::Argmax, numerics: None, weights: vec![], layer: None, inputs: vec![], outputs: vec![] },
            ],
        };
        assert!(p.validate().is_ok());
        assert_eq!(p.op_inventory(), ["argmax", "embed", "matvec", "rmsnorm"]);
    }
}
