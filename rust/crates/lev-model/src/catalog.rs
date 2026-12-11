//! Lower a Vulkan-shaped `KOp` stream to a backend-neutral catalog program.
//!
//! This is the M0 parity bridge: the same stream `gpu.rs` checks against
//! the hand-written pass with `steps_equal` must also express as a
//! `lev-catalog-1` program, so CUDA/TPU providers qualify against the
//! catalog instead of against Vulkan's choices. Nothing consumes the
//! result yet; existing behavior is unchanged.
//!
//! Mapping rules, mirroring `docs/CATALOG.md`:
//!
//! - `NormQuant` becomes `rmsnorm`; the quantize half is the numerics
//!   profile of the matvecs that follow, not part of the norm.
//! - `Quant` produces no node. Its source slot becomes the activation
//!   input of the next matvec, which carries the int8 numerics.
//! - `SwigluQuant` becomes `swiglu` for the same reason.
//! - `*Batch` / `*Paged` variants become the same op under a `Ragged` /
//!   `Paged` bucket layout; a stream whose variants disagree with the
//!   bucket layout is an error, never a silent substitution.
//! - `Embed` names its weight explicitly (`token_embd.weight`); `KOp`
//!   leaves it implicit.
//! - `SsmQkNorm` has no layer in `KOp`; it takes the layer of the
//!   preceding `SsmConv`, and is an error without one.
//!
//! Operand names are value roles. Matvec outputs keep their `Slot`
//! names (`mixed`, `qfull`, ...) as roles; they name values, not GPU
//! buffers, and a provider may materialize them however it likes.
//! `keep_hidden` adds a second norm output (`hidden_kept`).
//!
//! The numerics and weight layouts recorded here are the current
//! Vulkan profile, stated explicitly per node so another provider can
//! diff its own profile against it instead of inheriting it silently.

use lev_catalog::{BatchLayout, Bucket, Dtype, Node, Numerics, Op, Program, Tolerance, WeightLayout, WeightRef};

use crate::lower::{KOp, Slot};

/// Numerics of the current Vulkan path, per op. Only the matvec consumes
/// int8-grouped activations; the fused quantize steps exist to feed it.
fn numerics(op: Op, columns: u32) -> Option<Numerics> {
    match op {
        Op::Embed | Op::Argmax => None,
        // Wide buckets take the matrix-core GEMM path with f16
        // activations (gpu.rs BIG_SIZES = 64/128 columns); decode
        // buckets take the int8-grouped matvec path.
        Op::Matvec if columns >= 64 => Some(Numerics {
            activation: Dtype::F16,
            accumulation: Dtype::F32,
            tolerance: Tolerance::OneUlp,
        }),
        Op::Matvec => Some(Numerics {
            activation: Dtype::Int8Grouped,
            accumulation: Dtype::F32,
            tolerance: Tolerance::Quantized,
        }),
        _ => Some(Numerics { activation: Dtype::F32, accumulation: Dtype::F32, tolerance: Tolerance::Exact }),
    }
}

fn slot_name(slot: Slot) -> &'static str {
    match slot {
        Slot::Mixed => "mixed",
        Slot::Down => "down",
        Slot::Gate => "gate",
        Slot::Up => "up",
        Slot::Qkv => "qkv",
        Slot::Z => "z",
        Slot::Beta => "beta",
        Slot::Alpha => "alpha",
        Slot::Gated => "gated",
        Slot::Qfull => "qfull",
        Slot::Kin => "kin",
        Slot::Vin => "vin",
        Slot::AttnOut => "attn_out",
        Slot::Logits => "logits",
    }
}

fn weight(role: &str, name: &str) -> WeightRef {
    WeightRef { role: role.into(), name: name.into(), layout: WeightLayout::GgufBlocks }
}

/// Norm weights and SSM parameters are plain f32 tensors, not GGUF blocks.
fn weight_f32(role: &str, name: &str) -> WeightRef {
    WeightRef { role: role.into(), name: name.into(), layout: WeightLayout::F32 }
}

fn node(
    op: Op,
    columns: u32,
    weights: Vec<WeightRef>,
    inputs: Vec<&str>,
    outputs: Vec<&str>,
    layer: Option<usize>,
) -> Node {
    Node {
        op,
        numerics: numerics(op, columns),
        weights,
        inputs: inputs.into_iter().map(str::to_string).collect(),
        outputs: outputs.into_iter().map(str::to_string).collect(),
        layer,
    }
}

/// Bucket layouts a `KOp` variant may appear under; empty for ops that
/// run under every layout. The SSM batch variants are allowed under
/// `Paged` as well as `Ragged`: a paged-KV program still runs its
/// recurrent layers over the ragged state pool (`plan.rs` treats paged
/// as ragged for gated delta layers), so `BatchLayout` names the KV
/// layout and the state pool follows it.
fn variant_layouts(op: &KOp) -> &'static [BatchLayout] {
    match op {
        KOp::SsmConv { .. } | KOp::SsmDelta { .. } | KOp::AttnPrep { .. } | KOp::AttnDecode { .. } => {
            &[BatchLayout::Single]
        }
        KOp::SsmConvBatch { .. } | KOp::SsmDeltaBatch { .. } => &[BatchLayout::Ragged, BatchLayout::Paged],
        KOp::AttnPrepBatch { .. } | KOp::AttnDecodeBatch { .. } => &[BatchLayout::Ragged],
        KOp::AttnPrepPaged { .. } | KOp::AttnDecodePaged { .. } => &[BatchLayout::Paged],
        // Layout-agnostic ops, listed exhaustively so a future batch
        // variant cannot slip through as layout-agnostic by default.
        KOp::Embed
        | KOp::NormQuant { .. }
        | KOp::Quant { .. }
        | KOp::Matvec { .. }
        | KOp::SsmQkNorm
        | KOp::SwigluQuant
        | KOp::Argmax => &[],
    }
}

/// Express `ops` as a catalog program for `bucket`.
///
/// Fails when the stream's batch variants disagree with the bucket
/// layout, when a matvec has no activation source (no preceding norm,
/// quantize or swiglu), when `SsmQkNorm` has no preceding convolution
/// to take its layer from, or when the resulting program does not
/// validate.
pub fn catalog_program(ops: &[KOp], bucket: Bucket) -> Result<Program, String> {
    bucket.validate()?;
    let mut nodes = Vec::with_capacity(ops.len());
    // Value role the next matvec reads its activation from.
    let mut activation: Option<&'static str> = None;
    let mut conv_layer: Option<usize> = None;

    for (i, op) in ops.iter().enumerate() {
        let layouts = variant_layouts(op);
        if !layouts.is_empty() && !layouts.contains(&bucket.layout) {
            return Err(format!("op {i} ({op:?}) does not run in a {:?} bucket", bucket.layout));
        }
        match op {
            KOp::Embed => nodes.push(node(
                Op::Embed,
                bucket.columns,
                vec![weight("weight", "token_embd.weight")],
                vec!["token"],
                vec!["residual"],
                None,
            )),
            KOp::NormQuant { weight: w, add, keep_hidden } => {
                let mut inputs = vec!["residual"];
                if let Some(slot) = add {
                    inputs.push(slot_name(*slot));
                }
                let outputs = if *keep_hidden { vec!["hidden", "hidden_kept"] } else { vec!["hidden"] };
                nodes.push(node(
                    Op::RmsNorm,
                    bucket.columns,
                    vec![weight_f32("weight", w)],
                    inputs,
                    outputs,
                    None,
                ));
                activation = Some("hidden");
            }
            KOp::Quant { src } => activation = Some(slot_name(*src)),
            KOp::Matvec { weight: w, out } => {
                let src = activation.ok_or(format!("op {i}: matvec {w} has no activation source"))?;
                nodes.push(node(Op::Matvec, bucket.columns, vec![weight("weight", w)], vec![src], vec![slot_name(*out)], None));
            }
            KOp::SwigluQuant => {
                nodes.push(node(Op::Swiglu, bucket.columns, vec![], vec!["gate", "up"], vec!["swiglu"], None));
                activation = Some("swiglu");
            }
            KOp::SsmConv { layer, weight: w } | KOp::SsmConvBatch { layer, weight: w } => {
                conv_layer = Some(*layer);
                nodes.push(node(Op::SsmConv, bucket.columns, vec![weight_f32("weight", w)], vec!["qkv"], vec!["conv"], Some(*layer)));
            }
            KOp::SsmQkNorm => {
                let layer = conv_layer
                    .take()
                    .ok_or(format!("op {i}: ssm_qk_norm without a preceding ssm_conv"))?;
                nodes.push(node(Op::SsmQkNorm, bucket.columns, vec![], vec!["conv"], vec!["qk_normed"], Some(layer)));
            }
            KOp::SsmDelta { layer, dt_bias, a, norm } | KOp::SsmDeltaBatch { layer, dt_bias, a, norm } => {
                nodes.push(node(
                    Op::SsmDelta,
                    bucket.columns,
                    vec![weight_f32("dt_bias", dt_bias), weight_f32("a", a), weight_f32("norm", norm)],
                    vec!["conv", "qk_normed", "alpha", "beta", "z"],
                    vec!["gated"],
                    Some(*layer),
                ));
            }
            KOp::AttnPrep { layer, q_norm, k_norm }
            | KOp::AttnPrepBatch { layer, q_norm, k_norm }
            | KOp::AttnPrepPaged { layer, q_norm, k_norm } => {
                nodes.push(node(
                    Op::AttnPrep,
                    bucket.columns,
                    vec![weight_f32("q_norm", q_norm), weight_f32("k_norm", k_norm)],
                    vec!["qfull", "kin", "vin"],
                    vec!["kv", "q_prepared"],
                    Some(*layer),
                ));
            }
            KOp::AttnDecode { layer } | KOp::AttnDecodeBatch { layer } | KOp::AttnDecodePaged { layer } => {
                nodes.push(node(Op::AttnDecode, bucket.columns, vec![], vec!["kv", "q_prepared", "qfull"], vec!["attn_out"], Some(*layer)));
            }
            KOp::Argmax => nodes.push(node(Op::Argmax, bucket.columns, vec![], vec!["logits"], vec!["token", "margin"], None)),
        }
    }

    let program = Program { bucket, nodes };
    program.validate()?;
    Ok(program)
}

#[cfg(test)]
mod tests {
    use super::*;
    use lev_ir::pass::retarget_gguf;
    use lev_ir::ir::Graph;

    fn lowered(fixture: &str) -> Vec<KOp> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
        let g = retarget_gguf(&Graph::parse(&std::fs::read_to_string(path).unwrap()).unwrap()).unwrap();
        crate::lower::lower(&g).unwrap()
    }

    fn bucket(layout: BatchLayout) -> Bucket {
        Bucket { columns: 1, layout, max_past: 4096 }
    }

    fn count(p: &Program, op: Op) -> usize {
        p.nodes.iter().filter(|n| n.op == op).count()
    }

    #[test]
    fn tiny_single_ragged_and_paged_all_express_as_catalog() {
        let cases = [
            ("../lev-ir/tests/fixtures/tiny/ir.json", BatchLayout::Single),
            ("../lev-ir/tests/fixtures/tiny_ragged/ir.json", BatchLayout::Ragged),
            ("../lev-ir/tests/fixtures/tiny_paged/ir.json", BatchLayout::Paged),
        ];
        for (fixture, layout) in cases {
            let ops = lowered(fixture);
            let quant = ops.iter().filter(|o| matches!(o, KOp::Quant { .. })).count();
            let p = catalog_program(&ops, bucket(layout)).unwrap();
            // Every KOp becomes a node except Quant, which folds into
            // the following matvec's numerics and activation input.
            assert_eq!(p.nodes.len(), ops.len() - quant, "{fixture}");
            assert_eq!(p.nodes.first().unwrap().op, Op::Embed);
            assert_eq!(p.nodes.last().unwrap().op, Op::Argmax);
            assert_eq!(count(&p, Op::SsmQkNorm), 3, "{fixture}");
            // ssm_qk_norm inherits the preceding convolution's layer.
            let conv_layers: Vec<_> =
                p.nodes.iter().filter(|n| n.op == Op::SsmConv).map(|n| n.layer).collect();
            let qk_layers: Vec<_> =
                p.nodes.iter().filter(|n| n.op == Op::SsmQkNorm).map(|n| n.layer).collect();
            assert_eq!(qk_layers, conv_layers, "{fixture}");
        }
    }

    #[test]
    fn bundled_ornith_stream_expresses_as_catalog() {
        let ops = lowered("ir/ornith-1.5-9b.json");
        let p = catalog_program(&ops, bucket(BatchLayout::Single)).unwrap();
        assert_eq!(ops.len(), 468);
        assert_eq!(p.nodes.len(), 468 - 32); // 32 Quant ops fold away
        assert_eq!(count(&p, Op::Matvec), 249);
        assert_eq!(count(&p, Op::RmsNorm), 65);
        assert_eq!(count(&p, Op::Swiglu), 32);
        // The whole catalog inventory is exercised by one real model.
        assert_eq!(p.op_inventory().len(), Op::ALL.len());
        // Only the final norm keeps the hidden state, as in the KOp stream.
        assert_eq!(p.nodes.iter().filter(|n| n.outputs.iter().any(|o| o == "hidden_kept")).count(), 1);
        // Matvec activations come from a norm, a quantize source or swiglu.
        for n in p.nodes.iter().filter(|n| n.op == Op::Matvec) {
            assert!(
                matches!(n.inputs[0].as_str(), "hidden" | "swiglu" | "gated" | "attn_out"),
                "matvec {} reads {}",
                n.weights[0].name,
                n.inputs[0]
            );
        }
    }

    #[test]
    fn bundled_ornith_program_has_a_stable_canonical_digest() {
        let ops = lowered("ir/ornith-1.5-9b.json");
        let p = catalog_program(&ops, bucket(BatchLayout::Single)).unwrap();
        let json = p.to_canonical_json().unwrap();
        assert!(json.starts_with("{\"format\":\"lev-catalog-1\""), "{}", json.get(..64).unwrap_or(&json));
        // Re-lowering the same stream digests identically; another bucket
        // is another program and must not collide with it.
        let again = catalog_program(&ops, bucket(BatchLayout::Single)).unwrap();
        assert_eq!(p.digest().unwrap(), again.digest().unwrap());
        let ragged = catalog_program(
            &lowered("ir/ornith-1.5-9b-ragged.json"),
            Bucket { columns: 8, layout: BatchLayout::Ragged, max_past: 4096 },
        )
        .unwrap();
        assert_ne!(p.digest().unwrap(), ragged.digest().unwrap());
    }

    #[test]
    fn bundled_ragged_ornith_stream_expresses_as_catalog() {
        let ops = lowered("ir/ornith-1.5-9b-ragged.json");
        let p = catalog_program(&ops, Bucket { columns: 8, layout: BatchLayout::Ragged, max_past: 4096 }).unwrap();
        assert_eq!(p.nodes.len(), 468 - 32);
        assert_eq!(count(&p, Op::SsmConv), 24);
        assert_eq!(count(&p, Op::AttnDecode), 8);
    }

    #[test]
    fn catalog_parity_across_column_counts() {
        // The catalog counterpart of steps_equal: for every column count
        // the Vulkan path builds programs for, the same KOp stream must
        // express as a valid catalog program, deterministically, with
        // numerics following the bucket width.
        let single = lowered("ir/ornith-1.5-9b.json");
        let ragged = lowered("ir/ornith-1.5-9b-ragged.json");
        for columns in [1u32, 2, 3] {
            let b = Bucket { columns, layout: BatchLayout::Single, max_past: 4096 };
            let p = catalog_program(&single, b).unwrap();
            assert_eq!(p.digest().unwrap(), catalog_program(&single, b).unwrap().digest().unwrap());
            assert!(p.nodes.iter().filter(|n| n.op == Op::Matvec)
                .all(|n| n.numerics.unwrap().activation == Dtype::Int8Grouped));
        }
        let mut digests = Vec::new();
        for columns in [1u32, 2, 4, 8, 64] {
            let b = Bucket { columns, layout: BatchLayout::Ragged, max_past: 4096 };
            let p = catalog_program(&ragged, b).unwrap();
            assert_eq!(p.nodes.len(), 468 - 32, "columns {columns}");
            let expected = if columns >= 64 { Dtype::F16 } else { Dtype::Int8Grouped };
            assert!(p.nodes.iter().filter(|n| n.op == Op::Matvec)
                .all(|n| n.numerics.unwrap().activation == expected), "columns {columns}");
            digests.push(p.digest().unwrap());
        }
        digests.sort();
        digests.dedup();
        assert_eq!(digests.len(), 5, "each bucket is a distinct program identity");
    }

    #[test]
    fn layout_mismatch_is_an_error_not_a_substitution() {
        let ops = lowered("../lev-ir/tests/fixtures/tiny_ragged/ir.json");
        assert!(catalog_program(&ops, bucket(BatchLayout::Single)).is_err());
        let ops = lowered("../lev-ir/tests/fixtures/tiny/ir.json");
        assert!(catalog_program(&ops, bucket(BatchLayout::Paged)).is_err());
    }

    #[test]
    fn bundled_paged_ornith_stream_expresses_as_catalog() {
        let ops = lowered("ir/ornith-1.5-9b-paged.json");
        let p = catalog_program(&ops, Bucket { columns: 8, layout: BatchLayout::Paged, max_past: 4096 }).unwrap();
        assert_eq!(p.nodes.len(), 468 - 32);
        assert_eq!(count(&p, Op::AttnDecode), 8);
    }

    #[test]
    fn wide_bucket_matvec_uses_f16_gemm_numerics() {
        let ops = lowered("ir/ornith-1.5-9b-ragged.json");
        let p = catalog_program(&ops, Bucket { columns: 64, layout: BatchLayout::Ragged, max_past: 4096 }).unwrap();
        for n in p.nodes.iter().filter(|n| n.op == Op::Matvec) {
            assert_eq!(n.numerics.unwrap().activation, Dtype::F16);
        }
    }

    #[test]
    fn operand_edges_are_complete() {
        let ops = lowered("ir/ornith-1.5-9b.json");
        let p = catalog_program(&ops, bucket(BatchLayout::Single)).unwrap();
        for n in &p.nodes {
            match n.op {
                Op::SsmDelta => assert!(n.inputs.iter().any(|i| i == "conv"), "delta reads conv v"),
                Op::AttnPrep => assert!(n.outputs.iter().any(|o| o == "q_prepared")),
                Op::AttnDecode => assert!(n.inputs.iter().any(|i| i == "q_prepared")),
                Op::Argmax => assert_eq!(n.outputs, ["token", "margin"]),
                _ => {}
            }
        }
    }

    #[test]
    fn orphan_ops_are_errors() {
        let matvec = [KOp::Matvec { weight: "blk.0.ffn_down.weight".into(), out: Slot::Down }];
        assert!(catalog_program(&matvec, bucket(BatchLayout::Single)).is_err());
        assert!(catalog_program(&[KOp::SsmQkNorm], bucket(BatchLayout::Single)).is_err());
        // Dangling inputs are dataflow errors, not valid programs.
        let delta = [KOp::SsmDelta {
            layer: 0,
            dt_bias: "blk.0.ssm_dt.bias".into(),
            a: "blk.0.ssm_a".into(),
            norm: "blk.0.ssm_norm.weight".into(),
        }];
        assert!(catalog_program(&delta, bucket(BatchLayout::Single)).is_err());
        assert!(catalog_program(&[KOp::SwigluQuant], bucket(BatchLayout::Single)).is_err());
        // A consumed convolution does not lend its layer twice.
        let twice = [
            KOp::Embed,
            KOp::NormQuant { weight: "blk.0.attn_norm.weight".into(), add: None, keep_hidden: false },
            KOp::Matvec { weight: "blk.0.attn_qkv.weight".into(), out: Slot::Qkv },
            KOp::SsmConv { layer: 0, weight: "blk.0.ssm_conv1d.weight".into() },
            KOp::SsmQkNorm,
            KOp::SsmQkNorm,
        ];
        assert!(catalog_program(&twice, bucket(BatchLayout::Single)).is_err());
    }
}
