//! Canonical `lev-catalog-1` serialization and program digest.
//!
//! The canonical form is compact JSON with a fixed key order, stable enum
//! names, and weights sorted by role (role order carries no semantics;
//! node, input and output order do, and are preserved). Two programs that
//! differ only in weight declaration order therefore serialize — and
//! digest — identically, while any semantic, numerics, layout or bucket
//! difference changes the bytes. One exception: the exact GGUF block
//! type (Q4_K vs Q6_K) is part of weight identity outside this format,
//! so it does not change the digest.
//!
//! Byte profile: compact JSON, no whitespace, decimal integers, fixed
//! key order as written below; strings escape `"` and `\`, use short
//! escapes for newline/carriage-return/tab, lowercase `\u00xx` for
//! other C0 controls, and raw UTF-8 elsewhere.
//!
//! The digest is SHA-256 over the canonical bytes (`lev-digest`). It
//! identifies the program only;
//! sealed-artifact identity must additionally cover the selected
//! candidate, materialized weight bytes, and gate/fixture versions (see
//! `docs/BACKEND_EXPANSION.md`).

use crate::{BatchLayout, Bucket, Dtype, Node, Numerics, Program, Tolerance, WeightLayout, WeightRef, FORMAT};

impl BatchLayout {
    /// Stable serialized name.
    pub fn name(self) -> &'static str {
        match self {
            BatchLayout::Single => "single",
            BatchLayout::Ragged => "ragged",
            BatchLayout::PaddedStatic => "padded_static",
            BatchLayout::Paged => "paged",
        }
    }
}

impl Dtype {
    /// Stable serialized name.
    pub fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F16 => "f16",
            Dtype::Bf16 => "bf16",
            Dtype::Int8Grouped => "int8_grouped",
        }
    }
}

impl Tolerance {
    /// Stable serialized name.
    pub fn name(self) -> &'static str {
        match self {
            Tolerance::Exact => "exact",
            Tolerance::OneUlp => "one_ulp",
            Tolerance::Quantized => "quantized",
        }
    }
}

impl WeightLayout {
    /// Stable serialized name.
    pub fn name(self) -> &'static str {
        match self {
            WeightLayout::GgufBlocks => "gguf_blocks",
            WeightLayout::F32 => "f32",
            WeightLayout::Bf16RowMajor => "bf16_row_major",
            WeightLayout::Int8WeightOnly => "int8_weight_only",
            WeightLayout::ProviderTiled => "provider_tiled",
        }
    }
}

pub(crate) fn escape(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn string_list(items: &[String], out: &mut String) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        escape(item, out);
    }
    out.push(']');
}

fn numerics_json(n: &Numerics, out: &mut String) {
    // Exhaustive destructure: a new field must be a compile error here,
    // never a silent digest collision.
    let Numerics { activation, accumulation, tolerance } = n;
    out.push_str("{\"activation\":");
    escape(activation.name(), out);
    out.push_str(",\"accumulation\":");
    escape(accumulation.name(), out);
    out.push_str(",\"tolerance\":");
    escape(tolerance.name(), out);
    out.push('}');
}

impl Program {
    /// Canonical `lev-catalog-1` JSON for this program.
    ///
    /// Validates first: an invalid program has no canonical form, so a
    /// digest can never be minted for a program the gate would reject.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        self.validate()?;
        let Program { bucket, nodes } = self;
        let Bucket { columns, layout, max_past } = bucket;
        let mut out = String::new();
        out.push_str("{\"format\":");
        escape(FORMAT, &mut out);
        out.push_str(",\"bucket\":{\"columns\":");
        out.push_str(&columns.to_string());
        out.push_str(",\"layout\":");
        escape(layout.name(), &mut out);
        out.push_str(",\"max_past\":");
        out.push_str(&max_past.to_string());
        out.push_str("},\"nodes\":[");
        for (i, node) in nodes.iter().enumerate() {
            let Node { op, numerics, weights: node_weights, inputs, outputs, layer } = node;
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"op\":");
            escape(op.name(), &mut out);
            out.push_str(",\"layer\":");
            match layer {
                Some(layer) => out.push_str(&layer.to_string()),
                None => out.push_str("null"),
            }
            out.push_str(",\"numerics\":");
            match numerics {
                Some(n) => numerics_json(n, &mut out),
                None => out.push_str("null"),
            }
            // Weight role order is not semantic; sort for canonicity.
            let mut weights: Vec<_> = node_weights.iter().collect();
            weights.sort_by(|a, b| (&a.role, &a.name, a.layout.name()).cmp(&(&b.role, &b.name, b.layout.name())));
            out.push_str(",\"weights\":[");
            for (j, w) in weights.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let WeightRef { role, name, layout } = w;
                out.push_str("{\"role\":");
                escape(role, &mut out);
                out.push_str(",\"name\":");
                escape(name, &mut out);
                out.push_str(",\"layout\":");
                escape(layout.name(), &mut out);
                out.push('}');
            }
            out.push_str("],\"inputs\":");
            string_list(inputs, &mut out);
            out.push_str(",\"outputs\":");
            string_list(outputs, &mut out);
            out.push('}');
        }
        out.push_str("]}");
        Ok(out)
    }

    /// SHA-256 of the canonical JSON, lowercase hex.
    pub fn digest(&self) -> Result<String, String> {
        Ok(lev_digest::sha256_hex(self.to_canonical_json()?.as_bytes()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bucket, Node, Op, WeightRef};

    fn numerics() -> Numerics {
        Numerics {
            activation: Dtype::Int8Grouped,
            accumulation: Dtype::F32,
            tolerance: Tolerance::Quantized,
        }
    }

    fn wref(role: &str, name: &str) -> WeightRef {
        WeightRef { role: role.into(), name: name.into(), layout: WeightLayout::GgufBlocks }
    }

    fn program() -> Program {
        Program {
            bucket: Bucket { columns: 1, layout: BatchLayout::Single, max_past: 4096 },
            nodes: vec![
                Node {
                    op: Op::Embed,
                    numerics: None,
                    weights: vec![wref("weight", "token_embd")],
                    inputs: vec!["token".into()],
                    outputs: vec!["residual".into()],
                    layer: None,
                },
                Node {
                    op: Op::AttnPrep,
                    numerics: Some(numerics()),
                    weights: vec![wref("q_norm", "blk.0.attn_q_norm"), wref("k_norm", "blk.0.attn_k_norm")],
                    inputs: vec!["residual".into()],
                    outputs: vec!["prepared_q".into(), "logits".into()],
                    layer: Some(0),
                },
                Node {
                    op: Op::Argmax,
                    numerics: None,
                    weights: vec![],
                    inputs: vec!["logits".into()],
                    outputs: vec!["token".into(), "margin".into()],
                    layer: None,
                },
            ],
        }
    }


    #[test]
    fn canonical_json_is_golden() {
        let json = program().to_canonical_json().unwrap();
        assert_eq!(
            json,
            concat!(
                "{\"format\":\"lev-catalog-1\",",
                "\"bucket\":{\"columns\":1,\"layout\":\"single\",\"max_past\":4096},",
                "\"nodes\":[",
                "{\"op\":\"embed\",\"layer\":null,\"numerics\":null,",
                "\"weights\":[{\"role\":\"weight\",\"name\":\"token_embd\",\"layout\":\"gguf_blocks\"}],",
                "\"inputs\":[\"token\"],\"outputs\":[\"residual\"]},",
                "{\"op\":\"attn_prep\",\"layer\":0,",
                "\"numerics\":{\"activation\":\"int8_grouped\",\"accumulation\":\"f32\",\"tolerance\":\"quantized\"},",
                "\"weights\":[{\"role\":\"k_norm\",\"name\":\"blk.0.attn_k_norm\",\"layout\":\"gguf_blocks\"},",
                "{\"role\":\"q_norm\",\"name\":\"blk.0.attn_q_norm\",\"layout\":\"gguf_blocks\"}],",
                "\"inputs\":[\"residual\"],\"outputs\":[\"prepared_q\",\"logits\"]},",
                "{\"op\":\"argmax\",\"layer\":null,\"numerics\":null,\"weights\":[],",
                "\"inputs\":[\"logits\"],\"outputs\":[\"token\",\"margin\"]}",
                "]}"
            )
        );
    }

    #[test]
    fn weight_declaration_order_does_not_change_digest() {
        let mut reordered = program();
        reordered.nodes[1].weights.reverse();
        assert_eq!(program().digest().unwrap(), reordered.digest().unwrap());
    }

    #[test]
    fn bucket_and_numerics_change_digest() {
        let base = program().digest().unwrap();
        let mut other_bucket = program();
        other_bucket.bucket.max_past = 8192;
        assert_ne!(base, other_bucket.digest().unwrap());
        let mut other_numerics = program();
        other_numerics.nodes[1].numerics = Some(Numerics {
            activation: Dtype::Bf16,
            accumulation: Dtype::F32,
            tolerance: Tolerance::OneUlp,
        });
        assert_ne!(base, other_numerics.digest().unwrap());
        let mut other_layout = program();
        other_layout.nodes[0].weights[0].layout = WeightLayout::Bf16RowMajor;
        assert_ne!(base, other_layout.digest().unwrap());
    }

    #[test]
    fn node_and_operand_order_change_digest() {
        let base = program().digest().unwrap();
        let mut swapped_outputs = program();
        swapped_outputs.nodes[2].outputs.reverse();
        assert_ne!(base, swapped_outputs.digest().unwrap());
        let mut dangling = program();
        dangling.nodes[1].inputs = vec!["nope".into()];
        assert!(dangling.digest().is_err(), "unproduced input has no digest");
    }

    #[test]
    fn invalid_program_has_no_canonical_form() {
        let mut p = program();
        p.nodes[1].weights.clear();
        assert!(p.to_canonical_json().is_err());
        assert!(p.digest().is_err());
    }

    #[test]
    fn names_are_escaped() {
        let mut p = program();
        p.nodes[0].weights[0].name = "a\"b\\c\n\u{1}é".into();
        let json = p.to_canonical_json().unwrap();
        assert!(json.contains("\"a\\\"b\\\\c\\n\\u0001é\""), "{json}");
    }
}
