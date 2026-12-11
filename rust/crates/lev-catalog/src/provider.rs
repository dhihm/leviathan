//! Provider, candidate and qualification-manifest contracts.
//!
//! A provider declares the ops and buckets it can run and derives a
//! bounded, deterministic candidate list for a program (baseline first,
//! candidate 0). The gate qualifies candidates against the CPU oracle on
//! recorded fixtures, measures survivors, and records everything in a
//! [`QualificationManifest`]. The manifest is evidence, not a servable
//! artifact: sealing additionally binds the selected candidate,
//! materialized weight bytes and toolchain (see
//! `docs/BACKEND_EXPANSION.md`).
//!
//! Selection rule: the baseline is kept unless a qualified candidate is
//! faster by more than the manifest's margin. Ties and near-ties go to
//! the lower candidate index, so selection is deterministic for a given
//! manifest.

use crate::{Bucket, Op, Program};

/// What a provider declares about itself. `version` is part of sealed
/// identity: bump it when emitter output can change.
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
    /// the program is declared, and the program bucket is declared.
    pub fn covers(&self, program: &Program) -> Result<(), String> {
        self.validate()?;
        program.validate()?;
        for node in &program.nodes {
            if !self.ops.contains(&node.op) {
                return Err(format!("provider {} does not declare op {}", self.name, node.op.name()));
            }
        }
        if !self.buckets.contains(&program.bucket) {
            return Err(format!("provider {} does not declare bucket {:?}", self.name, program.bucket));
        }
        Ok(())
    }
}

/// One bounded candidate schedule for a program. Candidate 0 is the
/// baseline every provider must offer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub index: u32,
    /// Provider-local schedule description (e.g. workgroup shape). Part
    /// of sealed identity via the manifest digest.
    pub schedule: String,
}

/// Gate outcome for one candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateOutcome {
    /// Passed the oracle gate; measured median step time in nanoseconds
    /// over the manifest's fixture set.
    Qualified { median_ns: u64 },
    /// Rejected by the gate; the reason is recorded so "why is this op
    /// slow on this device" is answerable from data.
    Rejected { reason: String },
}

/// One candidate's gate outcome.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateResult {
    pub candidate: Candidate,
    pub outcome: GateOutcome,
}

/// Manifest format identifier, versioned like `lev-catalog-1`.
pub const MANIFEST_FORMAT: &str = "lev-manifest-1";

/// Qualification evidence for one (program, provider, bucket).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QualificationManifest {
    /// Digest of the catalog program (`Program::digest`).
    pub program_digest: String,
    pub provider: String,
    pub provider_version: String,
    pub bucket: Bucket,
    /// Gate/fixture set version the outcomes were produced under.
    pub gate_version: String,
    /// Digest of the fixture set the outcomes were measured on. A median
    /// across an undefined fixture set is not reproducible evidence.
    pub fixture_digest: String,
    /// Samples behind each candidate's median.
    pub sample_count: u32,
    /// A non-baseline candidate must beat the baseline by more than this
    /// many basis points to be selected.
    pub margin_bp: u32,
    pub results: Vec<CandidateResult>,
}

impl QualificationManifest {
    pub fn validate(&self) -> Result<(), String> {
        if self.program_digest.len() != 64
            || !self.program_digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err("manifest program_digest must be lowercase SHA-256 hex".into());
        }
        if self.provider.is_empty() || self.provider_version.is_empty() || self.gate_version.is_empty() {
            return Err("manifest provider, version and gate_version must be non-empty".into());
        }
        self.bucket.validate()?;
        if self.fixture_digest.len() != 64
            || !self.fixture_digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err("manifest fixture_digest must be lowercase SHA-256 hex".into());
        }
        if self.sample_count == 0 {
            return Err("manifest sample_count must be positive".into());
        }
        // margin_bp = 0 is allowed: any measured win switches candidates.
        if self.margin_bp >= 10_000 {
            return Err("manifest margin_bp must be below 10000".into());
        }
        if self.results.is_empty() {
            return Err("manifest has no candidate results".into());
        }
        for (i, CandidateResult { candidate, outcome }) in self.results.iter().enumerate() {
            if candidate.index != i as u32 {
                return Err(format!("candidate indices must be 0..n in order, got {} at {i}", candidate.index));
            }
            if candidate.schedule.is_empty() {
                return Err(format!("candidate {i} has an empty schedule"));
            }
            match outcome {
                GateOutcome::Qualified { median_ns: 0 } => {
                    return Err(format!("candidate {i} qualified with zero measured time"));
                }
                GateOutcome::Rejected { reason } if reason.is_empty() => {
                    return Err(format!("candidate {i} rejected without a reason"));
                }
                _ => {}
            }
        }
        let mut schedules: Vec<&str> = self.results.iter().map(|r| r.candidate.schedule.as_str()).collect();
        schedules.sort_unstable();
        schedules.dedup();
        if schedules.len() != self.results.len() {
            return Err("manifest has duplicate candidate schedules".into());
        }
        Ok(())
    }

    /// Check this manifest against the provider and program it claims:
    /// coverage, bucket and digest must all agree. A manifest that only
    /// passes `validate` is well-formed, not yet trustworthy.
    pub fn validate_against(&self, decl: &ProviderDecl, program: &Program) -> Result<(), String> {
        self.validate()?;
        decl.covers(program)?;
        if self.provider != decl.name || self.provider_version != decl.version {
            return Err(format!(
                "manifest provider {}/{} does not match declaration {}/{}",
                self.provider, self.provider_version, decl.name, decl.version
            ));
        }
        if self.bucket != program.bucket {
            return Err("manifest bucket does not match the program bucket".into());
        }
        if self.program_digest != program.digest()? {
            return Err("manifest program_digest does not match the program".into());
        }
        Ok(())
    }

    /// Deterministic selection: fastest qualified candidate, but the
    /// baseline (candidate 0) is kept unless the winner beats it by
    /// more than `margin_bp`. If the baseline itself was rejected, the
    /// fastest qualified candidate wins outright. `None` when nothing
    /// qualified.
    pub fn select(&self) -> Result<Option<&Candidate>, String> {
        self.validate()?;
        let qualified: Vec<(u32, u64)> = self
            .results
            .iter()
            .filter_map(|r| match &r.outcome {
                GateOutcome::Qualified { median_ns } => Some((r.candidate.index, *median_ns)),
                GateOutcome::Rejected { .. } => None,
            })
            .collect();
        let Some(&(best_index, best_ns)) = qualified.iter().min_by_key(|(index, ns)| (*ns, *index)) else {
            return Ok(None);
        };
        let chosen = |index: u32| Ok(Some(&self.results[index as usize].candidate));
        if best_index == 0 {
            return chosen(0);
        }
        let baseline_ns = qualified.iter().find(|(index, _)| *index == 0).map(|(_, ns)| *ns);
        match baseline_ns {
            None => chosen(best_index),
            Some(base) => {
                // best < base * (1 - margin_bp/10000), in integers.
                // u128 so a huge measured time cannot overflow.
                let threshold = base as u128 - base as u128 * self.margin_bp as u128 / 10_000;
                chosen(if (best_ns as u128) < threshold { best_index } else { 0 })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BatchLayout, Dtype, Node, Numerics, Tolerance, WeightLayout, WeightRef};

    fn bucket() -> Bucket {
        Bucket { columns: 1, layout: BatchLayout::Single, max_past: 4096 }
    }

    fn program() -> Program {
        Program {
            bucket: bucket(),
            nodes: vec![
                Node {
                    op: Op::Embed,
                    numerics: None,
                    weights: vec![WeightRef {
                        role: "weight".into(),
                        name: "token_embd".into(),
                        layout: WeightLayout::GgufBlocks,
                    }],
                    inputs: vec!["token".into()],
                    outputs: vec!["residual".into()],
                    layer: None,
                },
                Node {
                    op: Op::Argmax,
                    numerics: None,
                    weights: vec![],
                    inputs: vec!["residual".into()],
                    outputs: vec!["token".into(), "margin".into()],
                    layer: None,
                },
            ],
        }
    }

    fn manifest(results: Vec<(u32, GateOutcome)>) -> QualificationManifest {
        QualificationManifest {
            program_digest: program().digest().unwrap(),
            provider: "vulkan".into(),
            provider_version: "1".into(),
            bucket: bucket(),
            gate_version: "gate-1".into(),
            fixture_digest: "0".repeat(64),
            sample_count: 30,
            margin_bp: 500, // 5%
            results: results
                .into_iter()
                .map(|(index, outcome)| CandidateResult {
                    candidate: Candidate { index, schedule: format!("s{index}") },
                    outcome,
                })
                .collect(),
        }
    }

    fn q(ns: u64) -> GateOutcome {
        GateOutcome::Qualified { median_ns: ns }
    }

    #[test]
    fn provider_coverage_is_checked() {
        let decl = ProviderDecl {
            name: "cuda".into(),
            version: "1".into(),
            ops: vec![Op::Embed],
            buckets: vec![bucket()],
        };
        assert!(decl.covers(&program()).is_err(), "argmax not declared");
        let decl = ProviderDecl { ops: Op::ALL.to_vec(), ..decl };
        assert!(decl.covers(&program()).is_ok());
        let decl = ProviderDecl {
            buckets: vec![Bucket { columns: 8, ..bucket() }],
            ..decl
        };
        assert!(decl.covers(&program()).is_err(), "bucket not declared");
    }

    #[test]
    fn baseline_is_kept_within_margin() {
        // 4% faster is inside the 5% margin: baseline wins.
        let m = manifest(vec![(0, q(1000)), (1, q(960))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(0));
        // 10% faster clears the margin.
        let m = manifest(vec![(0, q(1000)), (1, q(900))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(1));
    }

    #[test]
    fn rejected_baseline_and_ties_are_deterministic() {
        let m = manifest(vec![
            (0, GateOutcome::Rejected { reason: "nan".into() }),
            (1, q(900)),
            (2, q(900)),
        ]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(1), "tie goes to lower index");
        let m = manifest(vec![(0, GateOutcome::Rejected { reason: "nan".into() })]);
        assert!(m.select().unwrap().is_none());
    }

    #[test]
    fn selection_does_not_overflow_on_huge_times() {
        let m = manifest(vec![(0, q(u64::MAX)), (1, q(u64::MAX / 2))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(1));
        let m = manifest(vec![(0, q(u64::MAX)), (1, q(u64::MAX - 1))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(0), "within margin at the top of the range");
    }

    #[test]
    fn exact_margin_boundary_keeps_baseline() {
        // best == threshold (950 = 1000 * 0.95) is not "more than" the margin.
        let m = manifest(vec![(0, q(1000)), (1, q(950))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(0));
        let m = manifest(vec![(0, q(1000)), (1, q(949))]);
        assert_eq!(m.select().unwrap().map(|c| c.index), Some(1));
    }

    #[test]
    fn manifest_binding_is_checked_against_provider_and_program() {
        let decl = ProviderDecl {
            name: "vulkan".into(),
            version: "1".into(),
            ops: Op::ALL.to_vec(),
            buckets: vec![bucket()],
        };
        let m = manifest(vec![(0, q(1000))]);
        assert!(m.validate_against(&decl, &program()).is_ok());
        let mut wrong_bucket = manifest(vec![(0, q(1000))]);
        wrong_bucket.bucket = Bucket { columns: 8, ..bucket() };
        assert!(wrong_bucket.validate().is_ok(), "well-formed on its own");
        assert!(wrong_bucket.validate_against(&decl, &program()).is_err());
        let mut wrong_digest = manifest(vec![(0, q(1000))]);
        wrong_digest.program_digest = "f".repeat(64);
        assert!(wrong_digest.validate_against(&decl, &program()).is_err());
    }

    #[test]
    fn manifest_validation_rejects_bad_evidence() {
        let mut m = manifest(vec![(0, q(1000))]);
        m.program_digest = "XYZ".into();
        assert!(m.validate().is_err());
        let m = manifest(vec![(1, q(1000))]);
        assert!(m.validate().is_err(), "indices must start at 0");
        let m = manifest(vec![(0, GateOutcome::Rejected { reason: String::new() })]);
        assert!(m.validate().is_err(), "rejection needs a reason");
        let m = manifest(vec![(0, q(0))]);
        assert!(m.validate().is_err(), "zero measured time");
    }

    #[test]
    fn numerics_types_are_reachable() {
        // Keep the test imports honest about the public surface.
        let _ = Numerics { activation: Dtype::F32, accumulation: Dtype::F32, tolerance: Tolerance::Exact };
    }
}

impl QualificationManifest {
    /// Canonical `lev-manifest-1` JSON: compact, fixed key order, same
    /// string escaping as the catalog program format. Validates first,
    /// so invalid evidence has no canonical form.
    pub fn to_canonical_json(&self) -> Result<String, String> {
        self.validate()?;
        let QualificationManifest {
            program_digest,
            provider,
            provider_version,
            bucket,
            gate_version,
            fixture_digest,
            sample_count,
            margin_bp,
            results,
        } = self;
        let Bucket { columns, layout, max_past } = bucket;
        let mut out = String::new();
        out.push_str("{\"format\":");
        crate::canonical::escape(MANIFEST_FORMAT, &mut out);
        out.push_str(",\"program_digest\":");
        crate::canonical::escape(program_digest, &mut out);
        out.push_str(",\"provider\":");
        crate::canonical::escape(provider, &mut out);
        out.push_str(",\"provider_version\":");
        crate::canonical::escape(provider_version, &mut out);
        out.push_str(",\"bucket\":{\"columns\":");
        out.push_str(&columns.to_string());
        out.push_str(",\"layout\":");
        crate::canonical::escape(layout.name(), &mut out);
        out.push_str(",\"max_past\":");
        out.push_str(&max_past.to_string());
        out.push_str("},\"gate_version\":");
        crate::canonical::escape(gate_version, &mut out);
        out.push_str(",\"fixture_digest\":");
        crate::canonical::escape(fixture_digest, &mut out);
        out.push_str(",\"sample_count\":");
        out.push_str(&sample_count.to_string());
        out.push_str(",\"margin_bp\":");
        out.push_str(&margin_bp.to_string());
        out.push_str(",\"results\":[");
        for (i, result) in results.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let CandidateResult { candidate, outcome } = result;
            let Candidate { index, schedule } = candidate;
            out.push_str("{\"index\":");
            out.push_str(&index.to_string());
            out.push_str(",\"schedule\":");
            crate::canonical::escape(schedule, &mut out);
            match outcome {
                GateOutcome::Qualified { median_ns } => {
                    out.push_str(",\"outcome\":\"qualified\",\"median_ns\":");
                    out.push_str(&median_ns.to_string());
                }
                GateOutcome::Rejected { reason } => {
                    out.push_str(",\"outcome\":\"rejected\",\"reason\":");
                    crate::canonical::escape(reason, &mut out);
                }
            }
            out.push('}');
        }
        out.push_str("]}");
        Ok(out)
    }

    /// SHA-256 of the canonical manifest JSON, lowercase hex. Sealed
    /// identity binds this digest plus materialized weights/toolchain.
    pub fn digest(&self) -> Result<String, String> {
        Ok(lev_digest::sha256_hex(self.to_canonical_json()?.as_bytes()))
    }
}

#[cfg(test)]
mod canonical_tests {
    use super::*;
    use crate::BatchLayout;

    #[test]
    fn manifest_canonical_form_and_digest() {
        let m = QualificationManifest {
            program_digest: "a".repeat(64),
            provider: "vulkan".into(),
            provider_version: "1".into(),
            bucket: Bucket { columns: 1, layout: BatchLayout::Single, max_past: 4096 },
            gate_version: "gate-1".into(),
            fixture_digest: "b".repeat(64),
            sample_count: 30,
            margin_bp: 500,
            results: vec![
                CandidateResult {
                    candidate: Candidate { index: 0, schedule: "baseline".into() },
                    outcome: GateOutcome::Qualified { median_ns: 1000 },
                },
                CandidateResult {
                    candidate: Candidate { index: 1, schedule: "wide".into() },
                    outcome: GateOutcome::Rejected { reason: "nan".into() },
                },
            ],
        };
        let json = m.to_canonical_json().unwrap();
        assert!(json.starts_with("{\"format\":\"lev-manifest-1\","), "{json}");
        assert_eq!(m.digest().unwrap().len(), 64);
        let mut other = m.clone();
        other.results[0].outcome = GateOutcome::Qualified { median_ns: 999 };
        assert_ne!(m.digest().unwrap(), other.digest().unwrap());
    }
}
