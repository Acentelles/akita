//! Deferred Stage 2 public-weight advice, obligation descriptors, and direct
//! verification (§10 / §11 of `akita-recursion.tex`).
//!
//! After direct setup claims are deferred, the remaining heavy Stage 2 public
//! work at each nonterminal fold consists of three scalar quantities:
//! 1. `relation_weight` (covering both the setup contribution and `m_other`),
//! 2. `coefficient_packing_weight`, and
//! 3. `compression_oracle`.
//!
//! In deferred verification, a fold may accept these three scalars from
//! untrusted advice, use them in the ordinary Stage 2 terminal equation, and
//! export an exact obligation bound to the fold's public challenges. The
//! exported obligations are later closed by direct recomputation (Phase 1) or
//! batched two-sided sumcheck against the schedule-fixed incidence matrix
//! `Lambda` (Phase 2).

use akita_error::AkitaError;
use jolt_field::Field;

/// The three deferrable public Stage 2 scalar weights for one nonterminal fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stage2WeightValues<E: Field> {
    /// Complete Stage 2 relation weight (including any setup contribution and `m_other`).
    pub relation_weight: E,
    /// Coefficient-packing opening weight (`E::zero()` for evaluation-trace folds).
    pub coefficient_packing_weight: E,
    /// Compression-oracle evaluation (`E::zero()` when compression is inactive).
    pub compression_oracle: E,
}

/// Public fold-challenge descriptor binding a deferred Stage 2 weight
/// obligation to its exact verifier state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stage2WeightDescriptor<E: Field> {
    pub level: u32,
    pub alpha: E,
    pub stage1_point: Vec<E>,
    pub stage2_challenges: Vec<E>,
    pub witness_eval: E,
    pub setup_claim: Option<E>,
    pub has_coefficient_packing: bool,
}

/// One exported Stage 2 public-weight obligation from a nonterminal fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeferredStage2WeightObligation<E: Field> {
    pub descriptor: Stage2WeightDescriptor<E>,
    pub values: Stage2WeightValues<E>,
}

/// Untrusted host advice supplying Stage 2 public weights during deferred
/// verification. Every returned value is exported as an obligation and must
/// still be decided before acceptance is sound.
pub trait Stage2WeightAdvice<E: Field> {
    fn answer(
        &mut self,
        descriptor: &Stage2WeightDescriptor<E>,
    ) -> Result<Stage2WeightValues<E>, AkitaError>;
}

/// Simple host advice provider backed by a recorded list of obligations.
///
/// Verifies that the queried descriptor matches the recorded entry before
/// returning its values so mismatched fold transcripts fail immediately.
#[derive(Debug, Clone)]
pub struct RecordedStage2WeightAdvice<E: Field> {
    entries: Vec<DeferredStage2WeightObligation<E>>,
    cursor: usize,
}

impl<E: Field> RecordedStage2WeightAdvice<E> {
    pub fn new(entries: Vec<DeferredStage2WeightObligation<E>>) -> Self {
        Self { entries, cursor: 0 }
    }

    pub fn entries(&self) -> &[DeferredStage2WeightObligation<E>] {
        &self.entries
    }

    pub fn entries_mut(&mut self) -> &mut [DeferredStage2WeightObligation<E>] {
        &mut self.entries
    }
}

impl<E: Field> Stage2WeightAdvice<E> for RecordedStage2WeightAdvice<E> {
    fn answer(
        &mut self,
        descriptor: &Stage2WeightDescriptor<E>,
    ) -> Result<Stage2WeightValues<E>, AkitaError> {
        let entry = self.entries.get(self.cursor).ok_or_else(|| {
            AkitaError::InvalidInput("missing recorded Stage 2 weight advice entry".into())
        })?;
        if &entry.descriptor != descriptor {
            return Err(AkitaError::InvalidInput(
                "Stage 2 weight advice descriptor mismatch".into(),
            ));
        }
        self.cursor += 1;
        Ok(entry.values)
    }
}

/// Direct native closer for Phase 1 Stage 2 weight deferral: verifies that
/// every deferred obligation matches the exact ground-truth obligations
/// recomputed natively for the same proof and setup.
pub fn decide_stage2_weight_obligations<E: Field>(
    expected: &[DeferredStage2WeightObligation<E>],
    deferred: &[DeferredStage2WeightObligation<E>],
) -> Result<(), AkitaError> {
    if expected.len() != deferred.len() {
        return Err(AkitaError::InvalidProof);
    }
    for (ground_truth, obligation) in expected.iter().zip(deferred.iter()) {
        if ground_truth != obligation {
            return Err(AkitaError::InvalidProof);
        }
    }
    Ok(())
}
