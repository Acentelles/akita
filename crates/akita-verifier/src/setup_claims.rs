//! Setup claims and the explicit choice to defer or check them.
use crate::stage2_weights::{
    DeferredStage2WeightObligation, Stage2WeightAdvice, Stage2WeightDescriptor, Stage2WeightValues,
};
use akita_error::AkitaError;
use akita_types::setup_claims::{SetupBatchStatement, SetupClaim, SetupPolynomialId, SetupQuery};
use jolt_field::Field;

pub trait SetupClaimAdvice<E: Field> {
    fn answer(&mut self, query: &SetupQuery<E>) -> Result<E, AkitaError>;
}

/// Setup obligations for one verification. Stage 3 reductions are always checked.
pub enum SetupPolicy<'a, 'b, E: Field> {
    /// Check this proof and any inherited batch. `None` is ordinary verification;
    /// an empty accumulator is also accepted. Pending claims and advice are
    /// rejected at entry; bind pending claims with `from_batch` first.
    Check(Option<&'a mut SetupClaimAccumulator<'b, E>>),
    /// Export direct setup evaluations using the accumulator's untrusted advice.
    Defer(&'a mut SetupClaimAccumulator<'b, E>),
}

impl<'a, 'b, E: Field> SetupPolicy<'a, 'b, E> {
    pub(crate) fn accumulator(&mut self) -> Option<&mut SetupClaimAccumulator<'b, E>> {
        match self {
            Self::Check(accumulator) => accumulator.as_deref_mut(),
            Self::Defer(accumulator) => Some(accumulator),
        }
    }

    pub(crate) fn pending_len(&mut self) -> (usize, usize) {
        self.accumulator().map_or((0, 0), |a| {
            (a.pending.len(), a.pending_stage2_weights.len())
        })
    }

    /// Consume the inherited batch on acceptance; on rejection, drop the
    /// claims collected since `pending_len` and keep the inherited batch.
    pub(crate) fn settle(&mut self, pending_len: (usize, usize), accepted: bool) {
        if let Some(accumulator) = self.accumulator() {
            if accepted {
                // Entry validation limits inherited batches to ordinary nonterminal folds.
                // The target checked, reduced, or carried the batch to pending.
                accumulator.batch = None;
            } else {
                accumulator.pending.truncate(pending_len.0);
                accumulator.pending_stage2_weights.truncate(pending_len.1);
            }
        }
    }
}

/// Input and output setup obligations for one proof verification.
///
/// Start with `new` to collect inner claims. Use `from_batch` to attach a bound
/// collection to the same nonterminal fold selected by the prover.
#[must_use = "every pending setup claim must be inherited or checked before acceptance"]
pub struct SetupClaimAccumulator<'a, E: Field> {
    pub(crate) polynomial: SetupPolynomialId,
    // Keep the bound input separate from claims collected during this replay.
    pub(crate) batch: Option<(u32, SetupBatchStatement<E>)>,
    pub(crate) pending: Vec<SetupClaim<E>>,
    pub(crate) advice: Option<&'a mut dyn SetupClaimAdvice<E>>,
    pub(crate) stage2_weight_advice: Option<&'a mut dyn Stage2WeightAdvice<E>>,
    pub(crate) record_stage2_weights: bool,
    pub(crate) pending_stage2_weights: Vec<DeferredStage2WeightObligation<E>>,
}

impl<'a, E: Field> SetupClaimAccumulator<'a, E> {
    pub fn new(polynomial: SetupPolynomialId) -> Self {
        Self {
            polynomial,
            batch: None,
            pending: Vec::new(),
            advice: None,
            stage2_weight_advice: None,
            record_stage2_weights: false,
            pending_stage2_weights: Vec::new(),
        }
    }

    pub fn from_batch(level: u32, batch: SetupBatchStatement<E>) -> Self {
        Self {
            polynomial: batch.polynomial().clone(),
            batch: (!batch.claims().is_empty()).then_some((level, batch)),
            pending: Vec::new(),
            advice: None,
            stage2_weight_advice: None,
            record_stage2_weights: false,
            pending_stage2_weights: Vec::new(),
        }
    }

    /// Supply candidate answers for direct folds of an archived proof.
    /// Every answer becomes a pending obligation; advice never authenticates it.
    pub fn with_advice(mut self, advice: &'a mut dyn SetupClaimAdvice<E>) -> Self {
        self.advice = Some(advice);
        self
    }

    /// Supply untrusted Stage 2 public-weight advice (`relation_weight`,
    /// `coefficient_packing_weight`, `compression_oracle`) for deferred
    /// verification (§10 of `akita-recursion.tex`). Every answered fold exports
    /// a pending [`DeferredStage2WeightObligation`].
    pub fn with_stage2_weight_advice(
        mut self,
        advice: &'a mut dyn Stage2WeightAdvice<E>,
    ) -> Self {
        self.stage2_weight_advice = Some(advice);
        self
    }

    /// Record exact ground-truth Stage 2 public weights computed during normal
    /// verification (used as honest host advice collector and native closer).
    pub fn with_stage2_weight_recording(mut self) -> Self {
        self.record_stage2_weights = true;
        self
    }

    /// Pending or recorded Stage 2 public-weight obligations.
    pub fn pending_stage2_weights(&self) -> &[DeferredStage2WeightObligation<E>] {
        &self.pending_stage2_weights
    }

    /// Return all unresolved setup claims together with pending/recorded
    /// Stage 2 public-weight obligations.
    pub fn into_pending_with_stage2_weights(
        mut self,
    ) -> (Vec<SetupClaim<E>>, Vec<DeferredStage2WeightObligation<E>>) {
        if let Some((_, batch)) = self.batch {
            self.pending.extend(batch.claims().iter().cloned());
        }
        (self.pending, self.pending_stage2_weights)
    }

    pub(crate) fn has_stage2_weight_advice(&self) -> bool {
        self.stage2_weight_advice.is_some()
    }

    pub(crate) fn resolve_stage2_weights(
        &mut self,
        descriptor: Stage2WeightDescriptor<E>,
    ) -> Result<Stage2WeightValues<E>, AkitaError> {
        let values = self
            .stage2_weight_advice
            .as_deref_mut()
            .ok_or_else(|| {
                AkitaError::InvalidInput("deferred Stage 2 weights require advice".into())
            })?
            .answer(&descriptor)?;
        self.pending_stage2_weights
            .push(DeferredStage2WeightObligation { descriptor, values });
        Ok(values)
    }

    pub(crate) fn record_stage2_weight(
        &mut self,
        descriptor: Stage2WeightDescriptor<E>,
        values: Stage2WeightValues<E>,
    ) {
        if self.record_stage2_weights {
            self.pending_stage2_weights
                .push(DeferredStage2WeightObligation { descriptor, values });
        }
    }

    /// Return all unresolved claims, including an input batch not yet replayed.
    pub fn into_pending(mut self) -> Vec<SetupClaim<E>> {
        if let Some((_, batch)) = self.batch {
            self.pending.extend(batch.claims().iter().cloned());
        }
        self.pending
    }

    pub(crate) fn resolve(&mut self, query: SetupQuery<E>) -> Result<E, AkitaError> {
        query.validate(&self.polynomial)?;
        let value = self
            .advice
            .as_deref_mut()
            .ok_or_else(|| {
                AkitaError::InvalidInput("deferred direct setup evaluation requires advice".into())
            })?
            .answer(&query)?;
        self.pending
            .push(SetupClaim::new(self.polynomial.clone(), query, value)?);
        Ok(value)
    }
}
