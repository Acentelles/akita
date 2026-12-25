//! FoldSchedule planner that applies each catalog-bound selection objective.
//!
//! Public entry: [`crate::find_schedule`]. The search is `Cfg`-free: every
//! per-preset input is carried by the plain-value [`PlannerPolicy`] plus
//! the `ring_challenge_config` closure,
//! exactly the shape generated catalog emission consumes. This keeps the DP a
//! pure function of `(policy, key, dimension domain)` for offline table generation.

use std::{num::NonZeroUsize, sync::Arc};

/// One modeled proof byte has the same weight as this many units of protocol work.
pub(crate) const WORK_ELEMENTS_PER_OBJECTIVE_BYTE: u128 = 1 << 18;

/// Proof-byte penalty weight for [`crate::SelectionPolicyId::MinProverWorkThenExactProofV1`].
///
/// One proof byte is weighted as this many prover-work units (scalar field
/// work units). This keeps prover work as the primary driver of schedule
/// selection while naturally bounding proof size (preventing multi-MB blowups
/// when marginal work savings per byte are negligible).
pub(crate) const PROVER_WORK_PER_OBJECTIVE_BYTE: u128 = 1 << 11;

/// Fixed prover-work overhead charged per non-terminal fold level (session
/// orchestration, transcript, NTT setup, and sumcheck rounds).
const PER_FOLD_LEVEL_PROVER_WORK_OVERHEAD: u128 = 4_000_000;

fn ring_matvec_work(num_blocks: usize, output_rank: usize, input_width: usize, ring_dim: usize) -> u128 {
    let blocks = num_blocks as u128;
    let rank = output_rank as u128;
    let width = input_width as u128;
    let d = ring_dim as u128;
    let half_log_d = (ring_dim.trailing_zeros() / 2) as u128;
    // Memory-bound matrix-vector MACs dominate in-cache NTT butterflies, so
    // weight pointwise rank*width*d at 4x vs log2(d)/2 for NTT butterflies.
    let pointwise = blocks
        .saturating_mul(rank)
        .saturating_mul(width)
        .saturating_mul(d)
        .saturating_mul(4);
    let ntt = blocks
        .saturating_mul(width.saturating_add(rank))
        .saturating_mul(d)
        .saturating_mul(half_log_d);
    pointwise.saturating_add(ntt)
}

/// Additive prover-work estimate (in scalar field work units) for one
/// non-terminal fold edge during `batched_prove`.
///
/// At `level == 0` (root), inner (`A * S`) and outer (`B * T`) commitments
/// happened during `commit`, so `batched_prove` pays for root folding,
/// opening commitment (`D * Z`), Stage 1/2 sumchecks over `output_witness_len`,
/// and Stage 2 setup scanning over `natural_setup_field_len`.
///
/// At `level >= 1` (recursive fold), `batched_prove` pays for committing the
/// recursive witness (`A * S` and `B * T`), folding, opening (`D * Z`), and
/// Stage 1/2 sumchecks.
pub(crate) fn nonterminal_prover_work_elements(
    level: usize,
    params: &CommittedGroupParams,
    output_witness_len: usize,
    natural_setup_field_len: usize,
) -> Result<u128, AkitaError> {
    let mut work = PER_FOLD_LEVEL_PROVER_WORK_OVERHEAD;
    if level > 0 {
        let a_ops = ring_matvec_work(
            params.blocks().live_blocks,
            params.inner().matrix.output_rank(),
            params.inner().matrix.input_width(),
            params.d_a(),
        );
        let b_ops = ring_matvec_work(
            params.outer_slice_count().get(),
            params.outer().matrix.output_rank(),
            params.outer().matrix.input_width(),
            params.role_dims().d_b(),
        );
        work = work.saturating_add(a_ops).saturating_add(b_ops);
    }

    // Folding S by short challenge c(X) across every group at this level.
    for group in params.groups() {
        let fold_elems = (group.profile.blocks.live_blocks as u128)
            .saturating_mul(group.profile.inner.matrix.input_width() as u128)
            .saturating_mul(group.profile.inner.matrix.ring_dimension() as u128);
        work = work.saturating_add(fold_elems.saturating_mul(4));
        if matches!(
            group.opening.opening_method,
            akita_params::OpeningMethod::EvaluationTrace
        ) {
            let poly_elems = 1u128
                .checked_shl(group.profile.group.num_vars() as u32)
                .unwrap_or(u128::MAX)
                .saturating_mul(group.profile.group.num_polynomials() as u128);
            work = work.saturating_add(poly_elems.saturating_mul(2));
        }
    }

    // Opening commit D * Z.
    let d_ops = ring_matvec_work(
        1,
        params.open().matrix.output_rank(),
        params.d_matrix_width(),
        params.role_dims().d_d(),
    );
    work = work.saturating_add(d_ops);

    // Stage 1 + Stage 2 sumchecks, relation witness materialization, and
    // Stage 2 ExtField setup evaluation scan.
    let relation_work = (output_witness_len as u128)
        .saturating_mul(24)
        .saturating_add((natural_setup_field_len as u128).saturating_mul(12));
    Ok(work.saturating_add(relation_work))
}

/// Additive prover-work estimate (in scalar field work units) for the terminal
/// fold during `batched_prove`: inner commit `A_T * S_T` plus terminal folding.
pub(crate) fn terminal_prover_work_elements(
    params: &akita_params::TerminalFoldParams,
) -> Result<u128, AkitaError> {
    let a_ops = ring_matvec_work(
        params.blocks.live_blocks,
        params.inner.matrix.output_rank(),
        params.inner.matrix.input_width(),
        params.d_a(),
    );
    let fold_ops = (params.blocks.live_blocks as u128)
        .saturating_mul(params.inner.matrix.input_width() as u128)
        .saturating_mul(params.d_a() as u128)
        .saturating_mul(4);
    Ok(a_ops.saturating_add(fold_ops))
}

/// Charge the direct verifier for both scanning field elements and processing
/// each common-base setup ring. Offloaded edges do not incur this work.
pub(crate) fn direct_setup_scan_work_elements(
    natural_field_len: usize,
    base_ring_dim: usize,
) -> Result<usize, AkitaError> {
    let rings = akita_error::checked::div_ceil(natural_field_len, base_ring_dim)
        .ok_or_else(|| AkitaError::InvalidSetup("direct setup scan ring count overflow".into()))?;
    natural_field_len
        .checked_mul(2)
        .and_then(|fields| {
            rings
                .checked_mul(64)
                .and_then(|overhead| fields.checked_add(overhead))
        })
        .ok_or_else(|| AkitaError::InvalidSetup("direct setup scan work overflow".into()))
}

use akita_challenges::FoldChallengeDistribution;
use akita_error::AkitaError;
use akita_params::sis::{
    decomposed_s_block_ring_count, num_digits_for_linf_cap, num_digits_inner_for_bound,
    num_digits_open, rounded_up_collision_inf_norm, rounded_up_role_a_inf_norm,
    BalancedSignedDigitFoldPolicy, FoldWitnessNorms, HonestFoldPolicy, HonestFoldSizingQuery,
    InnerCommitMatrixParams, OpenCommitMatrixParams, OuterCommitMatrixParams,
};
use akita_params::{
    active_setup_field_len, padded_setup_prefix_len, CommitmentRingDims, CommittedGroupParams,
    DecompositionParams, GroupCommitPhaseParams, GroupOpenPhaseParams, OpeningClaimsLayout,
    PolynomialGroupLayout, TranscriptGrindingCost,
};
#[cfg(all(test, feature = "catalog-gen"))]
use akita_params::{try_extension_opening_reduction_level_bytes, PlannedFoldSchedule};

use crate::{InnerBasisSource, PlannerPolicy};

mod candidate;
mod objective;
mod pareto;
mod relation_transition;
mod setup_score;
mod suffix_dp;
#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/unpruned_search.rs"]
mod unpruned_search;
pub use akita_params::suffix_opening_layout;
pub(crate) use akita_schedules::planner_support::{
    materialize_candidate_schedule, CandidateFoldStep, CandidateMaterializationCost,
    CandidateTerminalResponse,
};
pub(crate) use candidate::{
    derive_ab_commitment_candidate, derive_fold_candidates, derive_recursive_candidate_views,
    derive_terminal_candidates, recursive_split_search_domain, AbCommitmentCandidateRequest,
    CandidateInnerRoute, CandidateLayoutGuide, FoldCandidatePolicy, PlannerOpeningCandidate,
    RecursiveCandidateRequest, RecursiveFoldWork, SetupPrefixLayoutGuide, SetupPrefixSearchCache,
    SplitBoundPolicy,
};
#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) use candidate::{
    derive_unpruned_fold_candidates_for_oracle, derive_unpruned_terminal_candidates_for_oracle,
};
pub(crate) use objective::{select_complete_candidate, CompleteObjectiveBound};
#[cfg(feature = "test-support")]
pub use relation_transition::TestRelationModeFilter;
pub(crate) use relation_transition::{
    ReducedTransitionRejection, RelationModeFilter, RelationSearchDomain, RelationTraversalOrder,
};
pub(crate) use setup_score::{level_setup_field_elements, terminal_setup_field_elements};
pub(crate) use suffix_dp::{
    derive_selected_suffix_schedule, QuerySearch, ScheduleMemo, SetupFieldBudget, SuffixCtx,
    SuffixState, SuffixTopology, MAX_PRECOMMIT_OPENING_PRODUCTS,
};

pub(crate) fn root_inner_basis_source(
    source: akita_params::sis::CommittedSourceContract,
) -> InnerBasisSource {
    match source.class() {
        akita_params::sis::CommittedSourceClass::UnitOneHot { .. } => InnerBasisSource::UnitOneHot,
        akita_params::sis::CommittedSourceClass::BalancedSignedDigit => {
            InnerBasisSource::RawCoefficients {
                log_bound: source.decomposition().log_commit_bound,
            }
        }
    }
}

pub(crate) fn precommitted_groups_support_opening_dimension<'a>(
    profiles: impl IntoIterator<Item = &'a GroupCommitPhaseParams>,
    opening_ring_dimension: usize,
) -> bool {
    profiles.into_iter().all(|profile| {
        profile
            .inner
            .matrix
            .ring_dimension()
            .is_multiple_of(opening_ring_dimension)
    })
}

pub(crate) fn dimension_candidates(
    policy: &PlannerPolicy,
    level: usize,
    ceiling: CommitmentRingDims,
) -> Result<Vec<CommitmentRingDims>, AkitaError> {
    ceiling.validate_role_projection()?;
    let crate::RingDimensionSchedule {
        num_search_levels,
        suffix_dimensions,
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
    } = policy.ring_dimension_schedule;
    let candidates = if level >= num_search_levels {
        let Some(maximum_suffix_dimension) = suffix_dimension_ceiling(suffix_dimensions, ceiling)
        else {
            return Ok(Vec::new());
        };
        suffix_dimensions
            .iter()
            .copied()
            .take_while(|&dimension| dimension <= maximum_suffix_dimension)
            .map(CommitmentRingDims::uniform)
            .collect()
    } else {
        let mut candidates = Vec::new();
        for &inner in potential_a_dimensions {
            if inner > ceiling.d_a() {
                continue;
            }
            for &outer in potential_b_dimensions {
                if outer > ceiling.d_b() || !inner.is_multiple_of(outer) {
                    continue;
                }
                for &opening in potential_d_dimensions {
                    if opening > ceiling.d_d() || !inner.is_multiple_of(opening) {
                        continue;
                    }
                    candidates.push(CommitmentRingDims {
                        inner,
                        outer,
                        opening,
                    });
                }
            }
        }
        candidates
    };
    Ok(candidates)
}

pub(crate) fn initial_dimension_ceiling(
    policy: &PlannerPolicy,
) -> Result<CommitmentRingDims, AkitaError> {
    let crate::RingDimensionSchedule {
        potential_a_dimensions,
        potential_b_dimensions,
        potential_d_dimensions,
        ..
    } = policy.ring_dimension_schedule;
    Ok(CommitmentRingDims {
        inner: potential_a_dimensions
            .last()
            .copied()
            .ok_or_else(|| AkitaError::InvalidSetup("adaptive A domain is empty".into()))?,
        outer: potential_b_dimensions
            .last()
            .copied()
            .ok_or_else(|| AkitaError::InvalidSetup("adaptive B domain is empty".into()))?,
        opening: potential_d_dimensions
            .last()
            .copied()
            .ok_or_else(|| AkitaError::InvalidSetup("adaptive D domain is empty".into()))?,
    })
}

fn suffix_dimension_ceiling(
    suffix_dimensions: &[usize],
    ceiling: CommitmentRingDims,
) -> Option<usize> {
    let role_ceiling = ceiling.d_a().min(ceiling.d_b()).min(ceiling.d_d());
    suffix_dimensions
        .iter()
        .rev()
        .copied()
        .find(|&dimension| dimension <= role_ceiling)
}

#[cfg(all(test, feature = "catalog-gen"))]
pub(crate) const ADAPTIVE_SUFFIX_RING_DIMENSION: usize = 64;

/// Explicit A/B/D tuples used to construct adaptive planner test domains.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RingDimensionSearchDomain {
    candidates: Vec<CommitmentRingDims>,
}

#[cfg(test)]
impl RingDimensionSearchDomain {
    /// Construct and canonicalize a non-empty dimension domain.
    ///
    /// Every tuple must satisfy the schedule-local A-carrier invariant.
    pub(crate) fn new(
        candidates: impl IntoIterator<Item = CommitmentRingDims>,
    ) -> Result<Self, AkitaError> {
        let mut candidates = candidates.into_iter().collect::<Vec<_>>();
        candidates.sort_by_key(|dims| (dims.d_a(), dims.d_b(), dims.d_d()));
        candidates.dedup();
        if candidates.is_empty() {
            return Err(AkitaError::InvalidSetup(
                "ring-dimension search domain must be nonempty".into(),
            ));
        }
        for dims in &candidates {
            dims.validate_role_projection()?;
        }
        Ok(Self { candidates })
    }

    /// Canonically ordered admitted A/B/D tuples.
    pub(crate) fn candidates(&self) -> &[CommitmentRingDims] {
        &self.candidates
    }
}

#[cfg(all(test, feature = "catalog-gen"))]
fn componentwise_dimensions_at_most(
    dimensions: CommitmentRingDims,
    ceiling: CommitmentRingDims,
) -> bool {
    dimensions.d_a() <= ceiling.d_a()
        && dimensions.d_b() <= ceiling.d_b()
        && dimensions.d_d() <= ceiling.d_d()
}

#[derive(Clone, Debug, Default)]
pub(crate) struct CandidateFoldChain {
    head: Option<Arc<CandidateFoldNode>>,
    len: usize,
}

#[derive(Debug)]
struct CandidateFoldNode {
    step: CandidateFoldStep,
    tail: Option<Arc<CandidateFoldNode>>,
}

struct CandidateFoldIter<'a> {
    next: Option<&'a CandidateFoldNode>,
    remaining: usize,
}

struct CandidateFoldPartsIter<'a> {
    first: Option<&'a CandidateFoldStep>,
    suffix: CandidateFoldIter<'a>,
    remaining: usize,
}

impl<'a> Iterator for CandidateFoldPartsIter<'a> {
    type Item = &'a CandidateFoldStep;

    fn next(&mut self) -> Option<Self::Item> {
        let step = self.first.take().or_else(|| self.suffix.next())?;
        self.remaining -= 1;
        Some(step)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for CandidateFoldPartsIter<'_> {}

impl<'a> Iterator for CandidateFoldIter<'a> {
    type Item = &'a CandidateFoldStep;

    fn next(&mut self) -> Option<Self::Item> {
        let node = self.next?;
        self.next = node.tail.as_deref();
        self.remaining -= 1;
        Some(&node.step)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for CandidateFoldIter<'_> {}

impl CandidateFoldChain {
    pub(crate) fn is_empty(&self) -> bool {
        self.head.is_none()
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn first(&self) -> Option<&CandidateFoldStep> {
        self.head.as_deref().map(|node| &node.step)
    }

    #[cfg(all(test, feature = "catalog-gen"))]
    fn iter(&self) -> impl ExactSizeIterator<Item = &CandidateFoldStep> {
        CandidateFoldIter {
            next: self.head.as_deref(),
            remaining: self.len,
        }
    }

    fn iter_with_prefix<'a>(
        &'a self,
        first: Option<&'a CandidateFoldStep>,
    ) -> impl ExactSizeIterator<Item = &'a CandidateFoldStep> {
        CandidateFoldPartsIter {
            first,
            suffix: CandidateFoldIter {
                next: self.head.as_deref(),
                remaining: self.len,
            },
            remaining: self.len + usize::from(first.is_some()),
        }
    }

    pub(crate) fn prepend(&self, step: CandidateFoldStep) -> Self {
        Self {
            head: Some(Arc::new(CandidateFoldNode {
                step,
                tail: self.head.clone(),
            })),
            len: self.len + 1,
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<CandidateFoldStep> {
        let mut folds = Vec::with_capacity(self.len);
        let mut node = self.head.as_deref();
        while let Some(current) = node {
            folds.push(current.step.clone());
            node = current.tail.as_deref();
        }
        folds
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScheduleCandidate {
    pub(crate) first_direct_setup_field_len: Option<NonZeroUsize>,
    pub(crate) first_direct_output_witness_len: usize,
    pub(crate) cost: ProofCost,
    pub(crate) setup_field_elements: usize,
    pub(crate) folds: CandidateFoldChain,
    pub(crate) terminal: Arc<CandidateTerminalResponse>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProofCost {
    payload_bytes: usize,
    nonce_bytes: usize,
    nonce_bits: usize,
    expanded_query_count: u64,
    work_elements: u128,
    prover_work_elements: u128,
}

impl ProofCost {
    #[cfg(test)]
    pub(crate) fn new(
        payload_bytes: usize,
        nonce_bytes: usize,
        expanded_query_count: u64,
        work_elements: u128,
    ) -> Result<Self, AkitaError> {
        Self::with_prover_work(
            payload_bytes,
            nonce_bytes,
            expanded_query_count,
            work_elements,
            0,
        )
    }

    pub(crate) fn with_prover_work(
        payload_bytes: usize,
        nonce_bytes: usize,
        expanded_query_count: u64,
        work_elements: u128,
        prover_work_elements: u128,
    ) -> Result<Self, AkitaError> {
        let cost = Self {
            payload_bytes,
            nonce_bytes,
            nonce_bits: 0,
            expanded_query_count,
            work_elements,
            prover_work_elements,
        };
        cost.validate_objective()?;
        Ok(cost)
    }

    pub(crate) fn proof_bytes(self) -> usize {
        self.checked_proof_bytes()
            .expect("validated native proof cost")
    }

    pub(crate) fn exact_score(self) -> u128 {
        self.checked_exact_score()
            .expect("validated additive proof-and-work cost")
    }

    pub(crate) fn prover_work_score(self) -> u128 {
        self.checked_prover_work_score()
            .expect("validated additive prover-work-and-proof cost")
    }

    pub(crate) fn score_for(self, policy: crate::SelectionPolicyId) -> u128 {
        match policy {
            crate::SelectionPolicyId::MinProverWorkThenExactProofV1 => self.prover_work_score(),
            crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
            | crate::SelectionPolicyId::MinPaddedSetupEnvelopeThenFirstDirectThenExactProofAndWorkV6 => {
                self.exact_score()
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn checked_prepend(
        self,
        payload_bytes: usize,
        nonce_bytes: usize,
        nonce_bits: usize,
        expanded_query_count: u64,
        work_elements: usize,
    ) -> Result<Self, AkitaError> {
        self.checked_prepend_with_prover_work(
            payload_bytes,
            nonce_bytes,
            nonce_bits,
            expanded_query_count,
            work_elements,
            0,
        )
    }

    pub(crate) fn checked_prepend_with_prover_work(
        self,
        payload_bytes: usize,
        nonce_bytes: usize,
        nonce_bits: usize,
        expanded_query_count: u64,
        work_elements: usize,
        prover_work_elements: u128,
    ) -> Result<Self, AkitaError> {
        let payload_bytes = self
            .payload_bytes
            .checked_add(payload_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("suffix proof payload overflow".into()))?;
        let nonce_bits = self.nonce_bits.checked_add(nonce_bits).ok_or_else(|| {
            AkitaError::InvalidSetup("candidate nonce bit length overflow".into())
        })?;
        let nonce_bytes = self
            .nonce_bytes
            .checked_add(nonce_bytes)
            .ok_or_else(|| AkitaError::InvalidSetup("native nonce byte length overflow".into()))?;
        let expanded_query_count = self
            .expanded_query_count
            .checked_add(expanded_query_count)
            .ok_or_else(|| AkitaError::InvalidSetup("candidate query count overflow".into()))?;
        let work_elements = self
            .work_elements
            .checked_add(work_elements as u128)
            .ok_or_else(|| AkitaError::InvalidSetup("candidate work overflow".into()))?;
        let prover_work_elements = self
            .prover_work_elements
            .checked_add(prover_work_elements)
            .ok_or_else(|| AkitaError::InvalidSetup("candidate prover work overflow".into()))?;
        let cost = Self {
            payload_bytes,
            nonce_bytes,
            nonce_bits,
            expanded_query_count,
            work_elements,
            prover_work_elements,
        };
        cost.validate_objective()?;
        Ok(cost)
    }

    pub(crate) fn grinding_cost(self) -> TranscriptGrindingCost {
        TranscriptGrindingCost {
            total_nonce_bits: self.nonce_bits,
            nonce_max_bytes: self.nonce_bytes,
            expanded_query_count: self.expanded_query_count,
        }
    }

    pub(crate) const fn expanded_query_count(self) -> u64 {
        self.expanded_query_count
    }

    pub(crate) const fn fits_query_limit(self) -> bool {
        self.expanded_query_count < akita_params::TRANSCRIPT_GRINDING_QUERY_LIMIT
    }

    pub(crate) fn never_worse_for(self, policy: crate::SelectionPolicyId, other: Self) -> bool {
        (self.score_for(policy), self.proof_bytes())
            <= (other.score_for(policy), other.proof_bytes())
    }

    pub(crate) fn strictly_better_for(self, policy: crate::SelectionPolicyId, other: Self) -> bool {
        (self.score_for(policy), self.proof_bytes())
            < (other.score_for(policy), other.proof_bytes())
    }

    #[cfg(test)]
    pub(crate) fn never_worse(self, other: Self) -> bool {
        self.never_worse_for(
            crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
            other,
        )
    }

    #[cfg(test)]
    pub(crate) fn strictly_better(self, other: Self) -> bool {
        self.strictly_better_for(
            crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
            other,
        )
    }

    fn validate_objective(self) -> Result<(), AkitaError> {
        self.checked_exact_score()
            .ok_or_else(|| AkitaError::InvalidSetup("candidate objective overflow".into()))?;
        self.checked_prover_work_score().ok_or_else(|| {
            AkitaError::InvalidSetup("candidate prover-work objective overflow".into())
        })?;
        Ok(())
    }

    fn checked_exact_score(self) -> Option<u128> {
        (self.checked_proof_bytes()? as u128)
            .checked_mul(WORK_ELEMENTS_PER_OBJECTIVE_BYTE)?
            .checked_add(self.work_elements)
    }

    fn checked_prover_work_score(self) -> Option<u128> {
        (self.checked_proof_bytes()? as u128)
            .checked_mul(PROVER_WORK_PER_OBJECTIVE_BYTE)?
            .checked_add(self.prover_work_elements)
    }

    fn checked_proof_bytes(self) -> Option<usize> {
        self.payload_bytes.checked_add(self.nonce_bytes)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) struct SetupPrefixCapacity(usize);

impl SetupPrefixCapacity {
    pub(crate) const MAX: Self = Self(usize::MAX);

    pub(crate) fn for_natural_len(natural_len: usize) -> Self {
        Self(padded_setup_prefix_len(natural_len))
    }

    pub(crate) const fn field_elements(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct CandidateMetrics {
    pub(crate) first_direct_setup_capacity: SetupPrefixCapacity,
    pub(crate) first_direct_output_witness_len: usize,
    pub(crate) cost: ProofCost,
    pub(crate) setup_field_elements: usize,
}

impl CandidateMetrics {
    pub(crate) fn proof_bytes(self) -> usize {
        self.cost.proof_bytes()
    }
}

impl ScheduleCandidate {
    pub(crate) fn first_fold_params(&self) -> Option<&CommittedGroupParams> {
        self.folds.first().map(|fold| fold.params.as_ref())
    }

    pub(crate) fn metrics(&self) -> CandidateMetrics {
        CandidateMetrics {
            first_direct_setup_capacity: self
                .first_direct_setup_field_len
                .map_or(SetupPrefixCapacity::MAX, |natural_len| {
                    SetupPrefixCapacity::for_natural_len(natural_len.get())
                }),
            first_direct_output_witness_len: self.first_direct_output_witness_len,
            cost: self.cost,
            setup_field_elements: self.setup_field_elements,
        }
    }
}

pub(crate) fn candidate_schedule_descriptor_bytes(
    first_fold: Option<&CandidateFoldStep>,
    suffix_folds: &CandidateFoldChain,
    terminal: &akita_params::TerminalFoldParams,
    diagnostics: Option<&crate::diagnostics::PlannerDiagnostics>,
) -> Result<Vec<u8>, AkitaError> {
    let started = diagnostics.map(|_| std::time::Instant::now());
    let result = (|| {
        let fold_count = suffix_folds.len() + usize::from(first_fold.is_some());
        if fold_count == 0 {
            return Ok(terminal.canonical_descriptor_bytes());
        }
        let folds = || suffix_folds.iter_with_prefix(first_fold);
        let carrier_prefix_len = fold_count.min(2);
        let mut bytes = Vec::new();
        bytes.push(carrier_prefix_len as u8);
        bytes.extend(
            folds()
                .take(carrier_prefix_len)
                .map(|fold| fold.params.payload_mode.tag()),
        );
        let descriptor_steps =
            folds()
                .enumerate()
                .map(|(index, fold)| akita_params::FoldScheduleDescriptorStep {
                    params: &fold.params,
                    payload_mode: if index < carrier_prefix_len {
                        akita_params::CommitmentPayloadMode::Compressed
                    } else {
                        fold.params.payload_mode
                    },
                    input_witness_len: fold.input_witness_len,
                    output_witness_len: fold.output_witness_len,
                });
        akita_params::FoldSchedule::append_descriptor_bytes_from_steps(
            &mut bytes,
            descriptor_steps,
            terminal,
        )?;
        Ok(bytes)
    })();
    if let (Some(diagnostics), Some(started)) = (diagnostics, started) {
        diagnostics.record_descriptor(started.elapsed());
    }
    result
}

/// Stage-1 sparse-challenge closure shared by the planner entry points.
pub(crate) type RingChallengeConfigFn<'a> =
    &'a dyn Fn(usize) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError>;

pub(crate) type LayoutCandidateScore = (usize, usize, usize, usize);

/// Retain the root slices that reach the smallest padded first-direct setup.
///
/// Under [`crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5`]
/// the root is the first direct edge, so its padded setup capacity is the
/// leading objective coordinate and a root slice with a larger capacity can
/// never win. Equal-capacity slices can still differ in proof size or the
/// complete descriptor, so all of them are kept.
///
/// No other level or objective admits this pruning. A recursive fold's setup
/// enters the V5 objective only as a tie-breaker after proof bytes and work,
/// and the V6 envelope is the maximum over every level, so another level can
/// tie it while a larger-setup slice wins on proof bytes.
pub(crate) fn prune_root_slices_by_first_direct_setup(
    policy: &PlannerPolicy,
    opening_layout: &OpeningClaimsLayout,
    candidates: Vec<CommittedGroupParams>,
) -> Result<Vec<CommittedGroupParams>, AkitaError> {
    if candidates.len() <= 1
        || policy.selection_policy
            != crate::SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5
    {
        return Ok(candidates);
    }
    let mut best_setup = None;
    let mut retained = Vec::new();
    for params in candidates {
        let setup_score = padded_setup_prefix_len(active_setup_field_len(&params, opening_layout)?);
        match best_setup.map(|best| setup_score.cmp(&best)) {
            None | Some(std::cmp::Ordering::Less) => {
                best_setup = Some(setup_score);
                retained.clear();
                retained.push(params);
            }
            Some(std::cmp::Ordering::Equal) => retained.push(params),
            Some(std::cmp::Ordering::Greater) => {}
        }
    }
    Ok(retained)
}

/// Combine exact physical width, challenge work, chunk evaluator work,
/// and load imbalance when comparing `M` candidates. All terms count ring or
/// scalar work units; exact physical width remains an explicit tie-breaker.
pub(crate) fn layout_candidate_score(
    physical_width: usize,
    num_live_blocks: usize,
    num_chunks: usize,
) -> Result<LayoutCandidateScore, AkitaError> {
    if num_live_blocks == 0
        || num_chunks == 0
        || num_chunks > akita_params::MAX_WITNESS_CHUNKS
        || !num_chunks.is_power_of_two()
    {
        return Err(AkitaError::InvalidSetup(
            "layout candidate chunk geometry is malformed".to_string(),
        ));
    }
    let challenge_work = num_live_blocks;
    let chunk_work = num_live_blocks;
    // Canonical proportional partitioning gives every chunk either
    // `floor(blocks / chunks)` or `ceil(blocks / chunks)` blocks.
    let imbalance = usize::from(!num_live_blocks.is_multiple_of(num_chunks));
    let combined = physical_width
        .checked_add(challenge_work)
        .and_then(|cost| cost.checked_add(chunk_work))
        .and_then(|cost| cost.checked_add(imbalance))
        .ok_or_else(|| AkitaError::InvalidSetup("layout candidate score overflow".to_string()))?;
    Ok((combined, physical_width, chunk_work, imbalance))
}

#[cfg(test)]
#[path = "test/schedule_params.rs"]
mod tests;

#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/adaptive_dimensions.rs"]
mod adaptive_dimension_tests;

#[cfg(all(test, feature = "catalog-gen"))]
#[path = "test/adaptive_search.rs"]
mod adaptive_search_tests;

pub(crate) use akita_params::{RelationCandidateTopology, RingRelationPhase};
