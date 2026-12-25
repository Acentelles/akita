use std::cell::OnceCell;

use akita_error::AkitaError;
use akita_params::{active_setup_field_len, OpeningClaimsLayout};

use crate::schedule_params::{
    level_setup_field_elements, nonterminal_prover_work_elements, pareto,
};

type LevelFrontierEntry = (
    [usize; 7],
    usize,
    OnceCell<Vec<u8>>,
    super::PlannedFoldCandidate,
);

pub(super) fn level_candidates(
    selection_policy: crate::SelectionPolicyId,
    level: usize,
    opening_layout: &OpeningClaimsLayout,
    incoming_chunk_padding: bool,
    candidates: Vec<super::PlannedFoldCandidate>,
) -> Result<Vec<super::PlannedFoldCandidate>, AkitaError> {
    let prover_work_mode =
        selection_policy == crate::SelectionPolicyId::MinProverWorkThenExactProofV1;
    let mut frontier: Vec<LevelFrontierEntry> = Vec::new();
    for candidate in candidates {
        let params = &candidate.params;
        let outer_payload_coeffs = params.outer_payload_geometry()?.transmitted_coefficients();
        let natural_setup_len = active_setup_field_len(params, opening_layout)?;
        let level_setup = level_setup_field_elements(params)?;
        // Under `MinProverWorkThenExactProofV1`, setup size is only a final
        // tie-breaker after `(prover_work_score, proof_bytes)`. Keeping it out
        // of the primary Pareto vector lets a strictly faster, smaller-payload
        // candidate dominate a slower candidate even when the slower one has
        // slightly smaller setup, while preserving exactness on ties via
        // `tie_setup`.
        let (leading_coord, setup_coord, tie_setup) = if prover_work_mode {
            let prover_work = usize::try_from(nonterminal_prover_work_elements(
                level,
                params,
                candidate.next_witness_len,
                natural_setup_len,
            )?)
            .unwrap_or(usize::MAX);
            (prover_work, 0usize, level_setup)
        } else {
            (
                akita_params::padded_setup_prefix_len(natural_setup_len),
                level_setup,
                0usize,
            )
        };
        let coords = [
            leading_coord,
            setup_coord,
            outer_payload_coeffs,
            params
                .outer()
                .matrix
                .output_rank()
                .checked_mul(params.role_dims().d_b())
                .ok_or_else(|| AkitaError::InvalidSetup("B output dimension overflow".into()))?,
            params
                .open()
                .matrix
                .output_rank()
                .checked_mul(params.role_dims().d_d())
                .ok_or_else(|| AkitaError::InvalidSetup("D output dimension overflow".into()))?,
            candidate.opening_reduction_bytes,
            // The fold proof of work grows with the level's live challenges,
            // which the coordinates above do not see. The objective pays its
            // nonce bytes, so wider nonces of the same byte length tie.
            candidate.fold_cost.nonce_max_bytes(),
        ];
        let descriptor = OnceCell::new();
        pareto::insert(
            &mut frontier,
            (coords, tie_setup, descriptor, candidate),
            |(best, best_tie_setup, best_descriptor, best_candidate),
             (candidate, candidate_tie_setup, candidate_descriptor, candidate_entry)| {
                best_candidate.params.payload_mode == candidate_entry.params.payload_mode
                    && best_candidate.params.ring_relation_mode
                        == candidate_entry.params.ring_relation_mode
                    && best_candidate.params.role_dims() == candidate_entry.params.role_dims()
                    && matches!(
                        best_candidate.params.opening_method(),
                        akita_params::OpeningMethod::SubringCoefficientPacking { .. }
                    ) == matches!(
                        candidate_entry.params.opening_method(),
                        akita_params::OpeningMethod::SubringCoefficientPacking { .. }
                    )
                    && (level > 0
                        || (best_candidate.params.opening_method()
                            == candidate_entry.params.opening_method()
                            && best_candidate.params.d_matrix_width()
                                == candidate_entry.params.d_matrix_width()))
                    && std::mem::discriminant(
                        &best_candidate.params.inner().matrix.security_route(),
                    ) == std::mem::discriminant(
                        &candidate_entry.params.inner().matrix.security_route(),
                    )
                    // The consumer's block width affects its predecessor's
                    // padded output even when this consumer has one owner.
                    && (!incoming_chunk_padding
                        || best_candidate.params.blocks().positions_per_block
                            == candidate_entry.params.blocks().positions_per_block)
                    && (best_candidate.params.witness_chunk.num_chunks == 1
                        || (best_candidate.params.blocks().positions_per_block
                            == candidate_entry.params.blocks().positions_per_block
                            && best_candidate.chunk_shape == candidate_entry.chunk_shape))
                    && best_candidate.next_witness_len == candidate_entry.next_witness_len
                    && best_candidate.next_source_moment == candidate_entry.next_source_moment
                    && {
                        // Descriptors only break exact coordinate ties. Cache
                        // them on demand; unequal costs need no serialization.
                        let (best_key, candidate_key): ((usize, &[u8]), (usize, &[u8])) =
                            if best == candidate {
                                (
                                    (
                                        *best_tie_setup,
                                        best_descriptor.get_or_init(|| {
                                            best_candidate.params.canonical_descriptor_bytes()
                                        }),
                                    ),
                                    (
                                        *candidate_tie_setup,
                                        candidate_descriptor.get_or_init(|| {
                                            candidate_entry.params.canonical_descriptor_bytes()
                                        }),
                                    ),
                                )
                            } else {
                                ((0, &[]), (0, &[]))
                            };
                        pareto::canonical_dominates(
                            best,
                            &best_key,
                            candidate,
                            &candidate_key,
                        )
                    }
            },
        );
    }
    Ok(frontier
        .into_iter()
        .map(|(_, _, _, candidate)| candidate)
        .collect())
}
