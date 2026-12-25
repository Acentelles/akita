//! End-to-end verification of Track A Step 2 primitives on both:
//! - Option 1A: `Prime128Offset6A23801F` (`SisModulusProfileId::Q128Offset6A23801F`)
//! - Option 1B: `Prime64Offset59` / `Ext2` (`SisModulusProfileId::Q64Offset59`)
//!
//! Covers:
//! 1. S2 deterministic-L1 selective-L2 policy (`TypedProtocolMomentsDeterministicL1V1`,
//!    `InnerCommitSecurityRoute::L2DeterministicL1`, zero operator-norm rejection),
//! 2. Fixed-width little-endian `i16` terminal `z` wire encoding (`set_raw_i16_z`),
//! 3. §10 Stage 2 public-weight deferral (`relation_weight`, `coefficient_packing_weight`,
//!    `compression_oracle`) with honest verification, native closer, tamper rejection,
//!    and native verification timing comparison.

#![allow(missing_docs)]

use std::time::Instant;

use akita_config::{
    policy_of, proof_optimized::fp128, proof_optimized::fp64, validate_config_policy,
    CommitmentConfig, TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::{
    BasisMode, CommittedGroupBatchProfile, GroupCommitPhaseParams, InnerCommitSecurityRoute,
    PolynomialGroupLayout, PrecommittedGroupProfiles, ScheduleLookupKey, SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::{SelectionPolicyId, SelectiveL2ResponseModelId};
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{
    decide_stage2_weight_obligations, RecordedStage2WeightAdvice, SetupClaimAccumulator,
    SetupPolicy,
};
use jolt_field::{ExtField, Field, Fp128, One, Ring, Zero};

/// Lattice Jolt's native 128-bit prime: `p = 2^128 - 0x6A23801F`.
type Prime128Offset6A23801F = Fp128<340_282_366_920_938_463_463_374_607_429_987_500_001>;

const CHUNKING: akita_params::ChunkedWitnessCfg =
    akita_params::ChunkedWitnessCfg::default_non_chunked();
const NV: usize = 24;

/// Option 1A config: `Prime128Offset6A23801F` one-hot with S2 deterministic-L1 L2 policy.
#[derive(Clone, Copy, Debug, Default)]
struct TrackA1AFp128OneHotS2;

impl CommitmentConfig for TrackA1AFp128OneHotS2 {
    type Field = Prime128Offset6A23801F;
    type ExtField = Prime128Offset6A23801F;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        fp128::OneHot::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp128::OneHot::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp128::OneHot::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q128Offset6A23801F
    }
    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        SelectiveL2ResponseModelId::TypedProtocolMomentsDeterministicL1V1
    }
    fn opening_basis_range() -> (u32, u32) {
        fp128::OneHot::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp128::OneHot::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp128::OneHot::committed_source_class()
    }
    fn schedule_family_name() -> &'static str {
        "track_a_1a_fp128_6a23801f_onehot_s2"
    }
}

/// Option 1B config: `Prime64Offset59`/`Ext2` one-hot with S2 deterministic-L1 L2 policy.
#[derive(Clone, Copy, Debug, Default)]
struct TrackA1BFp64OneHotS2;

impl CommitmentConfig for TrackA1BFp64OneHotS2 {
    type Field = fp64::Field;
    type ExtField = fp64::ExtensionField;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        fp64::OneHot::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp64::OneHot::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp64::OneHot::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q64Offset59
    }
    fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
        SelectiveL2ResponseModelId::TypedProtocolMomentsDeterministicL1V1
    }
    fn opening_basis_range() -> (u32, u32) {
        fp64::OneHot::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp64::OneHot::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp64::OneHot::committed_source_class()
    }
    fn schedule_family_name() -> &'static str {
        "track_a_1b_fp64_onehot_s2"
    }
}

/// Mismatched profile sanity check for `Prime128Offset6A23801F`.
#[derive(Clone, Copy, Debug, Default)]
struct TrackA1AMismatchedProfile;

impl CommitmentConfig for TrackA1AMismatchedProfile {
    type Field = Prime128Offset6A23801F;
    type ExtField = Prime128Offset6A23801F;

    const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
        fp128::OneHot::RING_DIMENSION_SCHEDULE;

    fn decomposition() -> akita_params::DecompositionParams {
        fp128::OneHot::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
        fp128::OneHot::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        SisModulusProfileId::Q128OffsetA7F7
    }
    fn opening_basis_range() -> (u32, u32) {
        fp128::OneHot::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp128::OneHot::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        fp128::OneHot::committed_source_class()
    }
    fn schedule_family_name() -> &'static str {
        "track_a_1a_mismatched_profile"
    }
}

fn on_large_stack(test: fn()) {
    std::thread::Builder::new()
        .stack_size(512 * 1024 * 1024)
        .spawn(test)
        .unwrap()
        .join()
        .unwrap();
}

fn onehot_poly<Cfg: CommitmentConfig>(
    params: &akita_params::CommittedGroupParams,
    seed: usize,
) -> OneHotPoly<Cfg::Field, u8> {
    let onehot_k = akita_config::unit_onehot_source_chunk_size::<Cfg>().unwrap();
    let total_field = params.blocks().live_blocks * params.blocks().positions_per_block * params.d_a();
    assert_eq!(total_field % onehot_k, 0);
    let indices = (0..total_field / onehot_k)
        .map(|chunk| Some(((chunk * 29 + seed * 41 + 7) % onehot_k) as u8))
        .collect();
    OneHotPoly::new(onehot_k, indices).unwrap()
}

fn onehot_opening_lagrange<F, E>(poly: &OneHotPoly<F, u8>, k: usize, point: &[E]) -> E
where
    F: Field,
    E: ExtField<F> + Ring,
{
    let eq = akita_params::lagrange_weights(point).unwrap();
    assert_eq!(eq.len(), 1usize << point.len());
    let mut acc = E::zero();
    for (chunk_idx, slot) in poly.indices().iter().enumerate() {
        if let Some(pos) = *slot {
            let idx = chunk_idx * k + usize::from(pos);
            if idx < eq.len() {
                acc += eq[idx];
            }
        }
    }
    acc
}

fn plan_catalog<Cfg: CommitmentConfig>(raw_i16_z: bool) -> TrustedScheduleCatalog<Cfg> {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(NV));
    let policy = policy_of::<Cfg>(CHUNKING);
    let mut planned = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract().unwrap(),
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();

    // Verify S2 invariants: zero operator-norm rejection folds, and at least one L2DeterministicL1 fold.
    let mut l2_det_count = 0usize;
    for fold in &planned.schedule.recursive_folds {
        let route = fold.params.inner().matrix.security_route();
        assert!(
            !route.uses_operator_norm_rejection(),
            "S2 fold must never use operator-norm rejection: {route:?}"
        );
        if matches!(route, InnerCommitSecurityRoute::L2DeterministicL1 { .. }) {
            l2_det_count += 1;
        }
        let family = fold.params.own_group().fold_challenge_family().unwrap();
        assert!(
            family.rejection().is_none(),
            "runtime FoldChallengeFamily must have no operator-norm rejection"
        );
    }
    let term_route = planned.schedule.terminal.inner.matrix.security_route();
    assert!(
        !term_route.uses_operator_norm_rejection(),
        "S2 terminal must never use operator-norm rejection: {term_route:?}"
    );
    if matches!(term_route, InnerCommitSecurityRoute::L2DeterministicL1 { .. }) {
        l2_det_count += 1;
    }
    let term_family = planned.schedule.terminal.fold_challenge_family().unwrap();
    assert!(
        term_family.rejection().is_none(),
        "runtime terminal FoldChallengeFamily must have no operator-norm rejection"
    );
    assert!(
        l2_det_count > 0,
        "expected at least one L2DeterministicL1 fold at nv={NV}"
    );

    if raw_i16_z {
        for group in &mut planned.schedule.terminal.response_shape.layout.groups {
            group.set_raw_i16_z().unwrap();
        }
    }

    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &planned.schedule.root.params,
        )
        .unwrap(),
        precommitteds: key.precommitteds.clone(),
    };
    let validated = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        [(profiles, planned.schedule)],
        &policy,
        Cfg::ring_challenge_config,
    )
    .unwrap();
    TrustedScheduleCatalog::new(validated, CHUNKING).unwrap()
}

macro_rules! run_suite {
    ($cfg:ty, $label:expr, $raw_i16_z:expr) => {{
        type Cfg = $cfg;
        type F = <Cfg as CommitmentConfig>::Field;
        type E = <Cfg as CommitmentConfig>::ExtField;
        let label: &str = $label;
        let raw_i16_z: bool = $raw_i16_z;

        let catalog = plan_catalog::<Cfg>(raw_i16_z);
        let scheme = AkitaCommitmentScheme::<Cfg>::new(catalog);
        let schedule = scheme
            .schedules()
            .resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::singleton(
                NV,
            )))
            .unwrap()
            .schedule()
            .clone();

        let onehot_k = akita_config::unit_onehot_source_chunk_size::<Cfg>().unwrap();
        let poly = onehot_poly::<Cfg>(&schedule.root.params, 3);
        let point: Vec<E> = (0..NV)
            .map(|i| E::from_u64((i as u64).wrapping_mul(11).wrapping_add(3)))
            .collect();
        let opening = onehot_opening_lagrange::<F, E>(&poly, onehot_k, &point);

        let setup = scheme.setup_prover(NV, 1).unwrap();
        let backend = CpuBackend::new(setup.expanded.clone()).unwrap();
        let verifier_setup = scheme.setup_verifier(&setup).unwrap();

        let akita_cpu_backend::CommitOutput {
            committed_group: commitment,
            private_handle: hint,
        } = backend
            .commit(
                scheme.schedules(),
                &backend.import_source(vec![poly]).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();

        let prover_claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point.clone(),
            vec![opening],
            commitment.clone(),
        )
        .unwrap()])
        .unwrap();
        let prover_data = SelectedProverOpeningData::from_committed_claims(
            prover_claims,
            vec![hint],
            scheme.schedules(),
        )
        .unwrap();
        let selection = prover_data.selection();
        let session = label.as_bytes();
        let proof = scheme
            .batched_prove(&setup, prover_data, &backend, session, BasisMode::Lagrange)
            .unwrap();

        let verifier = scheme.verifier(verifier_setup.clone()).unwrap();
        let make_stmt = || {
            let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![opening],
                &commitment,
            )
            .unwrap()])
            .unwrap();
            GroupBatchStatement::new(selection, claims).unwrap()
        };

        // 1. Ordinary verification + Stage 2 weight recording (ground-truth host collector)
        let setup_domain = verifier_setup
            .expanded()
            .descriptor()
            .num_field_elements
            .next_power_of_two();
        let poly_id = SetupPolynomialId::new::<F, E>(verifier_setup.expanded(), setup_domain).unwrap();
        let t_ord_start = Instant::now();
        let mut record_acc =
            SetupClaimAccumulator::new(poly_id.clone()).with_stage2_weight_recording();
        verifier
            .batched_verify(
                &proof,
                session,
                make_stmt(),
                BasisMode::Lagrange,
                SetupPolicy::Check(Some(&mut record_acc)),
            )
            .expect("ordinary verification with Stage 2 weight recording must pass");
        let t_ord = t_ord_start.elapsed();
        let (_, recorded_weights) = record_acc.into_pending_with_stage2_weights();
        assert_eq!(
            recorded_weights.len(),
            1 + schedule.recursive_folds.len(),
            "expected one Stage 2 weight obligation per nonterminal fold"
        );

        // 2. Deferred Stage 2 weight verification (honest advice, averaged over 5 runs for clean timing)
        let mut t_def_total = std::time::Duration::ZERO;
        let mut deferred_weights_last = Vec::new();
        for _ in 0..5 {
            let mut honest_advice = RecordedStage2WeightAdvice::new(recorded_weights.clone());
            let mut defer_acc = SetupClaimAccumulator::new(poly_id.clone())
                .with_stage2_weight_advice(&mut honest_advice);
            let t_def_start = Instant::now();
            verifier
                .batched_verify(
                    &proof,
                    session,
                    make_stmt(),
                    BasisMode::Lagrange,
                    SetupPolicy::Defer(&mut defer_acc),
                )
                .expect("deferred verification with honest Stage 2 weight advice must pass");
            t_def_total += t_def_start.elapsed();
            let (pending_setup, deferred_weights) = defer_acc.into_pending_with_stage2_weights();
            assert!(
                pending_setup.is_empty(),
                "when full Stage 2 relation_weight is deferred, setup claims are subsumed"
            );
            deferred_weights_last = deferred_weights;
        }
        let t_def = t_def_total / 5;
        decide_stage2_weight_obligations(&recorded_weights, &deferred_weights_last)
            .expect("native closer must accept honest deferred Stage 2 weight obligations");

        // Also time ordinary verification over 5 runs (without recording) for apples-to-apples native timing
        let t_ord5_start = Instant::now();
        for _ in 0..5 {
            verifier
                .batched_verify(
                    &proof,
                    session,
                    make_stmt(),
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )
                .unwrap();
        }
        let t_ord_avg = t_ord5_start.elapsed() / 5;
        let _ = t_ord;

        // 3. Tamper rejection: flipping relation_weight, packing_weight, or compression_oracle
        for field_kind in 0..3 {
            let mut tampered_entries = recorded_weights.clone();
            match field_kind {
                0 => tampered_entries[0].values.relation_weight += E::one(),
                1 => tampered_entries[0].values.coefficient_packing_weight += E::one(),
                2 => tampered_entries[0].values.compression_oracle += E::one(),
                _ => unreachable!(),
            }
            assert!(
                decide_stage2_weight_obligations(&recorded_weights, &tampered_entries).is_err(),
                "native closer must reject tampered weight kind {field_kind}"
            );
            let mut bad_advice = RecordedStage2WeightAdvice::new(tampered_entries);
            let mut bad_acc = SetupClaimAccumulator::new(poly_id.clone())
                .with_stage2_weight_advice(&mut bad_advice);
            let res = verifier.batched_verify(
                &proof,
                session,
                make_stmt(),
                BasisMode::Lagrange,
                SetupPolicy::Defer(&mut bad_acc),
            );
            assert!(
                res.is_err(),
                "Stage 2 check must reject tampered advice kind {field_kind}"
            );
            assert!(
                bad_acc.pending_stage2_weights().is_empty(),
                "rejected proof must roll back pending Stage 2 weight obligations"
            );
        }

        // 4. Proof byte tamper rejection (including inside terminal z payload at tail of proof)
        for offset in [0usize, proof.len() / 2, proof.len() - 16, proof.len() - 1] {
            let mut mutated = proof.clone();
            mutated[offset] ^= 1;
            assert!(
                verifier
                    .batched_verify(
                        &mutated,
                        session,
                        make_stmt(),
                        BasisMode::Lagrange,
                        SetupPolicy::Check(None),
                    )
                    .is_err(),
                "tampered proof byte at offset {offset} must be rejected"
            );
        }

        let term_z_bytes = schedule.terminal.response_shape.layout.z_payload_bytes();
        let speedup = (1.0 - t_def.as_secs_f64() / t_ord_avg.as_secs_f64()) * 100.0;
        println!(
            "[PASS] {label:32} | raw_i16={raw_i16_z:5} | proof={:6} B (z_budget={term_z_bytes:5} B) | folds={} | verify ord={:6.2} ms -> s2_defer={:6.2} ms ({:+.1}%)",
            proof.len(),
            recorded_weights.len(),
            t_ord_avg.as_secs_f64() * 1e3,
            t_def.as_secs_f64() * 1e3,
            speedup,
        );
    }};
}

#[test]
fn q128_offset6a23801f_profile_binding() {
    validate_config_policy::<TrackA1AFp128OneHotS2>(CHUNKING).unwrap();
    validate_config_policy::<TrackA1BBitTableProverWork>(CHUNKING).unwrap();
    validate_config_policy::<TrackA1BDenseProverWork>(CHUNKING).unwrap();
    validate_config_policy::<TrackA1ABitTableProverWork>(CHUNKING).unwrap();
    validate_config_policy::<TrackA1ADenseProverWork>(CHUNKING).unwrap();
    let err = validate_config_policy::<TrackA1AMismatchedProfile>(CHUNKING).unwrap_err();
    assert!(
        err.to_string().contains("does not match field modulus"),
        "{err}"
    );
}

#[test]
fn track_a_1b_fp64_s2_golomb_and_raw_i16_and_stage2_defer() {
    on_large_stack(|| {
        run_suite!(TrackA1BFp64OneHotS2, "1B_fp64_s2_golomb", false);
        run_suite!(TrackA1BFp64OneHotS2, "1B_fp64_s2_raw_i16", true);
    });
}

#[test]
fn track_a_1a_fp128_6a23801f_s2_golomb_and_raw_i16_and_stage2_defer() {
    on_large_stack(|| {
        run_suite!(TrackA1AFp128OneHotS2, "1A_fp128_6a23801f_s2_golomb", false);
        run_suite!(TrackA1AFp128OneHotS2, "1A_fp128_6a23801f_s2_raw_i16", true);
    });
}

// ============================================================================
// Track A multi-group batched keys (BitTable U + Dense Z):
// V5 (MinFirstDirectSetupThenExactProofAndWorkV5) vs
// V1 (MinProverWorkThenExactProofV1, tag 16)
// ============================================================================

macro_rules! define_track_a_multigroup_pair {
    (
        $bit_cfg:ident,
        $dense_cfg:ident,
        $field:ty,
        $ext_field:ty,
        $sis_profile:expr,
        $field_bits:expr,
        $base_preset:ty,
        $selection_policy:expr,
        $bit_family:literal,
        $dense_family:literal
    ) => {
        #[derive(Clone, Copy, Debug, Default)]
        struct $bit_cfg;

        impl CommitmentConfig for $bit_cfg {
            type Field = $field;
            type ExtField = $ext_field;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                <$base_preset as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

            fn decomposition() -> akita_params::DecompositionParams {
                akita_params::DecompositionParams {
                    log_basis: 3,
                    log_commit_bound: 1,
                    log_open_bound: Some($field_bits),
                }
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
                <$base_preset as CommitmentConfig>::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> SisModulusProfileId {
                $sis_profile
            }
            fn selection_policy() -> SelectionPolicyId {
                $selection_policy
            }
            fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
                SelectiveL2ResponseModelId::TypedProtocolMomentsDeterministicL1V1
            }
            fn opening_basis_range() -> (u32, u32) {
                <$base_preset as CommitmentConfig>::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                <$base_preset as CommitmentConfig>::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                akita_params::sis::CommittedSourceClass::BalancedSignedDigit
            }
            fn schedule_family_name() -> &'static str {
                $bit_family
            }
        }

        #[derive(Clone, Copy, Debug, Default)]
        struct $dense_cfg;

        impl CommitmentConfig for $dense_cfg {
            type Field = $field;
            type ExtField = $ext_field;

            const RING_DIMENSION_SCHEDULE: akita_config::RingDimensionSchedule =
                <$base_preset as CommitmentConfig>::RING_DIMENSION_SCHEDULE;

            fn decomposition() -> akita_params::DecompositionParams {
                akita_params::DecompositionParams {
                    log_basis: 3,
                    log_commit_bound: $field_bits,
                    log_open_bound: None,
                }
            }
            fn ring_challenge_config(
                d: usize,
            ) -> Result<akita_challenges::FoldChallengeDistribution, AkitaError> {
                <$base_preset as CommitmentConfig>::ring_challenge_config(d)
            }
            fn sis_modulus_profile() -> SisModulusProfileId {
                $sis_profile
            }
            fn selection_policy() -> SelectionPolicyId {
                $selection_policy
            }
            fn selective_l2_response_model() -> SelectiveL2ResponseModelId {
                SelectiveL2ResponseModelId::TypedProtocolMomentsDeterministicL1V1
            }
            fn opening_basis_range() -> (u32, u32) {
                <$base_preset as CommitmentConfig>::opening_basis_range()
            }
            fn inner_basis_range() -> (u32, u32) {
                <$base_preset as CommitmentConfig>::inner_basis_range()
            }
            fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
                akita_params::sis::CommittedSourceClass::BalancedSignedDigit
            }
            fn schedule_family_name() -> &'static str {
                $dense_family
            }
        }
    };
}

define_track_a_multigroup_pair!(
    TrackA1BBitTableV5,
    TrackA1BDenseV5,
    fp64::Field,
    fp64::ExtensionField,
    SisModulusProfileId::Q64Offset59,
    64,
    fp64::Dense,
    SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
    "track_a_1b_bittable_s2_v5",
    "track_a_1b_dense_s2_v5"
);

define_track_a_multigroup_pair!(
    TrackA1BBitTableProverWork,
    TrackA1BDenseProverWork,
    fp64::Field,
    fp64::ExtensionField,
    SisModulusProfileId::Q64Offset59,
    64,
    fp64::Dense,
    SelectionPolicyId::MinProverWorkThenExactProofV1,
    "track_a_1b_bittable_s2_pw1",
    "track_a_1b_dense_s2_pw1"
);

define_track_a_multigroup_pair!(
    TrackA1ABitTableV5,
    TrackA1ADenseV5,
    Prime128Offset6A23801F,
    Prime128Offset6A23801F,
    SisModulusProfileId::Q128Offset6A23801F,
    128,
    fp128::Dense,
    SelectionPolicyId::MinFirstDirectSetupThenExactProofAndWorkV5,
    "track_a_1a_bittable_s2_v5",
    "track_a_1a_dense_s2_v5"
);

define_track_a_multigroup_pair!(
    TrackA1ABitTableProverWork,
    TrackA1ADenseProverWork,
    Prime128Offset6A23801F,
    Prime128Offset6A23801F,
    SisModulusProfileId::Q128Offset6A23801F,
    128,
    fp128::Dense,
    SelectionPolicyId::MinProverWorkThenExactProofV1,
    "track_a_1a_bittable_s2_pw1",
    "track_a_1a_dense_s2_pw1"
);

fn dense_opening_lagrange_base<F, E>(evals: &[F], point: &[E]) -> E
where
    F: Field,
    E: ExtField<F> + Ring,
{
    const LEAF: usize = 1 << 12;
    let mut scratch = vec![E::zero(); LEAF.min(evals.len())];
    fn rec<F: Field, E: ExtField<F> + Ring>(evals: &[F], point: &[E], scratch: &mut [E]) -> E {
        if evals.len() <= scratch.len() {
            let mut len = evals.len();
            for (dst, &src) in scratch[..len].iter_mut().zip(evals.iter()) {
                *dst = E::from_base_fn(|c| if c == 0 { src } else { F::zero() });
            }
            for &coord in point {
                let half = len / 2;
                for j in 0..half {
                    let low = scratch[2 * j];
                    let high = scratch[2 * j + 1];
                    scratch[j] = low + (high - low) * coord;
                }
                len = half;
            }
            return scratch[0];
        }
        let (&last, rest) = point.split_last().unwrap();
        let half = evals.len() / 2;
        let low = rec(&evals[..half], rest, scratch);
        let high = rec(&evals[half..], rest, scratch);
        low + (high - low) * last
    }
    rec(evals, point, &mut scratch)
}

fn format_schedule_levels(schedule: &akita_params::FoldSchedule) -> String {
    let mut parts = Vec::new();
    let r = &schedule.root;
    let om = |p: &akita_params::CommittedGroupParams| match p.opening_method() {
        akita_params::OpeningMethod::EvaluationTrace => "Tr",
        akita_params::OpeningMethod::SubringCoefficientPacking { .. } => "Pk",
    };
    parts.push(format!(
        "L0:D{}/{}/{}:{}(blk={},out={})",
        r.params.d_a(),
        r.params.role_dims().d_b(),
        r.params.role_dims().d_d(),
        om(&r.params),
        r.params.blocks().live_blocks,
        r.output_witness_len,
    ));
    for (idx, f) in schedule.recursive_folds.iter().enumerate() {
        parts.push(format!(
            "L{}:D{}/{}/{}:{}(blk={},nA={}x{},out={})",
            idx + 1,
            f.params.d_a(),
            f.params.role_dims().d_b(),
            f.params.role_dims().d_d(),
            om(&f.params),
            f.params.blocks().live_blocks,
            f.params.inner().matrix.output_rank(),
            f.params.inner().matrix.input_width(),
            f.output_witness_len,
        ));
    }
    let t = &schedule.terminal;
    parts.push(format!(
        "T:D{}(nA={}x{},z={})",
        t.d_a(),
        t.inner.matrix.output_rank(),
        t.inner.matrix.input_width(),
        t.inner.matrix.input_width() * t.d_a(),
    ));
    parts.join(" ")
}

macro_rules! prepare_track_a_multigroup {
    (
        $bit_cfg:ty,
        $dense_cfg:ty,
        $label:expr,
        $d_u:expr,
        $z_nv:expr,
        $z_polys:expr,
        $z_profile:expr,
        $z_catalog:expr,
        $z_eval_vecs:expr,
        $u_evals:expr,
        $z_point:expr,
        $u_point:expr,
        $z_openings:expr,
        $u_opening:expr
    ) => {{
        type BitCfg = $bit_cfg;
        type DenseCfg = $dense_cfg;
        type F = <BitCfg as CommitmentConfig>::Field;

        let label: &str = $label;
        let d_u: usize = $d_u;
        let z_nv: usize = $z_nv;
        let z_polys: usize = $z_polys;
        let z_profile = $z_profile;
        let z_catalog = &$z_catalog;

        // Plan multi-group batched schedule: precommitted Z (Dense) + final U (BitTable)
        let u_layout = PolynomialGroupLayout::singleton(d_u);
        let batch_key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: u_layout,
            precommitteds: vec![z_profile],
        };
        let u_policy = policy_of::<BitCfg>(CHUNKING);
        let t_plan_start = Instant::now();
        let mut u_planned = akita_planner::find_schedule(
            &batch_key,
            BitCfg::committed_source_contract().unwrap(),
            &[DenseCfg::committed_source_contract().unwrap()],
            &u_policy,
            BitCfg::ring_challenge_config,
        )
        .unwrap();
        let t_plan = t_plan_start.elapsed();
        for group in &mut u_planned.schedule.terminal.response_shape.layout.groups {
            group.set_raw_i16_z().unwrap();
        }
        let u_profiles = CommittedGroupBatchProfile {
            final_group: GroupCommitPhaseParams::try_from_params(
                u_layout,
                &u_planned.schedule.root.params,
            )
            .unwrap(),
            precommitteds: vec![z_profile],
        };
        let schedule = u_planned.schedule.clone();
        let u_validated = ValidatedScheduleCatalog::try_new(
            BitCfg::schedule_family_name(),
            [(u_profiles, u_planned.schedule)],
            &u_policy,
            BitCfg::ring_challenge_config,
        )
        .unwrap();
        let u_catalog = TrustedScheduleCatalog::<BitCfg>::new(u_validated, CHUNKING).unwrap();

        let scheme = AkitaCommitmentScheme::<BitCfg>::new(u_catalog);
        let setup = scheme.setup_prover(d_u, 1 + z_polys).unwrap();
        let backend = CpuBackend::new(setup.expanded.clone()).unwrap();
        let verifier_setup = scheme.setup_verifier(&setup).unwrap();

        let z_dense_polys: Vec<DensePoly<F>> = $z_eval_vecs
            .iter()
            .map(|evals| DensePoly::from_field_evals(z_nv, evals).unwrap())
            .collect();
        let u_poly = DensePoly::from_field_evals(d_u, &$u_evals).unwrap();

        let t_commit_start = Instant::now();
        let akita_cpu_backend::CommitOutput {
            committed_group: z_commitment,
            private_handle: z_hint,
        } = backend
            .commit(
                z_catalog,
                &backend.import_source(z_dense_polys).unwrap(),
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .unwrap();
        let precommitteds =
            PrecommittedGroupProfiles::from_profiles(vec![*z_commitment.profile()]).unwrap();
        let akita_cpu_backend::CommitOutput {
            committed_group: u_commitment,
            private_handle: u_hint,
        } = backend
            .commit(
                scheme.schedules(),
                &backend.import_source(vec![u_poly]).unwrap(),
                GroupContext::scheduler_with_precommitted_groups(&precommitteds),
            )
            .unwrap();
        let t_commit = t_commit_start.elapsed();

        let prover_claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new($z_point.clone(), $z_openings.clone(), z_commitment.clone())
                .unwrap(),
            PolynomialGroupClaims::new($u_point.clone(), vec![$u_opening], u_commitment.clone())
                .unwrap(),
        ])
        .unwrap();
        let selection = SelectedProverOpeningData::from_committed_claims(
            prover_claims,
            vec![z_hint.clone(), u_hint.clone()],
            scheme.schedules(),
        )
        .unwrap()
        .selection();
        let verifier = scheme.verifier(verifier_setup).unwrap();
        let grinding_plan = akita_config::derive_transcript_grinding_plan::<BitCfg>(
            &schedule,
            &batch_key.opening_layout().unwrap(),
            None,
        )
        .unwrap();
        let grinding_bits = grinding_plan.total_nonce_bits();

        (
            label,
            scheme,
            setup,
            backend,
            verifier,
            schedule,
            z_commitment,
            u_commitment,
            z_hint,
            u_hint,
            selection,
            t_plan,
            t_commit,
            grinding_bits,
        )
    }};
}

macro_rules! run_track_a_pair_comparison {
    (
        $bit_v5:ty,
        $dense_v5:ty,
        $bit_pw:ty,
        $label_v5:expr,
        $label_pw:expr,
        $d_u:expr,
        $z_nv:expr,
        $z_polys:expr
    ) => {{
        type F = <$bit_v5 as CommitmentConfig>::Field;
        type E = <$bit_v5 as CommitmentConfig>::ExtField;

        let d_u: usize = $d_u;
        let z_nv: usize = $z_nv;
        let z_polys: usize = $z_polys;

        // Plan standalone Dense precommit schedule for Z once so both opening
        // policies share the exact same frozen precommitted Z profile.
        let z_layout = PolynomialGroupLayout::new(z_nv, z_polys);
        let z_key = ScheduleLookupKey::single(z_layout);
        let z_policy = policy_of::<$dense_v5>(CHUNKING);
        let t_z_plan_start = Instant::now();
        let mut z_planned = akita_planner::find_schedule(
            &z_key,
            <$dense_v5 as CommitmentConfig>::committed_source_contract().unwrap(),
            &[],
            &z_policy,
            <$dense_v5 as CommitmentConfig>::ring_challenge_config,
        )
        .unwrap();
        let t_z_plan = t_z_plan_start.elapsed();
        for group in &mut z_planned.schedule.terminal.response_shape.layout.groups {
            group.set_raw_i16_z().unwrap();
        }
        let z_profile = GroupCommitPhaseParams::try_from_params(
            z_layout,
            &z_planned.schedule.root.params,
        )
        .unwrap();
        let z_profiles = CommittedGroupBatchProfile {
            final_group: z_profile,
            precommitteds: Vec::new(),
        };
        let z_validated = ValidatedScheduleCatalog::try_new(
            <$dense_v5 as CommitmentConfig>::schedule_family_name(),
            [(z_profiles, z_planned.schedule)],
            &z_policy,
            <$dense_v5 as CommitmentConfig>::ring_challenge_config,
        )
        .unwrap();
        let z_catalog = TrustedScheduleCatalog::<$dense_v5>::new(z_validated, CHUNKING).unwrap();

        let z_eval_vecs: Vec<Vec<F>> = (0..z_polys)
            .map(|p| {
                (0..(1usize << z_nv))
                    .map(|i| {
                        F::from_u64(((i as u64).wrapping_mul(31 + p as u64 * 17) ^ 0x5a5a) + 1)
                    })
                    .collect()
            })
            .collect();
        let neg_one = -F::one();
        let u_evals: Vec<F> = (0..(1usize << d_u))
            .map(|i| {
                if ((i.wrapping_mul(2654435761) >> 13) & 1) == 1 {
                    neg_one
                } else {
                    F::zero()
                }
            })
            .collect();
        let z_point: Vec<E> = (0..z_nv)
            .map(|i| E::from_u64((i as u64).wrapping_mul(13).wrapping_add(5)))
            .collect();
        let u_point: Vec<E> = (0..d_u)
            .map(|i| E::from_u64((i as u64).wrapping_mul(19).wrapping_add(7)))
            .collect();
        let z_openings: Vec<E> = z_eval_vecs
            .iter()
            .map(|evals| dense_opening_lagrange_base::<F, E>(evals, &z_point))
            .collect();
        let u_opening = dense_opening_lagrange_base::<F, E>(&u_evals, &u_point);

        // Prepare both policies before timing so thermal/planning state does
        // not bias one policy against the other.
        let (
            label_a,
            scheme_a,
            setup_a,
            backend_a,
            verifier_a,
            schedule_a,
            z_comm_a,
            u_comm_a,
            z_hint_a,
            u_hint_a,
            sel_a,
            t_plan_a,
            t_commit_a,
            grind_bits_a,
        ) = prepare_track_a_multigroup!(
            $bit_v5,
            $dense_v5,
            $label_v5,
            d_u,
            z_nv,
            z_polys,
            z_profile,
            z_catalog,
            z_eval_vecs,
            u_evals,
            z_point,
            u_point,
            z_openings,
            u_opening
        );

        let (
            label_b,
            scheme_b,
            setup_b,
            backend_b,
            verifier_b,
            schedule_b,
            z_comm_b,
            u_comm_b,
            z_hint_b,
            u_hint_b,
            sel_b,
            t_plan_b,
            t_commit_b,
            grind_bits_b,
        ) = prepare_track_a_multigroup!(
            $bit_pw,
            $dense_v5,
            $label_pw,
            d_u,
            z_nv,
            z_polys,
            z_profile,
            z_catalog,
            z_eval_vecs,
            u_evals,
            z_point,
            u_point,
            z_openings,
            u_opening
        );

        let make_pd_a = || {
            let claims = OpeningClaims::from_groups(vec![
                PolynomialGroupClaims::new(z_point.clone(), z_openings.clone(), z_comm_a.clone())
                    .unwrap(),
                PolynomialGroupClaims::new(u_point.clone(), vec![u_opening], u_comm_a.clone())
                    .unwrap(),
            ])
            .unwrap();
            SelectedProverOpeningData::from_committed_claims(
                claims,
                vec![z_hint_a.clone(), u_hint_a.clone()],
                scheme_a.schedules(),
            )
            .unwrap()
        };
        let make_pd_b = || {
            let claims = OpeningClaims::from_groups(vec![
                PolynomialGroupClaims::new(z_point.clone(), z_openings.clone(), z_comm_b.clone())
                    .unwrap(),
                PolynomialGroupClaims::new(u_point.clone(), vec![u_opening], u_comm_b.clone())
                    .unwrap(),
            ])
            .unwrap();
            SelectedProverOpeningData::from_committed_claims(
                claims,
                vec![z_hint_b.clone(), u_hint_b.clone()],
                scheme_b.schedules(),
            )
            .unwrap()
        };
        let make_stmt_a = || {
            let claims = OpeningClaims::from_groups(vec![
                PolynomialGroupClaims::new(z_point.clone(), z_openings.clone(), &z_comm_a)
                    .unwrap(),
                PolynomialGroupClaims::new(u_point.clone(), vec![u_opening], &u_comm_a).unwrap(),
            ])
            .unwrap();
            GroupBatchStatement::new(sel_a, claims).unwrap()
        };
        let make_stmt_b = || {
            let claims = OpeningClaims::from_groups(vec![
                PolynomialGroupClaims::new(z_point.clone(), z_openings.clone(), &z_comm_b)
                    .unwrap(),
                PolynomialGroupClaims::new(u_point.clone(), vec![u_opening], &u_comm_b).unwrap(),
            ])
            .unwrap();
            GroupBatchStatement::new(sel_b, claims).unwrap()
        };

        // Warmup both
        let proof_a = scheme_a
            .batched_prove(&setup_a, make_pd_a(), &backend_a, label_a.as_bytes(), BasisMode::Lagrange)
            .unwrap();
        let proof_b = scheme_b
            .batched_prove(&setup_b, make_pd_b(), &backend_b, label_b.as_bytes(), BasisMode::Lagrange)
            .unwrap();
        verifier_a
            .batched_verify(&proof_a, label_a.as_bytes(), make_stmt_a(), BasisMode::Lagrange, SetupPolicy::Check(None))
            .expect("V5 verify warmup");
        verifier_b
            .batched_verify(&proof_b, label_b.as_bytes(), make_stmt_b(), BasisMode::Lagrange, SetupPolicy::Check(None))
            .expect("ProverWorkV1 verify warmup");

        // Interleaved A/B/A/B/A/B prove & verify (5 rounds -> median)
        let mut prove_a = Vec::with_capacity(5);
        let mut prove_b = Vec::with_capacity(5);
        let mut ver_a = Vec::with_capacity(5);
        let mut ver_b = Vec::with_capacity(5);
        for _ in 0..5 {
            let t0 = Instant::now();
            let _ = scheme_a
                .batched_prove(&setup_a, make_pd_a(), &backend_a, label_a.as_bytes(), BasisMode::Lagrange)
                .unwrap();
            prove_a.push(t0.elapsed());

            let t1 = Instant::now();
            let _ = scheme_b
                .batched_prove(&setup_b, make_pd_b(), &backend_b, label_b.as_bytes(), BasisMode::Lagrange)
                .unwrap();
            prove_b.push(t1.elapsed());

            let t2 = Instant::now();
            verifier_a
                .batched_verify(&proof_a, label_a.as_bytes(), make_stmt_a(), BasisMode::Lagrange, SetupPolicy::Check(None))
                .expect("V5 verify");
            ver_a.push(t2.elapsed());

            let t3 = Instant::now();
            verifier_b
                .batched_verify(&proof_b, label_b.as_bytes(), make_stmt_b(), BasisMode::Lagrange, SetupPolicy::Check(None))
                .expect("ProverWorkV1 verify");
            ver_b.push(t3.elapsed());
        }
        prove_a.sort();
        prove_b.sort();
        ver_a.sort();
        ver_b.sort();

        for (label, schedule, proof, t_plan, t_commit, t_prove, t_ver, grind_bits) in [
            (label_a, &schedule_a, &proof_a, t_plan_a, t_commit_a, prove_a[2], ver_a[2], grind_bits_a),
            (label_b, &schedule_b, &proof_b, t_plan_b, t_commit_b, prove_b[2], ver_b[2], grind_bits_b),
        ] {
            let depth = 1 + schedule.recursive_folds.len();
            let z_len = schedule.terminal.inner.matrix.input_width() * schedule.terminal.d_a();
            let setup_elems =
                akita_params::setup_matrix_field_elements_for_schedule(schedule).unwrap();
            println!(
                "[BENCH] {label:28} | z_plan={:6.1}ms u_plan={:7.1}ms | depth={depth} | z_len={z_len:6} | proof={:7} B | setup={setup_elems:9} | grind={grind_bits:3}b | commit={:6.1}ms | prove={:7.1}ms | verify={:6.2}ms | {}",
                t_z_plan.as_secs_f64() * 1e3,
                t_plan.as_secs_f64() * 1e3,
                proof.len(),
                t_commit.as_secs_f64() * 1e3,
                t_prove.as_secs_f64() * 1e3,
                t_ver.as_secs_f64() * 1e3,
                format_schedule_levels(schedule),
            );
        }
    }};
}

#[test]
fn track_a_prover_work_policy_multigroup_e2e_small() {
    on_large_stack(|| {
        run_track_a_pair_comparison!(
            TrackA1ABitTableV5,
            TrackA1ADenseV5,
            TrackA1ABitTableProverWork,
            "1A_fp128_small_V5",
            "1A_fp128_small_ProverWorkV1",
            16,
            13,
            1
        );
    });
}

#[test]
#[ignore = "full-scale k=2 Track A release benchmark (d_U=22); run with --release -- --ignored --nocapture"]
fn track_a_selection_policy_comparison_k2() {
    on_large_stack(|| {
        run_track_a_pair_comparison!(
            TrackA1BBitTableV5,
            TrackA1BDenseV5,
            TrackA1BBitTableProverWork,
            "1B_fp64_k2_V5",
            "1B_fp64_k2_ProverWorkV1",
            22,
            17,
            2
        );
        run_track_a_pair_comparison!(
            TrackA1ABitTableV5,
            TrackA1ADenseV5,
            TrackA1ABitTableProverWork,
            "1A_fp128_k2_V5",
            "1A_fp128_k2_ProverWorkV1",
            22,
            18,
            1
        );
    });
}

#[test]
#[ignore = "heavy k=64 release benchmark (d_U=27); run with --release -- --ignored --nocapture"]
fn track_a_selection_policy_comparison_k64() {
    on_large_stack(|| {
        run_track_a_pair_comparison!(
            TrackA1BBitTableV5,
            TrackA1BDenseV5,
            TrackA1BBitTableProverWork,
            "1B_fp64_k64_V5",
            "1B_fp64_k64_ProverWorkV1",
            27,
            22,
            2
        );
        run_track_a_pair_comparison!(
            TrackA1ABitTableV5,
            TrackA1ADenseV5,
            TrackA1ABitTableProverWork,
            "1A_fp128_k64_V5",
            "1A_fp128_k64_ProverWorkV1",
            27,
            23,
            1
        );
    });
}
