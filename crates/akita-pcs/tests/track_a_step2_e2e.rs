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
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::{
    BasisMode, CommittedGroupBatchProfile, GroupCommitPhaseParams, InnerCommitSecurityRoute,
    PolynomialGroupLayout, ScheduleLookupKey, SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::SelectiveL2ResponseModelId;
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::{
    decide_stage2_weight_obligations, RecordedStage2WeightAdvice, SetupClaimAccumulator,
    SetupPolicy,
};
use jolt_field::{ExtField, Field, Fp128, One, Ring};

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
