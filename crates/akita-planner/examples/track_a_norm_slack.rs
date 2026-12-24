use akita_config::{
    policy_of, proof_optimized::fp128, proof_optimized::fp64, CommitmentConfig,
    RecursiveCommitmentConfig,
};
use akita_params::{
    ChunkedWitnessCfg, InnerCommitSecurityRoute, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_planner::find_schedule;
use akita_schedules::{SelectionPolicyId, SelectiveL2ResponseModelId};

fn route_tag(route: InnerCommitSecurityRoute) -> &'static str {
    match route {
        InnerCommitSecurityRoute::Linf(_) => "Linf",
        InnerCommitSecurityRoute::LinfSmallModulus { .. } => "LinfSM",
        InnerCommitSecurityRoute::L2 { .. } => "L2",
    }
}

fn summarize(
    family: &str,
    nv: usize,
    mode: &str,
    planned: &akita_params::PlannedFoldSchedule,
) {
    let s = &planned.schedule;
    let proof_bytes = planned
        .estimate
        .estimated_proof_payload_bytes()
        .expect("proof bytes");
    let setup_elems = akita_params::setup_matrix_field_elements_for_schedule(s)
        .expect("setup elems");

    let mut l2_folds = 0usize;
    let mut opnorm_folds = 0usize;
    let mut fold_summary = Vec::new();

    for (i, f) in s.recursive_folds.iter().enumerate() {
        let r = f.params.inner().matrix.security_route();
        let d_a = f.params.d_a();
        let n_a = f.params.inner().matrix.output_rank();
        let w_a = f.params.inner().matrix.input_width();
        let has_opnorm = f
            .params
            .fold_challenge_config()
            .operator_norm_rejection(d_a)
            .is_some();
        if matches!(r, InnerCommitSecurityRoute::L2 { .. }) {
            l2_folds += 1;
        }
        if has_opnorm {
            opnorm_folds += 1;
        }
        fold_summary.push(format!(
            "L{}:D{}({}:{},{})",
            i + 1,
            d_a,
            route_tag(r),
            n_a,
            w_a
        ));
    }

    let term = &s.terminal;
    let term_r = term.inner.matrix.security_route();
    let term_d = term.d_a();
    let term_n = term.inner.matrix.output_rank();
    let term_w = term.inner.matrix.input_width();
    let term_z_coords = term_w * term_d;
    let term_opnorm = term
        .fold_challenge_config
        .operator_norm_rejection(term_d)
        .is_some();
    if matches!(term_r, InnerCommitSecurityRoute::L2 { .. }) {
        l2_folds += 1;
    }
    if term_opnorm {
        opnorm_folds += 1;
    }

    let raw_i16_bytes = term_z_coords * 2;
    println!(
        "{family:20} | nv={nv:2} | {mode:10} | proof={proof_bytes:7} B | setup={setup_elems:9} | folds={} | L2={l2_folds} opnorm={opnorm_folds} | term:D{term_d}({}:{term_n}x{term_w}, z={term_z_coords}, raw_i16={raw_i16_bytes}B) | {}",
        s.recursive_folds.len() + 1,
        route_tag(term_r),
        fold_summary.join(" "),
    );
}

fn run_family<Cfg: CommitmentConfig>(
    family: &str,
    nvs: &[usize],
    force_recursive: bool,
    mode: &str,
    model: SelectiveL2ResponseModelId,
) {
    let mut policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    policy.selective_l2_response_model = model;
    if force_recursive {
        policy.recursive_setup_planning = true;
        policy.selection_policy = SelectionPolicyId::for_policy(true);
        policy.recursive_setup_search_policy =
            akita_schedules::RecursiveSetupSearchPolicy::RootAndFirstChildV1;
    }
    for &nv in nvs {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(nv));
        match find_schedule(
            &key,
            Cfg::committed_source_contract().expect("contract"),
            &[],
            &policy,
            Cfg::ring_challenge_config,
        ) {
            Ok(planned) => summarize(family, nv, mode, &planned),
            Err(e) => println!("{family:20} | nv={nv:2} | {mode:10} | ERR: {e}"),
        }
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "base".into());
    let nvs = [24usize, 27, 29, 30];

    if mode == "s2-fp128-d128" {
        const FP128_D128_SUFFIX: akita_schedules::RingDimensionSchedule =
            akita_schedules::RingDimensionSchedule {
                num_search_levels: akita_schedules::ADAPTIVE_SEARCH_LEVELS,
                suffix_dimensions: &[64, 128],
                potential_a_dimensions: &fp128::OneHot::A_RING_DIMENSIONS,
                potential_b_dimensions: &fp128::OneHot::B_RING_DIMENSIONS,
                potential_d_dimensions: &fp128::OneHot::D_RING_DIMENSIONS,
            };
        for (name, rec) in [("fp128_onehot_d128", false), ("fp128_onehot_rec_d128", true)] {
            let mut policy = policy_of::<fp128::OneHot>(ChunkedWitnessCfg::default_non_chunked());
            policy.selective_l2_response_model = SelectiveL2ResponseModelId::TypedProtocolMomentsV1;
            policy.ring_dimension_schedule = FP128_D128_SUFFIX;
            if rec {
                policy.recursive_setup_planning = true;
                policy.selection_policy = SelectionPolicyId::for_policy(true);
                policy.recursive_setup_search_policy =
                    akita_schedules::RecursiveSetupSearchPolicy::RootAndFirstChildV1;
            }
            for nv in [24usize, 29, 30] {
                let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(nv));
                match find_schedule(
                    &key,
                    fp128::OneHot::committed_source_contract().expect("contract"),
                    &[],
                    &policy,
                    fp128::OneHot::ring_challenge_config,
                ) {
                    Ok(planned) => summarize(name, nv, "S2-D128", &planned),
                    Err(e) => println!("{name:20} | nv={nv:2} | S2-D128    | ERR: {e}"),
                }
            }
        }
        return;
    }

    let (label, model) = match mode.as_str() {
        "base" => ("Baseline", SelectiveL2ResponseModelId::TypedProtocolMomentsV1),
        "s1" => ("S1-Linf", SelectiveL2ResponseModelId::Disabled),
        "s2" => ("S2-L2-L1", SelectiveL2ResponseModelId::TypedProtocolMomentsV1),
        other => panic!("unknown mode {other}"),
    };

    println!("=== MODE: {label} (AKITA_S2_NO_OPNORM={:?}) ===", std::env::var_os("AKITA_S2_NO_OPNORM"));
    // Option 1A: fp128 (Q128OffsetA7F7; exact same SIS rows as Prime128Offset6A23801F)
    run_family::<fp128::OneHot>("fp128_onehot", &nvs, false, label, model);
    run_family::<RecursiveCommitmentConfig<fp128::OneHot>>("fp128_onehot_rec", &nvs, false, label, model);
    run_family::<RecursiveCommitmentConfig<fp128::Dense>>("fp128_dense_rec", &nvs, false, label, model);

    // Option 1B: fp64 (Prime64Offset59 / Ext2)
    run_family::<fp64::OneHot>("fp64_onehot", &nvs, false, label, model);
    run_family::<fp64::OneHot>("fp64_onehot_rec", &nvs, true, label, model);
    run_family::<RecursiveCommitmentConfig<fp64::Dense>>("fp64_dense_rec", &nvs, false, label, model);
}
