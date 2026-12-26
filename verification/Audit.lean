import Lean
import StrategizeVerify

/-! Inspect every declaration originating in `StrategizeVerify` and all `StrategizeVerify.*`
submodules, including private helpers and compiler-generated terms. Reject any `unsafe`
declaration, any foundation outside `[propext, Classical.choice, Quot.sound]`, and any
missing headline theorem, non-vacuity witness, or negative-control counterexample. -/

open Lean

set_option maxHeartbeats 20000000 in
run_cmd do
  let env ← getEnv
  let allow := [``propext, ``Classical.choice, ``Quot.sound]
  let mut seen : NameSet := {}
  let mut seenTheorems : NameSet := {}
  let mut moduleCount : Nat := 0
  let mut declCount : Nat := 0
  let mut visibleTheorems : Nat := 0
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless (`StrategizeVerify).isPrefixOf mod do continue
    moduleCount := moduleCount + 1
    let mut modTheorems : Nat := 0
    for info in data.constants do
      declCount := declCount + 1
      if info.isUnsafe then
        throwError "Unexpected unsafe declaration {info.name} in {mod}"
      for dep in (← collectAxioms info.name) do
        unless allow.contains dep do
          throwError "Unexpected axiom {dep} in {info.name}"
      seen := seen.insert info.name
      if info.isTheorem && !info.name.isInternal then
        seenTheorems := seenTheorems.insert info.name
        visibleTheorems := visibleTheorems + 1
        modTheorems := modTheorems + 1
    logInfo m!"{mod}   {modTheorems} noninternal theorem declarations"

  let required := [
    -- Target 1: SimplexAndExactOptimization (KL exponential tilting, L2 KKT, simplex maps, counterexamples, witness)
    ``StrategizeVerify.SimplexAndExactOptimization.strictSimplex_isProbSimplex,
    ``StrategizeVerify.SimplexAndExactOptimization.klDiv_self_zero,
    ``StrategizeVerify.SimplexAndExactOptimization.klDiv_nonneg,
    ``StrategizeVerify.SimplexAndExactOptimization.klDiv_eq_zero_iff,
    ``StrategizeVerify.SimplexAndExactOptimization.expTiltZ_pos,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_shift_invariant,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_isStrictSimplex,
    ``StrategizeVerify.SimplexAndExactOptimization.reverseKLObj_bregman_identity,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_unique_global_maximizer,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_eq_baseline_iff_const,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_strict_expected_gain_over_baseline,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_zero_tau_and_large_lambda_shrinkage,
    ``StrategizeVerify.SimplexAndExactOptimization.expTilt_small_lambda_concentration_bound,
    ``StrategizeVerify.SimplexAndExactOptimization.affineSimplexL2Sol_sum_one,
    ``StrategizeVerify.SimplexAndExactOptimization.affineSimplexL2Sol_satisfies_implicit_exact_system,
    ``StrategizeVerify.SimplexAndExactOptimization.affineSimplexL2Sol_global_optimal,
    ``StrategizeVerify.SimplexAndExactOptimization.multiFactorImplicit_proposition1_stationarity_and_optimality,
    ``StrategizeVerify.SimplexAndExactOptimization.a2FullSimplex_isStrictSimplex_and_uniform_floor,
    ``StrategizeVerify.SimplexAndExactOptimization.a2FullSimplex_asymmetric_holdout_last,
    ``StrategizeVerify.SimplexAndExactOptimization.a2ImplicitSimplex_isStrictSimplex,
    ``StrategizeVerify.SimplexAndExactOptimization.stabilizedSoftmaxSimplex_shift_invariant_eq_a2FullSimplex,
    ``StrategizeVerify.SimplexAndExactOptimization.fullKKT_proposition1_feasibility_and_tangent_concavity_optimality,
    ``StrategizeVerify.SimplexAndExactOptimization.fullKKT_indefinite_interaction_saddle_suboptimal_counterexample,
    ``StrategizeVerify.SimplexAndExactOptimization.full_unconstrained_exact_violates_simplex_sum_counterexample,
    ``StrategizeVerify.SimplexAndExactOptimization.exact_affine_l2_negative_prob_small_lambda_counterexample,
    ``StrategizeVerify.SimplexAndExactOptimization.a2Simplex_implicit_holdout_asymmetry_counterexample,
    ``StrategizeVerify.SimplexAndExactOptimization.simplex_opt_nonvacuity_witness,
    -- Target 2: AdversarialEquilibrium (best-response duality gap, 4-quadrant pushforward, soft relaxation, counterexamples, witness)
    ``StrategizeVerify.AdversarialEquilibrium.dualityGap_eq_sum_brErrors,
    ``StrategizeVerify.AdversarialEquilibrium.brError_and_dualityGap_nonneg,
    ``StrategizeVerify.AdversarialEquilibrium.dualityGap_eq_zero_iff_saddlePoint,
    ``StrategizeVerify.AdversarialEquilibrium.tolerance_certificate_implies_eps_nash,
    ``StrategizeVerify.AdversarialEquilibrium.separablePenalty_preserves_unilateral_brError,
    ``StrategizeVerify.AdversarialEquilibrium.saddlePoint_value_unique_and_interchangeable,
    ``StrategizeVerify.AdversarialEquilibrium.zeroSum_and_qSign_routing,
    ``StrategizeVerify.AdversarialEquilibrium.primaryPushforward_weights_valid_mixture,
    ``StrategizeVerify.AdversarialEquilibrium.fourQuadrant_factored_eq_direct4D,
    ``StrategizeVerify.AdversarialEquilibrium.quadrantScenarioWeights_isProbSimplex,
    ``StrategizeVerify.AdversarialEquilibrium.repairedQuadrantMC_pairedContributions_exact_and_covDecomposition,
    ``StrategizeVerify.AdversarialEquilibrium.softRelaxation_exact_oneHot_and_affine,
    ``StrategizeVerify.AdversarialEquilibrium.softRelaxation_lipschitz_and_variance_bound,
    ``StrategizeVerify.AdversarialEquilibrium.splitPiBlockRepair_isProbSimplex,
    ``StrategizeVerify.AdversarialEquilibrium.nonEquilibrium_positive_exploitability_counterexample,
    ``StrategizeVerify.AdversarialEquilibrium.quadrant_product_of_means_covariance_counterexample,
    ``StrategizeVerify.AdversarialEquilibrium.softRelaxation_nonlinear_interior_gap_counterexample,
    ``StrategizeVerify.AdversarialEquilibrium.validate_equilibrium_bounded_window_false_positive_counterexample,
    ``StrategizeVerify.AdversarialEquilibrium.repairedValidateEquilibrium_globalAnchor_and_twoStageCRN_sound,
    ``StrategizeVerify.AdversarialEquilibrium.adversarial_equilibrium_nonvacuity_witness,
    -- Target 3: SchemaInvariance (v2 nominal code invariance, self-attention factor invariance, reference text, symmetric vs dropped ridge)
    ``StrategizeVerify.SchemaInvariance.resolveTrainingSchemaVersion_contract,
    ``StrategizeVerify.SchemaInvariance.nominalSummaryV2_injective_relabeling_invariant,
    ``StrategizeVerify.SchemaInvariance.nominalFusedValueTokenV2_fallback_and_readdressing_invariant,
    ``StrategizeVerify.SchemaInvariance.legacy_v1_nominal_code_sensitivity_counterexample,
    ``StrategizeVerify.SchemaInvariance.selfAttn_equivariant_and_pooled_factor_perm_invariant,
    ``StrategizeVerify.SchemaInvariance.softLevelMix_invariant_and_expTilt_level_equivariant,
    ``StrategizeVerify.SchemaInvariance.referenceCategoryText_invariant_and_rdev_zero,
    ``StrategizeVerify.SchemaInvariance.meanCodeRounding_relabeling_counterexample,
    ``StrategizeVerify.SchemaInvariance.symmetricRidge_global_optimal_and_baseline_invariant,
    ``StrategizeVerify.SchemaInvariance.naive_reference_drop_breaks_baseline_invariance_counterexample,
    ``StrategizeVerify.SchemaInvariance.schema_invariance_nonvacuity_witness,
    -- Target 4: CrossfitAndPolicyValue (product density ratios, ESS factorization, IPW/DR/Hájek, crossfit vs winner's curse)
    ``StrategizeVerify.CrossfitAndPolicyValue.productPolicyProb_nonneg_and_sum_one,
    ``StrategizeVerify.CrossfitAndPolicyValue.importanceWeight_factorization_and_mean_one,
    ``StrategizeVerify.CrossfitAndPolicyValue.designDiagnostics_secondMoment_factorization_and_ess_bounds,
    ``StrategizeVerify.CrossfitAndPolicyValue.kishESS_pos_and_le_n,
    ``StrategizeVerify.CrossfitAndPolicyValue.ipw_and_dr_unbiased_under_known_randomization,
    ``StrategizeVerify.CrossfitAndPolicyValue.dr_doubly_robust_consistency,
    ``StrategizeVerify.CrossfitAndPolicyValue.drHajek_shift_equivariance_and_reference_collapse,
    ``StrategizeVerify.CrossfitAndPolicyValue.forcedChoiceSymLink_complement_and_zero_intercept,
    ``StrategizeVerify.CrossfitAndPolicyValue.blockDeltaCovariance_psd,
    ``StrategizeVerify.CrossfitAndPolicyValue.crossfit_out_of_fold_and_weighted_summary_unbiased,
    ``StrategizeVerify.CrossfitAndPolicyValue.inSample_policy_selection_positive_bias_counterexample,
    ``StrategizeVerify.CrossfitAndPolicyValue.weight_clipping_induces_ipw_bias_counterexample,
    ``StrategizeVerify.CrossfitAndPolicyValue.nonlinear_link_at_mean_features_counterexample,
    ``StrategizeVerify.CrossfitAndPolicyValue.crossfit_policy_value_nonvacuity_witness
  ]
  for thm in required do
    unless seenTheorems.contains thm do
      throwError "Missing required noninternal theorem {thm} in StrategizeVerify audit"
  if moduleCount != 5 then
    throwError "Expected 5 StrategizeVerify modules (root + 4 targets), saw {moduleCount}"
  logInfo m!"PASS  audited {declCount} declarations and {visibleTheorems} noninternal theorems across {moduleCount} StrategizeVerify modules ({required.length} required headline/witness/counterexample theorems verified)."
