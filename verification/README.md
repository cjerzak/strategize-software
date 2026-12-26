# `strategize-software` Formal Verification Suite (`StrategizeVerify`)

Self-contained Lean 4 (`leanprover/lean4:v4.37.0-rc2` + Mathlib `v4.37.0-rc2`) and live R + JAX differential bridge verification suite strictly scoped to `/Users/cjerzak/Documents/strategize-software`.

## Scope & Strict Library Boundary

This verification package verifies **only** code and mathematical contracts defined inside `/Users/cjerzak/Documents/strategize-software` and its associated `strategize` manuscripts:
- `strategize/R/two_step_optimize_exact_solution.R`, `two_step_optimize_get_q.R`, `two_step_master.R`
- `strategize/R/helpers_adversarial.R`, `validate_equilibrium.R`, `validate_quadrant.R`, `validate_soft_relaxation.R`, `two_step_optimize_vectorize_q.R`
- `strategize/R/neural_schema_encoding.R`, `two_step_model_outcome_neural.R`, `prediction_api.R`
- `strategize/R/crossfit_q.R`, `crossfit_policy_selection.R`, `helpers_policy_value.R`, `policy_efficiency.R`, `helper_functions.R`
- Associated manuscripts (read-only reference): `Causalprob.tex` (`strategize-package`), `OC_Master.tex`, `OC_Supp_StepTwo.tex`, `OC_Supp_Bounds.tex`, and `ICLR/iclr2026_conference.tex` (`causalprob`).

**Explicitly excluded (outside `strategize-software`):** Sibling repositories (such as `preference_fm`) are verified separately in their own `verification/` directories and are strictly outside this suite's scope.

---

## Quickstart

Run the full 5-gate verification runner from any directory (single-threaded / low-concurrency safe):

```bash
LEAN_NUM_THREADS=1 /Users/cjerzak/Documents/strategize-software/verification/verify.sh
```

For an additional standalone replay of all compiled `.olean` proof objects and transitive imports starting from an empty kernel environment (run when sibling builds are idle):

```bash
/Users/cjerzak/Documents/strategize-software/verification/verify.sh --fresh
```

`verify.sh` executes five sequential gates:
1. **Live R + JAX differential bridge checks** (`bridge/verify_bridges.py` invoking `/usr/local/bin/Rscript --vanilla bridge/verify_bridges.R` via `pkgload::load_all("../strategize", compile = FALSE)` on CPU).
2. **Lean 4 compilation** (`lake build StrategizeVerify` with `autoImplicit = false` and `warningAsError = true`).
3. **Environment-wide foundation & safety audit** (`Audit.lean`), inspecting every declaration across all 5 `StrategizeVerify` modules to reject any `unsafe` constant, enforce standard Lean foundations only (`propext`, `Classical.choice`, `Quot.sound`), and verify via `info.isTheorem` (`seenTheorems`) the presence of all 72 required headline, repaired-soundness, non-vacuity witness, and formal counterexample theorems.
4. **Standalone kernel replay** (`lake env leanchecker --verbose StrategizeVerify`).
5. **Module completeness & prohibited-shortcut gate**, confirming `Audit.lean` and `leanchecker` covered every `StrategizeVerify` module and scanning `StrategizeVerify.lean` and `StrategizeVerify/*.lean` to reject `sorry`, `admit`, `axiom`, `unsafe`, `native_decide`, and `sorryAx`.

---

## Directory & Module Map

| File | Verification Surface | `strategize` Code & Paper Targets |
|---|---|---|
| `StrategizeVerify.lean` | Root library entrypoint importing all four verification target submodules | All `StrategizeVerify` surfaces |
| `StrategizeVerify/SimplexAndExactOptimization.lean` | **Target 1**: Gibbs/KL nonnegativity & uniqueness on the closed simplex `Δ`, closed-form exponential-tilting (`expTilt`) shift invariance, Bregman gap identity `J(π*) - J(q) = λ KL(q ‖ π*)`, unique global optimality over `Δ`, strict Jeffreys expected-utility gain `λ (KL(π* ‖ p0) + KL(p0 ‖ π*)) > 0` over baseline `p0`, `τ = 0` / large-`λ` log-odds shrinkage & small-`λ` exponential concentration, single-factor affine-simplex `L2` KKT optimality, full multi-factor (`D` factors, two-way cross-factor interactions `Γ`) Proposition 1 `Implicit` stationarity (`∇O(π) = 0 ↔ C π = B`) & global optimality under NSD `C`, **repaired equality-constrained `"Full"` KKT (`generate_ExactSolExplicit`) feasibility & tangent-space concavity optimality**, **shift-stabilized `softmax` `a2FullSimplex` / `a2Simplex` equivalence & overflow-freedom**, plus 4 negative-control / regression-guard counterexamples (including feasible interior KKT saddle suboptimality under indefinite `Γ`) & non-vacuity witness | `two_step_optimize_exact_solution.R`, `two_step_optimize_get_q.R`, `two_step_master.R`, `crossfit_policy_selection.R`, `Causalprob.tex` (Prop. 1), `OC_Supp_StepTwo.tex` |
| `StrategizeVerify/AdversarialEquilibrium.lean` | **Target 2**: Two-player zero-sum best-response errors & duality-gap nonnegativity, exact equivalence `dualityGap = 0 ↔ IsSaddlePoint`, candidate-set-scoped `tol`-Nash certificate soundness (`S_AST ⊆ P, S_DAG ⊆ Q`), **repaired `validate_equilibrium` global/clamped-reflection saturation escape & two-stage paired CRN zero-selection-bias soundness**, strategic equivalence of separable own-strategy regularization (`Q_SIGN = ±1`), equilibrium value uniqueness & strategy interchangeability, primary-pushforward nominee weight conservation (`∑ w_e + ∑ w_f = 1`), exact algebraic identity between the `O(n^2)` 4-quadrant evaluator and the `O(n^4)` 4D primary-to-general expectation, **repaired `compute_quadrant_breakdown` `"mc"` paired profile-level sum parity, empirical covariance decomposition, & `[0, 1]` bounds conservation**, soft-relaxation one-hot/affine exactness & Lipschitz variance bound (`gap^2 ≤ L^2 Var_π(φ)`), `neural_split_pi_blocks` simplex repair, plus 4 negative-control / regression-guard counterexamples & non-vacuity witness | `validate_equilibrium.R`, `helpers_adversarial.R`, `two_step_optimize_vectorize_q.R`, `validate_quadrant.R`, `validate_soft_relaxation.R`, `ICLR/iclr2026_conference.tex` (Eqs. 3–7) |
| `StrategizeVerify/SchemaInvariance.lean` | **Target 3**: Universally quantified `neural_training_schema_encoding_version` resolution, soundness (`v ∈ {1, 2}`), & disagreement rejection (`v1 ≠ v2 → none`), Schema v2 nominal distribution-summary invariance under arbitrary injective transport-code relabelings, v2 nominal fused-token code-independent fallback, missingness preservation, code re-addressing invariance, & non-integer float code rejection (`raw == floor(raw + 0.5)`, e.g. `code = 0.6`), positional-free self-attention factor-permutation equivariance & mean-pooled invariance, soft level-mixing invariance & `expTilt` level-relabeling equivariance, categorical reference-respondent text averaging invariance & respondent-deviation zero offset, symmetric full-level ridge global optimality & baseline-choice invariance, plus 3 negative-control counterexamples & non-vacuity witness | `neural_schema_encoding.R`, `two_step_model_outcome_neural.R` (commits `36bdeeac`, `39756405`, `51c03318`), `test-schema-invariance.R`, `OC_Master.tex` (Table 1) |
| `StrategizeVerify/CrossfitAndPolicyValue.lean` | **Target 4**: Product-of-Categoricals normalization on `Fin D → Fin L`, attribute-wise density-ratio factorization & unit mean, exact multiplicative second-moment factorization `E_{P0}[W^2] = ∏_d ∑_l π_{dl}^2 / p_{0,dl} ≥ 1` & population/Kish ESS bounds, IPW & DR exact unbiasedness under arbitrary out-of-fold model misspecification, double robustness, `dr_hajek` & `snips` shift equivariance & reference-policy nuisance collapse, forced-choice display-orientation complement conservation, `cs_policy_covariance` mixed dense-block + diagonal-vector block-diagonal PSD guarantee, finite-sample probability-space expectation unbiasedness of fold-wise cross-fitting & `n_oriented`-weighted summary aggregation, plus 3 negative-control counterexamples (in-sample winner's curse `+1/4` bias, active `weight_clip` downward bias, logistic mean-feature Jensen bias) & non-vacuity witness | `crossfit_q.R`, `crossfit_policy_selection.R`, `helpers_policy_value.R`, `policy_efficiency.R`, `helper_functions.R`, `OC_Supp_Bounds.tex` |
| `Audit.lean` | Environment-wide constant, foundation, safety, and 72-theorem (`seenTheorems`) completeness inspector | All `StrategizeVerify` modules |
| `bridge/verify_bridges.R` & `bridge/verify_bridges.py` | Live R + JAX CPU differential & negative-control checks executing the real functions in `../strategize/R/` | `strategize/R/*` |

See [`RESULTS.md`](./RESULTS.md) for the complete theorem inventory, live bridge audit results, and paper-vs-code boundary findings.
