module

public import StrategizeVerify.SimplexAndExactOptimization

/-!
# Target 4: Cross-Fitted IPW / Hájek / Doubly-Robust Policy Value, Product ESS, & Selection Bias

Formal verification of off-policy conjoint evaluation, design overlap diagnostics, fold-wise
cross-fitting, and Delta-method block covariance propagation in `strategize`:
- `strategize/R/crossfit_q.R` (`cs_crossfit_q_policy_prob`, `cs_crossfit_q_dr_hajek`, `ips`,
  `snips`, `dr`, `model`, forced-choice orientation complement, and `weight_clip`)
- `strategize/R/crossfit_policy_selection.R` (`cs_policy_design_diagnostics`,
  `cs_crossfit_benchmark_summary`)
- `strategize/R/helpers_policy_value.R` (`cs_cv_policy_value` nonlinear-link integration contract)
- `strategize/R/policy_efficiency.R` (`cs_policy_covariance` block-diagonal Delta method)
- `strategize/R/helper_functions.R` (`ess_fxn`)
- Associated manuscripts: `OC_Supp_Bounds.tex` and `ICLR/iclr2026_conference.tex`.
-/

@[expose] public section
namespace StrategizeVerify.CrossfitAndPolicyValue

open scoped BigOperators
open StrategizeVerify.SimplexAndExactOptimization

/-- Joint factored profile probability `Π(w) = ∏_{d=1}^D π_d(w_d)`
(`cs_crossfit_q_policy_prob` in `strategize/R/crossfit_q.R` line 631). -/
def productPolicyProb {D L : Nat} (pi : Fin D → Fin L → ℝ) (w : Fin D → Fin L) : ℝ :=
  ∏ d : Fin D, pi d (w d)

/-- Product-of-Categoricals normalization on the combinatorial profile space `Fin D → Fin L`:
if each attribute margin `π_d` lies in `Δ_{L-1}`, then `productPolicyProb π` is a valid
probability distribution over all `L^D` profiles. -/
theorem productPolicyProb_nonneg_and_sum_one {D L : Nat} (pi : Fin D → Fin L → ℝ)
    (hpi : ∀ d : Fin D, IsProbSimplex (pi d)) :
    (∀ w : Fin D → Fin L, 0 ≤ productPolicyProb pi w) ∧
    (∑ w : Fin D → Fin L, productPolicyProb pi w = 1) := by
  refine ⟨?_, ?_⟩
  · intro w
    unfold productPolicyProb
    exact Finset.prod_nonneg (fun d _ => (hpi d).1 (w d))
  · unfold productPolicyProb
    have hprod := (Finset.prod_univ_sum (t := fun _ : Fin D => (Finset.univ : Finset (Fin L)))
      (f := fun d l => pi d l)).symm
    have huniv : (Fintype.piFinset (fun _ : Fin D => (Finset.univ : Finset (Fin L)))) =
        (Finset.univ : Finset (Fin D → Fin L)) := by
      ext w
      simp
    rw [huniv] at hprod
    rw [hprod]
    exact Finset.prod_eq_one (fun d _ => (hpi d).2)

/-- Joint profile importance weight `W(w) = Π(w) / P0(w)` (`crossfit_q.R` line 1320). -/
noncomputable def jointImportanceWeight {D L : Nat} (pi p0 : Fin D → Fin L → ℝ)
    (w : Fin D → Fin L) : ℝ :=
  productPolicyProb pi w / productPolicyProb p0 w

/-- Attribute-wise density-ratio factorization and unit mean of importance weights under `P0`. -/
theorem importanceWeight_factorization_and_mean_one {D L : Nat} (pi p0 : Fin D → Fin L → ℝ)
    (hpi : ∀ d : Fin D, IsProbSimplex (pi d))
    (hp0 : ∀ d : Fin D, IsStrictSimplex (p0 d)) :
    (∀ w : Fin D → Fin L,
      jointImportanceWeight pi p0 w = ∏ d : Fin D, (pi d (w d) / p0 d (w d))) ∧
    (∑ w : Fin D → Fin L, productPolicyProb p0 w * jointImportanceWeight pi p0 w = 1) := by
  have hp0_pos : ∀ w : Fin D → Fin L, 0 < productPolicyProb p0 w := by
    intro w
    unfold productPolicyProb
    exact Finset.prod_pos (fun d _ => (hp0 d).1 (w d))
  refine ⟨?_, ?_⟩
  · intro w
    unfold jointImportanceWeight productPolicyProb
    rw [Finset.prod_div_distrib]
  · have hcancel : ∀ w : Fin D → Fin L,
        productPolicyProb p0 w * jointImportanceWeight pi p0 w = productPolicyProb pi w := by
      intro w
      unfold jointImportanceWeight
      exact mul_div_cancel₀ _ (ne_of_gt (hp0_pos w))
    simp_rw [hcancel]
    exact (productPolicyProb_nonneg_and_sum_one pi hpi).2

/-- Exact multiplicative second-moment factorization and population ESS bounds in
`cs_policy_design_diagnostics` (`crossfit_policy_selection.R` lines 12-17):
1. `E_{P0}[W(w)^2] = ∏_d (∑_l π_d(l)^2 / p0_d(l))` (justifying `sum(log(sum(pi^2 / p)))`),
2. `1 ≤ E_{P0}[W(w)^2]`, so `design_population_ess_fraction = 1 / E_{P0}[W^2] ∈ (0, 1]`,
3. `design_population_ess_fraction = 1` at the baseline assignment policy `π = p0`. -/
theorem designDiagnostics_secondMoment_factorization_and_ess_bounds {D L : Nat}
    (pi p0 : Fin D → Fin L → ℝ)
    (hpi : ∀ d : Fin D, IsProbSimplex (pi d))
    (hp0 : ∀ d : Fin D, IsStrictSimplex (p0 d)) :
    let eW2 := ∑ w : Fin D → Fin L, productPolicyProb p0 w * (jointImportanceWeight pi p0 w) ^ 2
    let factoredW2 := ∏ d : Fin D, (∑ l : Fin L, (pi d l) ^ 2 / p0 d l)
    eW2 = factoredW2 ∧
    1 ≤ eW2 ∧
    0 < 1 / eW2 ∧ 1 / eW2 ≤ 1 ∧
    (∏ d : Fin D, (∑ l : Fin L, (p0 d l) ^ 2 / p0 d l)) = 1 := by
  intro eW2 factoredW2
  have hp0_pos : ∀ w : Fin D → Fin L, 0 < productPolicyProb p0 w := by
    intro w
    unfold productPolicyProb
    exact Finset.prod_pos (fun d _ => (hp0 d).1 (w d))
  have hfact : eW2 = factoredW2 := by
    dsimp only [eW2, factoredW2]
    have hpt : ∀ w : Fin D → Fin L,
        productPolicyProb p0 w * (jointImportanceWeight pi p0 w) ^ 2 =
          ∏ d : Fin D, ((pi d (w d)) ^ 2 / p0 d (w d)) := by
      intro w
      rw [(importanceWeight_factorization_and_mean_one pi p0 hpi hp0).1 w]
      unfold productPolicyProb
      rw [← Finset.prod_pow, ← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl (fun d _ => ?_)
      have hne : p0 d (w d) ≠ 0 := ne_of_gt ((hp0 d).1 (w d))
      field_simp [hne]
    simp_rw [hpt]
    have hprod := (Finset.prod_univ_sum (t := fun _ : Fin D => (Finset.univ : Finset (Fin L)))
      (f := fun d l => (pi d l) ^ 2 / p0 d l)).symm
    have huniv : (Fintype.piFinset (fun _ : Fin D => (Finset.univ : Finset (Fin L)))) =
        (Finset.univ : Finset (Fin D → Fin L)) := by ext w; simp
    rw [huniv] at hprod
    exact hprod
  have hge1 : 1 ≤ eW2 := by
    have hmean1 := (importanceWeight_factorization_and_mean_one pi p0 hpi hp0).2
    have hp0_prob : ∀ d : Fin D, IsProbSimplex (p0 d) :=
      fun d => strictSimplex_isProbSimplex (hp0 d)
    have hp0_sum1 := (productPolicyProb_nonneg_and_sum_one p0 hp0_prob).2
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin D → Fin L))
      (fun w => Real.sqrt (productPolicyProb p0 w))
      (fun w => Real.sqrt (productPolicyProb p0 w) * jointImportanceWeight pi p0 w)
    have hlhs : (∑ w : Fin D → Fin L,
        Real.sqrt (productPolicyProb p0 w) *
          (Real.sqrt (productPolicyProb p0 w) * jointImportanceWeight pi p0 w)) = 1 := by
      have h1 : ∀ w : Fin D → Fin L,
          Real.sqrt (productPolicyProb p0 w) *
            (Real.sqrt (productPolicyProb p0 w) * jointImportanceWeight pi p0 w) =
          productPolicyProb p0 w * jointImportanceWeight pi p0 w := by
        intro w
        rw [← mul_assoc, Real.mul_self_sqrt (le_of_lt (hp0_pos w))]
      simp_rw [h1, hmean1]
    have hr1 : (∑ w : Fin D → Fin L, Real.sqrt (productPolicyProb p0 w) ^ 2) = 1 := by
      have h1 : ∀ w : Fin D → Fin L,
          Real.sqrt (productPolicyProb p0 w) ^ 2 = productPolicyProb p0 w :=
        fun w => Real.sq_sqrt (le_of_lt (hp0_pos w))
      simp_rw [h1, hp0_sum1]
    have hr2 : (∑ w : Fin D → Fin L,
        (Real.sqrt (productPolicyProb p0 w) * jointImportanceWeight pi p0 w) ^ 2) = eW2 := by
      dsimp only [eW2]
      refine Finset.sum_congr rfl (fun w _ => ?_)
      rw [mul_pow, Real.sq_sqrt (le_of_lt (hp0_pos w))]
    rw [hlhs, hr1, one_mul, hr2] at hcs
    linarith
  have heW2_pos : 0 < eW2 := lt_of_lt_of_le zero_lt_one hge1
  refine ⟨hfact, hge1, one_div_pos.mpr heW2_pos, div_le_one_of_le₀ hge1 (le_of_lt heW2_pos), ?_⟩
  refine Finset.prod_eq_one (fun d _ => ?_)
  have hpt : ∀ l : Fin L, (p0 d l) ^ 2 / p0 d l = p0 d l := by
    intro l
    have hne : p0 d l ≠ 0 := ne_of_gt ((hp0 d).1 l)
    field_simp [hne]
  simp_rw [hpt, (hp0 d).2]

/-- Sample Kish effective sample size `ess_fxn(w) = (∑ w_i)^2 / (∑ w_i^2)`
(`strategize/R/helper_functions.R` line 7). -/
noncomputable def kishESS {n : Nat} (w : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, w i) ^ 2 / (∑ i : Fin n, (w i) ^ 2)

theorem kishESS_pos_and_le_n {n : Nat} (w : Fin n → ℝ)
    (hsum_pos : 0 < ∑ i : Fin n, w i) :
    0 < kishESS w ∧ kishESS w ≤ (n : ℝ) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin n))
    (fun _ => (1 : ℝ)) w
  simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
             nsmul_eq_mul, mul_one] at hcs
  have hsq_pos : 0 < (∑ i : Fin n, w i) ^ 2 := sq_pos_of_pos hsum_pos
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    cases n with
    | zero => simp at hsum_pos
    | succ m => positivity
  have hden_pos : 0 < ∑ i : Fin n, (w i) ^ 2 := by
    by_contra hle
    have h0 : ∑ i : Fin n, (w i) ^ 2 ≤ 0 := le_of_not_gt hle
    have hprod_le : (n : ℝ) * (∑ i : Fin n, (w i) ^ 2) ≤ 0 :=
      mul_nonpos_of_nonneg_of_nonpos (le_of_lt hn_pos) h0
    linarith
  unfold kishESS
  refine ⟨div_pos hsq_pos hden_pos, ?_⟩
  rw [div_le_iff₀ hden_pos]
  linarith

/-- True expected outcome `Q(Π) = ∑_ω Π(ω) Y(ω)` over finite experimental profiles `Ω`. -/
def truePolicyValue {Ω : Type} [Fintype Ω] (Pi Y : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, Pi ω * Y ω

/-- Direct model plug-in estimator `μ_{m̂}(Π) = ∑_ω Π(ω) m̂(ω)`. -/
def modelPlugIn {Ω : Type} [Fintype Ω] (Pi mHat : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, Pi ω * mHat ω

/-- Per-observation inverse-propensity-weighted (`ips`) contribution `(Π(ω) / P0(ω)) Y(ω)`. -/
noncomputable def ipwTerm {Ω : Type} (Pi P0 Y : Ω → ℝ) (ω : Ω) : ℝ :=
  (Pi ω / P0 ω) * Y ω

/-- Per-observation doubly-robust (`dr`) contribution `μ_{m̂}(Π) + (Π(ω) / P0Hat(ω)) (Y(ω) - m̂(ω))`
(`crossfit_q.R` line 1339). -/
noncomputable def drTerm {Ω : Type} [Fintype Ω] (Pi P0Hat Y mHat : Ω → ℝ) (ω : Ω) : ℝ :=
  modelPlugIn Pi mHat + (Pi ω / P0Hat ω) * (Y ω - mHat ω)

/-- IPW and Doubly-Robust exact unbiasedness under known conjoint randomization (`P0 > 0`),
for ANY arbitrary (even completely misspecified) out-of-fold outcome model `mHat`, plus
zero-variance exactness whenever `mHat = Y`. -/
theorem ipw_and_dr_unbiased_under_known_randomization {Ω : Type} [Fintype Ω]
    (Pi P0 Y mHat : Ω → ℝ)
    (hP0_pos : ∀ ω : Ω, 0 < P0 ω) (hP0_sum : ∑ ω : Ω, P0 ω = 1) :
    (∑ ω : Ω, P0 ω * ipwTerm Pi P0 Y ω = truePolicyValue Pi Y) ∧
    (∑ ω : Ω, P0 ω * drTerm Pi P0 Y mHat ω = truePolicyValue Pi Y) ∧
    (∀ ω : Ω, drTerm Pi P0 Y Y ω = truePolicyValue Pi Y) := by
  have hipw : ∀ f : Ω → ℝ, ∑ ω : Ω, P0 ω * ((Pi ω / P0 ω) * f ω) = ∑ ω : Ω, Pi ω * f ω := by
    intro f
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    have hne : P0 ω ≠ 0 := ne_of_gt (hP0_pos ω)
    field_simp [hne]
  refine ⟨hipw Y, ?_, ?_⟩
  · unfold drTerm
    simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hP0_sum, one_mul, hipw]
    unfold modelPlugIn truePolicyValue
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring
  · intro ω
    unfold drTerm modelPlugIn truePolicyValue
    simp

/-- Double Robustness (`dr_doubly_robust_consistency`):
for estimated propensities `P0Hat` and estimated outcome model `mHat`,
`E_{P0}[drTerm]` equals `truePolicyValue Pi Y` whenever EITHER `P0Hat = P0` OR `mHat = Y`. -/
theorem dr_doubly_robust_consistency {Ω : Type} [Fintype Ω]
    (Pi P0 P0Hat Y mHat : Ω → ℝ)
    (hP0_pos : ∀ ω : Ω, 0 < P0 ω) (hP0_sum : ∑ ω : Ω, P0 ω = 1)
    (hEither : P0Hat = P0 ∨ mHat = Y) :
    ∑ ω : Ω, P0 ω * drTerm Pi P0Hat Y mHat ω = truePolicyValue Pi Y := by
  rcases hEither with rfl | rfl
  · exact (ipw_and_dr_unbiased_under_known_randomization Pi P0Hat Y mHat hP0_pos hP0_sum).2.1
  · unfold drTerm modelPlugIn truePolicyValue
    simp only [sub_self, mul_zero, add_zero, ← Finset.sum_mul, hP0_sum, one_mul]

/-- Self-normalized DR-Hájek estimator `cs_crossfit_q_dr_hajek` (`crossfit_q.R` lines 1586-1607):
`∑_i a_i μ_i + (∑_i a_i w_i (y_i - m_i)) / (∑_i a_i w_i)`. -/
noncomputable def drHajek {n : Nat} (a mu w y mObs : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, a i * mu i) +
    (∑ i : Fin n, a i * w i * (y i - mObs i)) / (∑ i : Fin n, a i * w i)

/-- Location-shift equivariance of `drHajek` & `snips`, and exact reference-policy nuisance
cancellation (`w = 1`, `μ_ref = m_obs`). -/
theorem drHajek_shift_equivariance_and_reference_collapse {n : Nat}
    (a mu w y mObs : Fin n → ℝ) (c : ℝ)
    (ha_sum : ∑ i : Fin n, a i = 1) (hden : ∑ i : Fin n, a i * w i ≠ 0) :
    drHajek a (fun i => mu i + c) w (fun i => y i + c) (fun i => mObs i + c) =
      drHajek a mu w y mObs + c ∧
    drHajek a (fun _ => 0) w (fun i => y i + c) (fun _ => 0) =
      drHajek a (fun _ => 0) w y (fun _ => 0) + c ∧
    drHajek a mObs (fun _ => 1) y mObs = ∑ i : Fin n, a i * y i := by
  refine ⟨?_, ?_, ?_⟩
  · unfold drHajek
    have hsub : ∀ i : Fin n, (y i + c) - (mObs i + c) = y i - mObs i := fun _ => by ring
    have hmu : (∑ i : Fin n, a i * (mu i + c)) = (∑ i : Fin n, a i * mu i) + c := by
      simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, ha_sum, one_mul]
    simp_rw [hsub, hmu]
    ring
  · unfold drHajek
    simp only [mul_zero, Finset.sum_const_zero, zero_add, sub_zero]
    have hnum : (∑ i : Fin n, a i * w i * (y i + c)) =
        (∑ i : Fin n, a i * w i * y i) + c * (∑ i : Fin n, a i * w i) := by
      simp_rw [mul_add, Finset.sum_add_distrib]
      congr 1
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hnum, add_div, mul_div_cancel_right₀ c hden]
  · unfold drHajek
    simp only [mul_one, ha_sum, div_one]
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    ring

/-- Forced-choice display-orientation symmetrizer `0.5 * (g(α + Δ) + (1 - g(α - Δ)))`
(`cs_crossfit_q_policy_model_mu` in `crossfit_q.R` line 815):
1. Satisfies exact complement conservation `gSym(Δ) + gSym(-Δ) = 1` for ANY link `g` and ANY
   display-position intercept `α`;
2. Collapses to `g(Δ)` at `α = 0` whenever `g(-x) = 1 - g(x)` (e.g. logistic `plogis`). -/
noncomputable def forcedChoiceSymLink (g : ℝ → ℝ) (alpha delta : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (g (alpha + delta) + (1 - g (alpha - delta)))

theorem forcedChoiceSymLink_complement_and_zero_intercept (g : ℝ → ℝ) (alpha delta : ℝ)
    (hsym : ∀ x : ℝ, g (-x) = 1 - g x) :
    forcedChoiceSymLink g alpha delta + forcedChoiceSymLink g alpha (-delta) = 1 ∧
    forcedChoiceSymLink g 0 delta = g delta := by
  constructor
  · unfold forcedChoiceSymLink
    have h1 : alpha + -delta = alpha - delta := by ring
    have h2 : alpha - -delta = alpha + delta := by ring
    rw [h1, h2]
    ring
  · unfold forcedChoiceSymLink
    simp only [zero_add, zero_sub, hsym delta]
    ring

/-- Block-diagonal Delta-method covariance positive-semidefiniteness
(`cs_policy_covariance` in `strategize/R/policy_efficiency.R` lines 124-136), covering BOTH the
dense matrix block branch `J1 B1 J1^T` (`!is.null(dim(block))`) and the diagonal variance vector
branch `tcrossprod(sweep(J2, 2, var2, *), J2)` (`is.null(dim(block))`). -/
theorem blockDeltaCovariance_psd {p k1 k2 : Nat}
    (J1 : Fin p → Fin k1 → ℝ) (J2 : Fin p → Fin k2 → ℝ)
    (B1 : Fin k1 → Fin k1 → ℝ) (var2 : Fin k2 → ℝ)
    (hB1_psd : ∀ u : Fin k1 → ℝ, 0 ≤ ∑ r : Fin k1, ∑ r' : Fin k1, u r * B1 r r' * u r')
    (hv2 : ∀ s : Fin k2, 0 ≤ var2 s)
    (v : Fin p → ℝ) :
    0 ≤ (∑ i : Fin p, ∑ j : Fin p, v i *
          ((∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') +
           (∑ s : Fin k2, J2 i s * var2 s * J2 j s)) * v j) := by
  have hrew :
      (∑ i : Fin p, ∑ j : Fin p, v i *
        ((∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') +
         (∑ s : Fin k2, J2 i s * var2 s * J2 j s)) * v j) =
      (∑ r : Fin k1, ∑ r' : Fin k1,
        (∑ i : Fin p, v i * J1 i r) * B1 r r' * (∑ j : Fin p, v j * J1 j r')) +
      (∑ s : Fin k2, var2 s * (∑ i : Fin p, v i * J2 i s) ^ 2) := by
    have hdense :
        (∑ i : Fin p, ∑ j : Fin p,
          v i * (∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') * v j) =
        ∑ r : Fin k1, ∑ r' : Fin k1,
          (∑ i : Fin p, v i * J1 i r) * B1 r r' * (∑ j : Fin p, v j * J1 j r') := by
      have h1 : ∀ i j : Fin p,
          v i * (∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') * v j =
            ∑ r : Fin k1, ∑ r' : Fin k1, (v i * J1 i r) * B1 r r' * (v j * J1 j r') := by
        intro i j
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun r _ => ?_)
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun r' _ => by ring)
      simp_rw [h1]
      have hswap_j : ∀ i : Fin p,
          (∑ j : Fin p, ∑ r : Fin k1, ∑ r' : Fin k1,
            (v i * J1 i r) * B1 r r' * (v j * J1 j r')) =
          ∑ r : Fin k1, ∑ r' : Fin k1, ∑ j : Fin p,
            (v i * J1 i r) * B1 r r' * (v j * J1 j r') := by
        intro i
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun r _ => Finset.sum_comm)
      simp_rw [hswap_j]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun r _ => ?_)
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun r' _ => ?_)
      simp_rw [← Finset.mul_sum]
      rw [← Finset.sum_mul, ← Finset.sum_mul]
    have hdiag :
        (∑ i : Fin p, ∑ j : Fin p, v i * (∑ s : Fin k2, J2 i s * var2 s * J2 j s) * v j) =
          ∑ s : Fin k2, var2 s * (∑ i : Fin p, v i * J2 i s) ^ 2 := by
      have hinner : ∀ i j : Fin p,
          v i * (∑ s : Fin k2, J2 i s * var2 s * J2 j s) * v j =
            ∑ s : Fin k2, var2 s * ((v i * J2 i s) * (v j * J2 j s)) := by
        intro i j
        rw [Finset.mul_sum, Finset.sum_mul]
        refine Finset.sum_congr rfl (fun s _ => by ring)
      simp_rw [hinner]
      have hswap1 : ∀ i : Fin p,
          (∑ j : Fin p, ∑ s : Fin k2, var2 s * ((v i * J2 i s) * (v j * J2 j s))) =
            ∑ s : Fin k2, ∑ j : Fin p, var2 s * ((v i * J2 i s) * (v j * J2 j s)) :=
        fun _ => Finset.sum_comm
      simp_rw [hswap1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun s _ => ?_)
      simp_rw [← Finset.mul_sum]
      congr 1
      rw [sq, Finset.sum_mul]
    have hsplit : ∀ i j : Fin p,
        v i * ((∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') +
               (∑ s : Fin k2, J2 i s * var2 s * J2 j s)) * v j =
          v i * (∑ r : Fin k1, ∑ r' : Fin k1, J1 i r * B1 r r' * J1 j r') * v j +
          v i * (∑ s : Fin k2, J2 i s * var2 s * J2 j s) * v j := fun _ _ => by ring
    simp_rw [hsplit, Finset.sum_add_distrib]
    rw [hdense, hdiag]
  rw [hrew]
  exact add_nonneg
    (hB1_psd (fun r => ∑ i : Fin p, v i * J1 i r))
    (Finset.sum_nonneg (fun s _ => mul_nonneg (hv2 s) (sq_nonneg _)))

/-- Fold-wise Cross-Fitting Independence & Weighted Fold Aggregation Unbiasedness
(`crossfit_q.R` & `cs_crossfit_benchmark_summary` in `crossfit_policy_selection.R` line 139):
1. When policy `piHat sTr` is selected/learned strictly on training fold `sTr` and evaluated on
   an independent held-out fold `sTe` (joint law `Ptr sTr * Pte sTe`) via any conditionally
   unbiased estimator `qEval`, the cross-fitted estimator has ZERO winner's-curse bias:
   `E_{sTr, sTe}[qEval (piHat sTr) sTe] = E_{sTr}[Qtrue (piHat sTr)]`.
2. Over any finite sample space `(Ω, P)`, if random fold estimators `qFoldHat k : Ω → ℝ` have
   expectations `E_P[qFoldHat k] = qFoldTarget k` with deterministic fold sizes `nOriented k`
   (`∑_k nOriented k ≠ 0`), then `stats::weighted.mean(Q_crossfit, n_oriented)` satisfies
   `E_P[(∑_k n_k Q̂_k) / (∑_k n_k)] = (∑_k n_k qFoldTarget_k) / (∑_k n_k)`, and is strictly
   unbiased for `Qbar` whenever every fold targets `Qbar`. -/
theorem crossfit_out_of_fold_and_weighted_summary_unbiased
    {Ωtr Ωte Pol Ω : Type} [Fintype Ωtr] [Fintype Ωte] [Fintype Ω]
    (Ptr : Ωtr → ℝ) (Pte : Ωte → ℝ)
    (piHat : Ωtr → Pol) (Qtrue : Pol → ℝ) (qEval : Pol → Ωte → ℝ)
    (hunbiased : ∀ π : Pol, ∑ sTe : Ωte, Pte sTe * qEval π sTe = Qtrue π)
    {K : Nat} (P : Ω → ℝ) (nOriented : Fin K → ℝ)
    (qFoldHat : Fin K → Ω → ℝ) (qFoldTarget : Fin K → ℝ)
    (hN : ∑ k : Fin K, nOriented k ≠ 0)
    (hfold_unb : ∀ k : Fin K, ∑ ω : Ω, P ω * qFoldHat k ω = qFoldTarget k) :
    (∑ sTr : Ωtr, ∑ sTe : Ωte, (Ptr sTr * Pte sTe) * qEval (piHat sTr) sTe =
      ∑ sTr : Ωtr, Ptr sTr * Qtrue (piHat sTr)) ∧
    (∑ ω : Ω, P ω * ((∑ k : Fin K, nOriented k * qFoldHat k ω) / (∑ k : Fin K, nOriented k)) =
      (∑ k : Fin K, nOriented k * qFoldTarget k) / (∑ k : Fin K, nOriented k)) ∧
    (∀ Qbar : ℝ, (∀ k : Fin K, qFoldTarget k = Qbar) →
      ∑ ω : Ω, P ω * ((∑ k : Fin K, nOriented k * qFoldHat k ω) / (∑ k : Fin K, nOriented k)) =
        Qbar) := by
  have hpart1 :
      (∑ sTr : Ωtr, ∑ sTe : Ωte, (Ptr sTr * Pte sTe) * qEval (piHat sTr) sTe) =
        ∑ sTr : Ωtr, Ptr sTr * Qtrue (piHat sTr) := by
    refine Finset.sum_congr rfl (fun sTr _ => ?_)
    have hpull : (∑ sTe : Ωte, (Ptr sTr * Pte sTe) * qEval (piHat sTr) sTe) =
        Ptr sTr * (∑ sTe : Ωte, Pte sTe * qEval (piHat sTr) sTe) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl (fun sTe _ => by ring)
    rw [hpull, hunbiased (piHat sTr)]
  have hpart2 :
      (∑ ω : Ω, P ω * ((∑ k : Fin K, nOriented k * qFoldHat k ω) / (∑ k : Fin K, nOriented k))) =
        (∑ k : Fin K, nOriented k * qFoldTarget k) / (∑ k : Fin K, nOriented k) := by
    set N := ∑ k : Fin K, nOriented k
    have hdiv_pull : ∀ ω : Ω,
        P ω * ((∑ k : Fin K, nOriented k * qFoldHat k ω) / N) =
          (∑ k : Fin K, nOriented k * (P ω * qFoldHat k ω)) / N := by
      intro ω
      rw [← mul_div_assoc, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl (fun k _ => by ring)
    simp_rw [hdiv_pull, ← Finset.sum_div]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun k _ => ?_)
    rw [← Finset.mul_sum, hfold_unb k]
  refine ⟨hpart1, hpart2, ?_⟩
  intro Qbar hQbar
  rw [hpart2]
  simp_rw [hQbar, ← Finset.sum_mul]
  exact mul_div_cancel_left₀ Qbar hN

/-- Negative-Control Counterexample 4A (Positive selection / winner's-curse bias WITHOUT
sample splitting vs zero bias WITH cross-fitting):
Consider 2 candidate policies (`Pol = Fin 2`) with identical true values `Qtrue 0 = Qtrue 1 = 1/2`
and 4 equiprobable conjoint samples `Ω = Fin 4` (`P s = 1/4`), where sample estimators
`qHat 0 = ![1, 1, 0, 0]` and `qHat 1 = ![1, 0, 1, 0]` are each individually unbiased (`E = 1/2`).
Selecting `piSel s = if qHat 1 s > qHat 0 s then 1 else 0` and evaluating IN-SAMPLE produces
`E_s[qHat (piSel s) s] = 3/4 > 1/2 = E_s[Qtrue (piSel s)]` (`+1/4` optimistic selection bias!),
whereas cross-fitting on an independent fold `(s1, s2)` achieves exact unbiasedness `1/2`. -/
theorem inSample_policy_selection_positive_bias_counterexample :
    let P : Fin 4 → ℝ := fun _ => 1 / 4
    let Qtrue : Fin 2 → ℝ := fun _ => 1 / 2
    let qHat : Fin 2 → Fin 4 → ℝ := ![![1, 1, 0, 0], ![1, 0, 1, 0]]
    let piSel : Fin 4 → Fin 2 := fun s => if qHat 0 s < qHat 1 s then 1 else 0
    (∀ π : Fin 2, ∑ s : Fin 4, P s * qHat π s = Qtrue π) ∧
    (∑ s : Fin 4, P s * Qtrue (piSel s) = 1 / 2) ∧
    (∑ s : Fin 4, P s * qHat (piSel s) s = 3 / 4) ∧
    (∑ s : Fin 4, P s * Qtrue (piSel s) < ∑ s : Fin 4, P s * qHat (piSel s) s) ∧
    (∑ s1 : Fin 4, ∑ s2 : Fin 4, (P s1 * P s2) * qHat (piSel s1) s2 = 1 / 2) := by
  intro P Qtrue qHat piSel
  have hunb : ∀ π : Fin 2, ∑ s : Fin 4, P s * qHat π s = Qtrue π := by
    intro π
    fin_cases π <;> {
      rw [Fin.sum_univ_four]
      dsimp [P, qHat, Qtrue]
      norm_num
    }
  have htrue : ∑ s : Fin 4, P s * Qtrue (piSel s) = 1 / 2 := by
    rw [Fin.sum_univ_four]
    dsimp [P, Qtrue]
    norm_num
  have hins : ∑ s : Fin 4, P s * qHat (piSel s) s = 3 / 4 := by
    rw [Fin.sum_univ_four]
    dsimp [P, qHat, piSel]
    norm_num
  have hcf : ∑ s1 : Fin 4, ∑ s2 : Fin 4, (P s1 * P s2) * qHat (piSel s1) s2 = 1 / 2 := by
    have hcf_id := (crossfit_out_of_fold_and_weighted_summary_unbiased P P piSel Qtrue qHat hunb
      (fun _ : Unit => (1 : ℝ)) (fun _ : Fin 1 => 1) (fun _ _ => 0) (fun _ => 0)
      (by simp) (fun _ => by simp)).1
    rw [hcf_id, htrue]
  have hlt : ∑ s : Fin 4, P s * Qtrue (piSel s) < ∑ s : Fin 4, P s * qHat (piSel s) s := by
    rw [htrue, hins]
    norm_num
  refine ⟨hunb, htrue, hins, hlt, hcf⟩

/-- Negative-Control Counterexample 4B (Active `weight_clip < max(w)` induces downward IPW bias
in `crossfit_q.R` line 1322):
For uniform assignment `P0 = ![1/2, 1/2]`, target policy `Pi = ![7/8, 1/8]` (weights `![7/4, 1/4]`),
outcomes `Y = ![1, 0]` (`truePolicyValue = 7/8`), and clip `c = 3/2`, clipped IPW expectation
equals `3/4 < 7/8`. -/
theorem weight_clipping_induces_ipw_bias_counterexample :
    let P0 : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    let Pi : Fin 2 → ℝ := ![7 / 8, 1 / 8]
    let Y : Fin 2 → ℝ := ![1, 0]
    let clip : ℝ := 3 / 2
    let clippedIPW := ∑ ω : Fin 2, P0 ω * (min (Pi ω / P0 ω) clip * Y ω)
    clippedIPW = 3 / 4 ∧
    truePolicyValue Pi Y = 7 / 8 ∧
    clippedIPW < truePolicyValue Pi Y := by
  intro P0 Pi Y clip clippedIPW
  have h1 : clippedIPW = 3 / 4 := by
    dsimp [clippedIPW, P0, Pi, Y, clip]
    rw [Fin.sum_univ_two]
    dsimp
    norm_num
  have h2 : truePolicyValue Pi Y = 7 / 8 := by
    unfold truePolicyValue
    rw [Fin.sum_univ_two]
    dsimp [Pi, Y]
    norm_num
  exact ⟨h1, h2, by linarith⟩

/-- Negative-Control Counterexample 4C (`helpers_policy_value.R` lines 1-3: applying nonlinear
logistic link `plogis` to mean features does NOT equal integrating `plogis` over actual profiles):
For logistic sigmoid `σ(x) = 1 / (1 + exp(-x))` and profile logits `![0, 2]` under uniform
policy `![1/2, 1/2]`, `σ(1) - (σ(0) + σ(2)) / 2 = (1 - exp(-1))^3 / (4*(1 + exp(-1))*(1 + exp(-2))) > 0`. -/
theorem nonlinear_link_at_mean_features_counterexample :
    let logistic : ℝ → ℝ := fun x => 1 / (1 + Real.exp (-x))
    let eta : Fin 2 → ℝ := ![0, 2]
    let pi : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    logistic (∑ i : Fin 2, pi i * eta i) > ∑ i : Fin 2, pi i * logistic (eta i) := by
  intro logistic eta pi
  set e : ℝ := Real.exp (-1)
  have he_pos : 0 < e := Real.exp_pos (-1)
  have he_lt1 : e < 1 := Real.exp_lt_one_iff.mpr (by norm_num)
  have he2 : Real.exp (-2) = e ^ 2 := by
    dsimp [e]
    rw [sq, ← Real.exp_add]
    norm_num
  have hlhs : logistic (∑ i : Fin 2, pi i * eta i) = 1 / (1 + e) := by
    rw [Fin.sum_univ_two]
    dsimp [logistic, pi, eta, e]
    norm_num
  have hrhs : (∑ i : Fin 2, pi i * logistic (eta i)) = (1 / 2 : ℝ) * (1 / 2 + 1 / (1 + e ^ 2)) := by
    rw [Fin.sum_univ_two]
    dsimp [logistic, pi, eta]
    rw [neg_zero, Real.exp_zero, he2]
    ring
  rw [hlhs, hrhs]
  have hd1 : 0 < 1 + e := by linarith
  have hd2 : 0 < 1 + e ^ 2 := by positivity
  have hdiff : 1 / (1 + e) - (1 / 2 : ℝ) * (1 / 2 + 1 / (1 + e ^ 2)) =
      (1 - e) ^ 3 / (4 * (1 + e) * (1 + e ^ 2)) := by
    field_simp [ne_of_gt hd1, ne_of_gt hd2]
    ring
  have hpos : 0 < (1 - e) ^ 3 / (4 * (1 + e) * (1 + e ^ 2)) := by
    apply div_pos
    · exact pow_pos (by linarith) 3
    · positivity
  linarith

/-- Non-Vacuity Witness for Target 4:
Concrete 2-attribute × 2-level conjoint design (`p0_d = (1/2, 1/2)`, shifted target policy
`pi_d = (3/4, 1/4)`), misspecified out-of-fold nuisance model `mHat ≠ Y`, and jointly satisfied
product normalization, design ESS fraction `= 64 / 100 ∈ (0, 1)`, and exact DR unbiasedness. -/
theorem crossfit_policy_value_nonvacuity_witness :
    let p0 : Fin 2 → Fin 2 → ℝ := fun _ _ => 1 / 2
    let pi : Fin 2 → Fin 2 → ℝ := fun _ => ![3 / 4, 1 / 4]
    let Y : (Fin 2 → Fin 2) → ℝ := fun w => (w 0 : Nat) + (w 1 : Nat)
    let mHat : (Fin 2 → Fin 2) → ℝ := fun _ => 10
    (∑ w : Fin 2 → Fin 2, productPolicyProb pi w = 1) ∧
    (∏ d : Fin 2, (∑ l : Fin 2, (pi d l) ^ 2 / p0 d l)) = 25 / 16 ∧
    (∑ w : Fin 2 → Fin 2,
      productPolicyProb p0 w * drTerm (productPolicyProb pi) (productPolicyProb p0) Y mHat w =
      truePolicyValue (productPolicyProb pi) Y) := by
  intro p0 pi Y mHat
  have hpi : ∀ d : Fin 2, IsProbSimplex (pi d) := by
    intro d
    refine ⟨?_, ?_⟩
    · intro l; fin_cases l <;> dsimp [pi] <;> norm_num
    · rw [Fin.sum_univ_two]; dsimp [pi]; norm_num
  have hp0 : ∀ d : Fin 2, IsStrictSimplex (p0 d) := by
    intro d
    refine ⟨fun _ => by dsimp [p0]; norm_num, by rw [Fin.sum_univ_two]; dsimp [p0]; norm_num⟩
  have hp0_joint_pos : ∀ w : Fin 2 → Fin 2, 0 < productPolicyProb p0 w := by
    intro w
    unfold productPolicyProb
    exact Finset.prod_pos (fun d _ => (hp0 d).1 (w d))
  have hp0_joint_sum : ∑ w : Fin 2 → Fin 2, productPolicyProb p0 w = 1 :=
    (productPolicyProb_nonneg_and_sum_one p0 (fun d => strictSimplex_isProbSimplex (hp0 d))).2
  refine ⟨(productPolicyProb_nonneg_and_sum_one pi hpi).2, ?_,
    (ipw_and_dr_unbiased_under_known_randomization
      (productPolicyProb pi) (productPolicyProb p0) Y mHat hp0_joint_pos hp0_joint_sum).2.1⟩
  rw [Fin.prod_univ_two]
  simp only [Fin.sum_univ_two]
  dsimp [pi, p0]
  norm_num

end StrategizeVerify.CrossfitAndPolicyValue
