module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Tactic

/-!
# Target 1: Simplex Parameterizations & Exact Two-Step Factor-Level Policy Optimization

Formal verification of exact and regularized stochastic-intervention optimization on
factor-level probability simplices in `strategize`:
- `strategize/R/two_step_optimize_exact_solution.R` (`generate_ExactSolImplicit` & `Full` mode)
- `strategize/R/two_step_optimize_get_q.R` (KL and `L2` penalties against baseline `p_0`)
- `strategize/R/two_step_master.R` (`a2FullSimplex`, `a2Simplex`, `LabelSmoothingFxn`,
  and exact-vs-GD simplex boundary fallback)
- `strategize/R/crossfit_policy_selection.R` (`cs_crossfit_amce_policies` exponential tilting)
- Associated manuscripts: `Causalprob.tex` / `OC_Master.tex` (Proposition 1) and
  `OC_Supp_StepTwo.tex`.
-/

@[expose] public section
namespace StrategizeVerify.SimplexAndExactOptimization

open scoped BigOperators

/-- Closed probability simplex `Δ_{n-1}` over `n` factor levels. -/
def IsProbSimplex {n : Nat} (p : Fin n → ℝ) : Prop :=
  (∀ i : Fin n, 0 ≤ p i) ∧ (∑ i : Fin n, p i = 1)

/-- Strictly positive interior `Δ_{n-1}°` of the probability simplex (full assignment support). -/
def IsStrictSimplex {n : Nat} (p : Fin n → ℝ) : Prop :=
  (∀ i : Fin n, 0 < p i) ∧ (∑ i : Fin n, p i = 1)

theorem strictSimplex_isProbSimplex {n : Nat} {p : Fin n → ℝ} (hp : IsStrictSimplex p) :
    IsProbSimplex p :=
  ⟨fun i => le_of_lt (hp.1 i), hp.2⟩

/-- Kullback-Leibler divergence `KL(q ‖ p) = ∑_i q_i log(q_i / p_i)`.
In Lean `0 * Real.log (0 / p_i) = 0`, matching the standard convention `0 log 0 = 0` on
simplex boundary faces. When called as `klDiv p0 pi`, this models the forward-KL penalty in
`two_step_optimize_get_q.R`; when called as `klDiv pi p0`, this models reverse-KL tilting in
`crossfit_policy_selection.R`. -/
noncomputable def klDiv {n : Nat} (q p : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, q i * Real.log (q i / p i)

theorem klDiv_self_zero {n : Nat} (p : Fin n → ℝ) (hp : ∀ i : Fin n, 0 < p i) :
    klDiv p p = 0 := by
  unfold klDiv
  apply Finset.sum_eq_zero
  intro i _
  have hne : p i ≠ 0 := ne_of_gt (hp i)
  simp [div_self hne]

private lemma term_kl_ge_sub {qi pi : ℝ} (hqi : 0 ≤ qi) (hpi : 0 < pi) :
    qi - pi ≤ qi * Real.log (qi / pi) := by
  rcases eq_or_lt_of_le hqi with rfl | hqpos
  · linarith
  · have hratio_pos : 0 < pi / qi := div_pos hpi hqpos
    have hlog : Real.log (pi / qi) ≤ pi / qi - 1 := Real.log_le_sub_one_of_pos hratio_pos
    have hmul : qi * Real.log (pi / qi) ≤ qi * (pi / qi - 1) :=
      mul_le_mul_of_nonneg_left hlog (le_of_lt hqpos)
    have hqne : qi ≠ 0 := ne_of_gt hqpos
    have hsimp : qi * (pi / qi - 1) = pi - qi := by
      field_simp [hqne]
    have hinv : Real.log (qi / pi) = -Real.log (pi / qi) := by
      rw [← Real.log_inv, inv_div]
    rw [hinv]
    linarith

private lemma term_kl_gt_sub_of_ne {qi pi : ℝ} (hqi : 0 ≤ qi) (hpi : 0 < pi) (hne : qi ≠ pi) :
    qi - pi < qi * Real.log (qi / pi) := by
  rcases eq_or_lt_of_le hqi with rfl | hqpos
  · simp [hpi]
  · have hratio_pos : 0 < pi / qi := div_pos hpi hqpos
    have hqne : qi ≠ 0 := ne_of_gt hqpos
    have hratio_ne : pi / qi ≠ 1 := by
      intro h1
      apply hne
      have : pi = qi := (div_eq_one_iff_eq hqne).mp h1
      exact this.symm
    have hlog : Real.log (pi / qi) < pi / qi - 1 :=
      Real.log_lt_sub_one_of_pos hratio_pos hratio_ne
    have hmul : qi * Real.log (pi / qi) < qi * (pi / qi - 1) :=
      mul_lt_mul_of_pos_left hlog hqpos
    have hsimp : qi * (pi / qi - 1) = pi - qi := by
      field_simp [hqne]
    have hinv : Real.log (qi / pi) = -Real.log (pi / qi) := by
      rw [← Real.log_inv, inv_div]
    rw [hinv]
    linarith

/-- Gibbs' inequality on the closed simplex: `0 ≤ KL(q ‖ p)` for every `q ∈ Δ` and `p ∈ Δ°`. -/
theorem klDiv_nonneg {n : Nat} {q p : Fin n → ℝ}
    (hq : IsProbSimplex q) (hp : IsStrictSimplex p) :
    0 ≤ klDiv q p := by
  unfold klDiv
  have hsum : (∑ i : Fin n, (q i - p i)) ≤ ∑ i : Fin n, q i * Real.log (q i / p i) := by
    apply Finset.sum_le_sum
    intro i _
    exact term_kl_ge_sub (hq.1 i) (hp.1 i)
  have hzero : (∑ i : Fin n, (q i - p i)) = 0 := by
    rw [Finset.sum_sub_distrib, hq.2, hp.2, sub_self]
  linarith

/-- Sharp Gibbs equality characterization on the closed simplex: `KL(q ‖ p) = 0 ↔ q = p`. -/
theorem klDiv_eq_zero_iff {n : Nat} {q p : Fin n → ℝ}
    (hq : IsProbSimplex q) (hp : IsStrictSimplex p) :
    klDiv q p = 0 ↔ q = p := by
  constructor
  · intro hkl
    funext i
    by_contra hne
    have hstrict : q i - p i < q i * Real.log (q i / p i) :=
      term_kl_gt_sub_of_ne (hq.1 i) (hp.1 i) hne
    have hlt : (∑ j : Fin n, (q j - p j)) < ∑ j : Fin n, q j * Real.log (q j / p j) := by
      apply Finset.sum_lt_sum
      · intro j _
        exact term_kl_ge_sub (hq.1 j) (hp.1 j)
      · exact ⟨i, Finset.mem_univ i, hstrict⟩
    have hzero : (∑ j : Fin n, (q j - p j)) = 0 := by
      rw [Finset.sum_sub_distrib, hq.2, hp.2, sub_self]
    unfold klDiv at hkl
    linarith
  · rintro rfl
    exact klDiv_self_zero q hp.1

/-- Partition function `Z = ∑_j p0_j exp(u_j / λ)` for exponential tilting. -/
noncomputable def expTiltZ {n : Nat} (p0 u : Fin n → ℝ) (lam : ℝ) : ℝ :=
  ∑ j : Fin n, p0 j * Real.exp (u j / lam)

/-- Closed-form exponential-tilting policy distribution
`π*_i = p0_i exp(u_i / λ) / ∑_j p0_j exp(u_j / λ)` (`cs_crossfit_amce_policies` `amce_soft`
with `τ = 1 / λ`). -/
noncomputable def expTilt {n : Nat} (p0 u : Fin n → ℝ) (lam : ℝ) (i : Fin n) : ℝ :=
  (p0 i * Real.exp (u i / lam)) / expTiltZ p0 u lam

theorem expTiltZ_pos {n : Nat} [NeZero n] {p0 : Fin n → ℝ} (hp0 : IsStrictSimplex p0)
    (u : Fin n → ℝ) (lam : ℝ) :
    0 < expTiltZ p0 u lam := by
  unfold expTiltZ
  apply Finset.sum_pos
  · intro j _
    exact mul_pos (hp0.1 j) (Real.exp_pos _)
  · exact ⟨⟨0, NeZero.pos n⟩, Finset.mem_univ _⟩

/-- Shift-stabilization invariance (`q <- p * exp(z - max(z)); q / sum(q)` in
`crossfit_policy_selection.R`): subtracting any constant `c` from utilities `u` leaves
`expTilt` bit-for-bit identical over `ℝ`. -/
theorem expTilt_shift_invariant {n : Nat} [NeZero n] (p0 u : Fin n → ℝ)
    (lam c : ℝ) (hlam : lam ≠ 0) :
    expTilt p0 (fun i => u i - c) lam = expTilt p0 u lam := by
  funext i
  unfold expTilt expTiltZ
  have hsplit : ∀ j : Fin n,
      p0 j * Real.exp ((u j - c) / lam) = Real.exp (-c / lam) * (p0 j * Real.exp (u j / lam)) := by
    intro j
    have hdiv : (u j - c) / lam = -c / lam + u j / lam := by
      field_simp [hlam]
      ring
    rw [hdiv, Real.exp_add]
    ring
  simp_rw [hsplit, ← Finset.mul_sum]
  have hexp_ne : Real.exp (-c / lam) ≠ 0 := ne_of_gt (Real.exp_pos _)
  exact mul_div_mul_left _ _ hexp_ne

/-- `expTilt` always lies in the strict probability simplex `Δ°` when `p0 ∈ Δ°`. -/
theorem expTilt_isStrictSimplex {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) (lam : ℝ) :
    IsStrictSimplex (expTilt p0 u lam) := by
  have hZ : 0 < expTiltZ p0 u lam := expTiltZ_pos hp0 u lam
  refine ⟨fun i => div_pos (mul_pos (hp0.1 i) (Real.exp_pos _)) hZ, ?_⟩
  unfold expTilt
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hZ)

/-- KL-regularized linear policy objective `J(q) = ∑_i u_i q_i - λ KL(q ‖ p0)`. -/
noncomputable def reverseKLObj {n : Nat} (p0 u : Fin n → ℝ) (lam : ℝ) (q : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, u i * q i) - lam * klDiv q p0

/-- Exact Bregman-KL gap identity on the closed simplex `Δ`:
for every `q ∈ Δ` and `λ > 0`, `J(expTilt) - J(q) = λ KL(q ‖ expTilt)` and
`J(expTilt) = λ log Z`. -/
theorem reverseKLObj_bregman_identity {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam)
    {q : Fin n → ℝ} (hq : IsProbSimplex q) :
    reverseKLObj p0 u lam (expTilt p0 u lam) = lam * Real.log (expTiltZ p0 u lam) ∧
    reverseKLObj p0 u lam (expTilt p0 u lam) - reverseKLObj p0 u lam q =
      lam * klDiv q (expTilt p0 u lam) := by
  have hZ : 0 < expTiltZ p0 u lam := expTiltZ_pos hp0 u lam
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  have hterm : ∀ r : Fin n → ℝ, IsProbSimplex r →
      reverseKLObj p0 u lam r =
        lam * Real.log (expTiltZ p0 u lam) - lam * klDiv r (expTilt p0 u lam) := by
    intro r hr
    unfold reverseKLObj klDiv
    have hpt : ∀ i : Fin n,
        u i * r i - lam * (r i * Real.log (r i / p0 i)) =
          lam * (r i * Real.log (expTiltZ p0 u lam)) -
            lam * (r i * Real.log (r i / expTilt p0 u lam i)) := by
      intro i
      rcases eq_or_lt_of_le (hr.1 i) with hri0 | hri_pos
      · simp [← hri0]
      · have hp0i : 0 < p0 i := hp0.1 i
        have hexpi : 0 < Real.exp (u i / lam) := Real.exp_pos _
        have hpi_pos : 0 < expTilt p0 u lam i :=
          div_pos (mul_pos hp0i hexpi) hZ
        have hlog_pi : Real.log (expTilt p0 u lam i) =
            Real.log (p0 i) + u i / lam - Real.log (expTiltZ p0 u lam) := by
          unfold expTilt
          rw [Real.log_div (ne_of_gt (mul_pos hp0i hexpi)) (ne_of_gt hZ),
              Real.log_mul (ne_of_gt hp0i) (ne_of_gt hexpi), Real.log_exp]
        have hlog1 : Real.log (r i / p0 i) = Real.log (r i) - Real.log (p0 i) :=
          Real.log_div (ne_of_gt hri_pos) (ne_of_gt hp0i)
        have hlog2 : Real.log (r i / expTilt p0 u lam i) =
            Real.log (r i) - Real.log (expTilt p0 u lam i) :=
          Real.log_div (ne_of_gt hri_pos) (ne_of_gt hpi_pos)
        rw [hlog1, hlog2, hlog_pi]
        field_simp [hlam_ne]
        ring
    have hsum : (∑ i : Fin n, (u i * r i - lam * (r i * Real.log (r i / p0 i)))) =
        ∑ i : Fin n, (lam * (r i * Real.log (expTiltZ p0 u lam)) -
          lam * (r i * Real.log (r i / expTilt p0 u lam i))) :=
      Finset.sum_congr rfl (fun i _ => hpt i)
    have hlhs : (∑ i : Fin n, u i * r i) - lam * ∑ i : Fin n, r i * Real.log (r i / p0 i) =
        ∑ i : Fin n, (u i * r i - lam * (r i * Real.log (r i / p0 i))) := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
    have hrhs : (∑ i : Fin n, (lam * (r i * Real.log (expTiltZ p0 u lam)) -
        lam * (r i * Real.log (r i / expTilt p0 u lam i)))) =
        lam * Real.log (expTiltZ p0 u lam) -
          lam * ∑ i : Fin n, r i * Real.log (r i / expTilt p0 u lam i) := by
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_mul, hr.2]
      ring
    linarith
  have hpi_strict : IsStrictSimplex (expTilt p0 u lam) := expTilt_isStrictSimplex hp0 u lam
  have hopt := hterm (expTilt p0 u lam) (strictSimplex_isProbSimplex hpi_strict)
  rw [klDiv_self_zero _ hpi_strict.1, mul_zero, sub_zero] at hopt
  have hq_eq := hterm q hq
  refine ⟨hopt, ?_⟩
  linarith

/-- Global optimality and strict uniqueness of exponential tilting over the entire closed
probability simplex `Δ` (including boundary faces and deterministic one-hot vertices). -/
theorem expTilt_unique_global_maximizer {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam)
    {q : Fin n → ℝ} (hq : IsProbSimplex q) :
    reverseKLObj p0 u lam q ≤ reverseKLObj p0 u lam (expTilt p0 u lam) ∧
    (reverseKLObj p0 u lam q = reverseKLObj p0 u lam (expTilt p0 u lam) ↔
      q = expTilt p0 u lam) := by
  have hpi_strict : IsStrictSimplex (expTilt p0 u lam) := expTilt_isStrictSimplex hp0 u lam
  have hbreg := (reverseKLObj_bregman_identity hp0 u hlam hq).2
  have hkl_nonneg : 0 ≤ klDiv q (expTilt p0 u lam) := klDiv_nonneg hq hpi_strict
  have hdiff_nonneg : 0 ≤ lam * klDiv q (expTilt p0 u lam) :=
    mul_nonneg (le_of_lt hlam) hkl_nonneg
  refine ⟨by linarith, ?_⟩
  constructor
  · intro heq
    have hmul0 : lam * klDiv q (expTilt p0 u lam) = 0 := by linarith
    have hkl0 : klDiv q (expTilt p0 u lam) = 0 :=
      (mul_eq_zero.mp hmul0).resolve_left (ne_of_gt hlam)
    exact (klDiv_eq_zero_iff hq hpi_strict).mp hkl0
  · rintro rfl
    rfl

/-- `expTilt` coincides with baseline `p0` if and only if marginal utilities `u` are constant. -/
theorem expTilt_eq_baseline_iff_const {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    expTilt p0 u lam = p0 ↔ ∀ i j : Fin n, u i = u j := by
  have hZ : 0 < expTiltZ p0 u lam := expTiltZ_pos hp0 u lam
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  constructor
  · intro heq i j
    have hi : expTilt p0 u lam i = p0 i := congrFun heq i
    have hj : expTilt p0 u lam j = p0 j := congrFun heq j
    unfold expTilt at hi hj
    have h1 : p0 i * Real.exp (u i / lam) = p0 i * expTiltZ p0 u lam :=
      (div_eq_iff (ne_of_gt hZ)).mp hi
    have h2 : p0 j * Real.exp (u j / lam) = p0 j * expTiltZ p0 u lam :=
      (div_eq_iff (ne_of_gt hZ)).mp hj
    have he1 : Real.exp (u i / lam) = expTiltZ p0 u lam :=
      mul_left_cancel₀ (ne_of_gt (hp0.1 i)) h1
    have he2 : Real.exp (u j / lam) = expTiltZ p0 u lam :=
      mul_left_cancel₀ (ne_of_gt (hp0.1 j)) h2
    have hexp_eq : Real.exp (u i / lam) = Real.exp (u j / lam) := he1.trans he2.symm
    have hdiv_eq : u i / lam = u j / lam := Real.exp_injective hexp_eq
    exact (div_left_inj₀ hlam_ne).mp hdiv_eq
  · intro hconst
    funext i
    unfold expTilt expTiltZ
    have hrew : ∀ j : Fin n, p0 j * Real.exp (u j / lam) = p0 j * Real.exp (u i / lam) := by
      intro j
      rw [hconst j i]
    simp_rw [hrew, ← Finset.sum_mul, hp0.2, one_mul]
    exact mul_div_cancel_right₀ (p0 i) (ne_of_gt (Real.exp_pos _))

/-- Jeffreys-divergence expected-utility improvement over baseline `p0`:
for every `λ > 0`, `∑ u_i π*_i - ∑ u_i p0_i = λ (KL(π* ‖ p0) + KL(p0 ‖ π*))`, which is strictly
positive whenever marginal utilities `u` are non-constant (`∃ i j, u i ≠ u j`). -/
theorem expTilt_strict_expected_gain_over_baseline {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hnonconst : ∃ i j : Fin n, u i ≠ u j) :
    let piStar := expTilt p0 u lam
    (∑ i : Fin n, u i * piStar i) - (∑ i : Fin n, u i * p0 i) =
      lam * (klDiv piStar p0 + klDiv p0 piStar) ∧
    0 < (∑ i : Fin n, u i * piStar i) - (∑ i : Fin n, u i * p0 i) := by
  intro piStar
  have hpi_strict : IsStrictSimplex piStar := expTilt_isStrictSimplex hp0 u lam
  have hbreg := (reverseKLObj_bregman_identity hp0 u hlam (strictSimplex_isProbSimplex hp0)).2
  have hp0_obj : reverseKLObj p0 u lam p0 = ∑ i : Fin n, u i * p0 i := by
    unfold reverseKLObj
    rw [klDiv_self_zero p0 hp0.1, mul_zero, sub_zero]
  have hid : (∑ i : Fin n, u i * piStar i) - (∑ i : Fin n, u i * p0 i) =
      lam * (klDiv piStar p0 + klDiv p0 piStar) := by
    change reverseKLObj p0 u lam piStar - reverseKLObj p0 u lam p0 =
      lam * klDiv p0 piStar at hbreg
    rw [hp0_obj] at hbreg
    unfold reverseKLObj at hbreg
    linarith
  refine ⟨hid, ?_⟩
  have hne : piStar ≠ p0 := by
    intro heq
    rcases hnonconst with ⟨i, j, hij⟩
    exact hij ((expTilt_eq_baseline_iff_const hp0 u hlam).mp heq i j)
  have hkl1_pos : 0 < klDiv piStar p0 := by
    have hnn := klDiv_nonneg (strictSimplex_isProbSimplex hpi_strict) hp0
    have hne0 : klDiv piStar p0 ≠ 0 := by
      intro h0
      exact hne ((klDiv_eq_zero_iff (strictSimplex_isProbSimplex hpi_strict) hp0).mp h0)
    exact lt_of_le_of_ne hnn hne0.symm
  have hkl2_nonneg : 0 ≤ klDiv p0 piStar :=
    klDiv_nonneg (strictSimplex_isProbSimplex hp0) hpi_strict
  rw [hid]
  exact mul_pos hlam (by linarith)

/-- Inverse-temperature (`τ = 0` / infinite-regularization `λ → ∞`) and log-odds shrinkage laws:
1. At `τ = 0` (`amce_tau_grid` baseline in `crossfit_policy_selection.R`), exponential tilting
   recovers `p0` identically.
2. For `λ > 0`, pairwise log-odds deviation from baseline shrinks exactly as `|u_i - u_j| / λ`. -/
theorem expTilt_zero_tau_and_large_lambda_shrinkage {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam) (i j : Fin n) :
    (fun k : Fin n => (p0 k * Real.exp (0 * u k)) / ∑ m : Fin n, p0 m * Real.exp (0 * u m)) = p0 ∧
    |Real.log (expTilt p0 u lam i / expTilt p0 u lam j) - Real.log (p0 i / p0 j)| =
      |u i - u j| / lam := by
  constructor
  · funext k
    simp [hp0.2]
  · have hZ : 0 < expTiltZ p0 u lam := expTiltZ_pos hp0 u lam
    have hnum_i : 0 < p0 i * Real.exp (u i / lam) := mul_pos (hp0.1 i) (Real.exp_pos _)
    have hnum_j : 0 < p0 j * Real.exp (u j / lam) := mul_pos (hp0.1 j) (Real.exp_pos _)
    have hratio : expTilt p0 u lam i / expTilt p0 u lam j =
        (p0 i / p0 j) * Real.exp ((u i - u j) / lam) := by
      unfold expTilt
      have hZne : expTiltZ p0 u lam ≠ 0 := ne_of_gt hZ
      have hp0j_ne : p0 j ≠ 0 := ne_of_gt (hp0.1 j)
      have hexp_sub : Real.exp (u i / lam) / Real.exp (u j / lam) =
          Real.exp ((u i - u j) / lam) := by
        rw [sub_div, Real.exp_sub]
      calc
        ((p0 i * Real.exp (u i / lam)) / expTiltZ p0 u lam) /
            ((p0 j * Real.exp (u j / lam)) / expTiltZ p0 u lam)
            = (p0 i * Real.exp (u i / lam)) / (p0 j * Real.exp (u j / lam)) := by
              field_simp [hZne, ne_of_gt hnum_j]
        _ = (p0 i / p0 j) * (Real.exp (u i / lam) / Real.exp (u j / lam)) := by
              field_simp [hp0j_ne, ne_of_gt (Real.exp_pos (u j / lam))]
        _ = (p0 i / p0 j) * Real.exp ((u i - u j) / lam) := by rw [hexp_sub]
    rw [hratio, Real.log_mul (ne_of_gt (div_pos (hp0.1 i) (hp0.1 j))) (ne_of_gt (Real.exp_pos _)),
        Real.log_exp]
    have hcancel : Real.log (p0 i / p0 j) + (u i - u j) / lam - Real.log (p0 i / p0 j) =
        (u i - u j) / lam := by ring
    rw [hcancel, abs_div, abs_of_pos hlam]

/-- Zero-regularization (`λ → 0+`) exponential concentration on a strict utility maximizer `iStar`:
if `u iStar ≥ u j + Δ` for all `j ≠ iStar` (`Δ > 0`), then the non-optimal probability mass
`1 - π*_{iStar}` is bounded by `((1 - p0_{iStar}) / p0_{iStar}) * exp(-Δ / λ)`. -/
theorem expTilt_small_lambda_concentration_bound {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsStrictSimplex p0) (u : Fin n → ℝ) (iStar : Fin n) (Delta : ℝ) {lam : ℝ}
    (hlam : 0 < lam)
    (hgap : ∀ j : Fin n, j ≠ iStar → u j + Delta ≤ u iStar) :
    1 - expTilt p0 u lam iStar ≤
      ((1 - p0 iStar) / p0 iStar) * Real.exp (-Delta / lam) := by
  have hZ : 0 < expTiltZ p0 u lam := expTiltZ_pos hp0 u lam
  have hp_star : 0 < p0 iStar := hp0.1 iStar
  have hexp_star : 0 < Real.exp (u iStar / lam) := Real.exp_pos _
  have hrest_le :
      (∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam)) ≤
        (1 - p0 iStar) * Real.exp ((u iStar - Delta) / lam) := by
    have hterm_le : ∀ j ∈ Finset.univ.erase iStar,
        p0 j * Real.exp (u j / lam) ≤ p0 j * Real.exp ((u iStar - Delta) / lam) := by
      intro j hj
      have hj_ne : j ≠ iStar := Finset.ne_of_mem_erase hj
      have huju : u j ≤ u iStar - Delta := by linarith [hgap j hj_ne]
      have hdiv_le : u j / lam ≤ (u iStar - Delta) / lam :=
        div_le_div_of_nonneg_right huju (le_of_lt hlam)
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hdiv_le) (le_of_lt (hp0.1 j))
    have hsum1 := Finset.sum_le_sum hterm_le
    rw [← Finset.sum_mul] at hsum1
    have herase_sum : (∑ j ∈ Finset.univ.erase iStar, p0 j) = 1 - p0 iStar := by
      have hsplit := Finset.add_sum_erase Finset.univ p0 (Finset.mem_univ iStar)
      linarith [hp0.2]
    rwa [herase_sum] at hsum1
  have hZ_split : expTiltZ p0 u lam =
      p0 iStar * Real.exp (u iStar / lam) +
        ∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam) := by
    unfold expTiltZ
    exact (Finset.add_sum_erase Finset.univ _ (Finset.mem_univ iStar)).symm
  have h1sub : 1 - expTilt p0 u lam iStar =
      (∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam)) / expTiltZ p0 u lam := by
    unfold expTilt
    rw [one_sub_div (ne_of_gt hZ), hZ_split]
    ring
  have hZ_ge : p0 iStar * Real.exp (u iStar / lam) ≤ expTiltZ p0 u lam := by
    rw [hZ_split]
    have hrest_nonneg : 0 ≤ ∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam) :=
      Finset.sum_nonneg (fun j _ => mul_nonneg (le_of_lt (hp0.1 j)) (le_of_lt (Real.exp_pos _)))
    linarith
  have hrest_nonneg : 0 ≤ ∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam) :=
    Finset.sum_nonneg (fun j _ => mul_nonneg (le_of_lt (hp0.1 j)) (le_of_lt (Real.exp_pos _)))
  rw [h1sub]
  calc
    (∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam)) / expTiltZ p0 u lam
        ≤ (∑ j ∈ Finset.univ.erase iStar, p0 j * Real.exp (u j / lam)) /
            (p0 iStar * Real.exp (u iStar / lam)) :=
          div_le_div_of_nonneg_left hrest_nonneg (mul_pos hp_star hexp_star) hZ_ge
    _ ≤ ((1 - p0 iStar) * Real.exp ((u iStar - Delta) / lam)) /
          (p0 iStar * Real.exp (u iStar / lam)) :=
          div_le_div_of_nonneg_right hrest_le (le_of_lt (mul_pos hp_star hexp_star))
    _ = ((1 - p0 iStar) / p0 iStar) * Real.exp (-Delta / lam) := by
          have hexp_eq : Real.exp ((u iStar - Delta) / lam) =
              Real.exp (u iStar / lam) * Real.exp (-Delta / lam) := by
            have harg : (u iStar - Delta) / lam = u iStar / lam + (-Delta / lam) := by ring
            rw [harg, Real.exp_add]
          rw [hexp_eq]
          field_simp [ne_of_gt hp_star, ne_of_gt hexp_star]

/-- `L2`-regularized linear policy objective `O(q) = ∑_i β_i q_i - λ ∑_i (q_i - p0_i)^2`
(`Causalprob.tex` / `OC_Master.tex` Proposition 1, main-effects factor block). -/
def l2Obj {n : Nat} (p0 beta : Fin n → ℝ) (lam : ℝ) (q : Fin n → ℝ) : ℝ :=
  (∑ i : Fin n, beta i * q i) - lam * ∑ i : Fin n, (q i - p0 i) ^ 2

/-- Mean main-effect coefficient `(1 / n) ∑_j β_j` (Lagrange dual multiplier `2 λ (π̄ - p̄) + β̄`). -/
noncomputable def meanVec {n : Nat} (beta : Fin n → ℝ) : ℝ :=
  (∑ j : Fin n, beta j) / (n : ℝ)

/-- Closed-form affine-simplex KKT `L2` optimal solution `π*_i = p0_i + (β_i - β̄) / (2 λ)`. -/
noncomputable def affineSimplexL2Sol {n : Nat} (p0 beta : Fin n → ℝ) (lam : ℝ) (i : Fin n) : ℝ :=
  p0 i + (beta i - meanVec beta) / (2 * lam)

theorem affineSimplexL2Sol_sum_one {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : ∑ i : Fin n, p0 i = 1) (beta : Fin n → ℝ) (lam : ℝ) :
    ∑ i : Fin n, affineSimplexL2Sol p0 beta lam i = 1 := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne n)
  unfold affineSimplexL2Sol meanVec
  rw [Finset.sum_add_distrib, hp0, ← Finset.sum_div]
  have hzero : (∑ i : Fin n, (beta i - (∑ j : Fin n, beta j) / (n : ℝ))) = 0 := by
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hn]
    ring
  rw [hzero, zero_div, add_zero]

/-- Exact equivalence with `generate_ExactSolImplicit` in `two_step_optimize_exact_solution.R`
and Proposition 1 of `Causalprob.tex`: when the holdout category `last` has baseline coefficient
`β_last = 0`, the explicit `m`-level prefix of `affineSimplexL2Sol` satisfies the exact matrix
system `-4 λ π_i - 2 λ ∑_{j ≠ i} π_j = -β_i - 4 λ p0_i - 2 λ ∑_{j ≠ i} p0_j` for all `i < m`,
and the shadow holdout probability equals `1 - ∑_{i < m} π_i`. -/
theorem affineSimplexL2Sol_satisfies_implicit_exact_system {m : Nat}
    (p0 beta : Fin (m + 1) → ℝ) {lam : ℝ} (hlam : lam ≠ 0)
    (hsum : ∑ k : Fin (m + 1), p0 k = 1)
    (hholdout : beta (Fin.last m) = 0) :
    let piStar := affineSimplexL2Sol p0 beta lam
    (piStar (Fin.last m) = 1 - ∑ j : Fin m, piStar j.castSucc) ∧
    (∀ i : Fin m,
      -4 * lam * piStar i.castSucc -
        2 * lam * (∑ j ∈ Finset.univ.erase i, piStar j.castSucc) =
      -beta i.castSucc - 4 * lam * p0 i.castSucc -
        2 * lam * (∑ j ∈ Finset.univ.erase i, p0 j.castSucc)) := by
  intro piStar
  have hsum_pi : ∑ k : Fin (m + 1), piStar k = 1 :=
    affineSimplexL2Sol_sum_one hsum beta lam
  have hsplit_pi : (∑ k : Fin (m + 1), piStar k) =
      (∑ j : Fin m, piStar j.castSucc) + piStar (Fin.last m) := Fin.sum_univ_castSucc piStar
  refine ⟨by linarith, ?_⟩
  intro i
  have hm1 : ((m + 1 : Nat) : ℝ) ≠ 0 := by positivity
  have hsplit_beta : (∑ k : Fin (m + 1), beta k) =
      (∑ j : Fin m, beta j.castSucc) + beta (Fin.last m) := Fin.sum_univ_castSucc beta
  rw [hholdout, add_zero] at hsplit_beta
  have herase_pi : piStar i.castSucc + (∑ j ∈ Finset.univ.erase i, piStar j.castSucc) =
      ∑ j : Fin m, piStar j.castSucc :=
    Finset.add_sum_erase Finset.univ (fun j : Fin m => piStar j.castSucc) (Finset.mem_univ i)
  have herase_p0 : p0 i.castSucc + (∑ j ∈ Finset.univ.erase i, p0 j.castSucc) =
      ∑ j : Fin m, p0 j.castSucc :=
    Finset.add_sum_erase Finset.univ (fun j : Fin m => p0 j.castSucc) (Finset.mem_univ i)
  have hsum_diff : (∑ j : Fin m, (piStar j.castSucc - p0 j.castSucc)) =
      meanVec beta / (2 * lam) := by
    unfold piStar affineSimplexL2Sol
    simp_rw [add_sub_cancel_left, ← Finset.sum_div]
    unfold meanVec
    rw [Finset.sum_sub_distrib, ← hsplit_beta, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
    push_cast
    field_simp [hm1, hlam]
    ring
  have hdiff_i : piStar i.castSucc - p0 i.castSucc =
      (beta i.castSucc - meanVec beta) / (2 * lam) := by
    unfold piStar affineSimplexL2Sol
    ring
  have hsum_sub : (∑ j : Fin m, piStar j.castSucc) - (∑ j : Fin m, p0 j.castSucc) =
      meanVec beta / (2 * lam) := by
    rwa [Finset.sum_sub_distrib] at hsum_diff
  have hcomb : -4 * lam * piStar i.castSucc -
      2 * lam * (∑ j ∈ Finset.univ.erase i, piStar j.castSucc) -
      (-beta i.castSucc - 4 * lam * p0 i.castSucc -
        2 * lam * (∑ j ∈ Finset.univ.erase i, p0 j.castSucc)) =
      -2 * lam * ((piStar i.castSucc - p0 i.castSucc) +
        ((∑ j : Fin m, piStar j.castSucc) - (∑ j : Fin m, p0 j.castSucc))) +
        beta i.castSucc := by
    have he1 : ∑ j ∈ Finset.univ.erase i, piStar j.castSucc =
        (∑ j : Fin m, piStar j.castSucc) - piStar i.castSucc := by linarith [herase_pi]
    have he2 : ∑ j ∈ Finset.univ.erase i, p0 j.castSucc =
        (∑ j : Fin m, p0 j.castSucc) - p0 i.castSucc := by linarith [herase_p0]
    rw [he1, he2]
    ring
  have hzero : -2 * lam * ((piStar i.castSucc - p0 i.castSucc) +
      ((∑ j : Fin m, piStar j.castSucc) - (∑ j : Fin m, p0 j.castSucc))) +
      beta i.castSucc = 0 := by
    rw [hdiff_i, hsum_sub]
    field_simp [hlam]
    ring
  linarith [hcomb, hzero]

/-- Exact quadratic KKT optimality on the probability simplex:
for every `q` with `∑ q_i = 1`, `O(π*) - O(q) = λ ∑_i (q_i - π*_i)^2 ≥ 0`, and when
`λ` satisfies the interior margin `∀ i, β̄ - β_i ≤ 2 λ p0_i`, `π* ∈ Δ` is the unique global
maximizer of `l2Obj` over `Δ`. -/
theorem affineSimplexL2Sol_global_optimal {n : Nat} [NeZero n] {p0 : Fin n → ℝ}
    (hp0 : IsProbSimplex p0) (beta : Fin n → ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hmargin : ∀ i : Fin n, meanVec beta - beta i ≤ 2 * lam * p0 i) :
    IsProbSimplex (affineSimplexL2Sol p0 beta lam) ∧
    ∀ q : Fin n → ℝ, (∑ i : Fin n, q i = 1) →
      l2Obj p0 beta lam (affineSimplexL2Sol p0 beta lam) - l2Obj p0 beta lam q =
        lam * ∑ i : Fin n, (q i - affineSimplexL2Sol p0 beta lam i) ^ 2 := by
  have hlam_ne : lam ≠ 0 := ne_of_gt hlam
  have hsum_pi : ∑ i : Fin n, affineSimplexL2Sol p0 beta lam i = 1 :=
    affineSimplexL2Sol_sum_one hp0.2 beta lam
  have hnonneg_pi : ∀ i : Fin n, 0 ≤ affineSimplexL2Sol p0 beta lam i := by
    intro i
    unfold affineSimplexL2Sol
    have h2lam : 0 < 2 * lam := by linarith
    have hdiv : -(p0 i) ≤ (beta i - meanVec beta) / (2 * lam) := by
      rw [le_div_iff₀ h2lam]
      linarith [hmargin i]
    linarith
  refine ⟨⟨hnonneg_pi, hsum_pi⟩, ?_⟩
  intro q hqsum
  set piStar := affineSimplexL2Sol p0 beta lam
  have hpt : ∀ i : Fin n,
      (beta i * piStar i - lam * (piStar i - p0 i) ^ 2) -
        (beta i * q i - lam * (q i - p0 i) ^ 2) =
      lam * (q i - piStar i) ^ 2 - meanVec beta * (q i - piStar i) := by
    intro i
    have hbi : beta i = 2 * lam * (piStar i - p0 i) + meanVec beta := by
      unfold piStar affineSimplexL2Sol
      field_simp [hlam_ne]
      ring
    rw [hbi]
    ring
  unfold l2Obj
  have hrew : ((∑ i : Fin n, beta i * piStar i) - lam * ∑ i : Fin n, (piStar i - p0 i) ^ 2) -
      ((∑ i : Fin n, beta i * q i) - lam * ∑ i : Fin n, (q i - p0 i) ^ 2) =
      ∑ i : Fin n, ((beta i * piStar i - lam * (piStar i - p0 i) ^ 2) -
        (beta i * q i - lam * (q i - p0 i) ^ 2)) := by
    simp only [Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hrew, Finset.sum_congr rfl (fun i _ => hpt i), Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_sub_distrib, hqsum, hsum_pi,
      sub_self, mul_zero, sub_zero]

/-- Multi-factor two-way interaction `Implicit` objective (`OC_Supp_StepTwo.tex` lines 42-46 &
`Causalprob.tex` Proposition 1) over `N` explicit non-holdout parameters across `D` factors. -/
noncomputable def multiFactorImplicitObj {N D : Nat} (factorOf : Fin N → Fin D)
    (beta0 : ℝ) (beta p0 : Fin N → ℝ) (Gamma : Fin N → Fin N → ℝ) (lam : ℝ)
    (pi : Fin N → ℝ) : ℝ :=
  beta0 + (∑ i : Fin N, beta i * pi i) +
    (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) -
    lam * (∑ i : Fin N, (pi i - p0 i) ^ 2) -
    lam * (∑ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) ^ 2)

/-- Exact matrix `C` constructed by `generate_ExactSolImplicit` in
`strategize/R/two_step_optimize_exact_solution.R` (lines 24-71; Proposition 1 of `Causalprob.tex`):
`-4 λ` on the diagonal, `-2 λ` on off-diagonal same-factor pairs, and `Γ_{i,j}` across distinct
factors. -/
def multiFactorImplicitC {N D : Nat} (factorOf : Fin N → Fin D)
    (Gamma : Fin N → Fin N → ℝ) (lam : ℝ) (i j : Fin N) : ℝ :=
  if i = j then
    -4 * lam
  else if factorOf i = factorOf j then
    -2 * lam
  else
    Gamma i j

/-- Exact RHS vector `b_vec` constructed by `generate_ExactSolImplicit` in
`strategize/R/two_step_optimize_exact_solution.R` (lines 18-22; Proposition 1 of `Causalprob.tex`). -/
def multiFactorImplicitB {N D : Nat} (factorOf : Fin N → Fin D)
    (beta p0 : Fin N → ℝ) (lam : ℝ) (i : Fin N) : ℝ :=
  -beta i - 4 * lam * p0 i -
    2 * lam * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i ∧ k ≠ i), p0 j)

/-- Multi-factor two-way interaction Proposition 1 (`Causalprob.tex` / `OC_Master.tex` Prop. 1 &
`two_step_optimize_exact_solution.R` lines 16-73):
For symmetric cross-factor interaction matrix `Γ` (`Γ_{i,j} = Γ_{j,i}` and `Γ_{i,j} = 0` within the
same factor):
1. Exact second-order Taylor identity:
   `O(π + δ) - O(π) = ∑_i ((C π)_i - B_i) δ_i + (1/2) ∑_{i,j} C_{i,j} δ_i δ_j`.
2. First-order stationarity equivalence: the linear directional derivative vanishes for all `δ`
   if and only if `C π = B`.
3. Concave global optimality ("for large enough `λ_n`"): whenever `C` is negative semidefinite
   (`∀ δ, ∑_{i,j} C_{i,j} δ_i δ_j ≤ 0`), any solution `π*` to `C π* = B` globally maximizes `O`. -/
theorem multiFactorImplicit_proposition1_stationarity_and_optimality {N D : Nat}
    (factorOf : Fin N → Fin D) (beta0 : ℝ) (beta p0 : Fin N → ℝ)
    (Gamma : Fin N → Fin N → ℝ) (lam : ℝ)
    (hSym : ∀ i j : Fin N, Gamma i j = Gamma j i)
    (hCross : ∀ i j : Fin N, factorOf i = factorOf j → Gamma i j = 0) :
    let O := multiFactorImplicitObj factorOf beta0 beta p0 Gamma lam
    let C := multiFactorImplicitC factorOf Gamma lam
    let B := multiFactorImplicitB factorOf beta p0 lam
    (∀ pi delta : Fin N → ℝ,
      O (fun i => pi i + delta i) - O pi =
        (∑ i : Fin N, ((∑ j : Fin N, C i j * pi j) - B i) * delta i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, C i j * delta i * delta j)) ∧
    (∀ pi : Fin N → ℝ,
      (∀ delta : Fin N → ℝ,
        (∑ i : Fin N, ((∑ j : Fin N, C i j * pi j) - B i) * delta i) = 0) ↔
      (∀ i : Fin N, ∑ j : Fin N, C i j * pi j = B i)) ∧
    (∀ piStar : Fin N → ℝ,
      (∀ i : Fin N, ∑ j : Fin N, C i j * piStar j = B i) →
      (∀ delta : Fin N → ℝ, ∑ i : Fin N, ∑ j : Fin N, C i j * delta i * delta j ≤ 0) →
      ∀ pi : Fin N → ℝ, O pi ≤ O piStar) := by
  intro O C B
  have hC_decomp : ∀ i j : Fin N,
      C i j = Gamma i j - (if i = j then 2 * lam else 0) -
        (if factorOf i = factorOf j then 2 * lam else 0) := by
    intro i j
    dsimp only [C, multiFactorImplicitC]
    by_cases hij : i = j
    · subst hij
      simp [hCross i i rfl]
      ring
    · by_cases hfac : factorOf i = factorOf j
      · simp [hij, hfac, hCross i j hfac]
      · simp [hij, hfac]
  have hB_decomp : ∀ i : Fin N,
      B i = -beta i - 2 * lam * p0 i -
        2 * lam * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), p0 j) := by
    intro i
    dsimp only [B, multiFactorImplicitB]
    have hmem : i ∈ Finset.univ.filter (fun k : Fin N => factorOf k = factorOf i) := by simp
    have herase : (Finset.univ.filter (fun k : Fin N => factorOf k = factorOf i)).erase i =
        Finset.univ.filter (fun k : Fin N => factorOf k = factorOf i ∧ k ≠ i) := by
      ext k
      simp [and_comm]
    have hsplit := Finset.add_sum_erase
      (Finset.univ.filter (fun k : Fin N => factorOf k = factorOf i)) p0 hmem
    rw [herase] at hsplit
    rw [← hsplit]
    ring
  have htaylor : ∀ pi delta : Fin N → ℝ,
      O (fun i => pi i + delta i) - O pi =
        (∑ i : Fin N, ((∑ j : Fin N, C i j * pi j) - B i) * delta i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, C i j * delta i * delta j) := by
    intro pi delta
    dsimp only [O, multiFactorImplicitObj]
    have hlin : (∑ i : Fin N, beta i * (pi i + delta i)) - (∑ i : Fin N, beta i * pi i) =
        ∑ i : Fin N, beta i * delta i := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    have hquad_gamma :
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
          Gamma i j * (pi i + delta i) * (pi j + delta j)) -
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) =
        (∑ i : Fin N, (∑ j : Fin N, Gamma i j * pi j) * delta i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * delta i * delta j) := by
      have hexp : ∀ i j : Fin N,
          Gamma i j * (pi i + delta i) * (pi j + delta j) - Gamma i j * pi i * pi j =
            (Gamma i j * pi j * delta i + Gamma i j * pi i * delta j) +
              Gamma i j * delta i * delta j := fun _ _ => by ring
      have hsub :
          (∑ i : Fin N, ∑ j : Fin N, Gamma i j * (pi i + delta i) * (pi j + delta j)) -
          (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) =
          ∑ i : Fin N, ∑ j : Fin N,
            ((Gamma i j * pi j * delta i + Gamma i j * pi i * delta j) +
              Gamma i j * delta i * delta j) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => hexp i j)
      have hcross_sym :
          (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * delta j) =
            ∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi j * delta i := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [hSym j i]
      have hpull : (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi j * delta i) =
          ∑ i : Fin N, (∑ j : Fin N, Gamma i j * pi j) * delta i := by
        refine Finset.sum_congr rfl (fun i _ => (Finset.sum_mul _ _ _).symm)
      have h1 : (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (pi i + delta i) * (pi j + delta j)) -
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) =
          (1 / 2 : ℝ) * ((∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (pi i + delta i) * (pi j + delta j)) -
            (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j)) := by ring
      rw [h1, hsub]
      simp_rw [Finset.sum_add_distrib]
      rw [hcross_sym, hpull]
      ring
    have hdiag_l2 :
        (∑ i : Fin N, ((pi i + delta i) - p0 i) ^ 2) - (∑ i : Fin N, (pi i - p0 i) ^ 2) =
          (∑ i : Fin N, 2 * (pi i - p0 i) * delta i) + (∑ i : Fin N, (delta i) ^ 2) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    have hgrp_l2 :
        (∑ d : Fin D,
          (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), ((pi i + delta i) - p0 i)) ^ 2) -
        (∑ d : Fin D,
          (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) ^ 2) =
        (∑ i : Fin N,
          2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), (pi j - p0 j)) *
            delta i) +
        (∑ i : Fin N, ∑ j : Fin N,
          (if factorOf i = factorOf j then (1 : ℝ) else 0) * delta i * delta j) := by
      have hstep1 :
          (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), ((pi i + delta i) - p0 i)) ^ 2) -
          (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) ^ 2) =
          (∑ d : Fin D,
            2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = d), (pi j - p0 j)) *
              (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i)) +
          (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) ^ 2) := by
        rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun d _ => ?_)
        have hsplit_d :
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), ((pi i + delta i) - p0 i)) =
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) +
              (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun i _ => by ring)
        rw [hsplit_d]
        ring
      have hfiber_lin :
          (∑ d : Fin D,
            2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = d), (pi j - p0 j)) *
              (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i)) =
          ∑ i : Fin N,
            2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), (pi j - p0 j)) *
              delta i := by
        have hpush : ∀ d : Fin D,
            2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = d), (pi j - p0 j)) *
              (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) =
            ∑ i ∈ Finset.univ.filter (fun k => factorOf k = d),
              2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), (pi j - p0 j)) *
                delta i := by
          intro d
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun i hi => ?_)
          have hd : factorOf i = d := (Finset.mem_filter.mp hi).2
          rw [hd]
        simp_rw [hpush]
        exact Finset.sum_fiberwise_of_maps_to (fun _ _ => Finset.mem_univ _) _
      have hfiber_quad :
          (∑ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) ^ 2) =
          ∑ i : Fin N, ∑ j : Fin N,
            (if factorOf i = factorOf j then (1 : ℝ) else 0) * delta i * delta j := by
        have hsq_d : ∀ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) ^ 2 =
            ∑ i ∈ Finset.univ.filter (fun k => factorOf k = d),
              (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), delta j) * delta i := by
          intro d
          rw [sq, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun i hi => ?_)
          have hd : factorOf i = d := (Finset.mem_filter.mp hi).2
          rw [hd, mul_comm]
        simp_rw [hsq_d]
        rw [Finset.sum_fiberwise_of_maps_to (fun _ _ => Finset.mem_univ _) _]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.sum_mul, Finset.sum_filter]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hfj : factorOf j = factorOf i
        · simp [hfj]; ring
        · have hne : factorOf i ≠ factorOf j := fun h => hfj h.symm
          simp [hfj, hne]
      rw [hstep1, hfiber_lin, hfiber_quad]
    have hgrad_match : ∀ i : Fin N,
        (∑ j : Fin N, C i j * pi j) - B i =
          beta i + (∑ j : Fin N, Gamma i j * pi j) - 2 * lam * (pi i - p0 i) -
            2 * lam * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i),
              (pi j - p0 j)) := by
      intro i
      simp_rw [hC_decomp i, hB_decomp i, sub_mul, Finset.sum_sub_distrib]
      have h1 : (∑ j : Fin N, (if i = j then 2 * lam else 0) * pi j) = 2 * lam * pi i := by
        simp
      have h2 : (∑ j : Fin N, (if factorOf i = factorOf j then 2 * lam else 0) * pi j) =
          2 * lam * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), pi j) := by
        rw [Finset.mul_sum, Finset.sum_filter]
        refine Finset.sum_congr rfl (fun j _ => ?_)
        by_cases hfj : factorOf j = factorOf i
        · simp [hfj]
        · have hne : factorOf i ≠ factorOf j := fun h => hfj h.symm
          simp [hfj, hne]
      rw [h1, h2]
      ring
    have hhess_match :
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, C i j * delta i * delta j) =
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * delta i * delta j) -
          lam * (∑ i : Fin N, (delta i) ^ 2) -
          lam * (∑ i : Fin N, ∑ j : Fin N,
            (if factorOf i = factorOf j then (1 : ℝ) else 0) * delta i * delta j) := by
      have hpt : ∀ i j : Fin N,
          C i j * delta i * delta j =
            Gamma i j * delta i * delta j -
            (if i = j then 2 * lam * delta i * delta j else 0) -
            (2 * lam) * ((if factorOf i = factorOf j then (1 : ℝ) else 0) * delta i * delta j) := by
        intro i j
        rw [hC_decomp i j]
        split_ifs <;> ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hdiag_sum :
          (∑ i : Fin N, ∑ j : Fin N, (if i = j then 2 * lam * delta i * delta j else 0)) =
            (2 * lam) * (∑ i : Fin N, (delta i) ^ 2) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        simp [sq]
        ring
      rw [hdiag_sum]
      ring
    have hlhs_comb :
        (beta0 + (∑ i : Fin N, beta i * (pi i + delta i)) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (pi i + delta i) * (pi j + delta j)) -
          lam * (∑ i : Fin N, ((pi i + delta i) - p0 i) ^ 2) -
          lam * (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), ((pi i + delta i) - p0 i)) ^ 2)) -
        (beta0 + (∑ i : Fin N, beta i * pi i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) -
          lam * (∑ i : Fin N, (pi i - p0 i) ^ 2) -
          lam * (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) ^ 2)) =
        ((∑ i : Fin N, beta i * (pi i + delta i)) - (∑ i : Fin N, beta i * pi i)) +
        ((1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (pi i + delta i) * (pi j + delta j)) -
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j)) -
        lam * ((∑ i : Fin N, ((pi i + delta i) - p0 i) ^ 2) -
          (∑ i : Fin N, (pi i - p0 i) ^ 2)) -
        lam * ((∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), ((pi i + delta i) - p0 i)) ^ 2) -
          (∑ d : Fin D,
            (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - p0 i)) ^ 2)) := by
      ring
    rw [hlhs_comb, hlin, hquad_gamma, hdiag_l2, hgrp_l2, hhess_match]
    simp_rw [hgrad_match]
    have hlin_merge :
        (∑ i : Fin N,
          (beta i + (∑ j : Fin N, Gamma i j * pi j) - 2 * lam * (pi i - p0 i) -
            2 * lam * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i),
              (pi j - p0 j))) * delta i) =
        (∑ i : Fin N, beta i * delta i) +
        (∑ i : Fin N, (∑ j : Fin N, Gamma i j * pi j) * delta i) -
        lam * (∑ i : Fin N, 2 * (pi i - p0 i) * delta i) -
        lam * (∑ i : Fin N,
          2 * (∑ j ∈ Finset.univ.filter (fun k => factorOf k = factorOf i), (pi j - p0 j)) *
            delta i) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib,
          ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [hlin_merge]
    ring
  refine ⟨htaylor, ?_, ?_⟩
  · intro pi
    constructor
    · intro hdir i
      have hi := hdir (fun k => if k = i then 1 else 0)
      simp at hi
      linarith
    · intro hsol delta
      simp [hsol]
  · intro piStar hsol hnsd pi
    have hstep := htaylor piStar (fun i => pi i - piStar i)
    have hadd : (fun i : Fin N => piStar i + (pi i - piStar i)) = pi := by
      funext i; ring
    rw [hadd] at hstep
    simp only [hsol, sub_self, zero_mul, Finset.sum_const_zero, zero_add] at hstep
    have hq := hnsd (fun i => pi i - piStar i)
    linarith

/-- `a2FullSimplex` + `LabelSmoothingFxn` (`two_step_master.R` lines 1356, 1369-1380):
maps unconstrained `m`-vector logits `a` (with baseline holdout logit `0`, `exp(0) = 1`, appended
LAST at `Fin.last m`, matching `# assumes holdout category is LAST`) to
`(1 - ε) * softmax([a, 0]) + ε / (m + 1)`. -/
noncomputable def a2FullSimplex {m : Nat} (a : Fin m → ℝ) (eps : ℝ) (k : Fin (m + 1)) : ℝ :=
  let raw : ℝ := Fin.snoc (α := fun _ => ℝ) (fun j : Fin m => Real.exp (a j)) (1 : ℝ) k
  let denom := (∑ j : Fin m, Real.exp (a j)) + (1 : ℝ)
  (1 - eps) * (raw / denom) + eps / ((m + 1 : Nat) : ℝ)

/-- Every `a2FullSimplex` output lies in `Δ°` and satisfies the uniform exploration floor
`ε / (m + 1) < π_k` across ALL `m + 1` categories (including the trailing holdout category). -/
theorem a2FullSimplex_isStrictSimplex_and_uniform_floor {m : Nat}
    (a : Fin m → ℝ) {eps : ℝ} (heps0 : 0 < eps) (heps1 : eps < 1) :
    IsStrictSimplex (a2FullSimplex a eps) ∧
    ∀ k : Fin (m + 1), eps / ((m + 1 : Nat) : ℝ) < a2FullSimplex a eps k := by
  have hdenom : 0 < (∑ j : Fin m, Real.exp (a j)) + (1 : ℝ) := by
    have hsum_nn : 0 ≤ ∑ j : Fin m, Real.exp (a j) :=
      Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos _))
    linarith
  have hraw_pos : ∀ k : Fin (m + 1),
      0 < Fin.snoc (α := fun _ => ℝ) (fun j : Fin m => Real.exp (a j)) (1 : ℝ) k := by
    intro k
    refine Fin.lastCases ?_ ?_ k
    · simp only [Fin.snoc_last]; norm_num
    · intro j; simp only [Fin.snoc_castSucc]; exact Real.exp_pos (a j)
  have hfloor : ∀ k : Fin (m + 1), eps / ((m + 1 : Nat) : ℝ) < a2FullSimplex a eps k := by
    intro k
    unfold a2FullSimplex
    have hterm : 0 < (1 - eps) *
        (Fin.snoc (α := fun _ => ℝ) (fun j : Fin m => Real.exp (a j)) (1 : ℝ) k /
          ((∑ j : Fin m, Real.exp (a j)) + (1 : ℝ))) :=
      mul_pos (by linarith) (div_pos (hraw_pos k) hdenom)
    linarith
  have hm1_pos : (0 : ℝ) < ((m + 1 : Nat) : ℝ) := by positivity
  refine ⟨⟨fun k => lt_trans (div_pos heps0 hm1_pos) (hfloor k), ?_⟩, hfloor⟩
  unfold a2FullSimplex
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, Fin.sum_univ_castSucc]
  simp only [Fin.snoc_castSucc, Fin.snoc_last, Finset.sum_const, Finset.card_univ,
             Fintype.card_fin, nsmul_eq_mul]
  rw [div_self (ne_of_gt hdenom)]
  field_simp [ne_of_gt hm1_pos]
  ring

/-- Asymmetric non-zero logit holdout-position witness for `a2FullSimplex`
(`two_step_master.R` lines 1369-1380): at `a = ![log 3]`, explicit category `0` receives unsmoothed
weight `3/4` while the trailing holdout category `Fin.last 1` receives `1/4` (and for general `ε`,
`π_0 - π_1 = (1 - ε) / 2`). -/
theorem a2FullSimplex_asymmetric_holdout_last :
    let a : Fin 1 → ℝ := ![Real.log 3]
    a2FullSimplex a 0 0 = 3 / 4 ∧
    a2FullSimplex a 0 (Fin.last 1) = 1 / 4 ∧
    ∀ eps : ℝ, a2FullSimplex a eps 0 - a2FullSimplex a eps (Fin.last 1) = (1 - eps) / 2 := by
  intro a
  have hexp3 : Real.exp (a 0) = 3 := by
    dsimp [a]
    exact Real.exp_log (by norm_num)
  have hc0 : (0 : Fin 2) = (0 : Fin 1).castSucc := rfl
  have h0 : ∀ eps : ℝ, a2FullSimplex a eps 0 = (1 - eps) * (3 / 4) + eps / 2 := by
    intro eps
    rw [hc0]
    unfold a2FullSimplex
    rw [Fin.snoc_castSucc, Fin.sum_univ_one, hexp3]
    push_cast
    ring
  have h1 : ∀ eps : ℝ, a2FullSimplex a eps (Fin.last 1) = (1 - eps) * (1 / 4) + eps / 2 := by
    intro eps
    unfold a2FullSimplex
    rw [Fin.snoc_last, Fin.sum_univ_one, hexp3]
    push_cast
    ring
  refine ⟨by rw [h0 0]; norm_num, by rw [h1 0]; norm_num, fun eps => by rw [h0 eps, h1 eps]; ring⟩

/-- `a2Simplex` + `getPrettyPi` in `Implicit` mode (`two_step_master.R` lines 1358-1368):
applies `LabelSmoothingFxn` to the `(m)`-vector of non-holdout probabilities BEFORE appending
the implied holdout probability `1 - ∑_{j < m} π̃_j`. -/
noncomputable def a2ImplicitSimplex {m : Nat} (a : Fin m → ℝ) (eps : ℝ) : Fin (m + 1) → ℝ :=
  let denom := (1 : ℝ) + ∑ j : Fin m, Real.exp (a j)
  let nonHoldout : Fin m → ℝ := fun j =>
    (1 - eps) * (Real.exp (a j) / denom) + eps / (m : ℝ)
  Fin.snoc nonHoldout (1 - ∑ j : Fin m, nonHoldout j)

/-- Even though `a2Simplex` smooths only the `m`-prefix, for `m ≥ 1` and `ε ∈ (0, 1)` the
resulting `(m+1)`-vector still lies in the strict probability simplex `Δ°`. -/
theorem a2ImplicitSimplex_isStrictSimplex {m : Nat} [NeZero m]
    (a : Fin m → ℝ) {eps : ℝ} (heps0 : 0 < eps) (heps1 : eps < 1) :
    IsStrictSimplex (a2ImplicitSimplex a eps) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (NeZero.pos m)
  have hdenom : 0 < (1 : ℝ) + ∑ j : Fin m, Real.exp (a j) := by
    have hsum_nn : 0 ≤ ∑ j : Fin m, Real.exp (a j) :=
      Finset.sum_nonneg (fun j _ => le_of_lt (Real.exp_pos _))
    linarith
  set nonHoldout : Fin m → ℝ := fun j =>
    (1 - eps) * (Real.exp (a j) / ((1 : ℝ) + ∑ i : Fin m, Real.exp (a i))) + eps / (m : ℝ)
  have hsum_nh : ∑ j : Fin m, nonHoldout j =
      (1 - eps) * ((∑ j : Fin m, Real.exp (a j)) / ((1 : ℝ) + ∑ i : Fin m, Real.exp (a i))) +
        eps := by
    simp only [nonHoldout, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div,
               Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hm_pos]
  have holdout_eq : 1 - (∑ j : Fin m, nonHoldout j) =
      (1 - eps) / ((1 : ℝ) + ∑ i : Fin m, Real.exp (a i)) := by
    rw [hsum_nh]
    field_simp [ne_of_gt hdenom]
    ring
  refine ⟨?_, ?_⟩
  · intro k
    unfold a2ImplicitSimplex
    refine Fin.lastCases ?_ ?_ k
    · simp only [Fin.snoc_last]
      rw [holdout_eq]
      exact div_pos (by linarith) hdenom
    · intro j
      simp only [Fin.snoc_castSucc]
      exact add_pos (mul_pos (by linarith) (div_pos (Real.exp_pos _) hdenom))
        (div_pos heps0 hm_pos)
  · unfold a2ImplicitSimplex
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.snoc_castSucc, Fin.snoc_last]
    ring

/-- Shift-stabilized softmax `a2FullSimplex` (`two_step_master.R` lines 1358-1402):
subtracts shift `M` (e.g., `max(0, max_j a_j)` inside `jax.nn.softmax([a, 0])`) from all explicit
logits and the trailing `0` holdout logit before exponentiating. -/
noncomputable def stabilizedSoftmaxFullSimplex {m : Nat} (a : Fin m → ℝ) (shift eps : ℝ)
    (k : Fin (m + 1)) : ℝ :=
  let raw : ℝ := Fin.snoc (α := fun _ => ℝ)
    (fun j : Fin m => Real.exp (a j - shift)) (Real.exp (-shift)) k
  let denom := (∑ j : Fin m, Real.exp (a j - shift)) + Real.exp (-shift)
  (1 - eps) * (raw / denom) + eps / ((m + 1 : Nat) : ℝ)

/-- Soundness & Overflow-Freedom of Stabilized Softmax Simplex Maps (`two_step_master.R`):
1. For every real shift `M ∈ ℝ`, `stabilizedSoftmaxFullSimplex a M eps = a2FullSimplex a eps`
   identically across all `m + 1` categories.
2. Whenever `0 ≤ M` and `∀ j, a j ≤ M` (such as `M = max(0, max_j a_j)`), every exponentiated
   term satisfies `exp(a_j - M) ≤ 1` and `exp(-M) ≤ 1`, preventing floating-point `exp` overflow
   for arbitrarily large logits in `float16` / `float32` / `float64`. -/
theorem stabilizedSoftmaxSimplex_shift_invariant_eq_a2FullSimplex {m : Nat}
    (a : Fin m → ℝ) (shift eps : ℝ) :
    stabilizedSoftmaxFullSimplex a shift eps = a2FullSimplex a eps ∧
    ((0 ≤ shift ∧ ∀ j : Fin m, a j ≤ shift) →
      Real.exp (-shift) ≤ 1 ∧ ∀ j : Fin m, Real.exp (a j - shift) ≤ 1) := by
  constructor
  · funext k
    unfold stabilizedSoftmaxFullSimplex a2FullSimplex
    dsimp only
    have hfac_sum : (∑ j : Fin m, Real.exp (a j - shift)) + Real.exp (-shift) =
        Real.exp (-shift) * ((∑ j : Fin m, Real.exp (a j)) + (1 : ℝ)) := by
      have hpt : ∀ j : Fin m, Real.exp (a j - shift) = Real.exp (-shift) * Real.exp (a j) := by
        intro j
        have harg : a j - shift = -shift + a j := by ring
        rw [harg, Real.exp_add]
      simp_rw [hpt, ← Finset.mul_sum]
      ring
    have hfac_raw :
        Fin.snoc (α := fun _ => ℝ)
          (fun j : Fin m => Real.exp (a j - shift)) (Real.exp (-shift)) k =
        Real.exp (-shift) *
          Fin.snoc (α := fun _ => ℝ) (fun j : Fin m => Real.exp (a j)) (1 : ℝ) k := by
      refine Fin.lastCases ?_ ?_ k
      · simp only [Fin.snoc_last]; ring
      · intro j
        simp only [Fin.snoc_castSucc]
        have harg : a j - shift = -shift + a j := by ring
        rw [harg, Real.exp_add]
    rw [hfac_raw, hfac_sum, mul_div_mul_left _ _ (ne_of_gt (Real.exp_pos (-shift)))]
  · rintro ⟨h0, ha⟩
    refine ⟨Real.exp_le_one_iff.mpr (by linarith), fun j => ?_⟩
    exact Real.exp_le_one_iff.mpr (by linarith [ha j])

/-- Full-simplex multi-factor two-way interaction quadratic objective (`ParameterizationType == "Full"`
in `two_step_optimize_exact_solution.R` & `two_step_master.R`) over `N` explicit levels across `D`
factors. -/
noncomputable def multiFactorFullObj {N : Nat}
    (beta0 : ℝ) (beta p0 : Fin N → ℝ) (Gamma : Fin N → Fin N → ℝ) (lam : ℝ)
    (pi : Fin N → ℝ) : ℝ :=
  beta0 + (∑ i : Fin N, beta i * pi i) +
    (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * pi i * pi j) -
    lam * (∑ i : Fin N, (pi i - p0 i) ^ 2)

/-- Hessian matrix `H = Γ - 2 λ I` constructed inside `generate_ExactSolExplicit`
(`strategize/R/two_step_optimize_exact_solution.R` lines 163-204). -/
def multiFactorFullH {N : Nat} (Gamma : Fin N → Fin N → ℝ) (lam : ℝ) (i j : Fin N) : ℝ :=
  Gamma i j - if i = j then 2 * lam else 0

/-- Soundness of Repaired 2c (`generate_ExactSolExplicit` equality-constrained KKT solver in
`two_step_optimize_exact_solution.R` + tangent-space curvature guard in `two_step_master.R`):
1. *Exact KKT Tangent-Space Identity*: For symmetric `Γ`, if `(π*, μ*)` satisfies KKT stationarity
   `H π* + Aᵀ μ* = -β - 2 λ p0` and per-factor normalization `∀ d, ∑_{factor(i)=d} π*_i = 1`, then
   for every per-factor normalized `π` (`∀ d, ∑_{factor(i)=d} π_i = 1`),
   `O_full(π) - O_full(π*) = (1/2) ∑_{i,j} H_{i,j} (π_i - π*_i)(π_j - π*_j)`.
2. *Global Optimality under Tangent-Space Concavity*: Whenever `H` is negative semidefinite on
   `ker(A) = {δ | ∀ d, ∑_{factor(i)=d} δ_i = 0}`, `O_full(π) ≤ O_full(π*)` for all per-factor
   normalized `π` (hence across the entire product of probability simplices `∏_d Δ_{L_d - 1}`).
3. *Uncentered-`β` Repair (`Γ = 0`)*: On a single factor (`∑ p0_i = 1`, `λ ≠ 0`),
   `(π* = affineSimplexL2Sol p0 β λ, μ* = -meanVec β)` satisfies `∑ π*_i = 1` and
   `-2 λ π*_i + μ* = -β_i - 2 λ p0_i` for every (even uncentered) `β`. -/
theorem fullKKT_proposition1_feasibility_and_tangent_concavity_optimality {N D n : Nat} [NeZero n]
    (factorOf : Fin N → Fin D) (beta0 : ℝ) (beta p0 : Fin N → ℝ)
    (Gamma : Fin N → Fin N → ℝ) (lam : ℝ)
    (hSym : ∀ i j : Fin N, Gamma i j = Gamma j i)
    {p0Single betaSingle : Fin n → ℝ} (hp0Single : ∑ k : Fin n, p0Single k = 1)
    {lamSingle : ℝ} (hlamSingle : lamSingle ≠ 0) :
    let O := multiFactorFullObj beta0 beta p0 Gamma lam
    let H := multiFactorFullH Gamma lam
    (∀ (piStar : Fin N → ℝ) (muStar : Fin D → ℝ),
      (∀ i : Fin N,
        (∑ j : Fin N, H i j * piStar j) + muStar (factorOf i) = -beta i - 2 * lam * p0 i) →
      (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), piStar i) = 1) →
      ∀ pi : Fin N → ℝ,
        (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), pi i) = 1) →
        O pi - O piStar =
          (1 / 2 : ℝ) *
            ∑ i : Fin N, ∑ j : Fin N, H i j * (pi i - piStar i) * (pi j - piStar j)) ∧
    (∀ (piStar : Fin N → ℝ) (muStar : Fin D → ℝ),
      (∀ i : Fin N,
        (∑ j : Fin N, H i j * piStar j) + muStar (factorOf i) = -beta i - 2 * lam * p0 i) →
      (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), piStar i) = 1) →
      (∀ delta : Fin N → ℝ,
        (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) = 0) →
        ∑ i : Fin N, ∑ j : Fin N, H i j * delta i * delta j ≤ 0) →
      ∀ pi : Fin N → ℝ,
        (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), pi i) = 1) →
        O pi ≤ O piStar) ∧
    ((∑ k : Fin n, affineSimplexL2Sol p0Single betaSingle lamSingle k = 1) ∧
      ∀ k : Fin n,
        -2 * lamSingle * affineSimplexL2Sol p0Single betaSingle lamSingle k +
          (-meanVec betaSingle) =
        -betaSingle k - 2 * lamSingle * p0Single k) := by
  intro O H
  have hQuadId : ∀ (piStar : Fin N → ℝ) (muStar : Fin D → ℝ),
      (∀ i : Fin N,
        (∑ j : Fin N, H i j * piStar j) + muStar (factorOf i) = -beta i - 2 * lam * p0 i) →
      (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), piStar i) = 1) →
      ∀ pi : Fin N → ℝ,
        (∀ d : Fin D, (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), pi i) = 1) →
        O pi - O piStar =
          (1 / 2 : ℝ) *
            ∑ i : Fin N, ∑ j : Fin N, H i j * (pi i - piStar i) * (pi j - piStar j) := by
    intro piStar muStar hStat hSumStar pi hSumPi
    set delta : Fin N → ℝ := fun i => pi i - piStar i
    have hpi_eq : pi = fun i => piStar i + delta i := by
      funext i; dsimp [delta]; ring
    have hdelta_zero : ∀ d : Fin D,
        (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), delta i) = 0 := by
      intro d
      dsimp [delta]
      rw [Finset.sum_sub_distrib, hSumPi d, hSumStar d, sub_self]
    have hmu_orth : (∑ i : Fin N, muStar (factorOf i) * delta i) = 0 := by
      rw [← Finset.sum_fiberwise_of_maps_to (g := factorOf) (fun _ _ => Finset.mem_univ _)]
      apply Finset.sum_eq_zero
      intro d _
      have hconst : ∀ i ∈ Finset.univ.filter (fun k : Fin N => factorOf k = d),
          muStar (factorOf i) * delta i = muStar d * delta i := by
        intro i hi
        rw [(Finset.mem_filter.mp hi).2]
      rw [Finset.sum_congr rfl hconst, ← Finset.mul_sum, hdelta_zero d, mul_zero]
    have hbeta_sub : ∀ i : Fin N,
        beta i = -2 * lam * p0 i - (∑ j : Fin N, H i j * piStar j) - muStar (factorOf i) := by
      intro i
      linarith [hStat i]
    have hH_piStar : ∀ i : Fin N,
        ∑ j : Fin N, H i j * piStar j =
          (∑ j : Fin N, Gamma i j * piStar j) - 2 * lam * piStar i := by
      intro i
      dsimp only [H, multiFactorFullH]
      simp_rw [sub_mul, Finset.sum_sub_distrib]
      have hdiag : (∑ j : Fin N, (if i = j then 2 * lam else 0) * piStar j) =
          2 * lam * piStar i := by simp
      rw [hdiag]
    change O pi - O piStar =
      (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, H i j * delta i * delta j
    rw [hpi_eq]
    dsimp only [O, multiFactorFullObj]
    have hlin : (∑ i : Fin N, beta i * (piStar i + delta i)) -
        (∑ i : Fin N, beta i * piStar i) = ∑ i : Fin N, beta i * delta i := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    have hgamma_diff :
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
          Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j) =
        (∑ i : Fin N, (∑ j : Fin N, Gamma i j * piStar j) * delta i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * delta i * delta j) := by
      have hexp : ∀ i j : Fin N,
          Gamma i j * (piStar i + delta i) * (piStar j + delta j) -
            Gamma i j * piStar i * piStar j =
          (Gamma i j * piStar j * delta i + Gamma i j * piStar i * delta j) +
            Gamma i j * delta i * delta j := fun _ _ => by ring
      have hsub :
          (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
          (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j) =
          ∑ i : Fin N, ∑ j : Fin N,
            ((Gamma i j * piStar j * delta i + Gamma i j * piStar i * delta j) +
              Gamma i j * delta i * delta j) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun j _ => hexp i j)
      have hcross :
          (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * delta j) =
            ∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar j * delta i := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [hSym j i]
      have hpull : (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar j * delta i) =
          ∑ i : Fin N, (∑ j : Fin N, Gamma i j * piStar j) * delta i :=
        Finset.sum_congr rfl (fun i _ => (Finset.sum_mul _ _ _).symm)
      have hhalf :
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j) =
          (1 / 2 : ℝ) * ((∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
            (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j)) := by ring
      rw [hhalf, hsub]
      simp_rw [Finset.sum_add_distrib]
      rw [hcross, hpull]
      ring
    have hl2_diff :
        (∑ i : Fin N, ((piStar i + delta i) - p0 i) ^ 2) -
          (∑ i : Fin N, (piStar i - p0 i) ^ 2) =
        (∑ i : Fin N, 2 * (piStar i - p0 i) * delta i) + (∑ i : Fin N, (delta i) ^ 2) := by
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun i _ => by ring)
    have hH_quad :
        (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, H i j * delta i * delta j) =
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * delta i * delta j) -
            lam * (∑ i : Fin N, (delta i) ^ 2) := by
      have hpt : ∀ i j : Fin N,
          H i j * delta i * delta j =
            Gamma i j * delta i * delta j -
              if i = j then 2 * lam * delta i * delta j else 0 := by
        intro i j
        dsimp only [H, multiFactorFullH]
        split_ifs <;> ring
      simp_rw [hpt, Finset.sum_sub_distrib]
      have hdiag_d :
          (∑ i : Fin N, ∑ j : Fin N, (if i = j then 2 * lam * delta i * delta j else 0)) =
            2 * lam * (∑ i : Fin N, (delta i) ^ 2) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => by simp [sq]; ring)
      rw [hdiag_d]
      ring
    have hfirst_order_cancel :
        (∑ i : Fin N, beta i * delta i) +
        (∑ i : Fin N, (∑ j : Fin N, Gamma i j * piStar j) * delta i) -
        lam * (∑ i : Fin N, 2 * (piStar i - p0 i) * delta i) = 0 := by
      have hpt_lin : ∀ i : Fin N,
          beta i * delta i + (∑ j : Fin N, Gamma i j * piStar j) * delta i -
            lam * (2 * (piStar i - p0 i) * delta i) =
          -(muStar (factorOf i) * delta i) := by
        intro i
        rw [hbeta_sub i, hH_piStar i]
        ring
      have hcomb :
          (∑ i : Fin N, beta i * delta i) +
          (∑ i : Fin N, (∑ j : Fin N, Gamma i j * piStar j) * delta i) -
          lam * (∑ i : Fin N, 2 * (piStar i - p0 i) * delta i) =
          ∑ i : Fin N,
            (beta i * delta i + (∑ j : Fin N, Gamma i j * piStar j) * delta i -
              lam * (2 * (piStar i - p0 i) * delta i)) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      rw [hcomb, Finset.sum_congr rfl (fun i _ => hpt_lin i), Finset.sum_neg_distrib,
          hmu_orth, neg_zero]
    have hrearr :
        (beta0 + (∑ i : Fin N, beta i * (piStar i + delta i)) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
          lam * (∑ i : Fin N, ((piStar i + delta i) - p0 i) ^ 2)) -
        (beta0 + (∑ i : Fin N, beta i * piStar i) +
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j) -
          lam * (∑ i : Fin N, (piStar i - p0 i) ^ 2)) =
        ((∑ i : Fin N, beta i * (piStar i + delta i)) - (∑ i : Fin N, beta i * piStar i)) +
        ((1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N,
            Gamma i j * (piStar i + delta i) * (piStar j + delta j)) -
          (1 / 2 : ℝ) * (∑ i : Fin N, ∑ j : Fin N, Gamma i j * piStar i * piStar j)) -
        lam * ((∑ i : Fin N, ((piStar i + delta i) - p0 i) ^ 2) -
          (∑ i : Fin N, (piStar i - p0 i) ^ 2)) := by ring
    rw [hrearr, hlin, hgamma_diff, hl2_diff]
    linarith [hH_quad, hfirst_order_cancel]
  refine ⟨hQuadId, ?_, ?_⟩
  · intro piStar muStar hStat hSumStar hCurv pi hSumPi
    have hid := hQuadId piStar muStar hStat hSumStar pi hSumPi
    have hker : ∀ d : Fin D,
        (∑ i ∈ Finset.univ.filter (fun k => factorOf k = d), (pi i - piStar i)) = 0 := by
      intro d
      rw [Finset.sum_sub_distrib, hSumPi d, hSumStar d, sub_self]
    have hnsd := hCurv (fun i => pi i - piStar i) hker
    linarith
  · refine ⟨affineSimplexL2Sol_sum_one hp0Single betaSingle lamSingle, fun k => ?_⟩
    unfold affineSimplexL2Sol
    field_simp [hlamSingle]
    ring

/-- Regression-Guard Counterexample 1D (Feasible interior KKT saddle point under indefinite
cross-factor interaction `Γ` without tangent-space curvature guard in `two_step_master.R`):
For two binary factors (`N = 4, D = 2`), uniform baselines `p0 = (1/2, 1/2, 1/2, 1/2)`, zero main
effects `β = 0`, `λ = 1`, and cross-factor interaction block `G = 2 * [[1, -1], [-1, 1]]`,
`π* = (1/2, 1/2, 1/2, 1/2)` with `μ* = (0, 0)` satisfies KKT stationarity, per-factor sums equal
to `1`, and strict interior `(0, 1)^4` membership; yet tangent direction
`δ = (1/2, -1/2, 1/2, -1/2) ∈ ker(A)` has positive quadratic curvature `δᵀ H δ = 2 > 0`, and
feasible corner `π_corner = (1, 0, 1, 0)` improves the penalized objective by `+1`. -/
theorem fullKKT_indefinite_interaction_saddle_suboptimal_counterexample :
    let factorOf : Fin 4 → Fin 2 := ![0, 0, 1, 1]
    let p0 : Fin 4 → ℝ := fun _ => 1 / 2
    let beta : Fin 4 → ℝ := fun _ => 0
    let Gamma : Fin 4 → Fin 4 → ℝ :=
      ![![0, 0, 2, -2], ![0, 0, -2, 2], ![2, -2, 0, 0], ![-2, 2, 0, 0]]
    let H := multiFactorFullH Gamma 1
    let piStar : Fin 4 → ℝ := fun _ => 1 / 2
    let muStar : Fin 2 → ℝ := fun _ => 0
    let delta : Fin 4 → ℝ := ![1 / 2, -1 / 2, 1 / 2, -1 / 2]
    let piCorner : Fin 4 → ℝ := ![1, 0, 1, 0]
    (∀ i : Fin 4, (∑ j : Fin 4, H i j * piStar j) + muStar (factorOf i) = -beta i - 2 * 1 * p0 i) ∧
    (∀ i : Fin 4, 0 < piStar i ∧ piStar i < 1) ∧
    (∑ i : Fin 4, ∑ j : Fin 4, H i j * delta i * delta j = 2) ∧
    (multiFactorFullObj 0 beta p0 Gamma 1 piCorner -
      multiFactorFullObj 0 beta p0 Gamma 1 piStar = 1) := by
  intro factorOf p0 beta Gamma H piStar muStar delta piCorner
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i <;> {
      rw [Fin.sum_univ_four]
      dsimp [H, multiFactorFullH, Gamma, piStar, muStar, factorOf, beta, p0]
      norm_num
    }
  · intro i; dsimp [piStar]; norm_num
  · simp only [Fin.sum_univ_four]
    dsimp [H, multiFactorFullH, Gamma, delta]
    norm_num
  · unfold multiFactorFullObj
    simp only [Fin.sum_univ_four]
    dsimp [beta, p0, Gamma, piCorner, piStar]
    norm_num

/-- Regression-Guard Counterexample 1A (Legacy unpatched `ParameterizationType == "Full"`
unconstrained linear solve in `two_step_optimize_exact_solution.R` before equality-constrained
KKT repair):
In legacy `Full` mode without a per-factor simplex Lagrange dual, `C = -2 λ I` and
`b = -β - 2 λ p0` gave `π_i = p0_i + β_i / (2 λ)`, violating `∑_i π_i = 1` whenever `∑_i β_i ≠ 0`
(concrete witness: `p0 = (1/2, 1/2)`, `β = (1, 1)`, `λ = 1` gives `∑ π_i = 2 ≠ 1`). -/
theorem full_unconstrained_exact_violates_simplex_sum_counterexample :
    let p0 : Fin 2 → ℝ := fun _ => 1 / 2
    let beta : Fin 2 → ℝ := fun _ => 1
    let lam : ℝ := 1
    let piFull : Fin 2 → ℝ := fun i => p0 i + beta i / (2 * lam)
    IsProbSimplex p0 ∧ (∑ i : Fin 2, piFull i) = 2 ∧ ¬ IsProbSimplex piFull := by
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨fun _ => by norm_num, ?_⟩
    simp
  · simp
    norm_num
  · intro hprob
    have h2 : (∑ _ : Fin 2, ((1 / 2 : ℝ) + (1 : ℝ) / (2 * 1))) = 1 := hprob.2
    norm_num at h2

/-- Negative-Control Counterexample 1B (Proposition 1 / `Implicit` analytical `L2` solve without
positivity clamping at small `λ`):
Even when `∑_i π*_i = 1` holds identically, for `p0 = (1/2, 1/2)`, `β = (3, 0)`, and `λ = 1`
(violating the interior margin `β̄ - β_1 = 3/2 ≤ 2 λ p0_1 = 1`), the exact analytical solution
produces `π*_1 = -1/4 < 0` and `π*_0 = 5/4 > 1`, violating simplex bounds and necessitating the
`any(pi_star_exact < 0) | any(pi_star_exact > 1)` gradient-ascent fallback in `two_step_master.R`. -/
theorem exact_affine_l2_negative_prob_small_lambda_counterexample :
    let p0 : Fin 2 → ℝ := fun _ => 1 / 2
    let beta : Fin 2 → ℝ := ![3, 0]
    let lam : ℝ := 1
    let piStar := affineSimplexL2Sol p0 beta lam
    (∑ i : Fin 2, piStar i = 1) ∧ piStar 0 = 5 / 4 ∧ piStar 1 = -1 / 4 ∧
      ¬ IsProbSimplex piStar := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact affineSimplexL2Sol_sum_one (by simp) ![3, 0] 1
  · simp [affineSimplexL2Sol, meanVec, Fin.sum_univ_two]
    norm_num
  · simp [affineSimplexL2Sol, meanVec, Fin.sum_univ_two]
    norm_num
  · intro hprob
    have hnn : 0 ≤ affineSimplexL2Sol (fun _ : Fin 2 => (1 / 2 : ℝ)) ![3, 0] 1 1 := hprob.1 1
    simp [affineSimplexL2Sol, meanVec, Fin.sum_univ_two] at hnn
    norm_num at hnn

/-- Negative-Control Counterexample 1C (`a2Simplex` holdout-category label-smoothing asymmetry
in `two_step_master.R` line 1363):
For a 3-level factor (`m = 2`) at neutral zero logits `a = (0, 0)` and `ε = 1/100`,
`a2ImplicitSimplex` assigns `0.335` to each explicit category (`k = 0, 1`) and `0.330` to the
implied holdout category (`k = 2`), breaking zero-logit uniformity (unlike `a2FullSimplex`,
which assigns `1/3` to all three categories). -/
theorem a2Simplex_implicit_holdout_asymmetry_counterexample :
    let a0 : Fin 2 → ℝ := fun _ => 0
    let eps : ℝ := 1 / 100
    a2ImplicitSimplex a0 eps 0 = 67 / 200 ∧
    a2ImplicitSimplex a0 eps (Fin.last 2) = 33 / 100 ∧
    a2ImplicitSimplex a0 eps 0 ≠ a2ImplicitSimplex a0 eps (Fin.last 2) ∧
    (∀ k : Fin 3, a2FullSimplex a0 eps k = 1 / 3) := by
  have h0 : a2ImplicitSimplex (fun _ : Fin 2 => (0 : ℝ)) (1 / 100) 0 = 67 / 200 := by
    have hc : (0 : Fin 3) = (0 : Fin 2).castSucc := rfl
    rw [hc]
    unfold a2ImplicitSimplex
    rw [Fin.snoc_castSucc]
    simp
    norm_num
  have h2 : a2ImplicitSimplex (fun _ : Fin 2 => (0 : ℝ)) (1 / 100) (Fin.last 2) = 33 / 100 := by
    unfold a2ImplicitSimplex
    rw [Fin.snoc_last]
    simp
    norm_num
  refine ⟨h0, h2, by linarith, ?_⟩
  intro k
  refine Fin.lastCases ?_ ?_ k
  · unfold a2FullSimplex
    rw [Fin.snoc_last]
    simp
    norm_num
  · intro j
    unfold a2FullSimplex
    rw [Fin.snoc_castSucc]
    simp
    norm_num

/-- Non-Vacuity Witness for Target 1:
Concrete 3-level conjoint attribute (`p0 = (1/2, 1/4, 1/4)`, non-constant utilities
`u = (1, 0, -1/2)`, `λ = 2`) jointly satisfying all hypotheses of both `expTilt` strict
expected-utility improvement AND `affineSimplexL2Sol` interior global optimality. -/
theorem simplex_opt_nonvacuity_witness :
    let p0 : Fin 3 → ℝ := ![1 / 2, 1 / 4, 1 / 4]
    let u : Fin 3 → ℝ := ![1, 0, -1 / 2]
    let lam : ℝ := 2
    IsStrictSimplex p0 ∧
    IsStrictSimplex (expTilt p0 u lam) ∧
    0 < (∑ i : Fin 3, u i * expTilt p0 u lam i) - (∑ i : Fin 3, u i * p0 i) ∧
    IsProbSimplex (affineSimplexL2Sol p0 u lam) := by
  intro p0 u lam
  have hp0 : IsStrictSimplex p0 := by
    refine ⟨?_, ?_⟩
    · intro i; fin_cases i <;> dsimp [p0] <;> norm_num
    · simp [p0, Fin.sum_univ_three]; norm_num
  have hlam : 0 < lam := by norm_num
  have hnonconst : ∃ i j : Fin 3, u i ≠ u j := ⟨0, 1, by simp [u]⟩
  have hmargin : ∀ i : Fin 3, meanVec u - u i ≤ 2 * lam * p0 i := by
    intro i
    fin_cases i <;> {
      simp [meanVec, u, p0, lam, Fin.sum_univ_three]
      norm_num
    }
  refine ⟨hp0, expTilt_isStrictSimplex hp0 u lam,
    (expTilt_strict_expected_gain_over_baseline hp0 u hlam hnonconst).2,
    (affineSimplexL2Sol_global_optimal (strictSimplex_isProbSimplex hp0) u hlam hmargin).1⟩

end StrategizeVerify.SimplexAndExactOptimization
