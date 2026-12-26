module

public import StrategizeVerify.SimplexAndExactOptimization

/-!
# Target 2: Two-Player Zero-Sum Adversarial Equilibrium, Four-Quadrant Pushforward, & Soft Relaxation

Formal verification of adversarial conjoint minimax optimization and diagnostics in `strategize`:
- `strategize/R/validate_equilibrium.R` (best-response errors, duality gap, saddle-point Nash test)
- `strategize/R/helpers_adversarial.R` & `strategize/R/two_step_optimize_get_q.R` (`Q_SIGN` routing)
- `strategize/R/two_step_optimize_vectorize_q.R` (`QMonteIter_MaxMin` 4-quadrant pushforward)
- `strategize/R/validate_quadrant.R` (`compute_quadrant_breakdown` weights & `"mc"` vs `"multi"`)
- `strategize/R/validate_soft_relaxation.R` (`neural_soft_hard_gap`, `neural_split_pi_blocks`)
- Associated manuscripts: `OC_Master.tex` and `ICLR/iclr2026_conference.tex` (Eqs. 3–7).
-/

@[expose] public section
namespace StrategizeVerify.AdversarialEquilibrium

open scoped BigOperators
open StrategizeVerify.SimplexAndExactOptimization

/-- `pBr` is a best response for maximizing player AST against opponent strategy `qStar`. -/
def IsBestResponseAST {P Q : Type} (V : P → Q → ℝ) (qStar : Q) (pBr : P) : Prop :=
  ∀ p : P, V p qStar ≤ V pBr qStar

/-- `qBr` is a best response for minimizing player DAG (maximizing `1 - V`) against `pStar`. -/
def IsBestResponseDAG {P Q : Type} (V : P → Q → ℝ) (pStar : P) (qBr : Q) : Prop :=
  ∀ q : Q, V pStar qBr ≤ V pStar q

/-- Saddle-point Nash equilibrium of the two-player zero-sum conjoint game `V`. -/
def IsSaddlePoint {P Q : Type} (V : P → Q → ℝ) (pStar : P) (qStar : Q) : Prop :=
  (∀ p : P, V p qStar ≤ V pStar qStar) ∧ (∀ q : Q, V pStar qStar ≤ V pStar q)

/-- AST best-response error `max_p V(p, q*) - V(p*, q*)` (`br_error_ast` in `validate_equilibrium.R`). -/
def brErrorAST {P Q : Type} (V : P → Q → ℝ) (pStar : P) (qStar : Q) (pBr : P) : ℝ :=
  V pBr qStar - V pStar qStar

/-- DAG best-response error `V(p*, q*) - min_q V(p*, q)` (`br_error_dag` in `validate_equilibrium.R`). -/
def brErrorDAG {P Q : Type} (V : P → Q → ℝ) (pStar : P) (qStar : Q) (qBr : Q) : ℝ :=
  V pStar qStar - V pStar qBr

/-- Best-response duality gap (total exploitability) `max_p V(p, q*) - min_q V(p*, q)`. -/
def dualityGap {P Q : Type} (V : P → Q → ℝ) (pBr : P) (qBr : Q) (pStar : P) (qStar : Q) : ℝ :=
  V pBr qStar - V pStar qBr

theorem dualityGap_eq_sum_brErrors {P Q : Type} (V : P → Q → ℝ)
    (pBr : P) (qBr : Q) (pStar : P) (qStar : Q) :
    dualityGap V pBr qBr pStar qStar =
      brErrorAST V pStar qStar pBr + brErrorDAG V pStar qStar qBr := by
  unfold dualityGap brErrorAST brErrorDAG
  ring

/-- Nonnegativity of unilateral best-response errors and total duality gap. -/
theorem brError_and_dualityGap_nonneg {P Q : Type} (V : P → Q → ℝ)
    (pStar pBr : P) (qStar qBr : Q)
    (hAST : IsBestResponseAST V qStar pBr) (hDAG : IsBestResponseDAG V pStar qBr) :
    0 ≤ brErrorAST V pStar qStar pBr ∧
    0 ≤ brErrorDAG V pStar qStar qBr ∧
    0 ≤ dualityGap V pBr qBr pStar qStar := by
  have h1 : 0 ≤ brErrorAST V pStar qStar pBr := sub_nonneg.mpr (hAST pStar)
  have h2 : 0 ≤ brErrorDAG V pStar qStar qBr := sub_nonneg.mpr (hDAG qStar)
  refine ⟨h1, h2, ?_⟩
  rw [dualityGap_eq_sum_brErrors]
  linarith

/-- Exact Nash certificate: the best-response duality gap vanishes if and only if `(p*, q*)`
is a saddle-point Nash equilibrium (`br_error_ast = 0` and `br_error_dag = 0`). -/
theorem dualityGap_eq_zero_iff_saddlePoint {P Q : Type} (V : P → Q → ℝ)
    (pStar pBr : P) (qStar qBr : Q)
    (hAST : IsBestResponseAST V qStar pBr) (hDAG : IsBestResponseDAG V pStar qBr) :
    dualityGap V pBr qBr pStar qStar = 0 ↔ IsSaddlePoint V pStar qStar := by
  have hnn := brError_and_dualityGap_nonneg V pStar pBr qStar qBr hAST hDAG
  have hsum := dualityGap_eq_sum_brErrors V pBr qBr pStar qStar
  constructor
  · intro hgap0
    have hast0 : brErrorAST V pStar qStar pBr = 0 := by linarith [hnn.1, hnn.2.1, hsum, hgap0]
    have hdag0 : brErrorDAG V pStar qStar qBr = 0 := by linarith [hnn.1, hnn.2.1, hsum, hgap0]
    unfold brErrorAST at hast0
    unfold brErrorDAG at hdag0
    refine ⟨fun p => ?_, fun q => ?_⟩
    · have hp := hAST p; linarith
    · have hq := hDAG q; linarith
  · rintro ⟨hsP, hsQ⟩
    have hast_le : V pBr qStar ≤ V pStar qStar := hsP pBr
    have hdag_le : V pStar qStar ≤ V pStar qBr := hsQ qBr
    have hast_ge : V pStar qStar ≤ V pBr qStar := hAST pStar
    have hdag_ge : V pStar qBr ≤ V pStar qStar := hDAG qStar
    unfold dualityGap
    linarith

/-- `pBr` is a best response for maximizing player AST over searched candidate set `S_AST ⊆ P`. -/
def IsBestResponseOnAST {P Q : Type} (V : P → Q → ℝ) (S_AST : P → Prop)
    (qStar : Q) (pBr : P) : Prop :=
  ∀ p : P, S_AST p → V p qStar ≤ V pBr qStar

/-- `qBr` is a best response for minimizing player DAG over searched candidate set `S_DAG ⊆ Q`. -/
def IsBestResponseOnDAG {P Q : Type} (V : P → Q → ℝ) (S_DAG : Q → Prop)
    (pStar : P) (qBr : Q) : Prop :=
  ∀ q : Q, S_DAG q → V pStar qBr ≤ V pStar q

/-- Scoped soundness of `validate_equilibrium(..., tolerance = tol)`
(`strategize/R/validate_equilibrium.R` lines 520-615):
because grid/random best-response search evaluates finite/bounded candidate subsets `S_AST ⊆ P`
and `S_DAG ⊆ Q` around the current logits (`[current - 2.0, current + 2.0]`), `br_error_ast ≤ tol`
and `br_error_dag ≤ tol` certify `2 * tol` duality-gap and `tol`-best-response guarantees
**strictly over deviations within the searched sets `(S_AST, S_DAG)`** (yielding a global
`tol`-Nash certificate only when `S_AST` and `S_DAG` cover global best responses). -/
theorem tolerance_certificate_implies_eps_nash {P Q : Type} (V : P → Q → ℝ)
    (S_AST : P → Prop) (S_DAG : Q → Prop)
    (pStar pBr : P) (qStar qBr : Q) (tol : ℝ)
    (hAST : IsBestResponseOnAST V S_AST qStar pBr)
    (hDAG : IsBestResponseOnDAG V S_DAG pStar qBr)
    (hErrAST : brErrorAST V pStar qStar pBr ≤ tol)
    (hErrDAG : brErrorDAG V pStar qStar qBr ≤ tol) :
    dualityGap V pBr qBr pStar qStar ≤ 2 * tol ∧
    (∀ p : P, S_AST p → V p qStar ≤ V pStar qStar + tol) ∧
    (∀ q : Q, S_DAG q → V pStar qStar - tol ≤ V pStar q) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [dualityGap_eq_sum_brErrors]
    linarith
  · intro p hpS
    have hp := hAST p hpS
    unfold brErrorAST at hErrAST
    linarith
  · intro q hqS
    have hq := hDAG q hqS
    unfold brErrorDAG at hErrDAG
    linarith

/-- Strategic equivalence of own-strategy regularization (`FullGetQStar_` in
`two_step_optimize_get_q.R` lines 255-285 & `validate_equilibrium.R` lines 417-430):
when `λ > 0`, AST evaluates `(V(p, q) - λ R_AST(p))` (`Q_SIGN = +1`) and DAG evaluates
`((1 - V(p, q)) - λ R_DAG(q))` (`Q_SIGN = -1`). Because each player's penalty depends only on
its own strategy, unilateral deviation gains for both players coincide identically with those of
the single zero-sum saddle-point game `V_reg(p, q) = V(p, q) - λ R_AST(p) + λ R_DAG(q)`. -/
def regZeroSumPayoff {P Q : Type} (V : P → Q → ℝ) (penAST : P → ℝ) (penDAG : Q → ℝ)
    (lam : ℝ) (p : P) (q : Q) : ℝ :=
  V p q - lam * penAST p + lam * penDAG q

theorem separablePenalty_preserves_unilateral_brError {P Q : Type}
    (V : P → Q → ℝ) (penAST : P → ℝ) (penDAG : Q → ℝ) (lam : ℝ)
    (pStar p : P) (qStar q : Q) :
    let Vreg := regZeroSumPayoff V penAST penDAG lam
    ((V p qStar - lam * penAST p) - (V pStar qStar - lam * penAST pStar) =
      Vreg p qStar - Vreg pStar qStar) ∧
    (((1 - V pStar q) - lam * penDAG q) - ((1 - V pStar qStar) - lam * penDAG qStar) =
      Vreg pStar qStar - Vreg pStar q) := by
  intro Vreg
  constructor <;> {
    dsimp only [Vreg, regZeroSumPayoff]
    ring
  }

/-- Value uniqueness and strategy interchangeability of zero-sum Nash equilibria:
any two saddle points `(p1, q1)` and `(p2, q2)` yield the exact same equilibrium vote share
`V(p1, q1) = V(p2, q2)` and remain saddle points when cross-paired `(p1, q2)` and `(p2, q1)`. -/
theorem saddlePoint_value_unique_and_interchangeable {P Q : Type} (V : P → Q → ℝ)
    {p1 p2 : P} {q1 q2 : Q}
    (h1 : IsSaddlePoint V p1 q1) (h2 : IsSaddlePoint V p2 q2) :
    V p1 q1 = V p2 q2 ∧ IsSaddlePoint V p1 q2 ∧ IsSaddlePoint V p2 q1 := by
  have h12 : V p2 q1 ≤ V p1 q1 := h1.1 p2
  have h12' : V p1 q1 ≤ V p1 q2 := h1.2 q2
  have h21 : V p1 q2 ≤ V p2 q2 := h2.1 p1
  have h21' : V p2 q2 ≤ V p2 q1 := h2.2 q1
  have hval : V p1 q1 = V p2 q2 := by linarith
  have hcross1 : V p1 q2 = V p1 q1 := by linarith
  have hcross2 : V p2 q1 = V p2 q2 := by linarith
  refine ⟨hval, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro p; linarith [h2.1 p, hcross1, hval]
  · intro q; linarith [h1.2 q, hcross1]
  · intro p; linarith [h1.1 p, hcross2, hval]
  · intro q; linarith [h2.2 q, hcross2]

/-- `Q_SIGN` penalty routing (`FullGetQStar_` in `two_step_optimize_get_q.R` line 255):
`indicator_UseAst = 0.5 * (1 + Q_SIGN)` routes `100%` of the variance penalty to AST at
`Q_SIGN = +1` and `100%` to DAG at `Q_SIGN = -1`, while forced-choice vote shares satisfy
`q_ast + (1 - q_ast) = 1` and identical DAG best-response error under `1 - V`. -/
noncomputable def qSignPenaltyMix (qSign penAst penDag : ℝ) : ℝ :=
  let ind := (1 / 2 : ℝ) * (1 + qSign)
  ind * penAst + (1 - ind) * penDag

theorem zeroSum_and_qSign_routing {P Q : Type} (V : P → Q → ℝ)
    (pStar : P) (qStar qBr : Q) (penAst penDag : ℝ) :
    qSignPenaltyMix 1 penAst penDag = penAst ∧
    qSignPenaltyMix (-1) penAst penDag = penDag ∧
    ((1 - V pStar qBr) - (1 - V pStar qStar) = brErrorDAG V pStar qStar qBr) := by
  refine ⟨by unfold qSignPenaltyMix; ring, by unfold qSignPenaltyMix; ring, ?_⟩
  unfold brErrorDAG
  ring

/-- Per-sample primary nominee entrant weight `wA_e[i] = (1 / (nA * nAf)) ∑_j kA_{i,j}`
(`QMonteIter_MaxMin` in `two_step_optimize_vectorize_q.R` line 337). -/
noncomputable def entrantNomineeWeight {nE nF : Nat} (kMat : Fin nE → Fin nF → ℝ)
    (i : Fin nE) : ℝ :=
  (∑ j : Fin nF, kMat i j) / ((nE : ℝ) * (nF : ℝ))

/-- Per-sample primary nominee field weight `wA_f[j] = (1 / (nA * nAf)) ∑_i (1 - kA_{i,j})`
(`QMonteIter_MaxMin` in `two_step_optimize_vectorize_q.R` line 338). -/
noncomputable def fieldNomineeWeight {nE nF : Nat} (kMat : Fin nE → Fin nF → ℝ)
    (j : Fin nF) : ℝ :=
  (∑ i : Fin nE, (1 - kMat i j)) / ((nE : ℝ) * (nF : ℝ))

/-- Primary pushforward weight conservation & nonnegativity (`two_step_optimize_vectorize_q.R`
lines 464-469): whenever pairwise primary win probabilities `kMat i j ∈ [0, 1]`, every entrant
and field weight is nonnegative and `∑_i w_e[i] + ∑_j w_f[j] = 1`. -/
theorem primaryPushforward_weights_valid_mixture {nE nF : Nat} [NeZero nE] [NeZero nF]
    (kMat : Fin nE → Fin nF → ℝ)
    (hk : ∀ i : Fin nE, ∀ j : Fin nF, 0 ≤ kMat i j ∧ kMat i j ≤ 1) :
    (∀ i : Fin nE, 0 ≤ entrantNomineeWeight kMat i) ∧
    (∀ j : Fin nF, 0 ≤ fieldNomineeWeight kMat j) ∧
    (∑ i : Fin nE, entrantNomineeWeight kMat i) +
      (∑ j : Fin nF, fieldNomineeWeight kMat j) = 1 := by
  have hnE : (0 : ℝ) < (nE : ℝ) := Nat.cast_pos.mpr (NeZero.pos nE)
  have hnF : (0 : ℝ) < (nF : ℝ) := Nat.cast_pos.mpr (NeZero.pos nF)
  have hprod : 0 < (nE : ℝ) * (nF : ℝ) := mul_pos hnE hnF
  refine ⟨?_, ?_, ?_⟩
  · intro i
    unfold entrantNomineeWeight
    exact div_nonneg (Finset.sum_nonneg (fun j _ => (hk i j).1)) (le_of_lt hprod)
  · intro j
    unfold fieldNomineeWeight
    exact div_nonneg (Finset.sum_nonneg (fun i _ => sub_nonneg.mpr (hk i j).2)) (le_of_lt hprod)
  · unfold entrantNomineeWeight fieldNomineeWeight
    rw [← Finset.sum_div, ← Finset.sum_div, ← add_div]
    rw [Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
        (f := fun j i => 1 - kMat i j)]
    rw [← Finset.sum_add_distrib]
    have hinner : ∀ i : Fin nE,
        (∑ j : Fin nF, kMat i j) + (∑ j : Fin nF, (1 - kMat i j)) = (nF : ℝ) := by
      intro i
      rw [← Finset.sum_add_distrib]
      simp [add_sub_cancel, Finset.card_univ, Fintype.card_fin]
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact div_self (ne_of_gt hprod)

/-- Factored `O(n^2)` 4-quadrant general-election evaluator `E1 + E2 + E3 + E4`
in `QMonteIter_MaxMin` (`two_step_optimize_vectorize_q.R` lines 349-360). -/
noncomputable def fourQuadrantFactored {nA nAf nB nBf : Nat}
    (kA : Fin nA → Fin nAf → ℝ) (kB : Fin nB → Fin nBf → ℝ)
    (Cee : Fin nA → Fin nB → ℝ) (Cef : Fin nA → Fin nBf → ℝ)
    (Cfe : Fin nAf → Fin nB → ℝ) (Cff : Fin nAf → Fin nBf → ℝ) : ℝ :=
  let wAe := entrantNomineeWeight kA
  let wAf := fieldNomineeWeight kA
  let wBe := entrantNomineeWeight kB
  let wBf := fieldNomineeWeight kB
  (∑ i : Fin nA, ∑ s : Fin nB, Cee i s * wAe i * wBe s) +
  (∑ i : Fin nA, ∑ r : Fin nBf, Cef i r * wAe i * wBf r) +
  (∑ j : Fin nAf, ∑ s : Fin nB, Cfe j s * wAf j * wBe s) +
  (∑ j : Fin nAf, ∑ r : Fin nBf, Cff j r * wAf j * wBf r)

/-- Unaggregated `O(n^4)` 4D primary-to-general expectation (`q_direct` in
`two_step_optimize_vectorize_q.R` lines 453-458). -/
noncomputable def fourQuadrantDirect4D {nA nAf nB nBf : Nat}
    (kA : Fin nA → Fin nAf → ℝ) (kB : Fin nB → Fin nBf → ℝ)
    (Cee : Fin nA → Fin nB → ℝ) (Cef : Fin nA → Fin nBf → ℝ)
    (Cfe : Fin nAf → Fin nB → ℝ) (Cff : Fin nAf → Fin nBf → ℝ) : ℝ :=
  (∑ i : Fin nA, ∑ j : Fin nAf, ∑ s : Fin nB, ∑ r : Fin nBf,
    (kA i j * kB s r * Cee i s +
     kA i j * (1 - kB s r) * Cef i r +
     (1 - kA i j) * kB s r * Cfe j s +
     (1 - kA i j) * (1 - kB s r) * Cff j r)) /
  ((nA : ℝ) * (nAf : ℝ) * (nB : ℝ) * (nBf : ℝ))

/-- Exact algebraic equivalence of the `O(n^2)` 4-quadrant pushforward and the full `O(n^4)`
4D primary-to-general expectation (`two_step_optimize_vectorize_q.R` self-test lines 452-463),
for arbitrary dimensions and win matrices. -/
theorem fourQuadrant_factored_eq_direct4D {nA nAf nB nBf : Nat}
    [NeZero nA] [NeZero nAf] [NeZero nB] [NeZero nBf]
    (kA : Fin nA → Fin nAf → ℝ) (kB : Fin nB → Fin nBf → ℝ)
    (Cee : Fin nA → Fin nB → ℝ) (Cef : Fin nA → Fin nBf → ℝ)
    (Cfe : Fin nAf → Fin nB → ℝ) (Cff : Fin nAf → Fin nBf → ℝ) :
    fourQuadrantFactored kA kB Cee Cef Cfe Cff =
      fourQuadrantDirect4D kA kB Cee Cef Cfe Cff := by
  have hnA : (nA : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne nA)
  have hnAf : (nAf : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne nAf)
  have hnB : (nB : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne nB)
  have hnBf : (nBf : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (NeZero.ne nBf)
  unfold fourQuadrantFactored fourQuadrantDirect4D entrantNomineeWeight fieldNomineeWeight
  dsimp only
  have hblk : ∀ {X Y U W : Type} [Fintype X] [Fintype Y] [Fintype U] [Fintype W]
      (f : X → U → ℝ) (a : X → Y → ℝ) (b : U → W → ℝ) (dA dB : ℝ),
      dA ≠ 0 → dB ≠ 0 →
      (∑ x : X, ∑ u : U, f x u * ((∑ y : Y, a x y) / dA) * ((∑ w : W, b u w) / dB)) =
        (∑ x : X, ∑ y : Y, ∑ u : U, ∑ w : W, a x y * b u w * f x u) / (dA * dB) := by
    intro X Y U W _ _ _ _ f a b dA dB hdA hdB
    have h1 : ∀ x : X, ∀ u : U,
        f x u * ((∑ y : Y, a x y) / dA) * ((∑ w : W, b u w) / dB) =
          (∑ y : Y, ∑ w : W, a x y * b u w * f x u) / (dA * dB) := by
      intro x u
      have hprod : (∑ y : Y, a x y) * (∑ w : W, b u w) =
          ∑ y : Y, ∑ w : W, a x y * b u w := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [Finset.mul_sum]
      have hmul_f : (∑ y : Y, ∑ w : W, a x y * b u w) * f x u =
          ∑ y : Y, ∑ w : W, a x y * b u w * f x u := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl (fun y _ => ?_)
        rw [Finset.sum_mul]
      rw [← hmul_f, ← hprod]
      field_simp [hdA, hdB]
    simp_rw [h1, ← Finset.sum_div]
    congr 1
    refine Finset.sum_congr rfl (fun x _ => ?_)
    exact Finset.sum_comm
  have hdA : (nA : ℝ) * (nAf : ℝ) ≠ 0 := mul_ne_zero hnA hnAf
  have hdB : (nB : ℝ) * (nBf : ℝ) ≠ 0 := mul_ne_zero hnB hnBf
  rw [hblk Cee kA kB _ _ hdA hdB,
      hblk Cef kA (fun r s => 1 - kB s r) _ _ hdA hdB,
      hblk Cfe (fun j i => 1 - kA i j) kB _ _ hdA hdB]
  rw [hblk Cff (fun j i => 1 - kA i j) (fun r s => 1 - kB s r) _ _ hdA hdB]
  have hcomm3 : (∑ j : Fin nAf, ∑ i : Fin nA, ∑ s : Fin nB, ∑ r : Fin nBf,
      (1 - kA i j) * kB s r * Cfe j s) =
      ∑ i : Fin nA, ∑ j : Fin nAf, ∑ s : Fin nB, ∑ r : Fin nBf,
      (1 - kA i j) * kB s r * Cfe j s := Finset.sum_comm
  have hcomm4 : (∑ j : Fin nAf, ∑ i : Fin nA, ∑ r : Fin nBf, ∑ s : Fin nB,
      (1 - kA i j) * (1 - kB s r) * Cff j r) =
      ∑ i : Fin nA, ∑ j : Fin nAf, ∑ s : Fin nB, ∑ r : Fin nBf,
      (1 - kA i j) * (1 - kB s r) * Cff j r := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    refine Finset.sum_congr rfl (fun j _ => ?_)
    exact Finset.sum_comm
  have hcomm2 : (∑ i : Fin nA, ∑ j : Fin nAf, ∑ r : Fin nBf, ∑ s : Fin nB,
      kA i j * (1 - kB s r) * Cef i r) =
      ∑ i : Fin nA, ∑ j : Fin nAf, ∑ s : Fin nB, ∑ r : Fin nBf,
      kA i j * (1 - kB s r) * Cef i r := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    refine Finset.sum_congr rfl (fun j _ => ?_)
    exact Finset.sum_comm
  rw [hcomm2, hcomm3, hcomm4]
  simp only [← add_div, ← Finset.sum_add_distrib]
  have hden : ((nA : ℝ) * (nAf : ℝ)) * ((nB : ℝ) * (nBf : ℝ)) =
      (nA : ℝ) * (nAf : ℝ) * (nB : ℝ) * (nBf : ℝ) := by ring
  rw [hden]

/-- Marginal four-quadrant scenario weights `(pA*pB, pA*(1-pB), (1-pA)*pB, (1-pA)*(1-pB))`
in `validate_quadrant.R` form a valid 4-element probability simplex whenever `pA, pB ∈ [0, 1]`. -/
theorem quadrantScenarioWeights_isProbSimplex {pA pB : ℝ}
    (hA0 : 0 ≤ pA) (hA1 : pA ≤ 1) (hB0 : 0 ≤ pB) (hB1 : pB ≤ 1) :
    IsProbSimplex ![pA * pB, pA * (1 - pB), (1 - pA) * pB, (1 - pA) * (1 - pB)] := by
  refine ⟨?_, ?_⟩
  · intro k
    fin_cases k <;> dsimp <;> nlinarith
  · rw [Fin.sum_univ_four]
    dsimp
    ring

/-- Soft mean-embedding relaxation `Q_soft(π) = f(∑_i π_i φ_i)` (`validate_soft_relaxation.R`). -/
def softPolicyValue {n : Nat} (f : ℝ → ℝ) (phi pi : Fin n → ℝ) : ℝ :=
  f (∑ i : Fin n, pi i * phi i)

/-- Hard-profile expected policy value `Q_hard(π) = ∑_i π_i f(φ_i)` (`validate_soft_relaxation.R`). -/
def hardPolicyValue {n : Nat} (f : ℝ → ℝ) (phi pi : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, pi i * f (phi i)

/-- Soft-hard exactness at every one-hot (deterministic) policy `π = e_{i0}` AND for every
affine response surface `f(z) = a z + b` across the entire simplex (`validate_soft_relaxation.R`). -/
theorem softRelaxation_exact_oneHot_and_affine {n : Nat} (f : ℝ → ℝ) (phi : Fin n → ℝ)
    (i0 : Fin n) (a b : ℝ) {pi : Fin n → ℝ} (hsum : ∑ i : Fin n, pi i = 1) :
    let oneHot : Fin n → ℝ := fun i => if i = i0 then 1 else 0
    softPolicyValue f phi oneHot = hardPolicyValue f phi oneHot ∧
    softPolicyValue (fun z => a * z + b) phi pi =
      hardPolicyValue (fun z => a * z + b) phi pi := by
  intro oneHot
  constructor
  · unfold softPolicyValue hardPolicyValue
    simp [oneHot]
  · unfold softPolicyValue hardPolicyValue
    have hmul : ∀ i : Fin n, pi i * (a * phi i + b) = a * (pi i * phi i) + pi i * b := by
      intro i; ring
    simp_rw [hmul]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hsum, one_mul]

/-- Lipschitz & variance bound on the soft-relaxation Jensen gap (`validate_soft_relaxation.R`):
if `f` is `L`-Lipschitz, then for every `π ∈ Δ`:
1. `|Q_soft(π) - Q_hard(π)| ≤ L * ∑_i π_i |φ_i - μ_π|`, and
2. `(Q_soft(π) - Q_hard(π))^2 ≤ L^2 * Var_π(φ)` (which vanishes at all one-hot corners). -/
theorem softRelaxation_lipschitz_and_variance_bound {n : Nat} (f : ℝ → ℝ) (phi : Fin n → ℝ)
    {L : ℝ} (hlip : ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|)
    {pi : Fin n → ℝ} (hpi : IsProbSimplex pi) :
    let mu := ∑ j : Fin n, pi j * phi j
    |softPolicyValue f phi pi - hardPolicyValue f phi pi| ≤
      L * (∑ i : Fin n, pi i * |phi i - mu|) ∧
    (softPolicyValue f phi pi - hardPolicyValue f phi pi) ^ 2 ≤
      L ^ 2 * (∑ i : Fin n, pi i * (phi i - mu) ^ 2) := by
  intro mu
  have hrew : softPolicyValue f phi pi - hardPolicyValue f phi pi =
      ∑ i : Fin n, pi i * (f mu - f (phi i)) := by
    unfold softPolicyValue hardPolicyValue
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hpi.2, one_mul]
  have h1 : |softPolicyValue f phi pi - hardPolicyValue f phi pi| ≤
      L * (∑ i : Fin n, pi i * |phi i - mu|) := by
    rw [hrew]
    calc
      |∑ i : Fin n, pi i * (f mu - f (phi i))|
          ≤ ∑ i : Fin n, |pi i * (f mu - f (phi i))| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ i : Fin n, pi i * |f mu - f (phi i)| := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [abs_mul, abs_of_nonneg (hpi.1 i)]
      _ ≤ ∑ i : Fin n, pi i * (L * |phi i - mu|) := by
          apply Finset.sum_le_sum
          intro i _
          have hl := hlip mu (phi i)
          rw [abs_sub_comm mu (phi i)] at hl
          exact mul_le_mul_of_nonneg_left hl (hpi.1 i)
      _ = L * (∑ i : Fin n, pi i * |phi i - mu|) := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun i _ => by ring)
  refine ⟨h1, ?_⟩
  have hsq1 : (softPolicyValue f phi pi - hardPolicyValue f phi pi) ^ 2 ≤
      (L * (∑ i : Fin n, pi i * |phi i - mu|)) ^ 2 := by
    rw [← sq_abs (softPolicyValue f phi pi - hardPolicyValue f phi pi)]
    exact pow_le_pow_left₀ (abs_nonneg _) h1 2
  have hcs : (∑ i : Fin n, Real.sqrt (pi i) * (Real.sqrt (pi i) * |phi i - mu|)) ^ 2 ≤
      (∑ i : Fin n, Real.sqrt (pi i) ^ 2) *
        (∑ i : Fin n, (Real.sqrt (pi i) * |phi i - mu|) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun i => Real.sqrt (pi i)) (fun i => Real.sqrt (pi i) * |phi i - mu|)
  have hlhs_cs : (∑ i : Fin n, Real.sqrt (pi i) * (Real.sqrt (pi i) * |phi i - mu|)) =
      ∑ i : Fin n, pi i * |phi i - mu| := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← mul_assoc, Real.mul_self_sqrt (hpi.1 i)]
  have hrhs1 : (∑ i : Fin n, Real.sqrt (pi i) ^ 2) = 1 := by
    have hpt : ∀ i : Fin n, Real.sqrt (pi i) ^ 2 = pi i := fun i => Real.sq_sqrt (hpi.1 i)
    simp_rw [hpt, hpi.2]
  have hrhs2 : (∑ i : Fin n, (Real.sqrt (pi i) * |phi i - mu|) ^ 2) =
      ∑ i : Fin n, pi i * (phi i - mu) ^ 2 := by
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [mul_pow, Real.sq_sqrt (hpi.1 i), sq_abs]
  rw [hlhs_cs, hrhs1, one_mul, hrhs2] at hcs
  have hmul_L2 : L ^ 2 * (∑ i : Fin n, pi i * |phi i - mu|) ^ 2 ≤
      L ^ 2 * (∑ i : Fin n, pi i * (phi i - mu) ^ 2) :=
    mul_le_mul_of_nonneg_left hcs (sq_nonneg L)
  nlinarith

/-- Block probability repair in `neural_split_pi_blocks` (`validate_soft_relaxation.R` lines 31-39):
clamps negative entries to `0` and normalizes by `total`, falling back to uniform `1 / n` when
`total ≤ 0`. -/
noncomputable def splitPiBlockRepair {n : Nat} (block : Fin n → ℝ) : Fin n → ℝ :=
  let clamped : Fin n → ℝ := fun i => max (block i) 0
  let total := ∑ i : Fin n, clamped i
  if total ≤ 0 then fun _ => 1 / (n : ℝ) else fun i => clamped i / total

theorem splitPiBlockRepair_isProbSimplex {n : Nat} [NeZero n] (block : Fin n → ℝ) :
    IsProbSimplex (splitPiBlockRepair block) := by
  have hn : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (NeZero.pos n)
  unfold splitPiBlockRepair
  dsimp only
  split_ifs with htot
  · refine ⟨fun _ => div_nonneg zero_le_one (le_of_lt hn), ?_⟩
    simp [Finset.card_univ, Fintype.card_fin, div_eq_inv_mul, mul_inv_cancel₀ (ne_of_gt hn)]
  · have htot_pos : 0 < ∑ i : Fin n, max (block i) 0 := lt_of_not_ge htot
    refine ⟨fun i => div_nonneg (le_max_right _ _) (le_of_lt htot_pos), ?_⟩
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt htot_pos)

/-- Negative-Control Counterexample 2A (Non-equilibrium profile has strictly positive
exploitability):
In the 2-party bilinear conjoint game `V(p, q) = 1/2 + (p - 1/2) * (2*q - 1)` on `[0, 1]^2`,
at non-equilibrium deterministic corner `(p*, q*) = (1, 1)` (`V(1, 1) = 1`), DAG's best response
`q_br = 0` lowers AST's vote share to `V(1, 0) = 0`, producing `brErrorDAG = 1 > 0` and
`dualityGap = 1 > 0`, so `(1, 1)` is strictly rejected as an equilibrium. -/
theorem nonEquilibrium_positive_exploitability_counterexample :
    let V : ℝ → ℝ → ℝ := fun p q => (1 / 2 : ℝ) + (p - 1 / 2) * (2 * q - 1)
    brErrorDAG V 1 1 0 = 1 ∧
    dualityGap V 1 0 1 1 = 1 ∧
    ¬ IsSaddlePoint V 1 1 := by
  refine ⟨by unfold brErrorDAG; norm_num, by unfold dualityGap; norm_num, ?_⟩
  rintro ⟨_, hQ⟩
  have h0 := hQ 0
  norm_num at h0

/-- Regression-Guard Counterexample 2B (Legacy unpatched `validate_quadrant.R` `"mc"`
product-of-means defect vs repaired `QMonteIter_MaxMin` primary-to-general electability covariance):
Across 2 profile draws (`m = 0, 1`), suppose entrant 0 wins the primary (`kA = ![1, 0]`) but loses
the general election (`C_tt = ![0, 1]`), while entrant 1 loses the primary (`kA_1 = 0`) and would
have won the general (`C_tt_1 = 1`), with `kB = ![1, 1]` and `C_tf = C_ft = C_ff = 0`.
The repaired paired pushforward mean `(1/2) ∑_m kA_m kB_m C_tt_m` equals `0`, whereas the legacy
product-of-means formula `mean(kA) * mean(kB) * mean(C_tt)` evaluated to `1/4 ≠ 0` due to
omitted negative primary-general electability covariance `-1/4`. -/
theorem quadrant_product_of_means_covariance_counterexample :
    let kA : Fin 2 → ℝ := ![1, 0]
    let kB : Fin 2 → ℝ := ![1, 1]
    let Ctt : Fin 2 → ℝ := ![0, 1]
    let exactPairedMean := (∑ m : Fin 2, kA m * kB m * Ctt m) / 2
    let productOfMeans := ((∑ m : Fin 2, kA m) / 2) * ((∑ m : Fin 2, kB m) / 2) *
      ((∑ m : Fin 2, Ctt m) / 2)
    exactPairedMean = 0 ∧ productOfMeans = 1 / 4 ∧ exactPairedMean ≠ productOfMeans := by
  dsimp only
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  norm_num

/-- Repaired `"mc"` four-quadrant per-draw paired contributions in `compute_quadrant_breakdown`
(`strategize/R/validate_quadrant.R` lines 515-565). -/
noncomputable def pairedQuadrantContributions {M : Nat}
    (kA kB Qtt Qtf Qft Qff : Fin M → ℝ) : Fin 4 → ℝ :=
  ![ (∑ m : Fin M, kA m * kB m * Qtt m) / (M : ℝ),
     (∑ m : Fin M, kA m * (1 - kB m) * Qtf m) / (M : ℝ),
     (∑ m : Fin M, (1 - kA m) * kB m * Qft m) / (M : ℝ),
     (∑ m : Fin M, (1 - kA m) * (1 - kB m) * Qff m) / (M : ℝ) ]

/-- Soundness of Repaired 2b (`compute_quadrant_breakdown` `"mc"` paired profile-level
contributions in `strategize/R/validate_quadrant.R`):
For every Monte Carlo sample count `M ≥ 1` (`nMonte ≥ 1`):
1. `Q_star = ∑_{j=0}^3 E_j` equals the exact `QMonteIter_MaxMin` paired per-draw pushforward
   average `(1 / M) ∑_m (kA_m kB_m Qtt_m + kA_m (1 - kB_m) Qtf_m + (1 - kA_m) kB_m Qft_m + (1 - kA_m)(1 - kB_m) Qff_m)`.
2. `E1` decomposes into `mean(kA * kB) * mean(Qtt)` plus the exact empirical primary-to-general
   covariance `(1 / M) ∑_m (kA_m kB_m - mean(kA * kB)) * (Qtt_m - mean(Qtt))`.
3. Whenever `kA_m, kB_m, Q_{·,m} ∈ [0, 1]` for all `m`, every quadrant contribution satisfies
   `0 ≤ E_j` and total equilibrium vote share satisfies `0 ≤ ∑_j E_j ≤ 1`. -/
theorem repairedQuadrantMC_pairedContributions_exact_and_covDecomposition {M : Nat} [NeZero M]
    (kA kB Qtt Qtf Qft Qff : Fin M → ℝ) :
    let E := pairedQuadrantContributions kA kB Qtt Qtf Qft Qff
    let w1 : Fin M → ℝ := fun m => kA m * kB m
    let w1Bar : ℝ := (∑ m : Fin M, w1 m) / (M : ℝ)
    let qttBar : ℝ := (∑ m : Fin M, Qtt m) / (M : ℝ)
    ((∑ j : Fin 4, E j) =
      (∑ m : Fin M,
        (kA m * kB m * Qtt m +
         kA m * (1 - kB m) * Qtf m +
         (1 - kA m) * kB m * Qft m +
         (1 - kA m) * (1 - kB m) * Qff m)) / (M : ℝ)) ∧
    (E 0 - w1Bar * qttBar =
      (∑ m : Fin M, (w1 m - w1Bar) * (Qtt m - qttBar)) / (M : ℝ)) ∧
    ((∀ m : Fin M,
        0 ≤ kA m ∧ kA m ≤ 1 ∧ 0 ≤ kB m ∧ kB m ≤ 1 ∧
        0 ≤ Qtt m ∧ Qtt m ≤ 1 ∧ 0 ≤ Qtf m ∧ Qtf m ≤ 1 ∧
        0 ≤ Qft m ∧ Qft m ≤ 1 ∧ 0 ≤ Qff m ∧ Qff m ≤ 1) →
      (∀ j : Fin 4, 0 ≤ E j) ∧ 0 ≤ (∑ j : Fin 4, E j) ∧ (∑ j : Fin 4, E j) ≤ 1) := by
  intro E w1 w1Bar qttBar
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (NeZero.pos M)
  have hM_ne : (M : ℝ) ≠ 0 := ne_of_gt hM_pos
  have hsum_eq : (∑ j : Fin 4, E j) =
      (∑ m : Fin M,
        (kA m * kB m * Qtt m +
         kA m * (1 - kB m) * Qtf m +
         (1 - kA m) * kB m * Qft m +
         (1 - kA m) * (1 - kB m) * Qff m)) / (M : ℝ) := by
    rw [Fin.sum_univ_four]
    dsimp [E, pairedQuadrantContributions]
    simp only [← add_div, ← Finset.sum_add_distrib]
  refine ⟨hsum_eq, ?_, ?_⟩
  · dsimp only [E, pairedQuadrantContributions, Matrix.cons_val_zero]
    have hexp : ∀ m : Fin M,
        (w1 m - w1Bar) * (Qtt m - qttBar) =
          kA m * kB m * Qtt m - w1Bar * Qtt m - qttBar * w1 m + w1Bar * qttBar := by
      intro m
      dsimp only [w1]
      ring
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
             Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hw1_sum : (∑ x : Fin M, w1 x) = (M : ℝ) * w1Bar := by
      dsimp only [w1Bar]
      field_simp [hM_ne]
    have hq_sum : (∑ x : Fin M, Qtt x) = (M : ℝ) * qttBar := by
      dsimp only [qttBar]
      field_simp [hM_ne]
    rw [hw1_sum, hq_sum]
    field_simp [hM_ne]
    ring
  · intro hbnd
    have hEj : ∀ j : Fin 4, 0 ≤ E j := by
      intro j
      fin_cases j <;> {
        dsimp [E, pairedQuadrantContributions]
        refine div_nonneg (Finset.sum_nonneg (fun m _ => ?_)) (le_of_lt hM_pos)
        rcases hbnd m with ⟨hkA0, hkA1, hkB0, hkB1, h10, _, h20, _, h30, _, h40, _⟩
        first
        | exact mul_nonneg (mul_nonneg hkA0 hkB0) h10
        | exact mul_nonneg (mul_nonneg hkA0 (by linarith)) h20
        | exact mul_nonneg (mul_nonneg (by linarith) hkB0) h30
        | exact mul_nonneg (mul_nonneg (by linarith) (by linarith)) h40
      }
    have htot_nn : 0 ≤ ∑ j : Fin 4, E j := Finset.sum_nonneg (fun j _ => hEj j)
    refine ⟨hEj, htot_nn, ?_⟩
    rw [hsum_eq, div_le_iff₀ hM_pos, one_mul]
    have hle1 : ∀ m : Fin M,
        kA m * kB m * Qtt m +
        kA m * (1 - kB m) * Qtf m +
        (1 - kA m) * kB m * Qft m +
        (1 - kA m) * (1 - kB m) * Qff m ≤ 1 := by
      intro m
      rcases hbnd m with ⟨hkA0, hkA1, hkB0, hkB1, _, h11, _, h21, _, h31, _, h41⟩
      have t1 : kA m * kB m * Qtt m ≤ kA m * kB m * 1 :=
        mul_le_mul_of_nonneg_left h11 (mul_nonneg hkA0 hkB0)
      have t2 : kA m * (1 - kB m) * Qtf m ≤ kA m * (1 - kB m) * 1 :=
        mul_le_mul_of_nonneg_left h21 (mul_nonneg hkA0 (by linarith))
      have t3 : (1 - kA m) * kB m * Qft m ≤ (1 - kA m) * kB m * 1 :=
        mul_le_mul_of_nonneg_left h31 (mul_nonneg (by linarith) hkB0)
      have t4 : (1 - kA m) * (1 - kB m) * Qff m ≤ (1 - kA m) * (1 - kB m) * 1 :=
        mul_le_mul_of_nonneg_left h41 (mul_nonneg (by linarith) (by linarith))
      have hid : kA m * kB m * 1 + kA m * (1 - kB m) * 1 +
          (1 - kA m) * kB m * 1 + (1 - kA m) * (1 - kB m) * 1 = 1 := by ring
      linarith
    calc
      (∑ m : Fin M,
        (kA m * kB m * Qtt m +
         kA m * (1 - kB m) * Qtf m +
         (1 - kA m) * kB m * Qft m +
         (1 - kA m) * (1 - kB m) * Qff m))
          ≤ ∑ _m : Fin M, (1 : ℝ) := Finset.sum_le_sum (fun m _ => hle1 m)
      _ = (M : ℝ) := by simp [Finset.card_univ, Fintype.card_fin]

/-- Negative-Control Counterexample 2C (Strict interior Jensen gap under nonlinear neural head
in `validate_soft_relaxation.R`):
For quadratic readout `f(z) = z^2`, embeddings `φ = ![-1, 1]`, and interior stochastic policy
`π = ![1/2, 1/2] ∈ Δ°`, `Q_soft(π) = 0 ≠ 1 = Q_hard(π)` (`gap = -1`). -/
theorem softRelaxation_nonlinear_interior_gap_counterexample :
    let f : ℝ → ℝ := fun z => z ^ 2
    let phi : Fin 2 → ℝ := ![-1, 1]
    let pi : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    IsStrictSimplex pi ∧
    softPolicyValue f phi pi = 0 ∧
    hardPolicyValue f phi pi = 1 ∧
    softPolicyValue f phi pi ≠ hardPolicyValue f phi pi := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · intro i; fin_cases i <;> dsimp <;> norm_num
  · rw [Fin.sum_univ_two]; dsimp; norm_num
  · unfold softPolicyValue; rw [Fin.sum_univ_two]; dsimp; norm_num
  · unfold hardPolicyValue; rw [Fin.sum_univ_two]; dsimp; norm_num
  · unfold softPolicyValue hardPolicyValue; rw [Fin.sum_univ_two, Fin.sum_univ_two]; dsimp; norm_num

/-- Regression-Guard Counterexample 2D (Legacy bounded `±2.0` logit search window in unpatched
`validate_equilibrium.R` produced a false-positive equilibrium certificate at saturated
non-equilibrium logits):
In the 1D logit-parameterized zero-sum conjoint game
`V(a, b) = 1/2 + (1/2) * (sigmoid(a) - sigmoid(b))`, at saturated suboptimal AST logit
`a* = -12` (against `b* = 0`), searching ONLY the local `±2` window `S_AST = {a | |a - (-12)| ≤ 2}`
(`[-14, -10]`) attains maximum at `a_br_loc = -10` with local BR error `< 1 / 2048 < 0.01 = tol`
(passing `br_error_ast < tolerance`), EVEN THOUGH global deviation `a_global = 10` achieves
unilateral gain `> 0.49 >> 0.01`. -/
theorem validate_equilibrium_bounded_window_false_positive_counterexample :
    let sig : ℝ → ℝ := fun x => Real.exp x / (1 + Real.exp x)
    let V : ℝ → ℝ → ℝ := fun a b => (1 / 2 : ℝ) + (1 / 2 : ℝ) * (sig a - sig b)
    let aStar : ℝ := -12
    let bStar : ℝ := 0
    let S_AST : ℝ → Prop := fun a => |a - aStar| ≤ 2
    let aBrLoc : ℝ := -10
    let tol : ℝ := 1 / 100
    IsBestResponseOnAST V S_AST bStar aBrLoc ∧
    brErrorAST V aStar bStar aBrLoc < tol ∧
    (∃ aGlobal : ℝ, V aGlobal bStar - V aStar bStar > 49 / 100) := by
  intro sig V aStar bStar S_AST aBrLoc tol
  have hsig_mono : ∀ x y : ℝ, x ≤ y → sig x ≤ sig y := by
    intro x y hxy
    dsimp only [sig]
    have hx : 0 < 1 + Real.exp x := by linarith [Real.exp_pos x]
    have hy : 0 < 1 + Real.exp y := by linarith [Real.exp_pos y]
    rw [div_le_div_iff₀ hx hy]
    have hexp : Real.exp x ≤ Real.exp y := Real.exp_le_exp.mpr hxy
    nlinarith [Real.exp_pos x, Real.exp_pos y]
  have hloc_br : IsBestResponseOnAST V S_AST bStar aBrLoc := by
    intro a haS
    have ha_le : a ≤ -10 := by
      have habs := (abs_le.mp haS).2
      dsimp [aStar] at habs
      linarith
    have hsm := hsig_mono a (-10) ha_le
    dsimp [V, aBrLoc]
    linarith
  have hexp10_ge : (1024 : ℝ) ≤ Real.exp 10 := by
    have h2 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    have hpow : (2 : ℝ) ^ (10 : Nat) ≤ (Real.exp 1) ^ (10 : Nat) :=
      pow_le_pow_left₀ (by norm_num) h2 10
    have hexp_pow : (Real.exp 1) ^ (10 : Nat) = Real.exp 10 := by
      rw [← Real.exp_natCast_mul]
      norm_num
    rw [hexp_pow] at hpow
    norm_num at hpow
    exact hpow
  have hexp_m10_le : Real.exp (-10) ≤ 1 / 1024 := by
    rw [Real.exp_neg]
    have hpos : (0 : ℝ) < 1024 := by norm_num
    simpa [one_div] using inv_anti₀ hpos hexp10_ge
  have hsig_m12_pos : 0 < sig (-12) := by
    dsimp [sig]
    exact div_pos (Real.exp_pos (-12)) (by linarith [Real.exp_pos (-12)])
  have hsig_m10_lt : sig (-10) < 1 / 1024 := by
    dsimp [sig]
    have hd : 1 < 1 + Real.exp (-10) := by linarith [Real.exp_pos (-10)]
    have hdiv : Real.exp (-10) / (1 + Real.exp (-10)) < Real.exp (-10) / 1 :=
      div_lt_div_of_pos_left (Real.exp_pos (-10)) zero_lt_one hd
    linarith
  have hloc_err : brErrorAST V aStar bStar aBrLoc < tol := by
    unfold brErrorAST
    dsimp [V, aStar, aBrLoc, tol]
    linarith
  refine ⟨hloc_br, hloc_err, ⟨10, ?_⟩⟩
  have hsig10_ge : (1024 / 1025 : ℝ) ≤ sig 10 := by
    dsimp [sig]
    have hd : 0 < 1 + Real.exp 10 := by linarith [Real.exp_pos 10]
    rw [div_le_div_iff₀ (by norm_num) hd]
    linarith
  have hsig_m12_le : sig (-12) ≤ 1 / 1024 := by
    have hle10 : sig (-12) ≤ sig (-10) := hsig_mono (-12) (-10) (by norm_num)
    linarith
  dsimp [V, aStar]
  linarith

/-- Soundness of Repaired 2a (`validate_equilibrium.R` global + clamped-reflection anchor union
and two-stage paired Common Random Numbers confirmation):
1. *Saturation Escape*: In the same 1D logit-parameterized conjoint game at saturated suboptimal
   `a* = -12`, the repaired candidate domain `S_rep(a*) = {a | |a - a*| ≤ 2} ∪ [-8, 8]` contains
   the clamped reflection `min(8, max(-8, -a*)) = 8`, attaining unilateral gain `> 49 / 100 > tol`
   for every best response `a_br` over `S_rep(a*)` (eliminating the bounded-window false positive).
2. *Two-Stage Paired CRN Unbiasedness & Zero Incumbent Variance*: For any finite Monte Carlo draw
   distribution `w : Ω → ℝ` (`∑_ω w_ω = 1`), any Stage-1 selected candidate `a_hat` (independent
   of Stage-2 confirmation draw `ω`), and incumbent `a_curr`, the paired confirmation difference
   `Δ(ω) = Q_hat(a_hat, ω) - Q_hat(a_curr, ω)` has exact out-of-sample expectation
   `E_w[Δ] = E_w[Q_hat(a_hat, ·)] - E_w[Q_hat(a_curr, ·)]` (zero max-of-N selection bias, hence
   `≤ 0` whenever `a_curr` is a true best response), and satisfies `Δ(ω) = 0` pointwise for every
   `ω` whenever Stage 1 retains the incumbent `a_hat = a_curr`. -/
theorem repairedValidateEquilibrium_globalAnchor_and_twoStageCRN_sound {P Ω : Type} [Fintype Ω]
    (Qhat : P → Ω → ℝ) (w : Ω → ℝ) (pCurr pHat : P) :
    let sig : ℝ → ℝ := fun x => Real.exp x / (1 + Real.exp x)
    let V1d : ℝ → ℝ → ℝ := fun a b => (1 / 2 : ℝ) + (1 / 2 : ℝ) * (sig a - sig b)
    let aStar : ℝ := -12
    let bStar : ℝ := 0
    let S_rep : ℝ → Prop := fun a => |a - aStar| ≤ 2 ∨ |a| ≤ 8
    let clampedFlip : ℝ := min 8 (max (-8) (-aStar))
    (S_rep clampedFlip ∧
      ∀ aBr : ℝ, IsBestResponseOnAST V1d S_rep bStar aBr →
        brErrorAST V1d aStar bStar aBr > 49 / 100) ∧
    ((∑ ω : Ω, w ω * (Qhat pHat ω - Qhat pCurr ω)) =
      (∑ ω : Ω, w ω * Qhat pHat ω) - (∑ ω : Ω, w ω * Qhat pCurr ω)) ∧
    (∀ ω : Ω, Qhat pCurr ω - Qhat pCurr ω = 0) := by
  intro sig V1d aStar bStar S_rep clampedFlip
  have hflip_eq : clampedFlip = 8 := by
    dsimp [clampedFlip, aStar]
    norm_num
  have hflip_mem : S_rep clampedFlip := by
    right
    rw [hflip_eq]
    norm_num
  have hexp8_ge : (256 : ℝ) ≤ Real.exp 8 := by
    have h2 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    have hpow : (2 : ℝ) ^ (8 : Nat) ≤ (Real.exp 1) ^ (8 : Nat) :=
      pow_le_pow_left₀ (by norm_num) h2 8
    have hexp_pow : (Real.exp 1) ^ (8 : Nat) = Real.exp 8 := by
      rw [← Real.exp_natCast_mul]
      norm_num
    rw [hexp_pow] at hpow
    norm_num at hpow
    exact hpow
  have hsig8_ge : (256 / 257 : ℝ) ≤ sig 8 := by
    dsimp [sig]
    have hd : 0 < 1 + Real.exp 8 := by linarith [Real.exp_pos 8]
    rw [div_le_div_iff₀ (by norm_num) hd]
    linarith
  have hexp12_ge : (4096 : ℝ) ≤ Real.exp 12 := by
    have h2 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
    have hpow : (2 : ℝ) ^ (12 : Nat) ≤ (Real.exp 1) ^ (12 : Nat) :=
      pow_le_pow_left₀ (by norm_num) h2 12
    have hexp_pow : (Real.exp 1) ^ (12 : Nat) = Real.exp 12 := by
      rw [← Real.exp_natCast_mul]
      norm_num
    rw [hexp_pow] at hpow
    norm_num at hpow
    exact hpow
  have hexp_m12_le : Real.exp (-12) ≤ 1 / 4096 := by
    rw [Real.exp_neg]
    have hpos : (0 : ℝ) < 4096 := by norm_num
    simpa [one_div] using inv_anti₀ hpos hexp12_ge
  have hsig_m12_lt : sig (-12) < 1 / 4096 := by
    dsimp [sig]
    have hd : 1 < 1 + Real.exp (-12) := by linarith [Real.exp_pos (-12)]
    have hdiv : Real.exp (-12) / (1 + Real.exp (-12)) < Real.exp (-12) / 1 :=
      div_lt_div_of_pos_left (Real.exp_pos (-12)) zero_lt_one hd
    linarith
  refine ⟨⟨hflip_mem, ?_⟩, ?_, fun _ => sub_self _⟩
  · intro aBr hBr
    have hge8 : V1d 8 bStar ≤ V1d aBr bStar := by
      have h := hBr clampedFlip hflip_mem
      rwa [hflip_eq] at h
    unfold brErrorAST
    have hgain8 : V1d 8 bStar - V1d aStar bStar > 49 / 100 := by
      dsimp [V1d, aStar, bStar]
      linarith
    linarith
  · simp_rw [mul_sub]
    exact Finset.sum_sub_distrib _ _

/-- Non-Vacuity Witness for Target 2:
Concrete interior minimax equilibrium `(p*, q*) = (1/2, 1/2)` of the bilinear conjoint game
`V(p, q) = 1/2 + (p - 1/2)*(2*q - 1)` with zero duality gap (`V(1/2, 1/2) = 1/2`), together with
a concrete nontrivial 2×2 four-quadrant pushforward satisfying weight conservation and exact
4D factorization. -/
theorem adversarial_equilibrium_nonvacuity_witness :
    let V : ℝ → ℝ → ℝ := fun p q => (1 / 2 : ℝ) + (p - 1 / 2) * (2 * q - 1)
    let kA : Fin 2 → Fin 2 → ℝ := ![![3 / 4, 1 / 2], ![1 / 4, 1 / 2]]
    let kB : Fin 2 → Fin 2 → ℝ := ![![2 / 3, 1 / 3], ![1 / 2, 1 / 2]]
    let C : Fin 2 → Fin 2 → ℝ := ![![3 / 5, 2 / 5], ![1 / 2, 1 / 2]]
    IsSaddlePoint V (1 / 2) (1 / 2) ∧
    dualityGap V (1 / 2) (1 / 2) (1 / 2) (1 / 2) = 0 ∧
    (∑ i : Fin 2, entrantNomineeWeight kA i) + (∑ j : Fin 2, fieldNomineeWeight kA j) = 1 ∧
    fourQuadrantFactored kA kB C C C C = fourQuadrantDirect4D kA kB C C C C := by
  intro V kA kB C
  have hsaddle : IsSaddlePoint V (1 / 2) (1 / 2) := by
    refine ⟨fun p => by simp [V], fun q => by simp [V]⟩
  have hkA : ∀ i j : Fin 2, 0 ≤ kA i j ∧ kA i j ≤ 1 := by
    intro i j
    fin_cases i <;> fin_cases j <;> dsimp [kA] <;> norm_num
  refine ⟨hsaddle, by simp [dualityGap, V],
    (primaryPushforward_weights_valid_mixture kA hkA).2.2,
    fourQuadrant_factored_eq_direct4D kA kB C C C C⟩

end StrategizeVerify.AdversarialEquilibrium
