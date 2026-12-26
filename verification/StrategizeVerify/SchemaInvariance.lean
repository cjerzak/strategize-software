module

public import StrategizeVerify.SimplexAndExactOptimization

/-!
# Target 3: Neural Schema Invariances, Factor/Level Symmetries, & Baseline-Choice Regularization

Formal verification of schema-invariance guarantees in `strategize`:
- `strategize/R/neural_schema_encoding.R` (`neural_schema_encoding_version`,
  `neural_training_schema_encoding_version`)
- `strategize/R/two_step_model_outcome_neural.R` (commit `36bdeeac` nominal transport-code
  invariance in `neural_covariate_distribution_summary` & `neural_build_covariate_fused_tokens`;
  commit `39756405` `neural_covariate_reference_value_text`; commit `51c03318` tower
  respondent-deviation bilinear term; positional-free factor self-attention & level mixing)
- `strategize/tests/testthat/test-schema-invariance.R`
- Associated manuscripts: `Causalprob.tex` / `OC_Master.tex` (Table 1 & Eq. 1 baseline-free
  sum-to-zero vs reference-dropped regularization).
-/

@[expose] public section
namespace StrategizeVerify.SchemaInvariance

open scoped BigOperators
open StrategizeVerify.SimplexAndExactOptimization

/-- Models `neural_training_schema_encoding_version(token_info, control)` in
`strategize/R/neural_schema_encoding.R`: resolves explicit version (`1` or `2`), defaults fresh
fits (`hasInitSites = false`) to `2` and legacy site-initialized fits (`hasInitSites = true`)
to `1`, and rejects (`none`) out-of-range versions or `token_info` vs `control` disagreements. -/
def resolveTrainingSchemaVersion (tokenVer ctrlVer : Option Nat) (hasInitSites : Bool) :
    Option Nat :=
  let raw :=
    match tokenVer with
    | some v => v
    | none =>
      match ctrlVer with
      | some v => v
      | none => if hasInitSites then 1 else 2
  if !(raw == 1 || raw == 2) then
    none
  else
    match ctrlVer with
    | some cv => if (cv == 1 || cv == 2) && cv == raw then some raw else none
    | none => some raw

theorem resolveTrainingSchemaVersion_contract :
    resolveTrainingSchemaVersion none none false = some 2 ∧
    resolveTrainingSchemaVersion none none true = some 1 ∧
    resolveTrainingSchemaVersion (some 3) none false = none ∧
    (∀ v1 v2 : Nat, v1 ≠ v2 → ∀ b : Bool,
      resolveTrainingSchemaVersion (some v1) (some v2) b = none) ∧
    (∀ tv cv : Option Nat, ∀ b : Bool, ∀ v : Nat,
      resolveTrainingSchemaVersion tv cv b = some v →
        (v = 1 ∨ v = 2) ∧ (∀ c : Nat, cv = some c → c = v)) := by
  refine ⟨by decide, by decide, by decide, ?_, ?_⟩
  · intro v1 v2 hne b
    unfold resolveTrainingSchemaVersion
    dsimp only
    split_ifs with h1 h2
    · rfl
    · exfalso
      simp only [Bool.and_eq_true, beq_iff_eq] at h2
      exact hne h2.2.symm
    · rfl
  · intro tv cv b v hres
    have hbool12 : ∀ x : Nat, (!(x == 1 || x == 2)) = false → x = 1 ∨ x = 2 := by
      intro x hx
      simp only [Bool.not_eq_false', Bool.or_eq_true, beq_iff_eq] at hx
      exact hx
    cases tv with
    | none =>
      cases cv with
      | none =>
        cases b <;>
        · unfold resolveTrainingSchemaVersion at hres
          dsimp only at hres
          injection hres with hv
          subst hv
          exact ⟨by decide, fun _ hc => by cases hc⟩
      | some c =>
        unfold resolveTrainingSchemaVersion at hres
        dsimp only at hres
        cases hbad : !(c == 1 || c == 2)
        · rw [hbad] at hres
          cases hok : ((c == 1 || c == 2) && c == c)
          · rw [hok] at hres
            simp only [Bool.false_eq_true, ↓reduceIte] at hres
            cases hres
          · rw [hok] at hres
            simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hres
            subst hres
            exact ⟨hbool12 c hbad, fun c' hc' => by injection hc' with hcc; exact hcc.symm⟩
        · rw [hbad] at hres
          simp only [↓reduceIte] at hres
          cases hres
    | some t =>
      cases cv with
      | none =>
        unfold resolveTrainingSchemaVersion at hres
        dsimp only at hres
        cases hbad : !(t == 1 || t == 2)
        · rw [hbad] at hres
          simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hres
          subst hres
          exact ⟨hbool12 t hbad, fun _ hc => by cases hc⟩
        · rw [hbad] at hres
          simp only [↓reduceIte] at hres
          cases hres
      | some c =>
        unfold resolveTrainingSchemaVersion at hres
        dsimp only at hres
        cases hbad : !(t == 1 || t == 2)
        · rw [hbad] at hres
          cases hok : ((c == 1 || c == 2) && c == t)
          · rw [hok] at hres
            simp only [Bool.false_eq_true, ↓reduceIte] at hres
            cases hres
          · rw [hok] at hres
            simp only [Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hres
            have hct : c = t := by
              simp only [Bool.and_eq_true, beq_iff_eq] at hok
              exact hok.2
            subst hres
            exact ⟨hbool12 t hbad, fun c' hc' => by injection hc' with hcc; omega⟩
        · rw [hbad] at hres
          simp only [↓reduceIte] at hres
          cases hres

/-- Version-2 nominal covariate distribution summary (`neural_covariate_distribution_summary`
with `schema_encoding_version = 2` and `covariate_value_type = 1` in
`two_step_model_outcome_neural.R` lines 4882-4890). Retains sample count, missing rate,
distinct category cardinality, unique ratio, and binary indicator while zeroing all 10
numerical moment/quantile/integer-like slots. -/
structure NominalSummaryV2 where
  nPresent : Nat
  missingRate : ℝ
  uniqueCount : Nat
  uniqueRatio : ℝ
  binaryLike : ℝ
  numericMoments : Fin 10 → ℝ

noncomputable def nominalSummaryV2 {n : Nat} (xCol : Fin n → ℝ) (present : Fin n → Bool) :
    NominalSummaryV2 :=
  let validIdx : Finset (Fin n) := Finset.univ.filter (fun i => present i = true)
  let nPres := validIdx.card
  if nPres = 0 then
    { nPresent := 0
      missingRate := 1
      uniqueCount := 0
      uniqueRatio := 0
      binaryLike := 0
      numericMoments := fun _ => 0 }
  else
    let uniq := by classical exact (validIdx.image xCol).card
    { nPresent := nPres
      missingRate := 1 - (nPres : ℝ) / (max n 1 : Nat)
      uniqueCount := uniq
      uniqueRatio := (uniq : ℝ) / (nPres : ℝ)
      binaryLike := if uniq ≤ 2 then 1 else 0
      numericMoments := fun _ => 0 }

/-- Schema Encoding v2 Transport-Code Relabeling Invariance:
under ANY injective relabeling `f : ℝ → ℝ` of nominal category codes (e.g. `{1, 2, 3} ↦ {55, -8, 400}`
in `test-schema-invariance.R`), `nominalSummaryV2` is completely unchanged, including on rows
where missing entries hold arbitrary sentinel values (`999` vs `-999`). -/
theorem nominalSummaryV2_injective_relabeling_invariant {n : Nat}
    (xCol yCol : Fin n → ℝ) (present : Fin n → Bool) (f : ℝ → ℝ)
    (hf : Function.Injective f)
    (hagree : ∀ i : Fin n, present i = true → yCol i = f (xCol i)) :
    nominalSummaryV2 yCol present = nominalSummaryV2 xCol present := by
  classical
  unfold nominalSummaryV2
  set validIdx : Finset (Fin n) := Finset.univ.filter (fun i => present i = true)
  by_cases h0 : validIdx.card = 0
  · simp [h0]
  · have himg : validIdx.image yCol = (validIdx.image xCol).image f := by
      ext z
      simp only [Finset.mem_image, validIdx, Finset.mem_filter, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨i, hip, rfl⟩
        exact ⟨xCol i, ⟨i, hip, rfl⟩, (hagree i hip).symm⟩
      · rintro ⟨w, ⟨i, hip, rfl⟩, rfl⟩
        exact ⟨i, hip, hagree i hip⟩
    have hcard : (validIdx.image yCol).card = (validIdx.image xCol).card := by
      rw [himg, Finset.card_image_of_injective _ hf]
    simp [h0, hcard]

/-- Version-2 nominal fused value token (`neural_build_covariate_fused_tokens` in
`two_step_model_outcome_neural.R` lines 7895-8035, including float-code round-trip check
`code_idx = floor(raw + 0.5); valid_code = (raw == code_idx) & (0 <= code_idx < n_value_codes)`
at lines 7969-7974):
- returns `eMissing` when `observed = false`;
- when `observed = true`, rounds `codeIdx = ⌊rawCode + 1/2⌋` and projects `textTable[codeIdx]`
  via `wText` ONLY if `rawCode = (codeIdx : ℝ)`, `0 ≤ codeIdx < nCodes`, and
  `textPresent[codeIdx] = true`; otherwise emits the code-independent zero vector `0`. -/
noncomputable def nominalFusedValueTokenV2 {nCodes d : Nat}
    (textTable : Fin nCodes → Fin d → ℝ) (textPresent : Fin nCodes → Bool)
    (wText : Fin d → Fin d → ℝ) (eMissing : Fin d → ℝ)
    (rawCode : ℝ) (observed : Bool) : Fin d → ℝ :=
  open Classical in
  if !observed then
    eMissing
  else
    let codeIdx : Int := ⌊rawCode + 1 / 2⌋
    if rawCode = (codeIdx : ℝ) ∧ 0 ≤ codeIdx then
      if hhi : codeIdx.toNat < nCodes then
        let cIdx : Fin nCodes := ⟨codeIdx.toNat, hhi⟩
        if textPresent cIdx then
          fun m => ∑ k : Fin d, textTable cIdx k * wText k m
        else
          fun _ => 0
      else
        fun _ => 0
    else
      fun _ => 0

/-- Code-independent fallback, missingness preservation, code-address equivariance, and
non-integer float nominal code rejection (`code = 0.6` in `test-schema-invariance.R` line 77 &
`two_step_model_outcome_neural.R` lines 7969-7974) of v2 nominal fused tokens. -/
theorem nominalFusedValueTokenV2_fallback_and_readdressing_invariant {n1 n2 d : Nat}
    (T1 : Fin n1 → Fin d → ℝ) (P1 : Fin n1 → Bool)
    (T2 : Fin n2 → Fin d → ℝ) (P2 : Fin n2 → Bool)
    (noTextP : Fin n1 → Bool) (hNoText : ∀ c : Fin n1, noTextP c = false)
    (wText : Fin d → Fin d → ℝ) (eMissing : Fin d → ℝ)
    (rho : Fin n1 → Fin n2)
    (hT : ∀ c : Fin n1, T2 (rho c) = T1 c)
    (hP : ∀ c : Fin n1, P2 (rho c) = P1 c)
    (codeA codeB nonIntCode : ℝ)
    (hNonInt : ∀ z : Int, nonIntCode ≠ (z : ℝ))
    (c : Fin n1) :
    nominalFusedValueTokenV2 T1 noTextP wText eMissing codeA true = (fun _ => 0) ∧
    nominalFusedValueTokenV2 T1 noTextP wText eMissing codeA true =
      nominalFusedValueTokenV2 T1 noTextP wText eMissing codeB true ∧
    nominalFusedValueTokenV2 T1 noTextP wText eMissing codeA false = eMissing ∧
    nominalFusedValueTokenV2 T2 P2 wText eMissing ((rho c).val : ℝ) true =
      nominalFusedValueTokenV2 T1 P1 wText eMissing (c.val : ℝ) true ∧
    nominalFusedValueTokenV2 T1 P1 wText eMissing nonIntCode true = (fun _ => 0) ∧
    nominalFusedValueTokenV2 T1 P1 wText eMissing (3 / 5 : ℝ) true = (fun _ => 0) := by
  classical
  have hzero : ∀ q : ℝ,
      nominalFusedValueTokenV2 T1 noTextP wText eMissing q true = (fun _ => 0) := by
    intro q
    unfold nominalFusedValueTokenV2
    dsimp only
    split_ifs with h0 h1 h2 h3
    · cases h0
    · rw [hNoText] at h3
      cases h3
    · rfl
    · rfl
    · rfl
  have hfloor_nat : ∀ k : Nat, ⌊(k : ℝ) + 1 / 2⌋ = (k : Int) := by
    intro k
    rw [Int.floor_eq_iff]
    push_cast
    constructor <;> linarith
  have hnat : ∀ {n : Nat} (T : Fin n → Fin d → ℝ) (P : Fin n → Bool) (idx : Fin n),
      nominalFusedValueTokenV2 T P wText eMissing (idx.val : ℝ) true =
        if P idx then (fun m => ∑ k : Fin d, T idx k * wText k m) else (fun _ => 0) := by
    intro n T P idx
    unfold nominalFusedValueTokenV2
    dsimp only
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    have hf : ⌊(idx.val : ℝ) + 1 / 2⌋ = (idx.val : Int) := hfloor_nat idx.val
    rw [hf]
    have hok : (idx.val : ℝ) = ((idx.val : Int) : ℝ) ∧ (0 : Int) ≤ (idx.val : Int) :=
      ⟨by push_cast; rfl, Int.natCast_nonneg _⟩
    have hlt : (idx.val : Int).toNat < n := by
      rw [Int.toNat_natCast]
      exact idx.isLt
    simp only [hok, hlt, and_self, ↓reduceIte, ↓reduceDIte]
    have hfin : (⟨(idx.val : Int).toNat, hlt⟩ : Fin n) = idx := by
      ext
      exact Int.toNat_natCast idx.val
    rw [hfin]
  have hnonint_zero : ∀ q : ℝ, (∀ z : Int, q ≠ (z : ℝ)) →
      nominalFusedValueTokenV2 T1 P1 wText eMissing q true = (fun _ => 0) := by
    intro q hq
    unfold nominalFusedValueTokenV2
    dsimp only
    split_ifs with h0 h1 h2 h3
    · cases h0
    · exact absurd h1.1 (hq _)
    · rfl
    · rfl
    · rfl
  have h35 : ∀ z : Int, (3 / 5 : ℝ) ≠ (z : ℝ) := by
    intro z hz
    have h1 : (5 : ℝ) * (3 / 5 : ℝ) = (5 : ℝ) * (z : ℝ) := congrArg (5 * ·) hz
    have h2 : ((5 * z : Int) : ℝ) = ((3 : Int) : ℝ) := by push_cast; linarith
    have h3 : 5 * z = 3 := Int.cast_injective h2
    omega
  refine ⟨hzero codeA, (hzero codeA).trans (hzero codeB).symm, ?_, ?_,
          hnonint_zero nonIntCode hNonInt, hnonint_zero (3 / 5 : ℝ) h35⟩
  · simp only [nominalFusedValueTokenV2, Bool.not_false, ↓reduceIte]
  · rw [hnat T2 P2 (rho c), hnat T1 P1 c, hP c, hT c]

/-- Negative-Control Counterexample 3A (Legacy `schema_encoding_version = 1` nominal transport-code
leakage in `two_step_model_outcome_neural.R` & `test-schema-invariance.R` line 71):
Without v2 nominal zeroing, raw transport codes enter `z * W_shared` and sample moments, so
relabeling category codes `1 ↦ 100` changes the legacy fallback token from `(1, 2)` to `(100, 200)`
and shifts the summary mean from `3/2` to `101/2`. -/
theorem legacy_v1_nominal_code_sensitivity_counterexample :
    let wShared : Fin 2 → ℝ := ![1, 2]
    let legacyTok : ℝ → Fin 2 → ℝ := fun code j => code * wShared j
    let meanA : ℝ := (1 + 2) / 2
    let meanB : ℝ := (1 + 100) / 2
    legacyTok 1 ≠ legacyTok 100 ∧ meanA ≠ meanB := by
  constructor
  · intro h
    have h0 := congrFun h 0
    dsimp at h0
    norm_num at h0
  · norm_num

/-- Positional-free scaled dot-product self-attention layer over `D` factor/covariate tokens
(`two_step_model_outcome_neural.R`): because conjoint factor order is arbitrary, no positional
index bias is added inside attention. -/
noncomputable def selfAttnLayer {D m : Nat}
    (qProj kProj vProj : (Fin m → ℝ) → (Fin m → ℝ))
    (X : Fin D → Fin m → ℝ) (i : Fin D) (c : Fin m) : ℝ :=
  let score : Fin D → Fin D → ℝ := fun a b => ∑ r : Fin m, qProj (X a) r * kProj (X b) r
  (∑ j : Fin D, Real.exp (score i j) * vProj (X j) c) /
    (∑ k : Fin D, Real.exp (score i k))

/-- Permutation equivariance of positional-free self-attention and strict permutation invariance
of mean-pooled candidate representations under ANY factor-ordering permutation `σ ∈ S_D`. -/
theorem selfAttn_equivariant_and_pooled_factor_perm_invariant {D m : Nat}
    (qProj kProj vProj : (Fin m → ℝ) → (Fin m → ℝ))
    (X : Fin D → Fin m → ℝ) (sigma : Equiv.Perm (Fin D)) :
    (selfAttnLayer qProj kProj vProj (X ∘ sigma) =
      (selfAttnLayer qProj kProj vProj X) ∘ sigma) ∧
    ((fun c : Fin m => (∑ i : Fin D, selfAttnLayer qProj kProj vProj (X ∘ sigma) i c) / (D : ℝ)) =
      (fun c : Fin m => (∑ i : Fin D, selfAttnLayer qProj kProj vProj X i c) / (D : ℝ))) := by
  have hequiv : selfAttnLayer qProj kProj vProj (X ∘ sigma) =
      (selfAttnLayer qProj kProj vProj X) ∘ sigma := by
    funext i c
    unfold selfAttnLayer
    dsimp only [Function.comp_apply]
    have hnum :
        (∑ j : Fin D,
          Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X (sigma j)) r) *
            vProj (X (sigma j)) c) =
        ∑ j : Fin D,
          Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X j) r) * vProj (X j) c :=
      Equiv.sum_comp sigma (fun j =>
        Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X j) r) * vProj (X j) c)
    have hden :
        (∑ k : Fin D,
          Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X (sigma k)) r)) =
        ∑ k : Fin D,
          Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X k) r) :=
      Equiv.sum_comp sigma (fun k =>
        Real.exp (∑ r : Fin m, qProj (X (sigma i)) r * kProj (X k) r))
    rw [hnum, hden]
  refine ⟨hequiv, ?_⟩
  funext c
  rw [hequiv]
  dsimp only [Function.comp_apply]
  rw [Equiv.sum_comp sigma (fun i => selfAttnLayer qProj kProj vProj X i c)]

/-- Level-relabeling invariance of soft factor-level embedding mixtures `∑_l π_l E_l` and
equivariance of optimal exponential-tilting policies under ANY level permutation `τ ∈ S_L`. -/
theorem softLevelMix_invariant_and_expTilt_level_equivariant {L m : Nat} [NeZero L]
    (pi p0 u : Fin L → ℝ) (E : Fin L → Fin m → ℝ) (lam : ℝ)
    (tau : Equiv.Perm (Fin L)) :
    ((fun c : Fin m => ∑ l : Fin L, (pi ∘ tau) l * (E ∘ tau) l c) =
      (fun c : Fin m => ∑ l : Fin L, pi l * E l c)) ∧
    (expTilt (p0 ∘ tau) (u ∘ tau) lam = (expTilt p0 u lam) ∘ tau) := by
  constructor
  · funext c
    exact Equiv.sum_comp tau (fun l => pi l * E l c)
  · funext l
    unfold expTilt expTiltZ
    dsimp only [Function.comp_apply]
    have hZ : (∑ j : Fin L, p0 (tau j) * Real.exp (u (tau j) / lam)) =
        ∑ j : Fin L, p0 j * Real.exp (u j / lam) :=
      Equiv.sum_comp tau (fun j => p0 j * Real.exp (u j / lam))
    rw [hZ]

/-- Categorical reference-respondent value-text mean (`neural_covariate_reference_value_text`
in `two_step_model_outcome_neural.R` lines 9153-9160, commit `39756405`): averages present
rows of the normalized value-text table with safe `max(count, 1)` denominator. -/
noncomputable def referenceCategoryText {nCodes d : Nat}
    (flatText : Fin nCodes → Fin d → ℝ) (present : Fin nCodes → Bool) (m : Fin d) : ℝ :=
  let count : ℝ := ∑ c : Fin nCodes, if present c then (1 : ℝ) else 0
  let total : ℝ := ∑ c : Fin nCodes, if present c then flatText c m else 0
  total / max count 1

/-- Tower respondent-deviation bilinear utility offset `<B (r - r_ref), cand>`
(`two_step_model_outcome_neural.R`, commit `51c03318`). -/
def respondentDeviationTerm {d : Nat} (B : Fin d → Fin d → ℝ) (r rRef cand : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, ∑ j : Fin d, B i j * (r i - rRef i) * cand j

/-- Code-permutation invariance of `referenceCategoryText` and exact zero-offset property of
`respondentDeviationTerm` at the study-average reference respondent (`r = rRef`) and under
Muon zero-initialization (`B = 0`). -/
theorem referenceCategoryText_invariant_and_rdev_zero {nCodes d : Nat}
    (flatText : Fin nCodes → Fin d → ℝ) (present : Fin nCodes → Bool)
    (sigma : Equiv.Perm (Fin nCodes))
    (B : Fin d → Fin d → ℝ) (r rRef cand : Fin d → ℝ) :
    referenceCategoryText (flatText ∘ sigma) (present ∘ sigma) =
      referenceCategoryText flatText present ∧
    respondentDeviationTerm B rRef rRef cand = 0 ∧
    respondentDeviationTerm (fun _ _ => 0) r rRef cand = 0 := by
  refine ⟨?_, ?_, ?_⟩
  · funext m
    unfold referenceCategoryText
    dsimp only [Function.comp_apply]
    have hcnt : (∑ c : Fin nCodes, if present (sigma c) then (1 : ℝ) else 0) =
        ∑ c : Fin nCodes, if present c then (1 : ℝ) else 0 :=
      Equiv.sum_comp sigma (fun c => if present c then (1 : ℝ) else 0)
    have htot : (∑ c : Fin nCodes, if present (sigma c) then flatText (sigma c) m else 0) =
        ∑ c : Fin nCodes, if present c then flatText c m else 0 :=
      Equiv.sum_comp sigma (fun c => if present c then flatText c m else 0)
    rw [hcnt, htot]
  · unfold respondentDeviationTerm
    simp
  · unfold respondentDeviationTerm
    simp

/-- Negative-Control Counterexample 3B (Pre-`39756405` rounded-mean category code lookup breaks
categorical relabeling invariance):
With 3 present categories having scalar texts `T = ![10, 20, 90]` and two respondents equally
split between the first and third categories (codes `0` and `2`, mean code `1`), rounding the
mean code selects category `1`'s text (`20`), whereas swapping codes `1 ↔ 2` (`T' = ![10, 90, 20]`,
observed codes `0` and `1`, rounded half-up mean code `1`) selects `90 ≠ 20`. By contrast,
`referenceCategoryText` evaluates to `40` under both labelings. -/
theorem meanCodeRounding_relabeling_counterexample :
    let T1 : Fin 3 → Fin 1 → ℝ := fun c _ => (![10, 20, 90] : Fin 3 → ℝ) c
    let T2 : Fin 3 → Fin 1 → ℝ := fun c _ => (![10, 90, 20] : Fin 3 → ℝ) c
    let pres : Fin 3 → Bool := fun _ => true
    let roundedLookup1 : ℝ := T1 1 0
    let roundedLookup2 : ℝ := T2 1 0
    roundedLookup1 = 20 ∧ roundedLookup2 = 90 ∧ roundedLookup1 ≠ roundedLookup2 ∧
    referenceCategoryText T1 pres 0 = 40 ∧ referenceCategoryText T2 pres 0 = 40 := by
  refine ⟨rfl, rfl, by dsimp; norm_num, ?_, ?_⟩
  · unfold referenceCategoryText
    simp [Fin.sum_univ_three]
    norm_num
  · unfold referenceCategoryText
    simp [Fin.sum_univ_three]
    norm_num

/-- Symmetric baseline-free 3-level ridge objective with unpenalized intercept `α`
(`L(α, θ) = ∑_{l=0}^2 (y_l - (α + θ_l))^2 + ∑_{l=0}^2 θ_l^2`). -/
def symRidgeLoss3 (y : Fin 3 → ℝ) (alpha : ℝ) (theta : Fin 3 → ℝ) : ℝ :=
  (∑ l : Fin 3, (y l - (alpha + theta l)) ^ 2) + (∑ l : Fin 3, (theta l) ^ 2)

noncomputable def symRidgeAlpha3 (y : Fin 3 → ℝ) : ℝ :=
  (y 0 + y 1 + y 2) / 3

noncomputable def symRidgeTheta3 (y : Fin 3 → ℝ) (l : Fin 3) : ℝ :=
  (y l - symRidgeAlpha3 y) / 2

noncomputable def symRidgePred3 (y : Fin 3 → ℝ) (l : Fin 3) : ℝ :=
  symRidgeAlpha3 y + symRidgeTheta3 y l

/-- Baseline-choice invariance and global quadratic optimality of symmetric full-level ridge:
`(symRidgeAlpha3 y, symRidgeTheta3 y)` uniquely minimizes `symRidgeLoss3 y`, satisfies the
ANOVA sum-to-zero constraint `∑_l θ*_l = 0` automatically, and produces fitted predictions
`symRidgePred3` that commute with ANY level permutation `τ ∈ S_3`. -/
theorem symmetricRidge_global_optimal_and_baseline_invariant (y : Fin 3 → ℝ)
    (alpha : ℝ) (theta : Fin 3 → ℝ) (tau : Equiv.Perm (Fin 3)) :
    (∑ l : Fin 3, symRidgeTheta3 y l = 0) ∧
    symRidgeLoss3 y alpha theta - symRidgeLoss3 y (symRidgeAlpha3 y) (symRidgeTheta3 y) =
      3 * ((alpha - symRidgeAlpha3 y) + (theta 0 + theta 1 + theta 2) / 3) ^ 2 +
      2 * ((theta 0 - symRidgeTheta3 y 0) ^ 2 +
           (theta 1 - symRidgeTheta3 y 1) ^ 2 +
           (theta 2 - symRidgeTheta3 y 2) ^ 2) -
      ((theta 0 + theta 1 + theta 2) ^ 2) / 3 ∧
    symRidgeLoss3 y (symRidgeAlpha3 y) (symRidgeTheta3 y) ≤ symRidgeLoss3 y alpha theta ∧
    symRidgePred3 (y ∘ tau) = (symRidgePred3 y) ∘ tau := by
  have hzero : ∑ l : Fin 3, symRidgeTheta3 y l = 0 := by
    rw [Fin.sum_univ_three]
    unfold symRidgeTheta3 symRidgeAlpha3
    ring
  have hid : symRidgeLoss3 y alpha theta -
      symRidgeLoss3 y (symRidgeAlpha3 y) (symRidgeTheta3 y) =
      3 * ((alpha - symRidgeAlpha3 y) + (theta 0 + theta 1 + theta 2) / 3) ^ 2 +
      2 * ((theta 0 - symRidgeTheta3 y 0) ^ 2 +
           (theta 1 - symRidgeTheta3 y 1) ^ 2 +
           (theta 2 - symRidgeTheta3 y 2) ^ 2) -
      ((theta 0 + theta 1 + theta 2) ^ 2) / 3 := by
    unfold symRidgeLoss3 symRidgeTheta3 symRidgeAlpha3
    simp only [Fin.sum_univ_three]
    ring
  have hge : symRidgeLoss3 y (symRidgeAlpha3 y) (symRidgeTheta3 y) ≤
      symRidgeLoss3 y alpha theta := by
    have hcs : ((theta 0 + theta 1 + theta 2) ^ 2) / 3 ≤
        (theta 0 - symRidgeTheta3 y 0) ^ 2 +
        (theta 1 - symRidgeTheta3 y 1) ^ 2 +
        (theta 2 - symRidgeTheta3 y 2) ^ 2 := by
      have hsum_d : (theta 0 - symRidgeTheta3 y 0) +
          (theta 1 - symRidgeTheta3 y 1) +
          (theta 2 - symRidgeTheta3 y 2) = theta 0 + theta 1 + theta 2 := by
        rw [Fin.sum_univ_three] at hzero
        linarith
      rw [← hsum_d]
      set d0 := theta 0 - symRidgeTheta3 y 0
      set d1 := theta 1 - symRidgeTheta3 y 1
      set d2 := theta 2 - symRidgeTheta3 y 2
      have hsq_nn : 0 ≤ (d0 - d1) ^ 2 + (d1 - d2) ^ 2 + (d2 - d0) ^ 2 := by positivity
      linarith
    linarith [hid, hcs, sq_nonneg ((alpha - symRidgeAlpha3 y) + (theta 0 + theta 1 + theta 2) / 3),
              sq_nonneg (theta 0 - symRidgeTheta3 y 0),
              sq_nonneg (theta 1 - symRidgeTheta3 y 1),
              sq_nonneg (theta 2 - symRidgeTheta3 y 2)]
  refine ⟨hzero, hid, hge, ?_⟩
  funext l
  unfold symRidgePred3 symRidgeTheta3 symRidgeAlpha3
  dsimp only [Function.comp_apply]
  have hsum_tau : y (tau 0) + y (tau 1) + y (tau 2) = y 0 + y 1 + y 2 := by
    have hs := Equiv.sum_comp tau y
    simpa only [Fin.sum_univ_three] using hs
  rw [hsum_tau]

/-- Negative-Control Counterexample 3C (Naive one-hot reference-level dropping breaks
baseline-choice invariance under `L2` regularization, even with an unpenalized intercept `α`):
For cell outcomes `y = ![0, 1, 3]`:
- Dropping baseline `b = 0` (`θ 0 = 0`) has unique global optimum `α* = 1, θ* = ![0, 0, 1]`,
  yielding fitted predictions `ŷ^{(b=0)} = ![1, 1, 2]` (collapsing the level 1-vs-0 contrast to `0`!).
- Dropping baseline `b = 2` (`θ 2 = 0`) has unique global optimum `α* = 7/4, θ* = ![-7/8, -3/8, 0]`,
  yielding fitted predictions `ŷ^{(b=2)} = ![7/8, 11/8, 7/4]` (`ŷ_0 = 7/8 ≠ 1` and contrast `1/2 ≠ 0`). -/
theorem naive_reference_drop_breaks_baseline_invariance_counterexample :
    let y : Fin 3 → ℝ := ![0, 1, 3]
    let alphaDrop0 : ℝ := 1
    let thetaDrop0 : Fin 3 → ℝ := ![0, 0, 1]
    let predDrop0 : Fin 3 → ℝ := fun l => alphaDrop0 + thetaDrop0 l
    let alphaDrop2 : ℝ := 7 / 4
    let thetaDrop2 : Fin 3 → ℝ := ![-7 / 8, -3 / 8, 0]
    let predDrop2 : Fin 3 → ℝ := fun l => alphaDrop2 + thetaDrop2 l
    (∀ a : ℝ, ∀ t : Fin 3 → ℝ, t 0 = 0 →
      symRidgeLoss3 y alphaDrop0 thetaDrop0 ≤ symRidgeLoss3 y a t) ∧
    (∀ a : ℝ, ∀ t : Fin 3 → ℝ, t 2 = 0 →
      symRidgeLoss3 y alphaDrop2 thetaDrop2 ≤ symRidgeLoss3 y a t) ∧
    predDrop0 0 = 1 ∧ predDrop2 0 = 7 / 8 ∧ predDrop0 0 ≠ predDrop2 0 ∧
    (predDrop0 1 - predDrop0 0 = 0) ∧ (predDrop2 1 - predDrop2 0 = 1 / 2) := by
  intro y alphaDrop0 thetaDrop0 predDrop0 alphaDrop2 thetaDrop2 predDrop2
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro a t ht0
    have hdiff : symRidgeLoss3 y a t - symRidgeLoss3 y alphaDrop0 thetaDrop0 =
        3 * ((a - 1) + (t 1 + (t 2 - 1)) / 3) ^ 2 +
        (5 / 3 : ℝ) * (t 1 - (t 2 - 1) / 5) ^ 2 +
        (8 / 5 : ℝ) * (t 2 - 1) ^ 2 := by
      unfold symRidgeLoss3
      simp only [Fin.sum_univ_three]
      rw [ht0]
      dsimp [y, alphaDrop0, thetaDrop0]
      ring
    have hnn : 0 ≤ 3 * ((a - 1) + (t 1 + (t 2 - 1)) / 3) ^ 2 +
        (5 / 3 : ℝ) * (t 1 - (t 2 - 1) / 5) ^ 2 +
        (8 / 5 : ℝ) * (t 2 - 1) ^ 2 := by positivity
    linarith
  · intro a t ht2
    have hdiff : symRidgeLoss3 y a t - symRidgeLoss3 y alphaDrop2 thetaDrop2 =
        3 * ((a - 7 / 4) + ((t 0 + 7 / 8) + (t 1 + 3 / 8)) / 3) ^ 2 +
        (5 / 3 : ℝ) * ((t 0 + 7 / 8) - (t 1 + 3 / 8) / 5) ^ 2 +
        (8 / 5 : ℝ) * (t 1 + 3 / 8) ^ 2 := by
      unfold symRidgeLoss3
      simp only [Fin.sum_univ_three]
      rw [ht2]
      dsimp [y, alphaDrop2, thetaDrop2]
      ring
    have hnn : 0 ≤ 3 * ((a - 7 / 4) + ((t 0 + 7 / 8) + (t 1 + 3 / 8)) / 3) ^ 2 +
        (5 / 3 : ℝ) * ((t 0 + 7 / 8) - (t 1 + 3 / 8) / 5) ^ 2 +
        (8 / 5 : ℝ) * (t 1 + 3 / 8) ^ 2 := by positivity
    linarith
  · dsimp [predDrop0, alphaDrop0, thetaDrop0]; norm_num
  · dsimp [predDrop2, alphaDrop2, thetaDrop2]; norm_num
  · dsimp [predDrop0, predDrop2, alphaDrop0, alphaDrop2, thetaDrop0, thetaDrop2]; norm_num
  · dsimp [predDrop0, alphaDrop0, thetaDrop0]; norm_num
  · dsimp [predDrop2, alphaDrop2, thetaDrop2]; norm_num

/-- Non-Vacuity Witness for Target 3:
Concrete 4-observation nominal column with missing row (`![1, 1, 2, 999]` vs `![55, 55, -8, -999]`
under `present = ![true, true, true, false]`), 2-factor self-attention profile under factor swap
`Equiv.swap 0 1`, and 3-level symmetric ridge under level swap `Equiv.swap 0 2`. -/
theorem schema_invariance_nonvacuity_witness :
    let xA : Fin 4 → ℝ := ![1, 1, 2, 999]
    let xB : Fin 4 → ℝ := ![-10, -10, -20, -999]
    let pres : Fin 4 → Bool := ![true, true, true, false]
    let X : Fin 2 → Fin 2 → ℝ := ![![1, 0], ![0, 2]]
    let y : Fin 3 → ℝ := ![0, 1, 3]
    nominalSummaryV2 xB pres = nominalSummaryV2 xA pres ∧
    (nominalSummaryV2 xA pres).nPresent = 3 ∧
    ((fun c : Fin 2 => (∑ i : Fin 2, selfAttnLayer id id id (X ∘ Equiv.swap 0 1) i c) / 2) =
      (fun c : Fin 2 => (∑ i : Fin 2, selfAttnLayer id id id X i c) / 2)) ∧
    symRidgePred3 (y ∘ Equiv.swap 0 2) = (symRidgePred3 y) ∘ Equiv.swap 0 2 := by
  intro xA xB pres X y
  have hinj : Function.Injective (fun z : ℝ => (-10 : ℝ) * z) := by
    intro u v huv; linarith
  have hagree : ∀ i : Fin 4, pres i = true → xB i = (-10 : ℝ) * xA i := by
    intro i hi
    fin_cases i
    · dsimp [xA, xB]; norm_num
    · dsimp [xA, xB]; norm_num
    · dsimp [xA, xB]; norm_num
    · dsimp [pres] at hi; contradiction
  have hsum_inv := nominalSummaryV2_injective_relabeling_invariant xA xB pres _ hinj hagree
  have hpres3 : (nominalSummaryV2 xA pres).nPresent = 3 := by
    unfold nominalSummaryV2
    decide
  refine ⟨hsum_inv, hpres3,
    (selfAttn_equivariant_and_pooled_factor_perm_invariant id id id X (Equiv.swap 0 1)).2,
    (symmetricRidge_global_optimal_and_baseline_invariant y 0 (fun _ => 0) (Equiv.swap 0 2)).2.2.2⟩

end StrategizeVerify.SchemaInvariance
