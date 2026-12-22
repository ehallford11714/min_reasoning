import Costs

/-!
# Response profiles and delayed binary questions
kineteq.ai research
-/

noncomputable section

namespace Shade.Memory
variable {X Q S : Type*} [Fintype X] {p : X → Q → ℝ} {ε : ℝ}

/-- For a surjective statistic, both inequalities reduce to verifying
which pairs conflict. -/
theorem statistic_cost [Fintype S] (he : 0 ≤ ε) (f : X → S)
    (hs : Function.Surjective f) (h : ∀ x y, Conflict p ε x y ↔ f x ≠ f y) :
    chromatic p ε he = Fintype.card S := by
  apply Nat.le_antisymm
  · apply (chromatic_le_iff he).mpr
    refine ⟨fun x => Fintype.equivFin S (f x), ?_⟩
    exact fun x y hxy heq => (h x y).mp hxy ((Fintype.equivFin S).injective heq)
  · apply clique_lower he (Function.surjInv hs)
    intro i j hij
    rw [h, Function.surjInv_eq hs, Function.surjInv_eq hs]
    exact hij

/-- Number of different response rows. No finiteness of the questions
or scores is needed. -/
def rowCount (f : X → S) : ℕ := by
  classical
  letI := Fintype.ofSurjective (Set.rangeFactorization f) Set.rangeFactorization_surjective
  exact Fintype.card (Set.range f)

theorem row_cost (he : 0 ≤ ε) (f : X → S)
    (h : ∀ x y, Conflict p ε x y ↔ f x ≠ f y) :
    chromatic p ε he = rowCount f := by
  classical
  letI := Fintype.ofSurjective (Set.rangeFactorization f) Set.rangeFactorization_surjective
  apply statistic_cost he (Set.rangeFactorization f) Set.rangeFactorization_surjective
  intro x y
  rw [h]
  apply not_congr
  symm
  exact Subtype.ext_iff

/-- Exact response preservation is the number of different rows. -/
theorem exact_cost (p : X → Q → ℝ) :
    chromatic p 0 le_rfl = rowCount p := by
  apply row_cost
  intro x y
  constructor
  · rintro ⟨q,hq⟩ hxy
    rw [hxy, sub_self, abs_zero, mul_zero] at hq
    exact lt_irrefl _ hq
  · intro hn
    by_contra h
    apply hn
    funext q
    by_contra hq
    exact h ⟨q, by rw [mul_zero]; exact abs_pos.mpr (sub_ne_zero.mpr hq)⟩

/-- Zero or one as a scalar probability. -/
def bitScore (b : Bool) : ℝ := if b then 1 else 0

def binary (f : X → Q → Bool) (x : X) (q : Q) : ℝ := bitScore (f x q)

omit [Fintype X] in
theorem binary_conflict (he : 0 ≤ ε) (hsmall : 2 * ε < 1)
    (f : X → Q → Bool) (x y : X) : Conflict (binary f) ε x y ↔ f x ≠ f y := by
  constructor
  · rintro ⟨q,hq⟩ hxy
    unfold binary at hq
    rw [hxy, sub_self, abs_zero] at hq
    linarith
  · intro hn
    have hw : ∃ q, f x q ≠ f y q := by
      by_contra h
      apply hn
      exact funext fun q => by_contra fun hq => h ⟨q,hq⟩
    obtain ⟨q,hq⟩ := hw
    refine ⟨q, ?_⟩
    unfold binary
    have hunit : |bitScore (f x q) - bitScore (f y q)| = 1 := by
      cases h₁ : f x q <;> cases h₂ : f y q <;> simp [h₁,h₂,bitScore] at hq ⊢
    rw [hunit]
    exact hsmall

theorem binary_cost (he : 0 ≤ ε) (hsmall : 2 * ε < 1) (f : X → Q → Bool) :
    chromatic (binary f) ε he = rowCount f :=
  row_cost he f (binary_conflict he hsmall f)

/-- Every independent pattern on m reachable bits costs m bits even if
the original state contains more data. -/
theorem independent_bits {m : ℕ} (he : 0 ≤ ε) (hsmall : 2 * ε < 1)
    (f : X → Fin m → Bool) (hs : Function.Surjective f) :
    bits (binary f) ε he = m := by
  unfold bits
  rw [statistic_cost he f hs (binary_conflict he hsmall f), Fintype.card_pi_const,
    Fintype.card_bool, Nat.clog_pow _ _ (by decide)]

/-- Binary INDEX with the question withheld until after encoding. -/
theorem delayed_index (M : ℕ) (he : 0 ≤ ε) (hsmall : 2 * ε < 1) :
    bits (binary (fun x : Fin M → Bool => x)) ε he = M :=
  independent_bits he hsmall _ Function.surjective_id

/-- Revealing that the question must address one of m distinct coordinates
leaves a cost of exactly m bits. -/
theorem candidate_indices {m M : ℕ} (he : 0 ≤ ε) (hsmall : 2 * ε < 1)
    (idx : Fin m → Fin M) (hi : Function.Injective idx) :
    bits (binary (fun x : Fin M → Bool => x ∘ idx)) ε he = m :=
  independent_bits he hsmall _ hi.surjective_comp_right

/-- When the index is public before encoding, just one bit is necessary
and sufficient for each nonempty single-index menu. -/
theorem known_index {M : ℕ} (i : Fin M) (he : 0 ≤ ε) (hsmall : 2 * ε < 1) :
    bits (binary (fun (x : Fin M → Bool) (_ : Fin 1) => x i)) ε he = 1 :=
  candidate_indices he hsmall (fun _ : Fin 1 => i) (fun _ _ _ => Subsingleton.elim _ _)

/-- A restricted collection of stimuli can repeat its bits arbitrarily.
If every independent bit is queried at least once then the number of
repetitions makes no difference. -/
theorem repeated_queries {m : ℕ} (he : 0 ≤ ε) (hsmall : 2 * ε < 1)
    (idx : Q → Fin m) (hs : Function.Surjective idx) :
    bits (binary (fun x : Fin m → Bool => x ∘ idx)) ε he = m := by
  apply le_antisymm
  · have hu := Nat.clog_mono_right 2 (subquestions_le
      (binary (fun x : Fin m → Bool => x)) idx he)
    exact hu.trans (delayed_index m he hsmall).le
  · have hl := Nat.clog_mono_right 2 (subquestions_le
      (binary (fun x : Fin m → Bool => x ∘ idx)) (Function.surjInv hs) he)
    simp only [binary, Function.comp_apply, Function.surjInv_eq hs] at hl
    exact (delayed_index m he hsmall).ge.trans hl

end Shade.Memory
