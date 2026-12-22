import ShadeMemory

/-!
# Symbol and bit costs
kineteq.ai research

The graph threshold is twice the tolerance argument of `chromatic`.
All code lengths below are fixed length. Static shared reader storage,
running time and temporary space are outside the objective.
-/

noncomputable section
open scoped Classical
namespace Shade.Memory

variable {X Q C : Type*} {p p' : X → Q → ℝ} {ε δ : ℝ} {k b : ℕ}

/-- Codes with unrestricted scalar readers. -/
def Feasible (p : X → Q → ℝ) (ε : ℝ) (k : ℕ) : Prop :=
  ∃ (c : X → Fin k) (r : Fin k → Q → ℝ), ∀ x q, |p x q - r (c x) q| ≤ ε

def Colorable (p : X → Q → ℝ) (ε : ℝ) (k : ℕ) : Prop :=
  ∃ c : X → Fin k, Proper p ε c

variable [Fintype X]

theorem feasible_iff_colorable : Feasible p ε k ↔ Colorable p ε k := by
  exact exists_congr fun _ => reader_iff

theorem injective_coloring (p : X → Q → ℝ) (he : 0 ≤ ε) :
    Colorable p ε (Fintype.card X) := by
  refine ⟨Fintype.equivFin X, ?_⟩
  intro x y h hc
  have hxy := (Fintype.equivFin X).injective hc
  subst y
  exact conflict_irrefl he x h

/-- The least cardinality among finite alphabets giving a proper coloring. -/
def chromatic (p : X → Q → ℝ) (ε : ℝ) (he : 0 ≤ ε) : ℕ :=
  Nat.find (show ∃ k, Colorable p ε k from ⟨_, injective_coloring p he⟩)

theorem chromatic_spec (p : X → Q → ℝ) (he : 0 ≤ ε) :
    Colorable p ε (chromatic p ε he) :=
  Nat.find_spec (show ∃ k, Colorable p ε k from ⟨_, injective_coloring p he⟩)

theorem chromatic_le_iff (he : 0 ≤ ε) :
    chromatic p ε he ≤ k ↔ Colorable p ε k := by
  constructor
  · intro hk
    obtain ⟨c,hc⟩ := chromatic_spec p he
    exact ⟨fun x => Fin.castLE hk (c x),
      fun x y h heq => hc x y h (Fin.castLE_injective hk heq)⟩
  · intro h
    exact Nat.find_min' (show ∃ k, Colorable p ε k from ⟨_, injective_coloring p he⟩) h

/-- Exact symbol threshold. -/
theorem symbols_iff (he : 0 ≤ ε) :
    Feasible p ε k ↔ chromatic p ε he ≤ k :=
  feasible_iff_colorable.trans (chromatic_le_iff he).symm

theorem probability_symbols_iff (he : 0 ≤ ε)
    (hp : ∀ x q, 0 ≤ p x q ∧ p x q ≤ 1) :
    (∃ (c : X → Fin k) (r : Fin k → Q → ℝ), (∀ a q, 0 ≤ r a q ∧ r a q ≤ 1) ∧
      ∀ x q, |p x q - r (c x) q| ≤ ε) ↔ chromatic p ε he ≤ k := by
  rw [chromatic_le_iff]
  exact exists_congr fun _ => probability_reader_iff hp

theorem chromatic_le_card (p : X → Q → ℝ) (he : 0 ≤ ε) :
    chromatic p ε he ≤ Fintype.card X :=
  (chromatic_le_iff he).mpr (injective_coloring p he)

theorem chromatic_pos [Nonempty X] (p : X → Q → ℝ) (he : 0 ≤ ε) :
    0 < chromatic p ε he := by
  obtain ⟨x⟩ := ‹Nonempty X›
  obtain ⟨c,_⟩ := chromatic_spec p he
  exact lt_of_le_of_lt (Nat.zero_le _) (c x).isLt

/-- Fixed-length cost in bits, using the natural-number ceiling logarithm. -/
def bits (p : X → Q → ℝ) (ε : ℝ) (he : 0 ≤ ε) : ℕ :=
  Nat.clog 2 (chromatic p ε he)

theorem bits_iff (he : 0 ≤ ε) :
    Feasible p ε (2^b) ↔ bits p ε he ≤ b :=
  (symbols_iff he).trans (Nat.clog_le_iff_le_pow (by decide : 1 < 2)).symm

/-- Indexing a clique by any finite type gives a lower certificate. -/
theorem clique_lower {I : Type*} [Fintype I] (he : 0 ≤ ε) (f : I → X)
    (hf : ∀ i j, i ≠ j → Conflict p ε (f i) (f j)) :
    Fintype.card I ≤ chromatic p ε he := by
  obtain ⟨c,hc⟩ := chromatic_spec p he
  have hi : Function.Injective (fun i => c (f i)) := by
    intro i j h
    by_contra hne
    exact hc _ _ (hf i j hne) h
  simpa using Fintype.card_le_of_injective _ hi

theorem clique_bits_lower {I : Type*} [Fintype I] (he : 0 ≤ ε) (f : I → X)
    (hf : ∀ i j, i ≠ j → Conflict p ε (f i) (f j)) :
    Nat.clog 2 (Fintype.card I) ≤ bits p ε he :=
  Nat.clog_mono_right 2 (clique_lower he f hf)

theorem complete_graph_cost (he : 0 ≤ ε)
    (hall : ∀ x y, x ≠ y → Conflict p ε x y) :
    chromatic p ε he = Fintype.card X :=
  (chromatic_le_card p he).antisymm (clique_lower he id hall)

/-- Any restriction or reindexing of the question menu cannot raise the cost. -/
theorem subquestions_le {R : Type*} (p : X → Q → ℝ) (f : R → Q) (he : 0 ≤ ε) :
    chromatic (fun x r => p x (f r)) ε he ≤ chromatic p ε he := by
  obtain ⟨c,hc⟩ := chromatic_spec p he
  apply (chromatic_le_iff he).mpr
  refine ⟨c, ?_⟩
  rintro x y ⟨r,hr⟩
  exact hc x y ⟨f r,hr⟩

theorem tolerance_antitone (p : X → Q → ℝ) (he : 0 ≤ ε) (hed : ε ≤ δ) :
    chromatic p δ (he.trans hed) ≤ chromatic p ε he := by
  obtain ⟨c,hc⟩ := chromatic_spec p he
  apply (chromatic_le_iff _).mpr
  refine ⟨c, ?_⟩
  rintro x y ⟨q,hq⟩
  exact hc x y ⟨q,by linarith⟩

/-- If the score table is estimated with a uniform error certificate,
an encoder-reader pair for that table transfers at additive slack. -/
theorem transfer (he : 0 ≤ ε) (hd : 0 ≤ δ)
    (h : ∀ x q, |p x q - p' x q| ≤ δ) :
    chromatic p (ε + δ) (add_nonneg he hd) ≤ chromatic p' ε he := by
  obtain ⟨c,r,hr⟩ := (symbols_iff (p := p') he).mpr le_rfl
  apply (symbols_iff _).mp
  refine ⟨c,r,?_⟩
  intro x q
  have ha := abs_le.mp (h x q)
  have hb := abs_le.mp (hr x q)
  apply abs_le.mpr
  constructor <;> linarith

/-- The extreme case of a tolerance large enough to erase all binary
probability distinctions allows a single codeword and hence zero bits. -/
theorem probability_collapse (he : 0 ≤ ε) (hε : 1 ≤ 2 * ε)
    (hp : ∀ x q, 0 ≤ p x q ∧ p x q ≤ 1) :
    bits p ε he = 0 := by
  apply Nat.eq_zero_of_le_zero
  apply (bits_iff he).mp
  rw [pow_zero]
  refine ⟨fun _ => 0, fun _ _ => 1/2, ?_⟩
  intro x q
  change |p x q - 1/2| ≤ ε
  have h := hp x q
  apply abs_le.mpr
  constructor <;> linarith

end Shade.Memory
