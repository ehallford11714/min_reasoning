import Costs

/-!
# Restarting an actual reader
kineteq.ai research

The model may accept only certain restart states. A codebook maps each
symbol to one such state before the question is revealed. This measures
the fixed per-instance symbol size, excluding codebook storage and work.
-/

noncomputable section
open scoped Classical

namespace Shade.Memory
variable {X Y Q : Type*} {p : X → Q → ℝ} {t : Y → Q → ℝ} {ε : ℝ} {k : ℕ}

/-- Output scores after restart must be realized by the actual reader t. -/
def Replay (p : X → Q → ℝ) (t : Y → Q → ℝ) (ε : ℝ) (k : ℕ) : Prop :=
  ∃ (c : X → Fin k) (a : Fin k → Y), ∀ x q, |p x q - t (a (c x)) q| ≤ ε

/-- A cover by k realizable response vectors, possibly with repetitions. -/
def Covers (p : X → Q → ℝ) (t : Y → Q → ℝ) (ε : ℝ) (k : ℕ) : Prop :=
  ∃ a : Fin k → Y, ∀ x, ∃ i, ∀ q, |p x q - t (a i) q| ≤ ε

theorem replay_iff_cover : Replay p t ε k ↔ Covers p t ε k := by
  constructor
  · rintro ⟨c,a,h⟩
    exact ⟨a,fun x => ⟨c x,h x⟩⟩
  · rintro ⟨a,h⟩
    exact ⟨fun x => Classical.choose (h x),a,fun x => Classical.choose_spec (h x)⟩

theorem replay_feasible (h : Replay p t ε k) : Feasible p ε k := by
  obtain ⟨c,a,hc⟩ := h
  exact ⟨c, fun i => t (a i), hc⟩

/-- Restart states that realize every original row can substitute for
a codebook of original representatives. -/
theorem replay_lift (hr : ∀ x, ∃ y, ∀ q, t y q = p x q)
    (h : Replay p p ε k) : Replay p t ε k := by
  obtain ⟨c,a,hc⟩ := h
  refine ⟨c, fun i => Classical.choose (hr (a i)), ?_⟩
  intro x q
  exact (Classical.choose_spec (hr (a (c x))) q).symm ▸ hc x q

/-- A fixed representative assignment transfers from a calibration table
to another table within uniform δ. Both the source and the representative
row can change, so the additive price is 2δ. -/
theorem representative_transfer {p' : X → Q → ℝ} {δ : ℝ} (a : X → X)
    (hclose : ∀ x q, |p x q - p' x q| ≤ δ)
    (hfit : ∀ x q, |p x q - p (a x) q| ≤ ε) :
    ∀ x q, |p' x q - p' (a x) q| ≤ ε + 2 * δ := by
  intro x q
  have hx := abs_le.mp (hclose x q)
  have ha := abs_le.mp (hclose (a x) q)
  have hs := abs_le.mp (hfit x q)
  apply abs_le.mpr
  constructor <;> linarith

/-- The same encoder and representative dictionary suffice after the
two-sided perturbation, without increasing the alphabet. -/
theorem replay_transfer {p' : X → Q → ℝ} {δ : ℝ}
    (hclose : ∀ x q, |p x q - p' x q| ≤ δ) (h : Replay p p ε k) :
    Replay p' p' (ε + 2 * δ) k := by
  obtain ⟨c,a,hfit⟩ := h
  exact ⟨c,a,representative_transfer (p := p) (fun x => a (c x)) hclose hfit⟩

/-- Outside the closed ε-band around one half the approximate and
reference binary decisions agree, for either deterministic tie convention. -/
theorem binary_margin {u v : ℝ} (hgap : ε < |u - 1/2|) (herr : |u - v| ≤ ε) :
    (1/2 ≤ u ↔ 1/2 ≤ v) ∧ (1/2 < u ↔ 1/2 < v) := by
  have ha := abs_le.mp herr
  rcases lt_abs.mp hgap with h | h
  · have hu : 1/2 < u := by linarith
    have hv : 1/2 < v := by linarith
    exact ⟨iff_of_true hu.le hv.le, iff_of_true hu hv⟩
  · have hu : u < 1/2 := by linarith
    have hv : v < 1/2 := by linarith
    exact ⟨iff_of_false hu.not_ge hv.not_ge, iff_of_false hu.not_gt hv.not_gt⟩

variable [Fintype X]

theorem replay_lower (he : 0 ≤ ε) (h : Replay p t ε k) :
    chromatic p ε he ≤ k :=
  (symbols_iff he).mp (replay_feasible h)

/-- Using the stricter graph at tolerance ε/2 makes every member of a
color class a valid representative for every other member. -/
theorem replay_upper [Nonempty X] (p : X → Q → ℝ) (he : 0 ≤ ε) :
    Replay p p ε (chromatic p (ε/2) (div_nonneg he zero_le_two)) := by
  obtain ⟨c,hc⟩ := chromatic_spec p (div_nonneg he zero_le_two)
  have pick (i : Fin (chromatic p (ε/2) (div_nonneg he zero_le_two))) :
      ∃ y, ∀ x, c x = i → c y = i := by
    by_cases h : ∃ x, c x = i
    · obtain ⟨y,hy⟩ := h
      exact ⟨y, fun _ _ => hy⟩
    · exact ⟨Classical.arbitrary X, fun x hx => (h ⟨x,hx⟩).elim⟩
  let a := fun i => Classical.choose (pick i)
  refine ⟨c,a,?_⟩
  intro x q
  have hrep : c (a (c x)) = c x := Classical.choose_spec (pick (c x)) x rfl
  apply le_of_not_gt
  intro h
  exact hc x (a (c x)) ⟨q, by linarith⟩ hrep.symm

/-- Minimum when restart states must be representatives from X. -/
def representatives [Nonempty X] (p : X → Q → ℝ) (ε : ℝ) (he : 0 ≤ ε) : ℕ :=
  Nat.find (show ∃ k, Replay p p ε k from ⟨_, replay_upper p he⟩)

theorem representatives_spec [Nonempty X] (p : X → Q → ℝ) (he : 0 ≤ ε) :
    Replay p p ε (representatives p ε he) :=
  Nat.find_spec (show ∃ k, Replay p p ε k from ⟨_, replay_upper p he⟩)

theorem representatives_le [Nonempty X] (he : 0 ≤ ε) (h : Replay p p ε k) :
    representatives p ε he ≤ k :=
  Nat.find_min' (show ∃ k, Replay p p ε k from ⟨_, replay_upper p he⟩) h

theorem replay_sandwich [Nonempty X] (p : X → Q → ℝ) (he : 0 ≤ ε) :
    chromatic p ε he ≤ representatives p ε he ∧
      representatives p ε he ≤ chromatic p (ε/2) (div_nonneg he zero_le_two) :=
  ⟨replay_lower he (representatives_spec p he), representatives_le he (replay_upper p he)⟩

/-- Marker scores. For 0 < ε ≤ 1/2 these are valid binary probabilities. -/
def marker (ε : ℝ) (x q : X) : ℝ := if x = q then 2 * ε else 0

/-- A single midpoint answer works for every question. -/
theorem marker_one [Nonempty X] (he : 0 ≤ ε) :
    chromatic (marker (X := X) ε) ε he = 1 := by
  apply Nat.le_antisymm _ (chromatic_pos _ he)
  apply (symbols_iff he).mp
  refine ⟨fun _ => 0,fun _ _ => ε,?_⟩
  intro x q
  change |marker ε x q - ε| ≤ ε
  unfold marker
  split <;> apply abs_le.mpr <;> constructor <;> linarith

/-- Restart by representative instead requires one symbol per input.
Thus the difference in fixed bit budgets has no constant upper bound. -/
theorem marker_all [Nonempty X] (hpos : 0 < ε) :
    representatives (marker (X := X) ε) ε hpos.le = Fintype.card X := by
  apply Nat.le_antisymm
  · exact (replay_sandwich _ hpos.le).2.trans (chromatic_le_card _ _)
  · obtain ⟨c,a,h⟩ := representatives_spec (marker (X := X) ε) hpos.le
    have hl : Function.LeftInverse a c := by
      intro x
      by_contra hne
      have hbad := h x x
      unfold marker at hbad
      rw [if_pos rfl, if_neg hne, sub_zero] at hbad
      have hh := (abs_le.mp hbad).2
      linarith
    simpa using Fintype.card_le_of_injective c hl.injective

end Shade.Memory
