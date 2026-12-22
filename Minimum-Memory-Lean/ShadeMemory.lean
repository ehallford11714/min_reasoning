import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Finset.Max
import Mathlib.Data.Nat.Log
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# The minimum memory of reasoning
kineteq.ai research

An encoder sees a state before a question is available. Only its symbol
and the eventual question enter the reader. The response table consists
of real scores, for example the probabilities of one binary outcome.
The state set is finite for the constructive direction. The question set
and the symbol type need not be finite.
-/

namespace Shade.Memory

variable {X Q C : Type*} {p : X → Q → ℝ} {ε : ℝ} {c : X → C}

/-- Two states conflict if one common question separates their scores by
strictly more than twice the tolerated error. -/
def Conflict (p : X → Q → ℝ) (ε : ℝ) (x y : X) : Prop :=
  ∃ q, 2 * ε < |p x q - p y q|

/-- A proper coloring, expressed without a graph library. -/
def Proper (p : X → Q → ℝ) (ε : ℝ) (c : X → C) : Prop :=
  ∀ x y, Conflict p ε x y → c x ≠ c y

theorem conflict_symm {x y : X} (h : Conflict p ε x y) : Conflict p ε y x := by
  obtain ⟨q,hq⟩ := h
  exact ⟨q, by rw [abs_sub_comm]; exact hq⟩

theorem conflict_irrefl (he : 0 ≤ ε) (x : X) : ¬ Conflict p ε x x := by
  rintro ⟨q, h⟩
  rw [sub_self, abs_zero] at h
  linarith

/-- Necessity holds for arbitrary state spaces and every fixed reader. -/
theorem proper_of_reader {r : C → Q → ℝ}
    (h : ∀ x q, |p x q - r (c x) q| ≤ ε) : Proper p ε c := by
  rintro x y ⟨q, hq⟩ hxy
  have ha := abs_le.mp (h x q)
  have hb := abs_le.mp (h y q)
  rw [hxy] at ha
  apply hq.not_ge
  apply abs_le.mpr
  constructor <;> linarith

/-- For a fixed symbol and question use the midpoint of the attained
score range. Empty colors are assigned zero. -/
theorem center_exists [Fintype X] (hc : Proper p ε c) (a : C) (q : Q) :
    ∃ z : ℝ, ∀ x, c x = a → |p x q - z| ≤ ε := by
  classical
  let s := Finset.univ.filter (fun x => c x = a)
  have mem (x : X) : x ∈ s ↔ c x = a := by simp [s]
  by_cases hs : s.Nonempty
  · obtain ⟨l, hl, hmin⟩ := s.exists_min_image (fun x => p x q) hs
    obtain ⟨u, hu, hmax⟩ := s.exists_max_image (fun x => p x q) hs
    have hspan : |p u q - p l q| ≤ 2 * ε := by
      apply le_of_not_gt
      intro h
      exact hc u l ⟨q, h⟩ (((mem u).mp hu).trans ((mem l).mp hl).symm)
    refine ⟨(p l q + p u q) / 2, ?_⟩
    intro x hx
    have hlo : p l q ≤ p x q := hmin x ((mem x).mpr hx)
    have hhi : p x q ≤ p u q := hmax x ((mem x).mpr hx)
    have hgap := (abs_le.mp hspan).2
    apply abs_le.mpr
    constructor <;> linarith
  · exact ⟨0, fun x hx => (hs ⟨x, (mem x).mpr hx⟩).elim⟩

/-- Sharp existence criterion for the reader of a prescribed assignment.
The equivalence still holds for negative ε, when each state has a
self-conflict if a question is present. -/
theorem reader_iff [Fintype X] :
    (∃ r : C → Q → ℝ, ∀ x q, |p x q - r (c x) q| ≤ ε) ↔ Proper p ε c := by
  constructor
  · rintro ⟨r,hr⟩
    exact proper_of_reader hr
  · intro hc
    let r := fun a q => Classical.choose (center_exists hc a q)
    exact ⟨r, fun x q => Classical.choose_spec (center_exists hc (c x) q) x rfl⟩

/-- Clipping the reader preserves each binary probability guarantee. -/
theorem probability_reader_iff [Fintype X]
    (hp : ∀ x q, 0 ≤ p x q ∧ p x q ≤ 1) :
    (∃ r : C → Q → ℝ, (∀ a q, 0 ≤ r a q ∧ r a q ≤ 1) ∧
      ∀ x q, |p x q - r (c x) q| ≤ ε) ↔ Proper p ε c := by
  constructor
  · rintro ⟨r,_,hr⟩
    exact proper_of_reader hr
  · intro hc
    obtain ⟨r,hr⟩ := reader_iff.mpr hc
    refine ⟨fun a q => min 1 (max 0 (r a q)), ?_, ?_⟩
    · intro a q
      exact ⟨le_min zero_le_one (le_max_left _ _), min_le_left _ _⟩
    · intro x q
      change |p x q - min 1 (max 0 (r (c x) q))| ≤ ε
      have hx := hp x q
      have ha := abs_le.mp (hr x q)
      apply abs_le.mpr
      rcases le_total (r (c x) q) 0 with h | h
      · rw [max_eq_left h, min_eq_right zero_le_one]
        constructor <;> linarith
      · rw [max_eq_right h]
        rcases le_total (r (c x) q) 1 with h' | h'
        · rw [min_eq_right h']
          exact ha
        · rw [min_eq_left h']
          constructor <;> linarith

end Shade.Memory
