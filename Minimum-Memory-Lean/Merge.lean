import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# The weighted cost of losing a distinction
kineteq.ai research

For two histories, each question has two nonnegative joint weights. The
loss below is an expectation when those weights sum to one over both
histories and all questions. Unnormalized weights are also allowed.
The optimality statements concern arbitrary scalar readers. The lower
bounds apply to any two observed post-intervention readouts, including
those of a fixed model.
-/

noncomputable section
namespace Shade.Merge

variable {Z : Type*}

/-- Clamp the lighter response u to within c of the heavier response t. -/
def clampTo (t u c : ℝ) : ℝ :=
  if u < t - c then t - c else if t + c < u then t + c else u

theorem clamp_spec (t u : ℝ) {c : ℝ} (hc : 0 ≤ c) :
    |t - clampTo t u c| ≤ c ∧
      |u - clampTo t u c| = max 0 (|u - t| - c) := by
  unfold clampTo
  split
  · rename_i h
    constructor
    · rw [abs_le]
      constructor <;> linarith
    · rw [abs_of_nonpos (show u - (t - c) ≤ 0 by linarith),
        abs_of_nonpos (show u - t ≤ 0 by linarith), max_eq_right (by linarith)]
      ring
  · rename_i h
    split
    · rename_i h'
      constructor
      · rw [abs_le]
        constructor <;> linarith
      · rw [abs_of_nonneg (show 0 ≤ u - (t + c) by linarith),
          abs_of_nonneg (show 0 ≤ u - t by linarith), max_eq_right (by linarith)]
        ring
    · rename_i h'
      have hu : |u - t| ≤ c := abs_le.mpr ⟨by linarith, by linarith⟩
      rw [abs_sub_comm t u, sub_self, abs_zero, max_eq_left (sub_nonpos.mpr hu)]
      exact ⟨hu, rfl⟩

/-- The two output coordinates use opposite roles depending on which
history carries more weight for this question. -/
def left (a b x y c : ℝ) : ℝ := if b ≤ a then x else clampTo y x c
def right (a b x y c : ℝ) : ℝ := if b ≤ a then clampTo x y c else y

theorem fitted_spec (a b x y : ℝ) {c : ℝ} (hc : 0 ≤ c) :
    |left a b x y c - right a b x y c| ≤ c ∧
    a * |x - left a b x y c| + b * |y - right a b x y c| =
      min a b * max 0 (|x - y| - c) := by
  by_cases h : b ≤ a
  · rw [left, right, if_pos h, if_pos h, sub_self, abs_zero, mul_zero, zero_add,
        min_eq_right h, (clamp_spec x y hc).2, abs_sub_comm y x]
    exact ⟨(clamp_spec x y hc).1, rfl⟩
  · rw [left, right, if_neg h, if_neg h, sub_self, abs_zero, mul_zero, add_zero,
        min_eq_left (le_of_not_ge h), (clamp_spec y x hc).2, abs_sub_comm (clampTo y x c) y]
    exact ⟨(clamp_spec y x hc).1, rfl⟩

theorem gap_bound (x y r s : ℝ) :
    |x - y| - |r - s| ≤ |x - r| + |y - s| := by
  have h := abs_sub_le r s y
  rw [abs_sub_comm s y] at h
  linarith [abs_sub_le x r y]

theorem pointwise {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (x y r s : ℝ) {c : ℝ} (hc : |r - s| ≤ c) :
    min a b * max 0 (|x - y| - c) ≤ a * |x - r| + b * |y - s| := by
  have h : max 0 (|x - y| - c) ≤ |x - r| + |y - s| :=
    max_le (add_nonneg (abs_nonneg _) (abs_nonneg _)) (by linarith [gap_bound x y r s])
  refine (mul_le_mul_of_nonneg_left h (le_min ha hb)).trans ?_
  rw [mul_add]
  exact add_le_add (mul_le_mul_of_nonneg_right (min_le_left a b) (abs_nonneg _))
    (mul_le_mul_of_nonneg_right (min_le_right a b) (abs_nonneg _))

section Tables
variable [Fintype Z]

/-- Loss when the two histories lead to post-intervention responses r and s. -/
def loss (a b x y r s : Z → ℝ) : ℝ :=
  ∑ z, (a z * |x z - r z| + b z * |y z - s z|)

/-- Least loss subject to a per-question cap on residual separation. -/
def frontier (a b x y c : Z → ℝ) : ℝ :=
  ∑ z, min (a z) (b z) * max 0 (|x z - y z| - c z)

/-- Least loss under exact merging. -/
def mergeCost (a b x y : Z → ℝ) : ℝ :=
  ∑ z, min (a z) (b z) * |x z - y z|

/-- A common reader may choose the more heavily weighted response separately
for each question. Ties are broken in favor of the first history. -/
def reader (a b x y : Z → ℝ) (z : Z) : ℝ :=
  if b z ≤ a z then x z else y z

variable {a b : Z → ℝ} (x y : Z → ℝ)

theorem partial_lower (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z)
    (r s : Z → ℝ) {c : Z → ℝ} (hc : ∀ z, |r z - s z| ≤ c z) :
    frontier a b x y c ≤ loss a b x y r s :=
  Finset.sum_le_sum fun z _ => pointwise (ha z) (hb z) _ _ _ _ (hc z)

theorem partial_attained (a b : Z → ℝ) {c : Z → ℝ} (hc : ∀ z, 0 ≤ c z) :
    ∃ r s : Z → ℝ, (∀ z, |r z - s z| ≤ c z) ∧
      loss a b x y r s = frontier a b x y c := by
  refine ⟨fun z => left (a z) (b z) (x z) (y z) (c z),
    fun z => right (a z) (b z) (x z) (y z) (c z), ?_, ?_⟩
  · exact fun z => (fitted_spec _ _ _ _ (hc z)).1
  · exact Finset.sum_congr rfl fun z _ => (fitted_spec _ _ _ _ (hc z)).2

theorem partial_iff (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z)
    {c : Z → ℝ} (hc : ∀ z, 0 ≤ c z) (budget : ℝ) :
    (∃ r s : Z → ℝ, (∀ z, |r z - s z| ≤ c z) ∧ loss a b x y r s ≤ budget) ↔
      frontier a b x y c ≤ budget := by
  constructor
  · rintro ⟨r, s, h, h'⟩
    exact (partial_lower x y ha hb r s h).trans h'
  · intro h
    obtain ⟨r, s, h₁, h₂⟩ := partial_attained x y a b hc
    exact ⟨r, s, h₁, h₂.le.trans h⟩

theorem no_separation (a b : Z → ℝ) :
    frontier a b x y (fun _ => 0) = mergeCost a b x y := by
  unfold frontier mergeCost
  exact Finset.sum_congr rfl fun z _ => by rw [sub_zero, max_eq_right (abs_nonneg _)]

theorem merge_lower (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (f : Z → ℝ) :
    mergeCost a b x y ≤ loss a b x y f f := by
  rw [← no_separation]
  exact partial_lower x y ha hb f f fun z => by rw [sub_self, abs_zero]

theorem merge_attained (a b : Z → ℝ) :
    loss a b x y (reader a b x y) (reader a b x y) = mergeCost a b x y := by
  unfold loss mergeCost
  apply Finset.sum_congr rfl
  intro z _
  by_cases h : b z ≤ a z
  · rw [reader, if_pos h, min_eq_right h, sub_self, abs_zero, mul_zero, zero_add,
      abs_sub_comm (y z) (x z)]
  · rw [reader, if_neg h, min_eq_left (le_of_not_ge h), sub_self, abs_zero, mul_zero, add_zero]

theorem merge_iff (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (budget : ℝ) :
    (∃ f : Z → ℝ, loss a b x y f f ≤ budget) ↔ mergeCost a b x y ≤ budget := by
  constructor
  · rintro ⟨f, h⟩
    exact (merge_lower x y ha hb f).trans h
  · exact fun h => ⟨reader a b x y, (merge_attained x y a b).le.trans h⟩

theorem merge_zero_iff (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) :
    mergeCost a b x y = 0 ↔ ∀ z, 0 < a z → 0 < b z → x z = y z := by
  unfold mergeCost
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun z _ => mul_nonneg (le_min (ha z) (hb z)) (abs_nonneg _))]
  constructor
  · intro h z h₁ h₂
    have h' := (mul_eq_zero.mp (h z (Finset.mem_univ z))).resolve_left (lt_min h₁ h₂).ne'
    exact sub_eq_zero.mp (abs_eq_zero.mp h')
  · intro h z _
    rcases (le_min (ha z) (hb z)).eq_or_lt with he | hl
    · rw [← he, zero_mul]
    · rw [h z (lt_min_iff.mp hl).1 (lt_min_iff.mp hl).2, sub_self, abs_zero, mul_zero]

/-- Plug in the actually observed separations. The positive part keeps
an increase on one question from canceling erasure on another. -/
theorem observed_lower (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (r s : Z → ℝ) :
    frontier a b x y (fun z => |r z - s z|) ≤ loss a b x y r s :=
  partial_lower x y ha hb r s fun _ => le_rfl

/-- A coarser scalar bound using just the total residual separation. -/
theorem leakage_lower (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (r s : Z → ℝ) :
    mergeCost a b x y - mergeCost a b r s ≤ loss a b x y r s := by
  refine le_trans ?_ (observed_lower x y ha hb r s)
  unfold mergeCost frontier
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro z _
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (le_max_right _ _) (le_min (ha z) (hb z))

/-- Exact cost of insisting that every question be answered from the
first history. This identity does not use sign constraints. -/
theorem frozen_excess (a b : Z → ℝ) :
    loss a b x y x x = mergeCost a b x y +
      ∑ z, max 0 (b z - a z) * |x z - y z| := by
  unfold loss mergeCost
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro z _
  rw [sub_self, abs_zero, mul_zero, zero_add, abs_sub_comm (y z) (x z), ← add_mul]
  rcases le_total (a z) (b z) with h | h
  · rw [min_eq_left h, max_eq_right (sub_nonneg.mpr h)]
    ring
  · rw [min_eq_right h, max_eq_left (sub_nonpos.mpr h), add_zero]

theorem frozen_optimal_iff (a b : Z → ℝ) :
    loss a b x y x x = mergeCost a b x y ↔ ∀ z, x z ≠ y z → b z ≤ a z := by
  rw [frozen_excess, add_eq_left, Finset.sum_eq_zero_iff_of_nonneg
    (fun z _ => mul_nonneg (le_max_left _ _) (abs_nonneg _))]
  constructor
  · intro h z hxy
    have hm := (mul_eq_zero.mp (h z (Finset.mem_univ z))).resolve_right
      (abs_ne_zero.mpr (sub_ne_zero.mpr hxy))
    exact sub_nonpos.mp ((le_max_right _ _).trans hm.le)
  · intro h z _
    by_cases he : x z = y z
    · rw [he, sub_self, abs_zero, mul_zero]
    · rw [max_eq_left (sub_nonpos.mpr (h z he)), zero_mul]

/-- At price k per retained unit, merging is weakly preferable precisely
when a common reader can be purchased within the savings. -/
theorem price_iff (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (k keep drop : ℝ) :
    (∃ f : Z → ℝ, loss a b x y f f + k * drop ≤ k * keep) ↔
      mergeCost a b x y ≤ k * (keep - drop) := by
  rw [mul_sub, ← merge_iff x y ha hb]
  simp only [le_sub_iff_add_le]

/-- With equiprobable histories and a common usage law w, the minimum is
one half the weighted response distance. -/
theorem equal_use (w : Z → ℝ) :
    mergeCost (fun z => w z / 2) (fun z => w z / 2) x y =
      (∑ z, w z * |y z - x z|) / 2 := by
  unfold mergeCost
  rw [div_eq_mul_one_div (∑ z, w z * |y z - x z|), Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro z _
  rw [min_self, abs_sub_comm]
  ring

theorem frozen_second_excess (a b : Z → ℝ) :
    loss a b x y y y = mergeCost a b x y +
      ∑ z, max 0 (a z - b z) * |x z - y z| := by
  unfold loss mergeCost
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro z _
  rw [sub_self, abs_zero, mul_zero, add_zero, ← add_mul]
  rcases le_total (a z) (b z) with h | h
  · rw [min_eq_left h, max_eq_left (sub_nonpos.mpr h), add_zero]
  · rw [min_eq_right h, max_eq_right (sub_nonneg.mpr h)]
    ring

/-- If the signs of the two contrasts are available, a reversal counts
even if the absolute size of the contrast has stayed the same. -/
theorem signed_lower (ha : ∀ z, 0 ≤ a z) (hb : ∀ z, 0 ≤ b z) (r s : Z → ℝ) :
    (∑ z, min (a z) (b z) * |(x z - y z) - (r z - s z)|) ≤ loss a b x y r s := by
  apply Finset.sum_le_sum
  intro z _
  rw [show (x z - y z) - (r z - s z) = (x z - r z) + (s z - y z) by ring]
  refine (mul_le_mul_of_nonneg_left (abs_add_le _ _) (le_min (ha z) (hb z))).trans ?_
  rw [abs_sub_comm (s z) (y z), mul_add]
  exact add_le_add (mul_le_mul_of_nonneg_right (min_le_left _ _) (abs_nonneg _))
    (mul_le_mul_of_nonneg_right (min_le_right _ _) (abs_nonneg _))

end Tables
end Shade.Merge
