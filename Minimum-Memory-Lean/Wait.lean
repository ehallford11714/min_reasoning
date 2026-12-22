import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-!
# When to forget on a finite observation tree
kineteq.ai research

A node's m is the minimum conditional loss of committing to an action
immediately, already optimized over the permitted actions at that node.
The other decision is to retain the state for one more observation at
price h, then act optimally on the resulting subtree. At a leaf commitment
is compulsory. Every decision is conditional on reaching its node.

The finite branch type is common to all nodes. Unused children may have
zero probability, so trees can have different effective branching factors.
-/

noncomputable section
namespace Shade.Wait

inductive Tree (I : Type*) where
  | leaf (m : ℝ)
  | node (m h : ℝ) (p : I → ℝ) (next : I → Tree I)

inductive Policy (I : Type*) where
  | commit
  | wait (next : I → Policy I)

variable {I : Type*}

/-- Immediate commitment cost. -/
def M : Tree I → ℝ
  | .leaf m => m
  | .node m _ _ _ => m

variable [Fintype I]

def Valid : Tree I → Prop
  | .leaf m => 0 ≤ m
  | .node m h p t =>
      0 ≤ m ∧ 0 ≤ h ∧ (∀ i, 0 ≤ p i) ∧ (∑ i, p i) = 1 ∧ ∀ i, Valid (t i)

/-- Cost of a planned stopping policy. At a leaf any remaining instructions
are ignored and the machine commits. -/
def cost : Tree I → Policy I → ℝ
  | .leaf m, _ => m
  | .node m _ _ _, .commit => m
  | .node _ h p t, .wait f => h + ∑ i, p i * cost (t i) (f i)

/-- Optimal cost by backward induction. -/
def V : Tree I → ℝ
  | .leaf m => m
  | .node m h p t => min m (h + ∑ i, p i * V (t i))

/-- An attaining policy. Ties favor immediate commitment. -/
def plan : Tree I → Policy I
  | .leaf _ => .commit
  | .node m h p t =>
    if m ≤ h + ∑ i, p i * V (t i) then .commit else .wait (fun i => plan (t i))

/-- Expected benefit of seeing just the next signal and then committing. -/
def G : Tree I → ℝ
  | .leaf _ => 0
  | .node m _ p t => m - ∑ i, p i * M (t i)

/-- Savings attainable by retaining the option to wait. -/
def U (t : Tree I) : ℝ := M t - V t

theorem commit_cost (s : Tree I) : cost s .commit = M s := by
  cases s <;> rfl

theorem lower_bound (s : Tree I) (hs : Valid s) (f : Policy I) :
    V s ≤ cost s f := by
  induction s generalizing f with
  | leaf m => exact le_rfl
  | node m h p t ih =>
    rw [Valid] at hs
    obtain ⟨_, _, hp, _, ht⟩ := hs
    cases f with
    | commit => rw [V, cost]; exact min_le_left _ _
    | wait g =>
      rw [V, cost]
      exact (min_le_right _ _).trans (add_le_add le_rfl (Finset.sum_le_sum
        fun i _ => mul_le_mul_of_nonneg_left (ih i (ht i) (g i)) (hp i)))

theorem attained (s : Tree I) : cost s (plan s) = V s := by
  induction s with
  | leaf m => rfl
  | node m h p t ih =>
    rw [plan, V]
    split
    · rename_i he
      rw [cost, min_eq_left he]
    · rename_i he
      rw [cost, min_eq_right (le_of_not_ge he)]
      exact congrArg (fun z : ℝ => h + z) (Finset.sum_congr rfl
        fun i _ => congrArg (fun z : ℝ => p i * z) (ih i))

theorem optimal (s : Tree I) (hs : Valid s) :
    ∃ f : Policy I, cost s f = V s ∧ ∀ g, cost s f ≤ cost s g := by
  refine ⟨plan s, attained s, ?_⟩
  intro g
  rw [attained]
  exact lower_bound s hs g

theorem valid_nonneg (s : Tree I) (hs : Valid s) : 0 ≤ V s := by
  induction s with
  | leaf m => exact hs
  | node m h p t ih =>
    rw [Valid] at hs
    obtain ⟨hm, hh, hp, _, ht⟩ := hs
    rw [V]
    exact le_min hm (add_nonneg hh (Finset.sum_nonneg
      fun i _ => mul_nonneg (hp i) (ih i (ht i))))

theorem option_range (s : Tree I) (hs : Valid s) : 0 ≤ U s ∧ U s ≤ M s := by
  unfold U
  have he := lower_bound s hs .commit
  rw [commit_cost] at he
  exact ⟨sub_nonneg.mpr he, sub_le_self _ (valid_nonneg s hs)⟩

theorem option_leaf (m : ℝ) : U (Tree.leaf (I := I) m) = 0 := by
  rw [U, M, V, sub_self]

section Internal
variable (m h : ℝ) (p : I → ℝ) (t : I → Tree I)

/-- If the current optimal action remains available after each observation
and its conditional losses average back to m, the one-step gain is nonnegative.
The statement only requires this consistency for the current optimal action. -/
theorem gain_nonneg (hp : ∀ i, 0 ≤ p i) (q : I → ℝ)
    (he : m = ∑ i, p i * q i) (hle : ∀ i, M (t i) ≤ q i) :
    0 ≤ G (.node m h p t) := by
  rw [G, sub_nonneg, he]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hle i) (hp i)

/-- The benefit available before paying for the next observation. -/
theorem gross_gain :
    G (.node m h p t) + (∑ i, p i * U (t i)) = m - ∑ i, p i * V (t i) := by
  unfold G U
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  linarith

theorem option_recursion :
    U (.node m h p t) =
      max 0 (G (.node m h p t) + (∑ i, p i * U (t i)) - h) := by
  rw [gross_gain, U, M, V]
  rcases le_total m (h + ∑ i, p i * V (t i)) with he | he
  · rw [min_eq_left he, max_eq_left (by linarith), sub_self]
  · rw [min_eq_right he, max_eq_right (by linarith)]
    linarith

theorem wait_threshold :
    h + (∑ i, p i * V (t i)) < m ↔
      h < G (.node m h p t) + ∑ i, p i * U (t i) := by
  rw [gross_gain]
  constructor <;> intro he <;> linarith

/-- A feasible plan beginning with a paid observation can strictly improve
on committing today exactly when the threshold is crossed. -/
theorem wait_better_iff (hs : Valid (.node m h p t)) :
    (∃ f : I → Policy I, cost (.node m h p t) (.wait f) < m) ↔
      h < G (.node m h p t) + ∑ i, p i * U (t i) := by
  rw [← wait_threshold]
  constructor
  · rintro ⟨f, hf⟩
    have hl := lower_bound _ hs (.wait f)
    rw [V] at hl
    exact lt_of_not_ge fun hc => (not_lt_of_ge (le_min le_rfl hc)) (hl.trans_lt hf)
  · intro he
    refine ⟨fun i => plan (t i), ?_⟩
    rw [cost]
    simp_rw [attained]
    exact he

theorem commit_optimal_iff :
    V (.node m h p t) = m ↔
      G (.node m h p t) + (∑ i, p i * U (t i)) ≤ h := by
  rw [V, min_eq_left_iff, gross_gain]
  constructor <;> intro he <;> linarith

end Internal

/-- A fair hidden bit. The first observation is uninformative and the second
reveals the bit. Predicting the bit before disclosure costs one half. -/
def reveal : Tree Bool :=
  .node (1/2) (1/8) (fun _ => 1/2) (fun _ => .leaf 0)

def delayed : Tree Bool := .node (1/2) (1/8) (fun _ => 1/2) (fun _ => reveal)

theorem delayed_valid : Valid delayed := by
  norm_num [delayed, reveal, Valid, Fintype.sum_bool]

theorem delayed_example :
    G delayed = 0 ∧ U reveal = 3/8 ∧ U delayed = 1/4 ∧ V delayed = 1/4 ∧
      cost delayed (.wait (fun _ => plan reveal)) < cost delayed .commit := by
  rw [show cost delayed (.wait (fun _ => plan reveal)) =
      1/8 + ∑ _ : Bool, (1/2 : ℝ) * cost reveal (plan reveal) by rfl]
  rw [attained, commit_cost]
  norm_num [delayed, reveal, U, G, M, V, Fintype.sum_bool, min_def]

/-- Charge the same price for every observation, leaving the branching
probabilities and immediate commitments unchanged. -/
def reprice (k : ℝ) : Tree I → Tree I
  | .leaf m => .leaf m
  | .node m _ p t => .node m k p (fun i => reprice k (t i))

/-- Expected number of observations purchased by a given stopping plan. -/
def duration : Tree I → Policy I → ℝ
  | .leaf _, _ => 0
  | .node _ _ _ _, .commit => 0
  | .node _ _ p t, .wait f => 1 + ∑ i, p i * duration (t i) (f i)

theorem affine_cost (s : Tree I) (f : Policy I) (k : ℝ) :
    cost (reprice k s) f = cost (reprice 0 s) f + k * duration s f := by
  induction s generalizing f with
  | leaf m => simp [cost, reprice, duration]
  | node m h p t ih =>
    cases f with
    | commit => simp [cost, reprice, duration]
    | wait g =>
      rw [reprice, reprice, cost, cost, duration, zero_add]
      have he : (∑ i, p i * cost (reprice k (t i)) (g i)) =
          (∑ i, p i * cost (reprice 0 (t i)) (g i)) +
          k * ∑ i, p i * duration (t i) (g i) := by
        rw [Finset.mul_sum, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro i _
        rw [ih i (g i), mul_add, mul_left_comm (p i) k]
      rw [he, mul_add, mul_one]
      exact add_left_comm _ _ _

/-- The gain g excludes the charge for t expected observations. -/
theorem break_even {g t h : ℝ} (ht : 0 < t) :
    g / t ≤ h ↔ g ≤ h * t := div_le_iff₀ ht

theorem fixed_plan_threshold (s : Tree I) (f : Policy I) (h : ℝ)
    (ht : 0 < duration s f) :
    cost (reprice h s) f < M s ↔
      h < (M s - cost (reprice 0 s) f) / duration s f := by
  rw [affine_cost s f h, lt_div_iff₀ ht]
  constructor <;> intro he <;> linarith

/-- The upper envelope of gain per expected observation is attained
on any finite nonempty menu of positive-duration plans. -/
theorem finite_price_threshold {B : Type*} [Fintype B] [Nonempty B]
    (s : Tree I) (f : B → Policy I) (ht : ∀ i, 0 < duration s (f i)) :
    ∃ j : B, ∀ h : ℝ, (∃ i : B, cost (reprice h s) (f i) < M s) ↔
      h < (M s - cost (reprice 0 s) (f j)) / duration s (f j) := by
  obtain ⟨j, _, hj⟩ := Finset.exists_max_image Finset.univ
    (fun i => (M s - cost (reprice 0 s) (f i)) / duration s (f i)) Finset.univ_nonempty
  refine ⟨j, ?_⟩
  intro h
  constructor
  · rintro ⟨i, hi⟩
    exact ((fixed_plan_threshold s (f i) h (ht i)).mp hi).trans_le (hj i (Finset.mem_univ i))
  · exact fun he => ⟨j, (fixed_plan_threshold s (f j) h (ht j)).mpr he⟩

end Shade.Wait
