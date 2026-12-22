import Mathlib.Data.Real.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Finset.Max
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Error propagation and precision allocation
kineteq.ai research

Boundary i follows transition i and produces state i+1. The radius is
measured at the state actually reached, before and after the codec.
All sequences can depend on a fixed input stream and on the policy.
-/

noncomputable section
open Finset
namespace Shade.Propagation

variable {L r d : ℕ → ℝ} {e : ℝ} {n : ℕ}

/-- Amplification from time i to n, with an empty product equal to one. -/
def gain (L : ℕ → ℝ) (i n : ℕ) : ℝ := ∏ j ∈ Ico i n, L j

/-- A radius incurred after transition i sees only the later gains. -/
def envelope (L r : ℕ → ℝ) (e : ℝ) (n : ℕ) : ℝ :=
  gain L 0 n * e + ∑ i ∈ range n, gain L (i+1) n * r i

theorem gain_step (L : ℕ → ℝ) {i n : ℕ} (hi : i ≤ n) :
    gain L i (n+1) = L n * gain L i n := by
  unfold gain
  rw [prod_Ico_succ_top hi, mul_comm]

theorem gain_nonneg (hl : ∀ j < n, 0 ≤ L j) (i : ℕ) : 0 ≤ gain L i n :=
  prod_nonneg fun j hj => hl j (mem_Ico.mp hj).2

theorem envelope_zero (L r : ℕ → ℝ) (e : ℝ) : envelope L r e 0 = e := by
  simp [envelope, gain]

theorem envelope_step (L r : ℕ → ℝ) (e : ℝ) (n : ℕ) :
    envelope L r e (n+1) = L n * envelope L r e n + r n := by
  unfold envelope
  rw [sum_range_succ, gain_step L (Nat.zero_le n)]
  have hlast : gain L (n+1) (n+1) = 1 := by simp [gain]
  rw [hlast, one_mul, mul_add, mul_sum, mul_assoc, ← add_assoc]
  refine congrArg (fun z => L n * (gain L 0 n * e) + z + r n) (sum_congr rfl ?_)
  intro i hi
  rw [gain_step L (Nat.succ_le_of_lt (mem_range.mp hi)), mul_assoc]

/-- The elementary recursion bound holds at every finite stopping index. -/
theorem propagate (hl : ∀ i < n, 0 ≤ L i) (h0 : d 0 ≤ e)
    (hd : ∀ i < n, d (i+1) ≤ L i * d i + r i) : d n ≤ envelope L r e n := by
  induction n with
  | zero => rwa [envelope_zero]
  | succ n ih =>
    rw [envelope_step]
    have hn := ih (fun i hi => hl i (Nat.lt_succ_of_lt hi))
      (fun i hi => hd i (Nat.lt_succ_of_lt hi))
    exact (hd n (Nat.lt_succ_self n)).trans
      (add_le_add_right (mul_le_mul_of_nonneg_left hn (hl n (Nat.lt_succ_self n))) _)

/-- Worst-case sharpness for the abstract nonnegative scalar recurrence. -/
theorem envelope_attained (hl : ∀ i, 0 ≤ L i) (hr : ∀ i, 0 ≤ r i) (he : 0 ≤ e) :
    ∃ D : ℕ → ℝ, D 0 = e ∧ (∀ i, 0 ≤ D i) ∧
      (∀ i, D (i+1) = L i * D i + r i) ∧ ∀ i, D i = envelope L r e i := by
  refine ⟨envelope L r e, envelope_zero .., ?_, envelope_step L r e, fun _ => rfl⟩
  intro i
  induction i with
  | zero => rwa [envelope_zero]
  | succ i ih =>
    rw [envelope_step]
    exact add_nonneg (mul_nonneg (hl i) ih) (hr i)

/-- A threshold test is unchanged if the upper bound is strictly inside the margin. -/
theorem threshold_safe {x y t B : ℝ} (hd : |y-x| ≤ B) (hm : B < |x-t|) :
    (t < y ↔ t < x) ∧ (t ≤ y ↔ t ≤ x) := by
  have hh := abs_le.mp hd
  rcases le_total x t with hx | hx
  · rw [abs_of_nonpos (sub_nonpos.mpr hx)] at hm
    constructor <;> constructor <;> intro h <;> linarith
  · rw [abs_of_nonneg (sub_nonneg.mpr hx)] at hm
    constructor <;> constructor <;> intro h <;> linarith

variable {X : Type*} {x y : ℕ → X} {F : ℕ → X → X}

/-- The same transition acts on the reference and on the reached compressed state.
Only the triangle inequality and the indicated on-path comparisons are used. -/
theorem trajectory
    (D : X → X → ℝ) (tri : ∀ u v w, D u w ≤ D u v + D v w)
    (hl : ∀ i < n, 0 ≤ L i) (h0 : D (y 0) (x 0) ≤ e)
    (natural : ∀ i < n, x (i+1) = F i (x i))
    (injury : ∀ i < n, D (y (i+1)) (F i (y i)) ≤ r i)
    (amp : ∀ i < n, D (F i (y i)) (F i (x i)) ≤ L i * D (y i) (x i)) :
    D (y n) (x n) ≤ envelope L r e n := by
  apply propagate (d := fun i => D (y i) (x i)) hl h0
  intro i hi
  dsimp only
  rw [natural i hi, add_comm _ (r i)]
  exact (tri _ (F i (y i)) _).trans (add_le_add (injury i hi) (amp i hi))

/-- A readout bound simultaneously for every tested time and every question. -/
theorem outputs {Q : Type*} {p : ℕ → Q → ℝ} {p' : ℕ → Q → ℝ} {K : ℕ → Q → ℝ}
    (hl : ∀ i < n, 0 ≤ L i) (h0 : d 0 ≤ e)
    (hd : ∀ i < n, d (i+1) ≤ L i * d i + r i)
    (hk : ∀ m ≤ n, ∀ q, 0 ≤ K m q)
    (hread : ∀ m ≤ n, ∀ q, |p' m q - p m q| ≤ K m q * d m) :
    ∀ m ≤ n, ∀ q, |p' m q - p m q| ≤ K m q * envelope L r e m := by
  intro m hm q
  apply (hread m hm q).trans
  exact mul_le_mul_of_nonneg_left
    (propagate (fun i hi => hl i (lt_of_lt_of_le hi hm)) h0
      (fun i hi => hd i (lt_of_lt_of_le hi hm))) (hk m hm q)

variable {g : ℕ → X → ℝ}

/-- g i evaluates the fixed remaining inputs and question from time i with
no more compression. Encode failures or later switches in the transition if needed. -/
def Suffix (F : ℕ → X → X) (g : ℕ → X → ℝ) (n : ℕ) : Prop :=
  ∀ i < n, ∀ z, g i z = g (i+1) (F i z)

/-- Signed effect of a single boundary at its reached state with a common suffix. -/
def jump (F : ℕ → X → X) (g : ℕ → X → ℝ) (y : ℕ → X) (i : ℕ) : ℝ :=
  g (i+1) (y (i+1)) - g (i+1) (F i (y i))

theorem suffix_initial (hs : Suffix F g n) (hx : ∀ i < n, x (i+1) = F i (x i)) :
    g n (x n) = g 0 (x 0) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [hx n (Nat.lt_succ_self _), ← hs n (Nat.lt_succ_self _)]
    exact ih (fun i hi => hs i (Nat.lt_succ_of_lt hi))
      (fun i hi => hx i (Nat.lt_succ_of_lt hi))

/-- This identity does not require any Lipschitz assumption. -/
theorem signed_telescope (hs : Suffix F g n) (h0 : y 0 = x 0)
    (hx : ∀ i < n, x (i+1) = F i (x i)) :
    g n (y n) - g n (x n) = ∑ i ∈ range n, jump F g y i := by
  rw [suffix_initial hs hx, ← h0, ← sum_range_sub (fun i => g i (y i))]
  refine sum_congr rfl ?_
  intro i hi
  unfold jump
  rw [hs i (mem_range.mp hi)]

theorem absolute_telescope (hs : Suffix F g n) (h0 : y 0 = x 0)
    (hx : ∀ i < n, x (i+1) = F i (x i)) :
    |g n (y n) - g n (x n)| ≤ ∑ i ∈ range n, |jump F g y i| := by
  rw [signed_telescope hs h0 hx]
  exact abs_sum_le_sum_abs ..

/-- Equality is possible on the real line. The reference stays at zero,
the transition scales by L, and the codec adds a fixed offset after each step. -/
theorem affine_sharp (hl : ∀ i, 0 ≤ L i) (hr : ∀ i, 0 ≤ r i) (he : 0 ≤ e) :
    ∃ x y : ℕ → ℝ, x 0 = 0 ∧ y 0 = e ∧
      (∀ i, x (i+1) = L i * x i) ∧ (∀ i, y (i+1) = L i * y i + r i) ∧
      ∀ i, |y i - x i| = envelope L r e i := by
  obtain ⟨D,hD,hn,hs,heq⟩ := envelope_attained hl hr he
  exact ⟨fun _ => 0, D, rfl, hD, fun i => (mul_zero (L i)).symm, hs,
    fun i => by rw [sub_zero, abs_of_nonneg (hn i), heq]⟩

/-! ## Equal-price integer refinement units

For a fixed nonnegative a, b successive units leave a residual a / 2^b.
The coefficients can absorb any fixed initial precision, local radius,
readout sensitivity and downstream gain. Allocating each unit has the
same resource cost. Schedules with different block sizes or different
weights for each additional unit require a separate optimization.
-/

def residual (a : ℝ) (b : ℕ) : ℝ := a * (1/2 : ℝ) ^ b

theorem residual_nonneg {a : ℝ} (ha : 0 ≤ a) (b : ℕ) : 0 ≤ residual a b :=
  mul_nonneg ha (pow_nonneg (by norm_num) _)

/-- The decrease from the next bit equals the residual after taking it. -/
theorem marginal (a : ℝ) (b : ℕ) :
    residual a b - residual a (b+1) = residual a (b+1) := by
  unfold residual
  rw [pow_succ]
  ring

theorem diminishing {a : ℝ} (ha : 0 ≤ a) : Antitone (residual a) := by
  apply antitone_nat_of_succ_le
  intro k
  linarith [marginal a k, residual_nonneg ha (k+1)]

/-- Last selected gain is at least p, and the next unselected gain is at most p. -/
def AtPrice (a p : ℝ) (b : ℕ) : Prop :=
  residual a (b+1) ≤ p ∧ (0 < b → p ≤ residual a b)

theorem scalar_price {a p : ℝ} {b : ℕ} (ha : 0 ≤ a) (hb : AtPrice a p b) (k : ℕ) :
    residual a b + p * b ≤ residual a k + p * k := by
  let f (j : ℕ) := residual a j + p * j
  have hf : ∀ j : ℕ, f (j+1) - f j = p - residual a (j+1) := by
    intro j
    unfold f
    rw [Nat.cast_add, Nat.cast_one, mul_add, mul_one]
    linarith [marginal a j]
  change f b ≤ f k
  rcases le_total b k with h | h
  · apply sub_nonneg.mp
    rw [← sum_Ico_sub f h]
    apply sum_nonneg
    intro j hj
    rw [hf]
    exact sub_nonneg.mpr ((diminishing ha (Nat.succ_le_succ (mem_Ico.mp hj).1)).trans hb.1)
  · apply sub_nonpos.mp
    rw [← sum_Ico_sub f h]
    apply sum_nonpos
    intro j hj
    rw [hf]
    have hjb := (mem_Ico.mp hj).2
    exact sub_nonpos.mpr ((hb.2 (Nat.zero_lt_of_lt hjb)).trans
      (diminishing ha (Nat.succ_le_of_lt hjb)))

variable {I : Type*} {a : I → ℝ} {b k : I → ℕ} {p : ℝ}

/-- A common price certifies global optimality over the entire integer budget. -/
theorem price_optimal [Fintype I] (ha : ∀ i, 0 ≤ a i) (hp : 0 ≤ p)
    (cert : ∀ i, AtPrice (a i) p (b i)) (budget : ∑ i, k i ≤ ∑ i, b i) :
    ∑ i, residual (a i) (b i) ≤ ∑ i, residual (a i) (k i) := by
  have hsum := sum_le_sum (s := univ) (fun i _ => scalar_price (ha i) (cert i) (k i))
  simp only [sum_add_distrib, ← mul_sum, ← Nat.cast_sum] at hsum
  have hcast : (↑(∑ i, k i) : ℝ) ≤ ↑(∑ i, b i) := Nat.cast_le.mpr budget
  linarith [mul_le_mul_of_nonneg_left hcast hp]

def addBit [DecidableEq I] (b : I → ℕ) (j i : I) : ℕ :=
  b i + if i = j then 1 else 0

theorem addBit_total [Fintype I] [DecidableEq I] (b : I → ℕ) (j : I) :
    (∑ i, addBit b j i) = (∑ i, b i) + 1 := by
  simp [addBit, sum_add_distrib]

/-- A largest next marginal preserves a certificate at the newly paid price. -/
theorem greedy_step [DecidableEq I] (ha : ∀ i, 0 ≤ a i)
    (cert : ∀ i, AtPrice (a i) p (b i)) (j : I)
    (best : ∀ i, residual (a i) (b i+1) ≤ residual (a j) (b j+1)) :
    ∀ i, AtPrice (a i) (residual (a j) (b j+1)) (addBit b j i) := by
  intro i
  by_cases hij : i = j
  · subst i
    simp only [addBit, if_true]
    exact ⟨diminishing (ha j) (Nat.le_succ _), fun _ => le_rfl⟩
  · simp only [addBit, if_neg hij, add_zero]
    exact ⟨best i, fun hi => (cert j).1.trans ((cert i).2 hi)⟩

/-- Every natural budget has a greedy realization on a nonempty finite menu.
An arbitrary tie at a maximal marginal is allowed by greedy_step. -/
theorem greedy_certificate [Fintype I] [Nonempty I] (ha : ∀ i, 0 ≤ a i) (B : ℕ) :
    ∃ (b : I → ℕ) (p : ℝ), (∑ i, b i) = B ∧ 0 ≤ p ∧ ∀ i, AtPrice (a i) p (b i) := by
  classical
  induction B with
  | zero =>
    obtain ⟨j,_,hj⟩ := exists_max_image univ (fun i => residual (a i) 1) univ_nonempty
    exact ⟨fun _ => 0, residual (a j) 1, by simp, residual_nonneg (ha j) 1,
      fun i => ⟨hj i (mem_univ i), fun hi => (Nat.lt_irrefl _ hi).elim⟩⟩
  | succ B ih =>
    obtain ⟨b,p,hB,_,cert⟩ := ih
    obtain ⟨j,_,hj⟩ := exists_max_image univ
      (fun i => residual (a i) (b i+1)) univ_nonempty
    exact ⟨addBit b j, residual (a j) (b j+1), by rw [addBit_total, hB],
      residual_nonneg (ha j) _, greedy_step ha cert j (fun i => hj i (mem_univ i))⟩

theorem integer_allocation [Fintype I] [Nonempty I] (ha : ∀ i, 0 ≤ a i) (B : ℕ) :
    ∃ b : I → ℕ, (∑ i, b i) = B ∧ ∀ k : I → ℕ, (∑ i, k i) ≤ B →
      (∑ i, residual (a i) (b i)) ≤ ∑ i, residual (a i) (k i) := by
  obtain ⟨b,p,hB,hp,cert⟩ := greedy_certificate ha B
  exact ⟨b,hB,fun _ hk => price_optimal ha hp cert (hk.trans_eq hB.symm)⟩

end Shade.Propagation
