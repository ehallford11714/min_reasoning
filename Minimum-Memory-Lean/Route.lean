import Forgetting

/-!
# Forecasting the value of a deletion under answer-dependent routing
kineteq.ai research

A run combines the observed scores of an evolving system and a table
computed at the initial write. The table is reused, without updating,
to simulate future branches. A score strictly above one half selects
the positive branch. The outcome at time n is read after n transitions.
All results hold for any horizon, including n = 2.
-/

noncomputable section
namespace Shade.Route
open Shade.Forgetting

variable {J Z A : Type*}

structure Run (J : Type*) where
  read : ℕ → ℝ
  table : J → ℝ

def digit (p : ℝ) : Bool := if 1 / 2 < p then true else false

def mark (event : Prop) : ℝ := by
  classical
  exact if event then 1 else 0

/-- A strict margin rules out even a tie-induced error. -/
theorem digit_stable {x y : ℝ} (h : |x - y| < |x - 1/2|) : digit x = digit y := by
  by_cases hx : 1/2 < x
  · rw [abs_of_pos (sub_pos.mpr hx)] at h
    have hy : 1/2 < y := by linarith [(abs_lt.mp h).2]
    rw [digit, digit, if_pos hx, if_pos hy]
  · rw [abs_of_nonpos (sub_nonpos.mpr (le_of_not_gt hx))] at h
    have hy : ¬ 1/2 < y := by linarith [(abs_lt.mp h).1]
    rw [digit, digit, if_neg hx, if_neg hy]

section Path
variable (N : J → Bool → J) (j : J) (x : Run J)

/-- Addresses visited during actual execution. -/
def actual : ℕ → J
  | 0 => j
  | i+1 => N (actual i) (digit (x.read i))

/-- Addresses predicted from the initial table. -/
def simulated : ℕ → J
  | 0 => j
  | i+1 => N (simulated i) (digit (x.table (simulated i)))

def proxy (n : ℕ) : ℝ := x.table (simulated N j x n)

def Matched (n : ℕ) : Prop :=
  ∀ i < n, digit (x.read i) = digit (proxy N j x i)

def FirstMismatch (n : ℕ) : Prop :=
  ∃ i < n, Matched N j x i ∧ digit (x.read i) ≠ digit (proxy N j x i)

theorem match_address {n : ℕ} (h : Matched N j x n) :
    actual N j x n = simulated N j x n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have he := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hd := h n (Nat.lt_succ_self n)
    rw [actual, simulated, he, hd]
    rfl

theorem mismatch_iff (n : ℕ) : FirstMismatch N j x n ↔ ¬ Matched N j x n := by
  constructor
  · rintro ⟨i, hi, _, hn⟩ hm
    exact hn (hm i hi)
  · induction n with
    | zero =>
      intro hn
      exact (hn (fun i hi => (Nat.not_lt_zero i hi).elim)).elim
    | succ n ih =>
      intro hn
      by_cases h : Matched N j x n
      · refine ⟨n, Nat.lt_succ_self _, h, ?_⟩
        intro hd
        apply hn
        intro i hi
        rcases lt_or_eq_of_le (Nat.le_of_lt_succ hi) with hl | he
        · exact h i hl
        · exact he.symm ▸ hd
      · obtain ⟨i, hi, hm, hd⟩ := ih h
        exact ⟨i, Nat.lt_succ_of_lt hi, hm, hd⟩

/-- Signed error remaining at the actual address. -/
def residual (n : ℕ) : ℝ := x.read n - x.table (actual N j x n)

/-- Signed effect of reading a different address in the same table. -/
def redirect (n : ℕ) : ℝ := x.table (actual N j x n) - proxy N j x n

theorem split_error (n : ℕ) :
    x.read n - proxy N j x n = residual N j x n + redirect N j x n := by
  unfold residual redirect
  ring

/-- Margins along the simulated route suffice, provided the errors are
bounded at the visited actual addresses. At the first mismatch the
addresses must still coincide. -/
theorem stable_route {n : ℕ} {e : ℕ → ℝ}
    (he : ∀ i < n, |residual N j x i| ≤ e i)
    (hm : ∀ i < n, e i < |proxy N j x i - 1/2|) :
    Matched N j x n := by
  by_contra hn
  obtain ⟨i, hi, hp, hd⟩ := (mismatch_iff N j x n).mpr hn
  have he' := he i hi
  rw [residual, match_address N j x hp, abs_sub_comm] at he'
  exact hd (digit_stable (he'.trans_lt (hm i hi))).symm

/-- A version using margins of the reference trajectory instead. -/
theorem stable_actual_route {n : ℕ} {e : ℕ → ℝ}
    (he : ∀ i < n, |residual N j x i| ≤ e i)
    (hm : ∀ i < n, e i < |x.read i - 1/2|) :
    Matched N j x n := by
  by_contra hn
  obtain ⟨i, hi, hp, hd⟩ := (mismatch_iff N j x n).mpr hn
  have he' := he i hi
  rw [residual, match_address N j x hp] at he'
  exact hd (digit_stable (he'.trans_lt (hm i hi)))

theorem no_redirect {n : ℕ} (h : actual N j x n = simulated N j x n) :
    redirect N j x n = 0 := by
  rw [redirect, proxy, h, sub_self]

theorem redirect_le_change (n : ℕ) (hb : ∀ k, 0 ≤ x.table k ∧ x.table k ≤ 1) :
    |redirect N j x n| ≤ mark (actual N j x n ≠ simulated N j x n) := by
  by_cases ha : actual N j x n = simulated N j x n
  · simp [mark, ha, no_redirect N j x ha]
  · simp only [mark, if_pos ha, redirect, proxy]
    obtain ⟨ha₁, ha₂⟩ := hb (actual N j x n)
    obtain ⟨hs₁, hs₂⟩ := hb (simulated N j x n)
    rw [abs_le]
    constructor <;> linarith

/-- A mismatch may have no terminal effect because paths can coalesce. -/
theorem change_le_mismatch (n : ℕ) :
    mark (actual N j x n ≠ simulated N j x n) ≤ mark (FirstMismatch N j x n) := by
  by_cases hm : Matched N j x n
  · simp [mark, mismatch_iff, hm, match_address N j x hm]
  · by_cases he : actual N j x n = simulated N j x n <;>
      simp [mark, mismatch_iff, hm, he]

theorem terminal_bound (n : ℕ) :
    |x.read n - proxy N j x n| ≤ |residual N j x n| + |redirect N j x n| := by
  rw [split_error]
  exact abs_add_le _ _

theorem terminal_change_bound (n : ℕ)
    (hb : ∀ k, 0 ≤ x.table k ∧ x.table k ≤ 1) :
    |x.read n - proxy N j x n| ≤
      |residual N j x n| + mark (actual N j x n ≠ simulated N j x n) :=
  (terminal_bound N j x n).trans (add_le_add le_rfl (redirect_le_change N j x n hb))

theorem terminal_mismatch_bound (n : ℕ)
    (hb : ∀ k, 0 ≤ x.table k ∧ x.table k ≤ 1) :
    |x.read n - proxy N j x n| ≤ |residual N j x n| + mark (FirstMismatch N j x n) :=
  (terminal_change_bound N j x n hb).trans (add_le_add le_rfl (change_le_mismatch N j x n))

/-- The difference between the signed shifts of two runs is the error
that matters for predicting the effect of the intervention. -/
def pairRadius (y : Run J) (n : ℕ) : ℝ :=
  |residual N j x n - residual N j y n| + |redirect N j x n - redirect N j y n|

theorem pair_bound (y : Run J) (n : ℕ) :
    |(proxy N j y n - proxy N j x n) - (y.read n - x.read n)| ≤
      pairRadius N j x y n := by
  rw [show (proxy N j y n - proxy N j x n) - (y.read n - x.read n) =
    (residual N j x n - residual N j y n) +
    (redirect N j x n - redirect N j y n) by unfold residual redirect; ring]
  exact abs_add_le _ _

end Path

section Population

variable [Fintype Z] (N : J → Bool → J) (j : Z → J) (n : ℕ) (w : Z → ℝ)
    (base : Z → Run J) (post : A → Z → Run J)

def objective (a : A) : ℝ :=
  value w (fun z => (base z).read n) (fun z => (post a z).read n)

def forecast (a : A) : ℝ :=
  value w (fun z => proxy N (j z) (base z) n) (fun z => proxy N (j z) (post a z) n)

def radius (a : A) : ℝ :=
  ∑ z, w z * pairRadius N (j z) (base z) (post a z) n

theorem forecast_error (hw : ∀ z, 0 ≤ w z) (a : A) :
    |objective n w base post a - forecast N j n w base post a| ≤ radius N j n w base post a := by
  unfold objective forecast
  refine (effect_transfer _ _ _ _ hw).trans ?_
  exact Finset.sum_le_sum fun z _ =>
    mul_le_mul_of_nonneg_left (pair_bound N (j z) (base z) (post a z) n) (hw z)

/-- Applies to any action set. Each action is simulated with its own
table, so a deletion can change the route as well as terminal scores. -/
theorem forecast_regret (hw : ∀ z, 0 ≤ w z) {a : A}
    (ha : Best (forecast N j n w base post) a) (b : A) :
    objective n w base post a - objective n w base post b ≤
      radius N j n w base post a + radius N j n w base post b :=
  action_regret ha (forecast_error N j n w base post hw) b

end Population

end Shade.Route
