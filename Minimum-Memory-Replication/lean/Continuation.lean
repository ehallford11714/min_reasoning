import ShadeMemory
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.FinCases

/-!
# The minimum memory of reasoning over continuations
kineteq.ai research

A static reader can consult the whole future word. An online reader must
update its state on each symbol and report the output without an external
clock. A compatible quotient also requires that encoding commute with
the update. The cyclic example separates even the unrestricted online
model from the static one.
-/

noncomputable section
namespace Shade.Continuation
open Shade.Memory

variable {X A C : Type*} {T : X → A → X} {p : X → ℝ} {c : X → C} {ε : ℝ}

/-- A word includes the option of stopping immediately. -/
def run (T : X → A → X) (x : X) (w : List A) : X := w.foldl T x

/-- All future scalar observations starting at the current state. -/
def profile (T : X → A → X) (p : X → ℝ) (x : X) (w : List A) : ℝ :=
  p (run T x w)

/-- States assigned the same color have successors of the same color
for each input. This is well-definedness of the quotient transition. -/
def Stable (T : X → A → X) (c : X → C) : Prop :=
  ∀ x y, c x = c y → ∀ a, c (T x a) = c (T y a)

/-- All future words are processed through the compressed machine.
Consistency is a separate requirement on the encoding. -/
def QuotientFits (T : X → A → X) (p : X → ℝ) (ε : ℝ) (c : X → C) : Prop :=
  ∃ (U : C → A → C) (r : C → ℝ),
    (∀ x a, c (T x a) = U (c x) a) ∧
    ∀ x w, |profile T p x w - profile U r (c x) w| ≤ ε

theorem run_cons (x : X) (a : A) (w : List A) :
    run T x (a :: w) = run T (T x a) w := rfl

theorem stable_words (hs : Stable T c) {x y : X} (h : c x = c y) (w : List A) :
    c (run T x w) = c (run T y w) := by
  induction w generalizing x y with
  | nil => exact h
  | cons a w ih => exact ih (hs x y h a)

theorem stable_iff_transition :
    Stable T c ↔ ∃ U : C → A → C, ∀ x a, c (T x a) = U (c x) a := by
  classical
  constructor
  · intro hs
    let U := fun z a => if h : ∃ x, c x = z then c (T h.choose a) else z
    refine ⟨U, ?_⟩
    intro x a
    have hx : ∃ y, c y = c x := ⟨x, rfl⟩
    simp only [U, dif_pos hx]
    exact hs _ _ hx.choose_spec.symm a
  · rintro ⟨U,hU⟩ x y h a
    rw [hU, hU, h]

theorem commute_run {U : C → A → C} (h : ∀ x a, c (T x a) = U (c x) a)
    (x : X) (w : List A) : c (run T x w) = run U (c x) w := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => rw [run_cons, run_cons, ih, h]

/-- For a proposed alphabet C and encoding c, a local condition exactly
characterizes feasibility for the consistent online reader. -/
theorem quotient_iff [Fintype X] :
    QuotientFits T p ε c ↔
      Stable T c ∧ ∀ x y, c x = c y → |p x - p y| ≤ 2 * ε := by
  constructor
  · rintro ⟨U,r,hU,hr⟩
    refine ⟨stable_iff_transition.mpr ⟨U,hU⟩, ?_⟩
    intro x y h
    have h₁ : |p x - r (c x)| ≤ ε := hr x []
    have h₂ : |p y - r (c y)| ≤ ε := hr y []
    rw [h] at h₁
    have a := abs_le.mp h₁
    have b := abs_le.mp h₂
    apply abs_le.mpr
    constructor <;> linarith
  · rintro ⟨hs,hd⟩
    obtain ⟨U,hU⟩ := stable_iff_transition.mp hs
    have hc : Proper (fun x (_ : Unit) => p x) ε c := by
      rintro x y ⟨_, h⟩ hxy
      exact h.not_ge (hd _ _ hxy)
    obtain ⟨u,hu⟩ := reader_iff.mpr hc
    refine ⟨U, fun z => u z (), hU, ?_⟩
    intro x w
    have h := hu (run T x w) ()
    rw [commute_run hU] at h
    exact h

/-- Equivalently the required coloring of the continuation graph must
also be stable under every transition. -/
theorem quotient_iff_stable_coloring [Fintype X] :
    QuotientFits T p ε c ↔ Stable T c ∧ Proper (profile T p) ε c := by
  rw [quotient_iff]
  constructor
  · rintro ⟨hs,hd⟩
    refine ⟨hs, ?_⟩
    rintro x y ⟨w,h⟩ hxy
    exact h.not_ge (hd _ _ (stable_words hs hxy w))
  · rintro ⟨hs,hc⟩
    refine ⟨hs, ?_⟩
    intro x y hxy
    exact le_of_not_gt (fun h => hc x y ⟨[], h⟩ hxy)

/-- The continuation profile itself is stable. -/
theorem profile_stable : Stable T (profile T p) := by
  intro x y h a
  funext w
  exact congrFun h (a :: w)

/-- The partition into equal profiles is the coarsest stable partition
on which the present observation is constant. -/
theorem profile_coarsest (hs : Stable T c)
    (hp : ∀ x y, c x = c y → p x = p y) (x y : X) (h : c x = c y) :
    profile T p x = profile T p y := by
  funext w
  exact hp _ _ (stable_words hs h w)

/-- The above profile partition attains zero error, even for infinite X. -/
theorem profile_exact : QuotientFits T p 0 (profile T p) := by
  obtain ⟨U,hU⟩ := stable_iff_transition.mp (profile_stable (T := T) (p := p))
  refine ⟨U, fun v => v [], hU, ?_⟩
  intro x w
  change |profile T p x w - (run U (profile T p x) w) []| ≤ 0
  rw [← commute_run hU]
  change |p (run T x w) - p (run T x w)| ≤ 0
  simp

/-- The online machine is time homogeneous. It may encode one original
state by different machine states along different histories. -/
def OnlineFits (T : X → A → X) (p : X → ℝ) (ε : ℝ) (C : Type*) : Prop :=
  ∃ (e : X → C) (U : C → A → C) (r : C → ℝ),
    ∀ x w, |profile T p x w - profile U r (e x) w| ≤ ε

/-- Each set indexed by z has small output diameter and admits a common
successor set for each input. Overlaps and empty sets are allowed. -/
def ClosedCover (T : X → A → X) (p : X → ℝ) (ε : ℝ) (R : X → C → Prop) : Prop :=
  (∀ x, ∃ z, R x z) ∧
  (∀ z a, ∃ t, ∀ x, R x z → R (T x a) t) ∧
  (∀ z x y, R x z → R y z → |p x - p y| ≤ 2 * ε)

theorem run_snoc (x : X) (w : List A) (a : A) :
    run T x (w ++ [a]) = T (run T x w) a := by
  simp [run, List.foldl_append]

theorem forward_words {R : X → C → Prop} {U : C → A → C}
    (hf : ∀ z a x, R x z → R (T x a) (U z a)) {x : X} {z : C} (h : R x z)
    (w : List A) : R (run T x w) (run U z w) := by
  induction w generalizing x z with
  | nil => exact h
  | cons a w ih => exact ih (hf z a x h)

theorem online_iff_cover [Fintype X] :
    OnlineFits T p ε C ↔ ∃ R : X → C → Prop, ClosedCover T p ε R := by
  classical
  constructor
  · rintro ⟨e,U,r,h⟩
    let R := fun x z => ∃ y w, run T y w = x ∧ run U (e y) w = z
    refine ⟨R, fun x => ⟨e x, x, [], rfl, rfl⟩, ?_, ?_⟩
    · intro z a
      refine ⟨U z a, ?_⟩
      rintro x ⟨y, w, rfl, rfl⟩
      exact ⟨y, w ++ [a], run_snoc _ _ _, run_snoc _ _ _⟩
    · have hr : ∀ x z, R x z → |p x - r z| ≤ ε := by
        rintro x z ⟨y, w, rfl, rfl⟩
        exact h y w
      intro z x y hx hy
      have a := abs_le.mp (hr x z hx)
      have b := abs_le.mp (hr y z hy)
      apply abs_le.mpr
      constructor <;> linarith
  · rintro ⟨R,hc,hf,hd⟩
    let e := fun x => (hc x).choose
    let U := fun z a => (hf z a).choose
    have hmid : ∀ z, ∃ t, ∀ x, R x z → |p x - t| ≤ ε := by
      intro z
      have hp : Proper (fun x : {x // R x z} => fun (_ : Unit) => p x.val)
          ε (fun _ => ()) := by
        rintro x y ⟨_, h⟩ _
        exact h.not_ge (hd z x.val y.val x.property y.property)
      obtain ⟨t,ht⟩ := center_exists hp () ()
      exact ⟨t, fun x hx => ht ⟨x,hx⟩ rfl⟩
    refine ⟨e,U, fun z => (hmid z).choose, ?_⟩
    intro x w
    have h : R (run T x w) (run U (e x) w) :=
      forward_words (fun z a => (hf z a).choose_spec) (hc x).choose_spec w
    exact (hmid _).choose_spec _ h

theorem online_of_quotient (h : QuotientFits T p ε c) : OnlineFits T p ε C := by
  obtain ⟨U,r,_,hr⟩ := h
  exact ⟨c,U,r,hr⟩

theorem static_of_online (h : OnlineFits T p ε C) :
    ∃ e : X → C, Proper (profile T p) ε e := by
  obtain ⟨e,U,r,hr⟩ := h
  exact ⟨e, proper_of_reader (r := profile U r) hr⟩

/-! ## An unbounded gap between static and online memory

Set n = 2^(d+1). One input advances the phase modulo n. Readings are 0
at phase 0, 1 at phase n/2 and 1/2 elsewhere. At tolerance 1/4, a
static reader with access to the whole word needs only two messages.
Any deterministic online reader needs all n states, even when asked to
start from phase zero alone.
-/

abbrev Phase (d : ℕ) := ZMod (2 ^ (d + 1))

def opposite (d : ℕ) : Phase d := ((2 ^ d : ℕ) : Phase d)

variable {d : ℕ}

def rotate (x : Phase d) (_ : Unit) : Phase d := x + 1

def signal (x : Phase d) : ℝ :=
  if x = 0 then 0 else if x = opposite d then 1 else 1/2

def half (x : Phase d) : Fin 2 := if x.val < 2^d then 0 else 1

theorem opposite_val (d : ℕ) : (opposite d).val = 2 ^ d := by
  unfold opposite
  apply ZMod.val_natCast_of_lt
  rw [pow_succ]
  have h : 0 < 2 ^ d := Nat.two_pow_pos _
  omega

theorem opposite_ne_zero (d : ℕ) : opposite d ≠ 0 := by
  intro h
  have ht := opposite_val d
  rw [h, ZMod.val_zero] at ht
  exact (Nat.two_pow_pos d).ne ht

theorem opposite_half (x : Phase d) : half x ≠ half (x + opposite d) := by
  have hx := ZMod.val_lt x
  have he : 2 ^ (d+1) = (2 : ℕ)^d * 2 := pow_succ _ _
  have hval := ZMod.val_add x (opposite d)
  rw [opposite_val] at hval
  unfold half
  by_cases h : x.val < 2^d
  · rw [Nat.mod_eq_of_lt (by omega)] at hval
    rw [if_pos h, if_neg (by omega)]
    decide
  · have hl : x.val + 2 ^ d ≥ 2 ^ (d + 1) := by omega
    rw [Nat.mod_eq_sub_mod hl, Nat.mod_eq_of_lt (by omega)] at hval
    rw [if_neg h, if_pos (by omega)]
    decide

theorem rotation_word (x : Phase d) (w : List Unit) :
    run rotate x w = x + w.length := by
  induction w generalizing x with
  | nil => simp [run]
  | cons a w ih =>
    rw [run_cons, ih, List.length_cons, Nat.cast_succ]
    unfold rotate
    ac_rfl

theorem separated_by_half {x y : Phase d} {w : List Unit}
    (h₀ : run rotate x w = 0) (h₁ : run rotate y w = opposite d) : half x ≠ half y := by
  rw [rotation_word] at h₀ h₁
  have hy : y = x + opposite d := by
    apply add_right_cancel (b := (w.length : Phase d))
    rw [h₁, add_right_comm, h₀, zero_add]
  rw [hy]
  exact opposite_half x

theorem two_static_colors (d : ℕ) :
    Proper (profile (@rotate d) signal) (1/4) half := by
  rintro x y ⟨w,h⟩ he
  have h₁ : ¬ (run rotate x w = 0 ∧ run rotate y w = opposite d) :=
    fun a => separated_by_half a.1 a.2 he
  have h₂ : ¬ (run rotate y w = 0 ∧ run rotate x w = opposite d) :=
    fun a => separated_by_half a.1 a.2 he.symm
  unfold profile signal at h
  split_ifs at h <;> norm_num at h <;> tauto

theorem two_static_suffice (d : ℕ) :
    ∃ r : Fin 2 → List Unit → ℝ,
      ∀ (x : Phase d) w, |profile rotate signal x w - r (half x) w| ≤ 1/4 :=
  reader_iff.mpr (two_static_colors d)

theorem endpoint_conflict (d : ℕ) :
    Conflict (profile rotate signal) (1/4) (0 : Phase d) (opposite d) := by
  refine ⟨[], ?_⟩
  change 2 * (1/4 : ℝ) < |signal (0 : Phase d) - signal (opposite d)|
  norm_num [signal, opposite_ne_zero]

theorem two_static_necessary [Fintype C] {e : Phase d → C}
    (h : Proper (profile rotate signal) (1/4) e) : 2 ≤ Fintype.card C :=
  Fintype.one_lt_card_iff.mpr ⟨_, _, h _ _ (endpoint_conflict d)⟩

/-- The antipode is the cyclic group's only nonzero involution. -/
theorem only_involution {x : Phase d} (hn : x ≠ 0) (h : x + x = 0) :
    x = opposite d := by
  have hv : x.val ≠ 0 := by
    intro he
    exact hn (ZMod.val_injective _ (by rw [he, ZMod.val_zero]))
  have ht := ZMod.val_lt x
  have he : 2 ^ (d+1) = (2 : ℕ)^d * 2 := pow_succ _ _
  have hz := ZMod.val_add x x
  rw [h, ZMod.val_zero] at hz
  apply ZMod.val_injective
  rw [opposite_val]
  by_cases hl : x.val + x.val < 2^(d+1)
  · rw [Nat.mod_eq_of_lt hl] at hz
    omega
  · rw [Nat.mod_eq_sub_mod (le_of_not_gt hl), Nat.mod_eq_of_lt (by omega)] at hz
    omega

/-- Repeated doubling of a nonzero element reaches the antipode just
before the first zero. -/
theorem hits_opposite_aux (x : Phase d) (hn : x ≠ 0) (j : ℕ)
    (hz : (2^j : ℕ) • x = 0) : ∃ m : ℕ, m • x = opposite d := by
  induction j with
  | zero => simp [hn] at hz
  | succ j ih =>
    rw [pow_succ' (2 : ℕ) j, mul_smul, two_smul ℕ] at hz
    by_cases h : (2^j : ℕ) • x = 0
    · exact ih h
    · exact ⟨2^j, only_involution h hz⟩

theorem hits_opposite {x : Phase d} (hn : x ≠ 0) : ∃ m : ℕ, m • x = opposite d := by
  apply hits_opposite_aux x hn (d + 1)
  rw [nsmul_eq_mul, ZMod.natCast_self, zero_mul]

/-- The machine state after n identical inputs. -/
def tick (U : C → Unit → C) (z : C) (n : ℕ) : C :=
  run U z (List.replicate n ())

theorem tick_add (U : C → Unit → C) (z : C) (n m : ℕ) :
    tick U z (n + m) = tick U (tick U z n) m := by
  simp only [tick, run, List.replicate_add, List.foldl_append]

theorem tick_phase (n : ℕ) :
    tick rotate (0 : Phase d) n = (n : Phase d) := by
  simp [tick, rotation_word]

theorem tick_period {U : C → Unit → C} {z : C} {i s n : ℕ}
    (h : tick U z i = tick U z (i + s)) (hi : i ≤ n) (m : ℕ) :
    tick U z n = tick U z (n + m * s) := by
  have period (t : ℕ) (ht : i ≤ t) : tick U z t = tick U z (t + s) := by
    calc
      tick U z t = tick U (tick U z i) (t-i) := by rw [← tick_add, Nat.add_sub_of_le ht]
      _ = tick U (tick U z (i + s)) (t-i) := by rw [← h]
      _ = tick U z (t + s) := by rw [← tick_add]; congr 1; omega
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Nat.succ_mul, ← add_assoc]
    exact ih.trans (period _ (by omega))

/-- Even starting from a single phase, the first n online states must
be distinct. No commutation hypothesis on the encoding is needed. -/
theorem tick_separated {U : C → Unit → C} {r : C → ℝ} {z : C}
    (h : ∀ n : ℕ, |signal (n : Phase d) - r (tick U z n)| ≤ 1/4)
    {i j : ℕ} (hij : i < j) (hj : j < 2^(d+1)) :
    tick U z i ≠ tick U z j := by
  intro he
  let s := j-i
  have hsn : (s : Phase d) ≠ 0 := by
    intro hzero
    have hv : (s : Phase d).val = s := ZMod.val_natCast_of_lt (by unfold s; omega)
    rw [hzero, ZMod.val_zero] at hv
    unfold s at hv
    omega
  obtain ⟨m,hm⟩ := hits_opposite hsn
  have he' : tick U z i = tick U z (i + s) := by
    rw [show i+s = j by unfold s; omega]
    exact he
  have hp := tick_period he' (show i ≤ 2^(d+1) by omega) m
  have h₁ := h (2^(d+1))
  have h₂ := h (2^(d+1) + m*s)
  rw [ZMod.natCast_self] at h₁
  rw [Nat.cast_add, ZMod.natCast_self, zero_add, Nat.cast_mul,
    ← nsmul_eq_mul, hm, ← hp] at h₂
  simp only [signal, if_true, opposite_ne_zero, if_false] at h₁ h₂
  have a := abs_le.mp h₁
  have b := abs_le.mp h₂
  linarith

theorem online_floor_from_zero [Fintype C] {U : C → Unit → C} {r : C → ℝ} {z : C}
    (h : ∀ w, |profile rotate signal (0 : Phase d) w - profile U r z w| ≤ 1/4) :
    2^(d+1) ≤ Fintype.card C := by
  have ht (n : ℕ) : |signal (n : Phase d) - r (tick U z n)| ≤ 1/4 := by
    rw [← tick_phase]
    exact h (List.replicate n ())
  let f := fun i : Fin (2^(d+1)) => tick U z i.val
  have hinj : Function.Injective f := by
    intro i j e
    rcases lt_trichotomy i.val j.val with lt | eq | gt
    · exact (tick_separated ht lt j.isLt e).elim
    · exact Fin.ext eq
    · exact (tick_separated ht gt i.isLt e.symm).elim
  simpa using Fintype.card_le_of_injective f hinj

theorem cycle_online_floor [Fintype C]
    (h : OnlineFits (@rotate d) signal (1/4) C) : 2^(d+1) ≤ Fintype.card C := by
  obtain ⟨e,U,r,hr⟩ := h
  exact online_floor_from_zero (hr 0)

theorem cycle_online_attained (d : ℕ) :
    Fintype.card (Phase d) = 2^(d+1) ∧
    QuotientFits (@rotate d) signal (1/4) id := by
  refine ⟨ZMod.card _, rotate, signal, fun _ _ => rfl, ?_⟩
  intro x w
  norm_num

/-! ## Overlapping sets can save memory

The endpoints swap and the middle state remains fixed. The two
overlapping pairs {0,1} and {1,2} swap. Any stable partition that
merges an endpoint with the middle state must merge the endpoints.
-/

def swapEnds (x : Fin 3) (_ : Unit) : Fin 3 := 2 - x

def trit (x : Fin 3) : ℝ := (x.val : ℝ) / 2

def overlap (x : Fin 3) (z : Fin 2) : Prop :=
  z.val ≤ x.val ∧ x.val ≤ z.val + 1

theorem swap_cover : ClosedCover swapEnds trit (1/4) overlap := by
  constructor
  · unfold overlap
    decide
  constructor
  · intro z a
    revert z
    unfold overlap swapEnds
    decide
  · intro z x y hx hy
    unfold overlap at hx hy
    have h₁ : x.val ≤ y.val + 1 := by omega
    have h₂ : y.val ≤ x.val + 1 := by omega
    have a := (Nat.cast_le (α := ℝ)).mpr h₁
    have b := (Nat.cast_le (α := ℝ)).mpr h₂
    simp only [Nat.cast_add, Nat.cast_one] at a b
    unfold trit
    apply abs_le.mpr
    constructor <;> linarith

theorem swap_online_two : OnlineFits swapEnds trit (1/4) (Fin 2) :=
  online_iff_cover.mpr ⟨overlap,swap_cover⟩

theorem swap_online_floor [Fintype C] (h : OnlineFits swapEnds trit (1/4) C) :
    2 ≤ Fintype.card C := by
  obtain ⟨e,he⟩ := static_of_online h
  refine Fintype.one_lt_card_iff.mpr ⟨_, _, he 0 2 ⟨[], ?_⟩⟩
  change 2 * (1/4 : ℝ) < |trit 0 - trit 2|
  norm_num [trit]

theorem swap_quotient_floor [Fintype C] {e : Fin 3 → C}
    (h : QuotientFits swapEnds trit (1/4) e) : 3 ≤ Fintype.card C := by
  obtain ⟨hs,hd⟩ := quotient_iff.mp h
  have h02 : e 0 ≠ e 2 := by
    intro he
    have := hd 0 2 he
    norm_num [trit] at this
  have h01 : e 0 ≠ e 1 := by
    intro he
    have ht : e 2 = e 1 := hs 0 1 he ()
    exact h02 (he.trans ht.symm)
  have h12 : e 1 ≠ e 2 := by
    intro he
    have ht : e 1 = e 0 := hs 1 2 he ()
    exact h01 ht.symm
  have hi : Function.Injective e := by
    intro x y hxy
    fin_cases x <;> fin_cases y <;>
      first
      | rfl
      | exact (h01 hxy).elim
      | exact (h02 hxy).elim
      | exact (h12 hxy).elim
      | exact (h01 hxy.symm).elim
      | exact (h02 hxy.symm).elim
      | exact (h12 hxy.symm).elim
  simpa using Fintype.card_le_of_injective e hi

theorem swap_quotient_three : QuotientFits swapEnds trit (1/4) id := by
  refine ⟨swapEnds, trit, fun _ _ => rfl, ?_⟩
  intro x w
  norm_num

end Shade.Continuation
