import Index
import Mathlib.Tactic.FinCases

/-!
# Finite horizons with publicly scheduled memory
kineteq.ai research

The original states, input alphabets and question menus may vary over time.
The machine knows its stage and must support every permitted action stream.
At a given stage the reader sees the current symbol and the question only.
The cost concerns the per-instance symbol, excluding the public clock and
the program for the stage. The initial states are all of X 0. The hypothesis
"Reachable" requires each later state to have an immediate predecessor.
This loses no generality when X t is the set of reachable states.
-/

noncomputable section
namespace Shade.Dynamic
open Shade.Memory

universe u v w
variable {X : ℕ → Type u} {A : ℕ → Type v} {Q : ℕ → Type w}
    {H : ℕ} {T : ∀ t, X t → A t → X (t+1)}
    {p : ∀ t, X t → Q t → ℝ} {k : ℕ → ℕ} {ε : ℕ → ℝ}

/-- All states at a given cut are reachable from the preceding cut. -/
def Reachable (H : ℕ) (T : ∀ t, X t → A t → X (t+1)) : Prop :=
  ∀ t, t < H → ∀ x, ∃ y a, T t y a = x

/-- Histories are implicit in this joint reachability relation. The code
can depend on the path that led to the current original state. -/
def Paired (H : ℕ) (T : ∀ t, X t → A t → X (t+1)) (k : ℕ → ℕ)
    (e : X 0 → Fin (k 0)) (U : ∀ t, t < H → Fin (k t) → A t → Fin (k (t+1))) :
    ∀ t, X t → Fin (k t) → Prop
  | 0, x, z => e x = z
  | t+1, x, z => ∃ h : t < H, ∃ y b a,
      Paired H T k e U t y b ∧ T t y a = x ∧ U t h b a = z

/-- Feasibility of a schedule k of symbol counts through horizon H. -/
def Fits (H : ℕ) (T : ∀ t, X t → A t → X (t+1)) (p : ∀ t, X t → Q t → ℝ)
    (ε : ℕ → ℝ) (k : ℕ → ℕ) : Prop :=
  ∃ (e : X 0 → Fin (k 0)) (U : ∀ t, t < H → Fin (k t) → A t → Fin (k (t+1)))
      (r : ∀ t, Fin (k t) → Q t → ℝ),
    ∀ t, t ≤ H → ∀ x z, Paired H T k e U t x z → ∀ q, |p t x q - r t z q| ≤ ε t

/-- A cover per layer, with one shared successor per occupied set and action.
Empty sets are allowed. The third clause also chooses a successor for empty
sets whenever the action exists. -/
def Layered (H : ℕ) (T : ∀ t, X t → A t → X (t+1)) (p : ∀ t, X t → Q t → ℝ)
    (ε : ℕ → ℝ) (k : ℕ → ℕ) (R : ∀ t, t ≤ H → X t → Fin (k t) → Prop) : Prop :=
  (∀ t ht x, ∃ z, R t ht x z) ∧
  (∀ t ht z x y, R t ht x z → R t ht y z → ∀ q, |p t x q - p t y q| ≤ 2 * ε t) ∧
  (∀ t (ht : t < H) z a, ∃ b, ∀ x, R t ht.le x z → R (t+1) ht (T t x a) b)

theorem covered_by_pairs (hr : Reachable H T) (e : X 0 → Fin (k 0))
    (U : ∀ t, t < H → Fin (k t) → A t → Fin (k (t+1))) :
    ∀ t, t ≤ H → ∀ x, ∃ z, Paired H T k e U t x z := by
  intro t
  induction t with
  | zero => exact fun _ x => ⟨e x, by rw [Paired]⟩
  | succ t ih =>
    intro ht x
    obtain ⟨y, a, rfl⟩ := hr t ht x
    obtain ⟨b,hb⟩ := ih (Nat.le_of_lt ht) y
    refine ⟨U t ht b a, ?_⟩
    rw [Paired]
    exact ⟨ht,y,b,a,hb,rfl,rfl⟩

theorem layered_of_fits (hr : Reachable H T) (h : Fits H T p ε k) :
    ∃ R, Layered H T p ε k R := by
  obtain ⟨e, U, r, hf⟩ := h
  refine ⟨fun t _ => Paired H T k e U t, covered_by_pairs hr e U, ?_, ?_⟩
  · intro t ht z x y hx hy q
    have a := abs_le.mp (hf t ht x z hx q)
    have b := abs_le.mp (hf t ht y z hy q)
    apply abs_le.mpr
    constructor <;> linarith
  · intro t ht z a
    refine ⟨U t ht z a, ?_⟩
    intro x hx
    rw [Paired]
    exact ⟨ht,x,z,a,hx,rfl,rfl⟩

theorem fits_of_layered [∀ t, Fintype (X t)]
    {R : ∀ t, t ≤ H → X t → Fin (k t) → Prop} (h : Layered H T p ε k R) :
    Fits H T p ε k := by
  classical
  obtain ⟨hc,hd,hf⟩ := h
  let e : X 0 → Fin (k 0) := fun x => (hc 0 (Nat.zero_le H) x).choose
  let U : ∀ t, t < H → Fin (k t) → A t → Fin (k (t+1)) :=
    fun t ht z a => (hf t ht z a).choose
  have hp : ∀ t ht x z, Paired H T k e U t x z → R t ht x z := by
    intro t
    induction t with
    | zero =>
      intro ht x z h
      rw [Paired] at h
      rw [← h]
      exact (hc 0 ht x).choose_spec
    | succ t ih =>
      intro ht x z h
      rw [Paired] at h
      obtain ⟨hu,y,b,a,hb,rfl,rfl⟩ := h
      exact (hf t hu b a).choose_spec y (ih hu.le y b hb)
  have centers : ∀ t ht z q, ∃ d : ℝ, ∀ x, R t ht x z → |p t x q - d| ≤ ε t := by
    intro t ht z q
    have hproper : Proper (fun x : {x // R t ht x z} => p t x.val)
        (ε t) (fun _ => ()) := by
      rintro x y ⟨q', hxy⟩ _
      exact hxy.not_ge (hd t ht z x.val y.val x.property y.property q')
    obtain ⟨d,hd'⟩ := center_exists hproper () q
    exact ⟨d, fun x hx => hd' ⟨x,hx⟩ rfl⟩
  refine ⟨e,U,fun t z q => if ht : t ≤ H then (centers t ht z q).choose else 0, ?_⟩
  intro t ht x z hpair q
  simp only [dif_pos ht]
  exact (centers t ht z q).choose_spec x (hp t ht x z hpair)

theorem fits_iff_layered [∀ t, Fintype (X t)] (hr : Reachable H T) :
    Fits H T p ε k ↔ ∃ R, Layered H T p ε k R :=
  ⟨layered_of_fits hr, fun ⟨_,h⟩ => fits_of_layered h⟩

/-- Adding unused symbols at any stage or relaxing any tolerance is harmless. -/
theorem fits_mono [∀ t, Fintype (X t)] [∀ t, Nonempty (X t)]
    (hr : Reachable H T) (h : Fits H T p ε k) {j : ℕ → ℕ} {δ : ℕ → ℝ}
    (hk : ∀ t, t ≤ H → k t ≤ j t) (he : ∀ t, t ≤ H → ε t ≤ δ t) :
    Fits H T p δ j := by
  classical
  obtain ⟨R,hc,hd,hf⟩ := layered_of_fits hr h
  apply (fits_iff_layered hr).mpr
  refine ⟨fun t ht x z => ∃ b, R t ht x b ∧ Fin.castLE (hk t ht) b = z, ?_, ?_, ?_⟩
  · intro t ht x
    obtain ⟨b,hb⟩ := hc t ht x
    exact ⟨_,b,hb,rfl⟩
  · rintro t ht z x y ⟨b,hb,rfl⟩ ⟨c,hc',h'⟩ q
    have heq : c = b := Fin.ext (congrArg (@Fin.val (j t)) h')
    subst c
    exact (hd t ht b x y hb hc' q).trans (by linarith [he t ht])
  · intro t ht z a
    by_cases hz : ∃ b : Fin (k t), Fin.castLE (hk t ht.le) b = z
    · obtain ⟨b,rfl⟩ := hz
      obtain ⟨d,hd'⟩ := hf t ht b a
      refine ⟨Fin.castLE (hk (t+1) ht) d, ?_⟩
      rintro x ⟨c,hc',h'⟩
      have heq : c = b := Fin.ext (congrArg (@Fin.val (j t)) h')
      subst c
      exact ⟨d,hd' x hc',rfl⟩
    · obtain ⟨b,_⟩ := hc (t+1) ht (Classical.arbitrary _)
      exact ⟨Fin.castLE (hk (t+1) ht) b, fun _ ⟨c,_,hz'⟩ => (hz ⟨c,hz'⟩).elim⟩

/-- Either ask at t, or perform one admissible action then choose from
the next menu. The last argument is the number of remaining updates. -/
def Menu (A : ℕ → Type v) (Q : ℕ → Type w) : ℕ → ℕ → Type (max v w)
  | t, 0 => ULift.{v} (Q t)
  | t, n+1 => Q t ⊕ (A t × Menu A Q (t+1) n)

/-- Complete profile of future responses, including stopping now. -/
def profile (T : ∀ t, X t → A t → X (t+1)) (p : ∀ t, X t → Q t → ℝ) :
    ∀ t n, X t → Menu A Q t n → ℝ
  | t, 0, x => fun q => p t x q.down
  | t, n+1, x => Sum.elim (p t x)
      (fun aq => profile T p (t+1) n (T t x aq.1) aq.2)

theorem now_of_equal {t n : ℕ} {x y : X t}
    (h : profile T p t n x = profile T p t n y) : p t x = p t y := by
  funext q
  cases n with
  | zero => exact congrFun h (ULift.up q)
  | succ n => exact congrFun h (Sum.inl q)

theorem next_of_equal {t n : ℕ} {x y : X t}
    (h : profile T p t (n+1) x = profile T p t (n+1) y) (a : A t) :
    profile T p (t+1) n (T t x a) = profile T p (t+1) n (T t y a) := by
  funext q
  exact congrFun h (Sum.inr (a,q))

theorem layered_diameter {R : ∀ t, t ≤ H → X t → Fin (k t) → Prop}
    (h : Layered H T p ε k R) {δ : ℝ} (he : ∀ t, t ≤ H → ε t ≤ δ)
    (t n : ℕ) (ht : t ≤ H) (hn : t+n ≤ H) (z : Fin (k t))
    (x y : X t) (hx : R t ht x z) (hy : R t ht y z) (q : Menu A Q t n) :
    |profile T p t n x q - profile T p t n y q| ≤ 2 * δ := by
  induction n generalizing t with
  | zero =>
    exact (h.2.1 t ht z x y hx hy q.down).trans (by linarith [he t ht])
  | succ n ih =>
    have hs : t < H := by omega
    change Q t ⊕ (A t × Menu A Q (t+1) n) at q
    rcases q with q | ⟨a,q⟩
    · exact (h.2.1 t ht z x y hx hy q).trans (by linarith [he t ht])
    · obtain ⟨b,hb⟩ := h.2.2 t hs z a
      exact ih (t+1) hs (by omega) b (T t x a) (T t y a) (hb _ hx) (hb _ hy) q

/-- The chromatic cost of the remaining menu at every cut is necessary
under a common error envelope, even when a state has several legal codes. -/
theorem profile_lower [∀ t, Fintype (X t)] (hr : Reachable H T)
    (h : Fits H T p ε k) {δ : ℝ} (hd : 0 ≤ δ)
    (he : ∀ t, t ≤ H → ε t ≤ δ) (t : ℕ) (ht : t ≤ H) :
    chromatic (profile T p t (H-t)) δ hd ≤ k t := by
  obtain ⟨R,hR⟩ := layered_of_fits hr h
  apply (chromatic_le_iff hd).mpr
  let c := fun x => (hR.1 t ht x).choose
  refine ⟨c, ?_⟩
  rintro x y ⟨q,hq⟩ hxy
  have hx : R t ht x (c x) := (hR.1 t ht x).choose_spec
  have hy : R t ht y (c y) := (hR.1 t ht y).choose_spec
  rw [hxy] at hx
  exact hq.not_ge (layered_diameter hR he t (H-t) ht (by omega) (c y) x y hx hy q)


/-- Assign the same code precisely to identical rows. -/
theorem row_encoder {B D : Type*} [Fintype B] {f : B → D} {m : ℕ}
    (h : rowCount f ≤ m) : ∃ c : B → Fin m, ∀ x y, c x = c y ↔ f x = f y := by
  classical
  letI := Fintype.ofSurjective (Set.rangeFactorization f) Set.rangeFactorization_surjective
  have le : Fintype.card (Set.range f) ≤ Fintype.card (Fin m) := by
    rw [Fintype.card_fin]
    exact h
  obtain ⟨j⟩ := Function.Embedding.nonempty_of_card_le le
  refine ⟨fun x => j (Set.rangeFactorization f x), ?_⟩
  intro x y
  exact j.injective.eq_iff.trans Subtype.ext_iff

/-- At zero error, the complete remaining rows give compatible codes at
all cuts simultaneously. Every X t is nonempty, and unused codes can
therefore be routed to an arbitrary code at the next stage. -/
theorem fits_zero_iff [∀ t, Fintype (X t)] [∀ t, Nonempty (X t)]
    (hr : Reachable H T) :
    Fits H T p (fun _ => 0) k ↔
      ∀ t, t ≤ H → rowCount (profile T p t (H-t)) ≤ k t := by
  classical
  constructor
  · intro h t ht
    rw [← exact_cost]
    exact profile_lower hr h le_rfl (fun _ _ => le_rfl) t ht
  · intro hn
    let c := fun t (ht : t ≤ H) => (row_encoder (hn t ht)).choose
    have hc (t) (ht : t ≤ H) (x y : X t) :
        c t ht x = c t ht y ↔ profile T p t (H-t) x = profile T p t (H-t) y :=
      (row_encoder (hn t ht)).choose_spec x y
    apply (fits_iff_layered hr).mpr
    refine ⟨fun t ht x z => c t ht x = z, fun t ht x => ⟨c t ht x, rfl⟩, ?_, ?_⟩
    · intro t ht z x y hx hy q
      have hp := now_of_equal ((hc t ht x y).mp (hx.trans hy.symm))
      simp [hp]
    · intro t ht z a
      by_cases h : ∃ y, c t ht.le y = z
      · obtain ⟨y, hy⟩ := h
        refine ⟨c (t+1) ht (T t y a), ?_⟩
        intro x hx
        apply (hc (t+1) ht _ _).mpr
        have hh := (hc t ht.le x y).mp (hx.trans hy.symm)
        have hs : H-t = H-(t+1)+1 := by omega
        rw [hs] at hh
        exact next_of_equal hh a
      · exact ⟨c (t+1) ht (Classical.arbitrary (X (t+1))), fun x hx => (h ⟨x,hx⟩).elim⟩

/-- Stagewise minimum fixed-length bits when the true scores are required. -/
def need [∀ t, Fintype (X t)] (H : ℕ) (T : ∀ t, X t → A t → X (t+1))
    (p : ∀ t, X t → Q t → ℝ) (t : ℕ) : ℕ :=
  Nat.clog 2 (rowCount (profile T p t (H-t)))

theorem bits_zero_iff [∀ t, Fintype (X t)] [∀ t, Nonempty (X t)]
    (hr : Reachable H T) {b : ℕ → ℕ} :
    Fits H T p (fun _ => 0) (fun t => 2 ^ b t) ↔
      ∀ t, t ≤ H → need H T p t ≤ b t := by
  rw [fits_zero_iff hr]
  simp only [need, Nat.clog_le_iff_le_pow (by decide : 1 < 2)]

theorem minimum_schedule [∀ t, Fintype (X t)] [∀ t, Nonempty (X t)]
    (hr : Reachable H T) (p : ∀ t, X t → Q t → ℝ) :
    Fits H T p (fun _ => 0) (fun t => 2 ^ need H T p t) :=
  (bits_zero_iff hr).mpr (fun _ _ => le_rfl)

/-- One schedule minimizes every lossless footprint that is monotone
in the bit counts at the charged stages, including weighted sums and peaks. -/
theorem schedule_optimal [∀ t, Fintype (X t)] [∀ t, Nonempty (X t)]
    (hr : Reachable H T) {B : Type*} [Preorder B] (cost : (ℕ → ℕ) → B)
    (hm : ∀ f g, (∀ t, t ≤ H → f t ≤ g t) → cost f ≤ cost g)
    {b : ℕ → ℕ} (h : Fits H T p (fun _ => 0) (fun t => 2 ^ b t)) :
    cost (need H T p) ≤ cost b :=
  hm _ _ ((bits_zero_iff hr).mp h)


/-- With two cuts the only paths to check have length zero or one. -/
theorem fits_one_iff :
    Fits 1 T p ε k ↔
      ∃ (e : X 0 → Fin (k 0)) (u : Fin (k 0) → A 0 → Fin (k 1))
        (r₀ : Fin (k 0) → Q 0 → ℝ) (r₁ : Fin (k 1) → Q 1 → ℝ),
      (∀ x q, |p 0 x q - r₀ (e x) q| ≤ ε 0) ∧
      (∀ x a q, |p 1 (T 0 x a) q - r₁ (u (e x) a) q| ≤ ε 1) := by
  constructor
  · rintro ⟨e,U,r,h⟩
    refine ⟨e,U 0 (by decide),r 0,r 1,?_,?_⟩
    · intro x
      exact h 0 (by decide) _ _ (by rw [Paired])
    · intro x a
      apply h 1 le_rfl
      rw [Paired]
      exact ⟨by decide,x,e x,a,by rw [Paired],rfl,rfl⟩
  · rintro ⟨e,u,r₀,r₁,h₀,h₁⟩
    let U : ∀ t, t < 1 → Fin (k t) → A t → Fin (k (t+1))
      | 0, _ => u
      | _+1,h => (by omega : False).elim
    let r : ∀ t, Fin (k t) → Q t → ℝ
      | 0 => r₀
      | 1 => r₁
      | _+2 => fun _ _ => 0
    refine ⟨e,U,r,?_⟩
    intro t ht x z hp
    match t with
    | 0 =>
      rw [Paired] at hp
      rw [← hp]
      exact h₀ x
    | 1 =>
      rw [Paired] at hp
      obtain ⟨_,y,b,a,hb,rfl,rfl⟩ := hp
      rw [Paired] at hb
      subst b
      exact h₁ y a
    | _+2 => omega

/-! A nonzero tolerance can make the independent chromatic optima
incompatible. There are two initial histories. Low and high force scores
0 and 1. The middle action returns either 1/3 or 2/3 according to history.
At tolerance 1/6 the two middle outcomes may share a symbol. -/

abbrev GateX (t : ℕ) := Fin (if t = 0 then 2 else 4)
abbrev GateA (_ : ℕ) := Fin 3
abbrev GateQ (_ : ℕ) := Unit

def gate : ∀ t, GateX t → GateA t → GateX (t+1)
  | 0 => fun x a => if a = 0 then 0 else if a = 1 then (if x = 0 then 1 else 2) else 3
  | _+1 => fun x _ => x

def gateScore (t : ℕ) (x : GateX t) (_ : GateQ t) : ℝ :=
  if t = 0 then 0 else (x.val : ℝ) / 3

def gateTol (_ : ℕ) : ℝ := 1/6

theorem gate_reachable : Reachable 1 gate := by
  intro t ht
  have h : t = 0 := by omega
  subst t
  intro x
  change Fin 4 at x
  fin_cases x
  · exact ⟨0,0,rfl⟩
  · exact ⟨0,1,rfl⟩
  · exact ⟨1,1,rfl⟩
  · exact ⟨0,2,rfl⟩

theorem gate_one_three : Fits 1 gate gateScore gateTol (fun t => if t = 0 then 1 else 3) := by
  apply fits_one_iff.mpr
  refine ⟨fun _ => 0, fun _ a => a, fun _ _ => 0,
    fun b _ => if b = 0 then 0 else if b = 1 then 1/2 else 1, ?_, ?_⟩
  · intro x q
    norm_num [gateScore,gateTol]
  · intro x a q
    change Fin 2 at x
    change Fin 3 at a
    fin_cases x <;> fin_cases a <;> norm_num [gateScore,gateTol,gate,abs_le]

theorem gate_two_two : Fits 1 gate gateScore gateTol (fun _ => 2) := by
  apply fits_one_iff.mpr
  refine ⟨fun x => x, fun x a => if a = 0 then 0 else if a = 1 then x else 1,
    fun _ _ => 0, fun b _ => if b = 0 then 1/6 else 5/6, ?_, ?_⟩
  · intro x q
    norm_num [gateScore,gateTol]
  · intro x a q
    change Fin 2 at x
    change Fin 3 at a
    fin_cases x <;> fin_cases a <;> norm_num [gateScore,gateTol,gate,abs_le]

/-- Each separate chromatic bound is attained, but by different schedules. -/
theorem gate_chromatic :
    chromatic (profile gate gateScore 0 1) (1/6) (by norm_num) = 1 ∧
    chromatic (profile gate gateScore 1 0) (1/6) (by norm_num) = 2 := by
  have he : ∀ t, t ≤ (1 : ℕ) → gateTol t ≤ (1:ℝ)/6 := fun _ _ => le_rfl
  have hp : 0 ≤ (1:ℝ)/6 := by norm_num
  constructor
  · exact Nat.le_antisymm (profile_lower gate_reachable gate_one_three hp he 0 (by decide))
      (chromatic_pos _ hp)
  · apply Nat.le_antisymm (profile_lower gate_reachable gate_two_two hp he 1 le_rfl)
    let f : Fin 2 → GateX 1 := fun i => if i = 0 then 0 else 3
    have hc : ∀ i j, i ≠ j → Conflict (profile gate gateScore 1 0) (1/6) (f i) (f j) := by
      intro i j hij
      refine ⟨ULift.up (), ?_⟩
      fin_cases i <;> fin_cases j <;> first | exact (hij rfl).elim | norm_num [profile,gateScore,f]
    simpa using clique_lower hp f hc

/-- Forgetting the initial history forces three distinct next symbols.
The low output is incompatible with the upper middle value, and the high
output is incompatible with the lower middle value. -/
theorem gate_late_floor (hf : Fits 1 gate gateScore gateTol k) (hk : k 0 = 1) :
    3 ≤ k 1 := by
  obtain ⟨e,u,_,r,_,h⟩ := fits_one_iff.mp hf
  let f : Fin 3 → Fin (k 1) := u (e 0)
  have bound : ∀ x a, |gateScore 1 (gate 0 x a) () - r (f a) ()| ≤ 1/6 := by
    intro x a
    have he : e x = e 0 := by
      apply Fin.ext
      have hx := (e x).isLt
      have hz := (e 0).isLt
      omega
    dsimp [f]
    rw [← he]
    exact h x a ()
  have low := bound 0 0
  have loMid := bound 0 1
  have hiMid := bound 1 1
  have high := bound 0 2
  change |((3 : ℕ) : ℝ)/3 - r (f 2) ()| ≤ 1/6 at high
  norm_num [gate,gateScore,abs_le] at low loMid hiMid high
  have h01 : f 0 ≠ f 1 := by
    intro a
    rw [a] at low
    linarith
  have h02 : f 0 ≠ f 2 := by
    intro a
    rw [a] at low
    linarith
  have h12 : f 1 ≠ f 2 := by
    intro a
    rw [a] at loMid
    linarith
  have hi : Function.Injective f := by
    intro i j hij
    fin_cases i <;> fin_cases j <;>
      first
      | rfl
      | exact (h01 hij).elim
      | exact (h01 hij.symm).elim
      | exact (h02 hij).elim
      | exact (h02 hij.symm).elim
      | exact (h12 hij).elim
      | exact (h12 hij.symm).elim
  simpa using Fintype.card_le_of_injective f hi

theorem gate_incompatible : ¬ Fits 1 gate gateScore gateTol (fun t => if t = 0 then 1 else 2) :=
  fun h => (by decide : ¬ 3 ≤ 2) (gate_late_floor h rfl)

/-- The complete feasible region is the upward closure of two incomparable
allocations, (1,3) and (2,2). -/
theorem gate_frontier :
    Fits 1 gate gateScore gateTol k ↔
      (1 ≤ k 0 ∧ 3 ≤ k 1) ∨ (2 ≤ k 0 ∧ 2 ≤ k 1) := by
  haveI : ∀ t, Nonempty (GateX t) := by
    intro t
    exact ⟨⟨0,by split <;> decide⟩⟩
  constructor
  · intro h
    have hb := profile_lower gate_reachable h (δ := 1/6) (by norm_num) (fun _ _ => le_rfl)
    have h₀ : 1 ≤ k 0 := gate_chromatic.1.symm.le.trans (hb 0 (by decide))
    have h₁ : 2 ≤ k 1 := gate_chromatic.2.symm.le.trans (hb 1 le_rfl)
    by_cases ha : k 0 = 1
    · exact Or.inl ⟨h₀, gate_late_floor h ha⟩
    · exact Or.inr ⟨by omega, h₁⟩
  · rintro (⟨h₀,h₁⟩|⟨h₀,h₁⟩)
    · refine fits_mono gate_reachable gate_one_three ?_ (fun _ _ => le_rfl)
      intro t ht
      rcases (show t = 0 ∨ t = 1 by omega) with rfl | rfl
      · exact h₀
      · exact h₁
    · refine fits_mono gate_reachable gate_two_two ?_ (fun _ _ => le_rfl)
      intro t ht
      rcases (show t = 0 ∨ t = 1 by omega) with rfl | rfl
      · exact h₀
      · exact h₁

/-- In fixed-length bits, these two allocations become (0,2) and (1,1). -/
theorem gate_bit_frontier (b : ℕ → ℕ) :
    Fits 1 gate gateScore gateTol (fun t => 2 ^ b t) ↔
      2 ≤ b 1 ∨ (1 ≤ b 0 ∧ 1 ≤ b 1) := by
  rw [gate_frontier]
  have hp : ∀ x y, Nat.clog 2 x ≤ y ↔ x ≤ 2 ^ y :=
    fun _ _ => Nat.clog_le_iff_le_pow (by decide : 1 < 2)
  have h₀ := (hp 1 0).mpr (by decide)
  have h₁ := (hp 2 1).mpr (by decide)
  have h₁' := mt (hp 2 0).mp (by decide)
  have h₂ := (hp 3 2).mpr (by decide)
  have h₂' := mt (hp 3 1).mp (by decide)
  simp only [← hp]
  omega

end Shade.Dynamic
