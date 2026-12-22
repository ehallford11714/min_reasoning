import Std

/-!
# Finite-horizon allocation by Bellman recursion
kineteq.ai research

A state records the information needed to determine future choices, such as
the current cover, the previous codec and any remaining budget. A sentinel
initial state can offer all admissible first covers. The next-state list
includes only feasible transitions. Each edge has a nonnegative integral
charge. The terminal test permits an infeasible horizon.

The recursion returns the path as well as the optimal charge. It uses no
oracle for the minimum. For efficiency an implementation may memoize each
(time, state, remaining horizon) calculation.
-/

namespace Shade.Allocation

variable {X : Type}

structure Problem (X : Type) where
  next : Nat → X → List X
  charge : Nat → X → X → Nat
  accept : Nat → X → Bool

structure Plan (X : Type) where
  cost : Nat
  nodes : List X
deriving Repr, DecidableEq

def prepend (y : X) (c : Nat) (p : Plan X) : Plan X :=
  ⟨c + p.cost, y :: p.nodes⟩

/-- The semantic feasible paths, indexed by remaining steps, clock and state. -/
def Admits (D : Problem X) : Nat → Nat → X → Plan X → Prop
  | 0, t, x, p => D.accept t x = true ∧ p = ⟨0, []⟩
  | n+1, t, x, p => ∃ y, y ∈ D.next t x ∧ ∃ q,
      Admits D n (t+1) y q ∧ p = prepend y (D.charge t x y) q

/-- A result either certifies infeasibility or exhibits a cheapest path. -/
def Optimal (P : Plan X → Prop) : Option (Plan X) → Prop
  | none => ∀ p, ¬P p
  | some p => P p ∧ ∀ q, P q → p.cost ≤ q.cost

def better : Option (Plan X) → Option (Plan X) → Option (Plan X)
  | none, y => y
  | some p, none => some p
  | some p, some q => if p.cost ≤ q.cost then some p else some q

theorem better_optimal {P Q : Plan X → Prop} {a b : Option (Plan X)}
    (ha : Optimal P a) (hb : Optimal Q b) :
    Optimal (fun p => P p ∨ Q p) (better a b) := by
  cases a with
  | none =>
    cases b with
    | none =>
      exact fun p h => h.elim (ha p) (hb p)
    | some q =>
      exact ⟨Or.inr hb.1,fun r h => h.elim (fun hp => (ha r hp).elim) (hb.2 r)⟩
  | some p =>
    cases b with
    | none =>
      exact ⟨Or.inl ha.1,fun r h => h.elim (ha.2 r) (fun hq => (hb r hq).elim)⟩
    | some q =>
      simp only [better]
      split
      next h =>
        exact ⟨Or.inl ha.1,fun r hr => hr.elim (ha.2 r)
          (fun hq => Nat.le_trans h (hb.2 r hq))⟩
      next h =>
        exact ⟨Or.inr hb.1,fun r hr => hr.elim
          (fun hp => Nat.le_trans (Nat.le_of_not_le h) (ha.2 r hp)) (hb.2 r)⟩

def choose (f : X → Option (Plan X)) : List X → Option (Plan X)
  | [] => none
  | y :: ys => better (f y) (choose f ys)

theorem choose_optimal {f : X → Option (Plan X)} {P : X → Plan X → Prop}
    (hf : ∀ y, Optimal (P y) (f y)) (ys : List X) :
    Optimal (fun p => ∃ y, y ∈ ys ∧ P y p) (choose f ys) := by
  induction ys with
  | nil => simp [choose, Optimal]
  | cons y ys ih =>
    have h : (fun p => ∃ z, z ∈ y :: ys ∧ P z p) =
        (fun p => P y p ∨ ∃ z, z ∈ ys ∧ P z p) := by
      funext p
      apply propext
      constructor
      · rintro ⟨z,hz,hp⟩
        rcases List.mem_cons.mp hz with rfl | hm
        · exact Or.inl hp
        · exact Or.inr ⟨z,hm,hp⟩
      · rintro (hp | ⟨z,hz,hp⟩)
        · exact ⟨y,List.mem_cons_self,hp⟩
        · exact ⟨z,List.mem_cons_of_mem y hz,hp⟩
    rw [h, choose]
    exact better_optimal (hf y) ih

theorem prepend_optimal {P : Plan X → Prop} {a : Option (Plan X)}
    (ha : Optimal P a) (y : X) (c : Nat) :
    Optimal (fun p => ∃ q, P q ∧ p = prepend y c q) (a.map (prepend y c)) := by
  cases a with
  | none =>
    intro p h
    obtain ⟨q,hq,_⟩ := h
    exact ha q hq
  | some r =>
    refine ⟨⟨r,ha.1,rfl⟩,?_⟩
    rintro p ⟨q,hq,rfl⟩
    exact Nat.add_le_add_left (ha.2 q hq) c

/-- Bellman recurrence. The empty option is the infeasible value. -/
def solve (D : Problem X) : Nat → Nat → X → Option (Plan X)
  | 0, t, x => if D.accept t x then some ⟨0, []⟩ else none
  | n+1, t, x => choose (fun y =>
      (solve D n (t+1) y).map (prepend y (D.charge t x y))) (D.next t x)

theorem bellman (D : Problem X) (n t : Nat) (x : X) :
    Optimal (Admits D n t x) (solve D n t x) := by
  induction n generalizing t x with
  | zero =>
    cases h : D.accept t x <;> simp [solve, Optimal, Admits, h]
  | succ n ih =>
    rw [solve]
    exact choose_optimal (P := fun y p => ∃ q, Admits D n (t+1) y q ∧
      p = prepend y (D.charge t x y) q)
      (fun y => prepend_optimal (ih (t+1) y) y _) (D.next t x)

variable {D : Problem X} {n t : Nat} {x : X} {p : Plan X}

theorem solve_none_iff :
    solve D n t x = none ↔ ∀ p, ¬Admits D n t x p := by
  have h := bellman D n t x
  cases e : solve D n t x with
  | none =>
    rw [e] at h
    exact ⟨fun _ => h, fun _ => rfl⟩
  | some q =>
    rw [e] at h
    exact ⟨(fun no => nomatch no), fun no => (no q h.1).elim⟩

theorem solve_minimum (he : solve D n t x = some p) :
    Admits D n t x p ∧ ∀ q, Admits D n t x q → p.cost ≤ q.cost := by
  have h := bellman D n t x
  rw [he] at h
  exact h

theorem solve_budget (b : Nat) :
    (∃ p, Admits D n t x p ∧ p.cost ≤ b) ↔
      ∃ p, solve D n t x = some p ∧ p.cost ≤ b := by
  constructor
  · rintro ⟨p, hp, hb⟩
    cases e : solve D n t x with
    | none => exact (solve_none_iff.mp e p hp).elim
    | some q => exact ⟨q,rfl,Nat.le_trans ((solve_minimum e).2 p hp) hb⟩
  · rintro ⟨q,hq,hb⟩
    exact ⟨q,(solve_minimum hq).1,hb⟩

theorem length_of_admits (h : Admits D n t x p) : p.nodes.length = n := by
  induction n generalizing t x p with
  | zero =>
    obtain ⟨_,rfl⟩ := h
    rfl
  | succ n ih =>
    obtain ⟨y,_,q,hq,rfl⟩ := h
    exact congrArg Nat.succ (ih hq)

/-- Local certificate, including states without a completion. -/
structure Potential (D : Problem X) (T : Nat) (V : Nat → X → Nat) : Prop where
  last : ∀ x, D.accept T x = true → V T x = 0
  edge : ∀ t, t < T → ∀ x y, y ∈ D.next t x →
    V t x ≤ D.charge t x y + V (t+1) y

variable {V : Nat → X → Nat} {T : Nat}

theorem lower_bound (hv : Potential D T V) (ht : t+n = T)
    (hp : Admits D n t x p) : V t x ≤ p.cost := by
  induction n generalizing t x p with
  | zero =>
    obtain ⟨hfinal,rfl⟩ := hp
    simp only [Nat.add_zero] at ht
    subst T
    exact Nat.le_of_eq (hv.last x hfinal)
  | succ n ih =>
    obtain ⟨y,hy,q,hq,rfl⟩ := hp
    apply Nat.le_trans (hv.edge t (by omega) x y hy)
    exact Nat.add_le_add_left (ih (by omega) hq) _

theorem tight_optimal (hv : Potential D T V) (ht : t+n = T)
    (hp : Admits D n t x p) (he : p.cost = V t x) :
    Admits D n t x p ∧ ∀ q, Admits D n t x q → p.cost ≤ q.cost := by
  refine ⟨hp, ?_⟩
  intro q hq
  rw [he]
  exact lower_bound hv ht hq

/-- Truncate the remaining cost at M. The missing-path case also takes M. -/
def capped (D : Problem X) (T M t : Nat) (x : X) : Nat :=
  match solve D (T-t) t x with
  | none => M
  | some p => min M p.cost

theorem capped_le (D : Problem X) (T M t : Nat) (x : X) :
    capped D T M t x ≤ M := by
  unfold capped
  split
  · exact Nat.le_refl M
  · exact Nat.min_le_left _ _

theorem capped_below_iff {M b : Nat} (hb : b < M) :
    capped D T M t x ≤ b ↔ ∃ p, Admits D (T-t) t x p ∧ p.cost ≤ b := by
  rw [solve_budget]
  unfold capped
  cases e : solve D (T-t) t x with
  | none => simp [Nat.not_le_of_lt hb]
  | some p =>
    simp only [Option.some.injEq, exists_eq_left']
    omega

theorem capped_potential (D : Problem X) (T M : Nat) :
    Potential D T (capped D T M) := by
  constructor
  · intro x hx
    simp [capped,solve,hx]
  intro t ht x y hy
  by_cases hM : M ≤ D.charge t x y + capped D T M (t+1) y
  · exact Nat.le_trans (capped_le D T M t x) hM
  have hs : capped D T M (t+1) y < M := by omega
  obtain ⟨q,hq,hcost⟩ := (capped_below_iff hs).mp (Nat.le_refl _)
  apply (capped_below_iff (Nat.lt_of_not_ge hM)).mpr
  refine ⟨prepend y (D.charge t x y) q,?_,Nat.add_le_add_left hcost _⟩
  rw [show T-t = T-(t+1)+1 by omega]
  exact ⟨y,hy,q,hq,rfl⟩

/-- Completeness of local lower certificates for every integral budget. -/
theorem budget_iff_potentials (D : Problem X) (T b : Nat) (x : X) :
    (∃ p, Admits D T 0 x p ∧ p.cost ≤ b) ↔
      ∀ V, Potential D T V → V 0 x ≤ b := by
  constructor
  · rintro ⟨p,hp,hb⟩ V hv
    exact Nat.le_trans (lower_bound hv (Nat.zero_add T) hp) hb
  · intro h
    exact (capped_below_iff (Nat.lt_succ_self b)).mp
      (h _ (capped_potential D T (b+1)))

/-- Every feasible optimum is certified by a tight local potential. -/
theorem optimal_iff_tight (hp : Admits D T 0 x p) :
    (∀ q, Admits D T 0 x q → p.cost ≤ q.cost) ↔
      ∃ V, Potential D T V ∧ p.cost = V 0 x := by
  constructor
  · intro h
    refine ⟨capped D T p.cost, capped_potential D T p.cost, ?_⟩
    apply Nat.le_antisymm _ (capped_le D T p.cost 0 x)
    apply Classical.byContradiction
    intro hn
    have ht := Nat.lt_of_not_ge hn
    obtain ⟨q,hq,hc⟩ := (capped_below_iff ht).mp (Nat.le_refl _)
    exact hn (Nat.le_trans (h q hq) hc)
  · rintro ⟨V,hv,he⟩
    exact (tight_optimal hv (Nat.zero_add T) hp he).2

/-- A mode can be chosen freely at the first clock and is then locked in.
At the second clock one may only stay in the same mode. -/
def lockIn : Problem Bool where
  next t x := if t = 0 then [false,true] else [x]
  charge t _ y := if t = 0 then (if y then 2 else 1) else (if y then 1 else 4)
  accept _ _ := true

theorem cheap_first :
    lockIn.charge 0 false false < lockIn.charge 0 false true := by decide

theorem cheap_total :
    Admits lockIn 2 0 false ⟨5,[false,false]⟩ := by
  refine ⟨false,by simp [lockIn],⟨4,[false]⟩,?_,rfl⟩
  exact ⟨false,by simp [lockIn],⟨0,[]⟩,⟨rfl,rfl⟩,rfl⟩

theorem best_total :
    solve lockIn 2 0 false = some ⟨3,[true,true]⟩ := by rfl

theorem impossible_two :
    ¬∃ p, Admits lockIn 2 0 false p ∧ p.cost ≤ 2 := by
  rw [solve_budget, best_total]
  simp

end Shade.Allocation
