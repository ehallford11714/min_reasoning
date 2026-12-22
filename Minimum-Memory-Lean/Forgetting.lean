import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Intelligent forgetting for a specified continuation law
kineteq.ai research

All coordinates of the intact response and the post-intervention response
are indexed by the same future scenario. They may follow different trajectories
inside that scenario. Scores can refer to any fixed future read or to a set of
reads whose temporal weights are absorbed into the scenario weights.

The forecast is a function of the information available at the write. Every
claim here is conditional on that information. No access to the realized
future or to correct labels is needed at selection time. The transfer results
charge model and scenario errors explicitly.
-/

noncomputable section
namespace Shade.Forgetting

variable {Z I A : Type*}

/-- Cost of forgetting, in units of absolute response distortion. -/
def value [Fintype Z] (w p r : Z → ℝ) : ℝ := ∑ z, w z * |r z - p z|

/-- A probability law on a finite menu. -/
def Law [Fintype Z] (w : Z → ℝ) : Prop :=
  (∀ z, 0 ≤ w z) ∧ ∑ z, w z = 1

section Future

variable [Fintype Z] {w v : Z → ℝ} (p r : Z → ℝ)

theorem value_nonneg (hw : ∀ z, 0 ≤ w z) :
    0 ≤ value w p r :=
  Finset.sum_nonneg fun z _ => mul_nonneg (hw z) (abs_nonneg _)

theorem value_self (w p : Z → ℝ) : value w p p = 0 := by
  simp [value]

theorem value_symm (w : Z → ℝ) : value w p r = value w r p := by
  unfold value
  exact Finset.sum_congr rfl fun z _ => by rw [abs_sub_comm]

/-- Forgotten distinctions must be invisible on the support, including
all scenarios with arbitrarily small but positive mass. -/
theorem value_zero_iff (hw : ∀ z, 0 ≤ w z) :
    value w p r = 0 ↔ ∀ z, 0 < w z → r z = p z := by
  unfold value
  rw [Finset.sum_eq_zero_iff_of_nonneg
    (fun z _ => mul_nonneg (hw z) (abs_nonneg _))]
  constructor
  · intro h z hz
    exact sub_eq_zero.mp (abs_eq_zero.mp
      ((mul_eq_zero.mp (h z (Finset.mem_univ z))).resolve_left hz.ne'))
  · intro h z _
    rcases (hw z).eq_or_lt with he | hl
    · simp [← he]
    · simp [h z hl]

theorem value_le (hw : Law w) {e : ℝ} (h : ∀ z, |r z - p z| ≤ e) :
    value w p r ≤ e := by
  calc
    value w p r ≤ ∑ z, w z * e :=
      Finset.sum_le_sum fun z _ => mul_le_mul_of_nonneg_left (h z) (hw.1 z)
    _ = e := by rw [← Finset.sum_mul, hw.2, one_mul]

/-- A guarantee uniform in the future law demands a guarantee on every
continuation. The extreme laws already suffice to test necessity. -/
theorem robust_iff (e : ℝ) :
    (∀ u : Z → ℝ, Law u → value u p r ≤ e) ↔ ∀ z, |r z - p z| ≤ e := by
  classical
  constructor
  · intro h z
    let u : Z → ℝ := fun y => if y = z then 1 else 0
    have hu : Law u := by
      constructor
      · intro y
        by_cases hy : y = z <;> simp [u, hy]
      · simp [u]
    simpa [value, u] using (h u hu)
  · exact fun h _ hu => value_le p r hu h

/-- The surviving continuation menu may be partitioned by the next branch.
Weights need not be normalized. The inner menu can be padded by zeros. -/
theorem value_branch [Fintype I] (π : I → ℝ) (cond : I → Z → ℝ)
    (base post : I → Z → ℝ) :
    value (fun a : I × Z => π a.1 * cond a.1 a.2)
        (fun a => base a.1 a.2) (fun a => post a.1 a.2) =
      ∑ i, π i * value (cond i) (base i) (post i) := by
  unfold value
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun z _ => mul_assoc _ _ _

theorem value_triangle (q : Z → ℝ) (hw : ∀ z, 0 ≤ w z) :
    value w p r ≤ value w p q + value w q r := by
  unfold value
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro z _
  rw [← mul_add, add_comm |q z - p z|]
  exact mul_le_mul_of_nonneg_left (abs_sub_le _ _ _) (hw z)

/-- Setwise stability when either readout is approximated. -/
theorem score_transfer (ph rh : Z → ℝ) (hw : ∀ z, 0 ≤ w z) :
    |value w p r - value w ph rh| ≤ value w p ph + value w r rh := by
  have h₁ := value_triangle p r ph hw
  have h₂ := value_triangle ph r rh hw
  have h₃ := value_triangle ph rh p hw
  have h₄ := value_triangle p rh r hw
  rw [value_symm rh r w] at h₂
  rw [value_symm ph p w] at h₃
  rw [abs_le]
  constructor <;> linarith

/-- Common shifts of the intact and intervened readout cancel. The signed
  change caused by the action is what needs to transfer. -/
theorem effect_transfer (ph rh : Z → ℝ) (hw : ∀ z, 0 ≤ w z) :
    |value w p r - value w ph rh| ≤
      value w (fun z => r z - p z) (fun z => rh z - ph z) := by
  let d := fun z => r z - p z
  let e := fun z => rh z - ph z
  have h := score_transfer (fun _ => 0) d (fun _ => 0) e hw
  rw [value_self, zero_add] at h
  simpa [value, d, e] using h

/-- Total variation for finite scenario laws. -/
def tv (w v : Z → ℝ) : ℝ := (∑ z, |w z - v z|) / 2

/-- The factor one half comes from centering each distortion at 1/2. -/
theorem law_transfer (he : ∑ z, w z = ∑ z, v z)
    (hb : ∀ z, |r z - p z| ≤ 1) :
    |value w p r - value v p r| ≤ tv w v := by
  have hzero : (∑ z, (w z - v z)) = 0 := by
    rw [Finset.sum_sub_distrib, he, sub_self]
  have ctr : value w p r - value v p r =
      ∑ z, (w z - v z) * (|r z - p z| - 1/2) := by
    unfold value
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hzero, zero_mul, sub_zero]
    simp_rw [sub_mul, Finset.sum_sub_distrib]
  rw [ctr]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  unfold tv
  rw [div_eq_mul_one_div (∑ z, |w z - v z|), Finset.sum_mul]
  apply Finset.sum_le_sum
  intro z _
  rw [abs_mul]
  apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
  rw [abs_le]
  constructor <;> linarith [abs_nonneg (r z - p z), hb z]

/-- The proxy is allowed to use a different law and two different readouts. -/
theorem value_transfer (ph rh : Z → ℝ) (hw : Law w) (hv : Law v)
    (hb : ∀ z, |rh z - ph z| ≤ 1) :
    |value w p r - value v ph rh| ≤
      value w p ph + value w r rh + tv w v := by
  exact (abs_sub_le _ (value w ph rh) _).trans
    (add_le_add (score_transfer p r ph rh hw.1)
      (law_transfer ph rh (hw.2.trans hv.2.symm) hb))

end Future

/-- A minimum over an action set which can include full retention. -/
def Best (loss : A → ℝ) (a : A) : Prop := ∀ b, loss a ≤ loss b

/-- Unit price times retained bytes is charged in the same units as risk. -/
def priced (loss bytes : A → ℝ) (price : ℝ) (a : A) : ℝ :=
  loss a + price * bytes a

theorem best_exists [Fintype A] [Nonempty A] (loss : A → ℝ) :
    ∃ a, Best loss a := by
  obtain ⟨a, _, h⟩ := Finset.exists_min_image Finset.univ loss Finset.univ_nonempty
  exact ⟨a, fun b => h b (Finset.mem_univ b)⟩

theorem price_threshold [Fintype Z] (w p r : Z → ℝ) (price keep drop : ℝ) :
    value w p r + price * drop ≤ value w p p + price * keep ↔
      value w p r ≤ price * (keep - drop) := by
  rw [value_self, zero_add, mul_sub, le_sub_iff_add_le]

section Decisions

variable {actual forecast : A → ℝ} {a : A}

/-- Different deviations for the chosen action and its comparator. -/
theorem action_regret {err : A → ℝ} (h : Best forecast a)
    (hdev : ∀ u, |actual u - forecast u| ≤ err u) (b : A) :
    actual a - actual b ≤ err a + err b := by
  linarith [(abs_le.mp (hdev a)).2, (abs_le.mp (hdev b)).1, h b]

theorem uniform_regret {δ : ℝ} (h : Best forecast a)
    (hdev : ∀ u, |actual u - forecast u| ≤ δ) (b : A) :
    actual a - actual b ≤ 2 * δ := by
  have hh := action_regret (err := fun _ => δ) h hdev b
  linarith

/-- A forecast gap that covers both error bars certifies optimality. -/
theorem margin_certificate {err : A → ℝ}
    (hdev : ∀ u, |actual u - forecast u| ≤ err u)
    (hgap : ∀ b, b ≠ a → forecast a + err a ≤ forecast b - err b) :
    Best actual a := by
  intro b
  by_cases he : b = a
  · exact (congrArg actual he).ge
  · linarith [(abs_le.mp (hdev a)).2, (abs_le.mp (hdev b)).1, hgap b he]

/-- Equal byte charges appear in both the forecast and actual objectives
for a fixed action. Charges may differ between actions. -/
theorem priced_regret {err : A → ℝ} {bytes : A → ℝ} {price : ℝ}
    (h : Best (priced forecast bytes price) a)
    (hdev : ∀ u, |actual u - forecast u| ≤ err u) (b : A) :
    priced actual bytes price a - priced actual bytes price b ≤ err a + err b := by
  apply action_regret h _ b
  intro u
  simpa [priced] using hdev u

/-- For the same scenario weights, direct probes can be used to choose a
deletion before its downstream readouts are available. -/
theorem direct_regret [Fintype Z] {w : Z → ℝ} {p ph : Z → ℝ}
    {r rh : A → Z → ℝ} (hw : ∀ z, 0 ≤ w z)
    (h : Best (fun u => value w ph (rh u)) a) (b : A) :
    value w p (r a) - value w p (r b) ≤
      2 * value w p ph + value w (r a) (rh a) + value w (r b) (rh b) := by
  have hh := action_regret (actual := fun u => value w p (r u))
    (err := fun u => value w p ph + value w (r u) (rh u))
    h (fun u => score_transfer p (r u) ph (rh u) hw) b
  linarith

/-- Extension to a different design law. Only the two competing actions'
forecast errors enter the final certificate. -/
theorem transfer_regret [Fintype Z] {w v : Z → ℝ} {p ph : Z → ℝ}
    {r rh : A → Z → ℝ} {bytes : A → ℝ} {price : ℝ}
    (hw : Law w) (hv : Law v) (hb : ∀ u z, |rh u z - ph z| ≤ 1)
    (h : Best (priced (fun u => value v ph (rh u)) bytes price) a) (b : A) :
    priced (fun u => value w p (r u)) bytes price a -
        priced (fun u => value w p (r u)) bytes price b ≤
      (value w p ph + value w (r a) (rh a) + tv w v) +
      (value w p ph + value w (r b) (rh b) + tv w v) := by
  exact priced_regret (actual := fun u => value w p (r u))
    (err := fun u => value w p ph + value w (r u) (rh u) + tv w v)
    h (fun u => value_transfer p (r u) ph (rh u) hw hv (hb u)) b

/-- Two tied forecasts can attain the entire uniform bound.
For δ ≤ 1/2 both true losses are in the unit interval. -/
theorem regret_sharp (δ : ℝ) (hd : 0 ≤ δ) :
    ∃ t f : Bool → ℝ, Best f false ∧ Best t true ∧
      (∀ u, |t u - f u| ≤ δ) ∧ t false - t true = 2 * δ := by
  refine ⟨(fun u => if u then 0 else 2 * δ), (fun _ => δ), ?_, ?_, ?_, ?_⟩
  · intro u
    exact le_rfl
  · intro u
    cases u <;> simp
    linarith
  · intro u
    cases u <;> simp <;> rw [abs_le] <;> constructor <;> linarith
  · simp

end Decisions

section Branches

variable [Fintype I] {weights : I → ℝ} {loss : I → A → ℝ} {policy : I → A}

/-- The branch can be any signal observed before the decision. If the signal
reveals the future, this is a hindsight lower bound. -/
theorem branch_advantage (hw : ∀ i, 0 ≤ weights i)
    (hopt : ∀ i, Best (loss i) (policy i)) (a : A) :
    (∑ i, weights i * loss i (policy i)) ≤ ∑ i, weights i * loss i a :=
  Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hopt i a) (hw i)

/-- A fixed decision matches the branch-specific optimum exactly when
it is itself optimal on every positive-mass branch. -/
theorem branch_equality_iff (hw : ∀ i, 0 ≤ weights i)
    (hopt : ∀ i, Best (loss i) (policy i)) (a : A) :
    (∑ i, weights i * loss i (policy i)) = (∑ i, weights i * loss i a) ↔
      ∀ i, 0 < weights i → Best (loss i) a := by
  have hz : ∀ i ∈ Finset.univ, 0 ≤ weights i * loss i a - weights i * loss i (policy i) :=
    fun i _ => sub_nonneg.mpr (mul_le_mul_of_nonneg_left (hopt i a) (hw i))
  constructor
  · intro he i hi b
    have hsum : ∑ j, (weights j * loss j a - weights j * loss j (policy j)) = 0 := by
      rw [Finset.sum_sub_distrib, he, sub_self]
    have h := (Finset.sum_eq_zero_iff_of_nonneg hz).mp hsum i (Finset.mem_univ i)
    rw [← mul_sub] at h
    have hv := sub_eq_zero.mp ((mul_eq_zero.mp h).resolve_left hi.ne')
    exact hv.le.trans (hopt i b)
  · intro h
    apply Finset.sum_congr rfl
    intro i _
    rcases (hw i).eq_or_lt with he | hl
    · simp [← he]
    · exact congrArg (fun v => weights i * v)
        (le_antisymm (hopt i a) (h i hl (policy i)))

/-- Regret of using forecast-optimal actions against a comparator policy,
averaged over the finite population or the available branches. -/
theorem weighted_regret {forecast err : I → A → ℝ}
    (hw : ∀ i, 0 ≤ weights i) (h : ∀ i, Best (forecast i) (policy i))
    (hd : ∀ i u, |loss i u - forecast i u| ≤ err i u) (compare : I → A) :
    (∑ i, weights i * loss i (policy i)) - (∑ i, weights i * loss i (compare i)) ≤
      ∑ i, weights i * (err i (policy i) + err i (compare i)) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_le_sum
  intro i _
  rw [← mul_sub]
  exact mul_le_mul_of_nonneg_left (action_regret (h i) (hd i) (compare i)) (hw i)

end Branches

end Shade.Forgetting
