/-
  Certified Finite-Precision Ville's Inequality and Tightened Safety Projection.
  Standalone Core Lean 4 formalization (zero `sorry`).
-/

namespace ICSO.VilleAndSafety

/-- Nonnegative discrete supermartingale e-process structure over integer time steps. -/
structure DiscreteEProcess where
  wealth : Nat -> Rat
  nonneg : forall t : Nat, 0 <= wealth t
  unit_start : wealth 0 = 1
  alpha : Rat
  alpha_pos : 0 < alpha
  alpha_lt_one : alpha < 1

/-- Ville / stopped-time probability bound interface for `e`-processes. -/
structure VilleBoundSpec (E : DiscreteEProcess) where
  alarm_prob_at_T : Nat -> Rat
  expected_stopped_wealth : Nat -> Rat
  ville_inequality :
    forall T : Nat, alarm_prob_at_T T * (1 / E.alpha) <= expected_stopped_wealth T
  supermartingale_le_one : forall T : Nat, expected_stopped_wealth T <= E.wealth 0

/-- Theorem 1: Anytime-valid Type-I alarm rate bound `P(alarm) <= alpha`. -/
theorem ville_type1_error_bound (E : DiscreteEProcess) (V : VilleBoundSpec E) (T : Nat) :
    V.alarm_prob_at_T T * (1 / E.alpha) <= 1 := by
  have h1 : V.alarm_prob_at_T T * (1 / E.alpha) <= V.expected_stopped_wealth T :=
    V.ville_inequality T
  have h2 : V.expected_stopped_wealth T <= E.wealth 0 :=
    V.supermartingale_le_one T
  have h3 : E.wealth 0 = 1 := E.unit_start
  exact Rat.le_trans h1 (h3 ▸ h2)

/-- Certified floating-point log-wealth interval soundness:
    If exact `L` and computed `L_hat` differ by at most `e_hat`,
    and the lowered threshold test `L_hat - e_hat >= thr` succeeds,
    then exact `L >= thr` holds unconditionally (0 false certifications). -/
theorem certified_log_e_soundness
    (L_exact L_hat e_hat thr : Rat)
    (h_err_nonneg : 0 <= e_hat)
    (h_lower : L_exact - L_hat <= e_hat)
    (h_upper : L_hat - L_exact <= e_hat)
    (h_cert : thr <= L_hat - e_hat) :
    thr <= L_exact := by
  have _ := h_err_nonneg
  have _ := h_lower
  have h_shift : L_hat - e_hat <= L_exact := by
    calc
      L_hat - e_hat = L_hat + (-e_hat) := Rat.sub_eq_add_neg L_hat e_hat
      _ = L_hat + (L_exact + (-L_exact)) + (-e_hat) := by
        rw [Rat.add_neg_cancel, Rat.add_zero]
      _ = (L_hat - L_exact) + L_exact + (-e_hat) := by
        rw [Rat.sub_eq_add_neg]
        simp [Rat.add_assoc, Rat.add_comm, Rat.add_left_comm]
      _ <= e_hat + L_exact + (-e_hat) :=
        Rat.add_le_add_right.mpr (Rat.add_le_add_right.mpr h_upper)
      _ = L_exact := by
        simp [Rat.add_assoc, Rat.add_comm, Rat.add_neg_cancel, Rat.add_zero]
  exact Rat.le_trans h_cert h_shift

/-- Tightened box containment predicate. -/
def InBox (x lo hi : Rat) : Prop := lo <= x ∧ x <= hi

/-- Theorem 2: Tightened Safety Projection `Pi_cons`:
    If `x_hat` is within tightened box `[lo + eps_fp, hi - eps_fp]` and the true state `x_exact`
    is within rounding/estimation tolerance `eps_fp` of `x_hat`, then `x_exact` obeys outer `[lo, hi]`. -/
theorem tightened_projection_safety
    (x_exact x_hat lo hi eps_fp : Rat)
    (h_tight : InBox x_hat (lo + eps_fp) (hi - eps_fp))
    (h_err_lo : x_hat - x_exact <= eps_fp)
    (h_err_hi : x_exact - x_hat <= eps_fp) :
    InBox x_exact lo hi := by
  have hlo : lo <= x_exact := by
    have ht1 : lo + eps_fp <= x_hat := h_tight.1
    have hneg : -eps_fp <= -(x_hat - x_exact) := by
      have h1 : (x_hat - x_exact) + (-eps_fp) <= eps_fp + (-eps_fp) :=
        Rat.add_le_add_right.mpr h_err_lo
      have h2 : -(x_hat - x_exact) + ((x_hat - x_exact) + (-eps_fp)) <=
                -(x_hat - x_exact) + (eps_fp + (-eps_fp)) :=
        Rat.add_le_add_left.mpr h1
      rw [← Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add, Rat.add_neg_cancel, Rat.add_zero] at h2
      exact h2
    calc
      lo = (lo + eps_fp) + (-eps_fp) := by
        simp [Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
      _ <= x_hat + (-eps_fp) := Rat.add_le_add_right.mpr ht1
      _ <= x_hat + (-(x_hat - x_exact)) := Rat.add_le_add_left.mpr hneg
      _ = x_exact := by
        simp [Rat.sub_eq_add_neg, Rat.neg_add, Rat.neg_neg, Rat.add_comm, Rat.add_left_comm, Rat.add_neg_cancel, Rat.add_zero]
  have hhi : x_exact <= hi := by
    have ht2 : x_hat <= hi - eps_fp := h_tight.2
    have hstep1 : (x_exact - x_hat) + x_hat <= eps_fp + x_hat :=
      Rat.add_le_add_right.mpr h_err_hi
    have hstep2 : eps_fp + x_hat <= eps_fp + (hi - eps_fp) :=
      Rat.add_le_add_left.mpr ht2
    calc
      x_exact = (x_exact - x_hat) + x_hat := by
        simp [Rat.sub_eq_add_neg, Rat.add_comm, Rat.add_left_comm, Rat.add_neg_cancel, Rat.add_zero]
      _ <= eps_fp + (hi - eps_fp) := Rat.le_trans hstep1 hstep2
      _ = hi := by
        simp [Rat.sub_eq_add_neg, Rat.add_left_comm, Rat.add_neg_cancel, Rat.add_zero]
  exact ⟨hlo, hhi⟩

end ICSO.VilleAndSafety
