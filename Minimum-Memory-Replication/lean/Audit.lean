import ShadeMemory
import Costs
import Index
import Replay
import Continuation
import Dynamic
import Allocation
import Propagation
import Forgetting
import Route
import Merge
import Wait

-- All named theorems in the accompanying modules.

-- ShadeMemory
#print axioms Shade.Memory.conflict_symm
#print axioms Shade.Memory.conflict_irrefl
#print axioms Shade.Memory.proper_of_reader
#print axioms Shade.Memory.center_exists
#print axioms Shade.Memory.reader_iff
#print axioms Shade.Memory.probability_reader_iff

-- Costs
#print axioms Shade.Memory.feasible_iff_colorable
#print axioms Shade.Memory.injective_coloring
#print axioms Shade.Memory.chromatic_spec
#print axioms Shade.Memory.chromatic_le_iff
#print axioms Shade.Memory.symbols_iff
#print axioms Shade.Memory.probability_symbols_iff
#print axioms Shade.Memory.chromatic_le_card
#print axioms Shade.Memory.chromatic_pos
#print axioms Shade.Memory.bits_iff
#print axioms Shade.Memory.clique_lower
#print axioms Shade.Memory.clique_bits_lower
#print axioms Shade.Memory.complete_graph_cost
#print axioms Shade.Memory.subquestions_le
#print axioms Shade.Memory.tolerance_antitone
#print axioms Shade.Memory.transfer
#print axioms Shade.Memory.probability_collapse

-- Index
#print axioms Shade.Memory.statistic_cost
#print axioms Shade.Memory.row_cost
#print axioms Shade.Memory.exact_cost
#print axioms Shade.Memory.binary_conflict
#print axioms Shade.Memory.binary_cost
#print axioms Shade.Memory.independent_bits
#print axioms Shade.Memory.delayed_index
#print axioms Shade.Memory.candidate_indices
#print axioms Shade.Memory.known_index
#print axioms Shade.Memory.repeated_queries

-- Replay
#print axioms Shade.Memory.replay_iff_cover
#print axioms Shade.Memory.replay_feasible
#print axioms Shade.Memory.replay_lift
#print axioms Shade.Memory.representative_transfer
#print axioms Shade.Memory.replay_transfer
#print axioms Shade.Memory.binary_margin
#print axioms Shade.Memory.replay_lower
#print axioms Shade.Memory.replay_upper
#print axioms Shade.Memory.representatives_spec
#print axioms Shade.Memory.representatives_le
#print axioms Shade.Memory.replay_sandwich
#print axioms Shade.Memory.marker_one
#print axioms Shade.Memory.marker_all

-- Continuation
#print axioms Shade.Continuation.run_cons
#print axioms Shade.Continuation.stable_words
#print axioms Shade.Continuation.stable_iff_transition
#print axioms Shade.Continuation.commute_run
#print axioms Shade.Continuation.quotient_iff
#print axioms Shade.Continuation.quotient_iff_stable_coloring
#print axioms Shade.Continuation.profile_stable
#print axioms Shade.Continuation.profile_coarsest
#print axioms Shade.Continuation.profile_exact
#print axioms Shade.Continuation.run_snoc
#print axioms Shade.Continuation.forward_words
#print axioms Shade.Continuation.online_iff_cover
#print axioms Shade.Continuation.online_of_quotient
#print axioms Shade.Continuation.static_of_online
#print axioms Shade.Continuation.opposite_val
#print axioms Shade.Continuation.opposite_ne_zero
#print axioms Shade.Continuation.opposite_half
#print axioms Shade.Continuation.rotation_word
#print axioms Shade.Continuation.separated_by_half
#print axioms Shade.Continuation.two_static_colors
#print axioms Shade.Continuation.two_static_suffice
#print axioms Shade.Continuation.endpoint_conflict
#print axioms Shade.Continuation.two_static_necessary
#print axioms Shade.Continuation.only_involution
#print axioms Shade.Continuation.hits_opposite_aux
#print axioms Shade.Continuation.hits_opposite
#print axioms Shade.Continuation.tick_add
#print axioms Shade.Continuation.tick_phase
#print axioms Shade.Continuation.tick_period
#print axioms Shade.Continuation.tick_separated
#print axioms Shade.Continuation.online_floor_from_zero
#print axioms Shade.Continuation.cycle_online_floor
#print axioms Shade.Continuation.cycle_online_attained
#print axioms Shade.Continuation.swap_cover
#print axioms Shade.Continuation.swap_online_two
#print axioms Shade.Continuation.swap_online_floor
#print axioms Shade.Continuation.swap_quotient_floor
#print axioms Shade.Continuation.swap_quotient_three

-- Dynamic
#print axioms Shade.Dynamic.covered_by_pairs
#print axioms Shade.Dynamic.layered_of_fits
#print axioms Shade.Dynamic.fits_of_layered
#print axioms Shade.Dynamic.fits_iff_layered
#print axioms Shade.Dynamic.fits_mono
#print axioms Shade.Dynamic.now_of_equal
#print axioms Shade.Dynamic.next_of_equal
#print axioms Shade.Dynamic.layered_diameter
#print axioms Shade.Dynamic.profile_lower
#print axioms Shade.Dynamic.row_encoder
#print axioms Shade.Dynamic.fits_zero_iff
#print axioms Shade.Dynamic.bits_zero_iff
#print axioms Shade.Dynamic.minimum_schedule
#print axioms Shade.Dynamic.schedule_optimal
#print axioms Shade.Dynamic.fits_one_iff
#print axioms Shade.Dynamic.gate_reachable
#print axioms Shade.Dynamic.gate_one_three
#print axioms Shade.Dynamic.gate_two_two
#print axioms Shade.Dynamic.gate_chromatic
#print axioms Shade.Dynamic.gate_late_floor
#print axioms Shade.Dynamic.gate_incompatible
#print axioms Shade.Dynamic.gate_frontier
#print axioms Shade.Dynamic.gate_bit_frontier

-- Allocation
#print axioms Shade.Allocation.better_optimal
#print axioms Shade.Allocation.choose_optimal
#print axioms Shade.Allocation.prepend_optimal
#print axioms Shade.Allocation.bellman
#print axioms Shade.Allocation.solve_none_iff
#print axioms Shade.Allocation.solve_minimum
#print axioms Shade.Allocation.solve_budget
#print axioms Shade.Allocation.length_of_admits
#print axioms Shade.Allocation.lower_bound
#print axioms Shade.Allocation.tight_optimal
#print axioms Shade.Allocation.capped_le
#print axioms Shade.Allocation.capped_below_iff
#print axioms Shade.Allocation.capped_potential
#print axioms Shade.Allocation.budget_iff_potentials
#print axioms Shade.Allocation.optimal_iff_tight
#print axioms Shade.Allocation.cheap_first
#print axioms Shade.Allocation.cheap_total
#print axioms Shade.Allocation.best_total
#print axioms Shade.Allocation.impossible_two

-- Propagation
#print axioms Shade.Propagation.gain_step
#print axioms Shade.Propagation.gain_nonneg
#print axioms Shade.Propagation.envelope_zero
#print axioms Shade.Propagation.envelope_step
#print axioms Shade.Propagation.propagate
#print axioms Shade.Propagation.envelope_attained
#print axioms Shade.Propagation.threshold_safe
#print axioms Shade.Propagation.trajectory
#print axioms Shade.Propagation.outputs
#print axioms Shade.Propagation.suffix_initial
#print axioms Shade.Propagation.signed_telescope
#print axioms Shade.Propagation.absolute_telescope
#print axioms Shade.Propagation.affine_sharp
#print axioms Shade.Propagation.residual_nonneg
#print axioms Shade.Propagation.marginal
#print axioms Shade.Propagation.diminishing
#print axioms Shade.Propagation.scalar_price
#print axioms Shade.Propagation.price_optimal
#print axioms Shade.Propagation.addBit_total
#print axioms Shade.Propagation.greedy_step
#print axioms Shade.Propagation.greedy_certificate
#print axioms Shade.Propagation.integer_allocation

-- Forgetting
#print axioms Shade.Forgetting.value_nonneg
#print axioms Shade.Forgetting.value_self
#print axioms Shade.Forgetting.value_symm
#print axioms Shade.Forgetting.value_zero_iff
#print axioms Shade.Forgetting.value_le
#print axioms Shade.Forgetting.robust_iff
#print axioms Shade.Forgetting.value_branch
#print axioms Shade.Forgetting.value_triangle
#print axioms Shade.Forgetting.score_transfer
#print axioms Shade.Forgetting.effect_transfer
#print axioms Shade.Forgetting.law_transfer
#print axioms Shade.Forgetting.value_transfer
#print axioms Shade.Forgetting.best_exists
#print axioms Shade.Forgetting.price_threshold
#print axioms Shade.Forgetting.action_regret
#print axioms Shade.Forgetting.uniform_regret
#print axioms Shade.Forgetting.margin_certificate
#print axioms Shade.Forgetting.priced_regret
#print axioms Shade.Forgetting.direct_regret
#print axioms Shade.Forgetting.transfer_regret
#print axioms Shade.Forgetting.regret_sharp
#print axioms Shade.Forgetting.branch_advantage
#print axioms Shade.Forgetting.branch_equality_iff
#print axioms Shade.Forgetting.weighted_regret

-- Route
#print axioms Shade.Route.digit_stable
#print axioms Shade.Route.match_address
#print axioms Shade.Route.mismatch_iff
#print axioms Shade.Route.split_error
#print axioms Shade.Route.stable_route
#print axioms Shade.Route.stable_actual_route
#print axioms Shade.Route.no_redirect
#print axioms Shade.Route.redirect_le_change
#print axioms Shade.Route.change_le_mismatch
#print axioms Shade.Route.terminal_bound
#print axioms Shade.Route.terminal_change_bound
#print axioms Shade.Route.terminal_mismatch_bound
#print axioms Shade.Route.pair_bound
#print axioms Shade.Route.forecast_error
#print axioms Shade.Route.forecast_regret

-- Merge
#print axioms Shade.Merge.clamp_spec
#print axioms Shade.Merge.fitted_spec
#print axioms Shade.Merge.gap_bound
#print axioms Shade.Merge.pointwise
#print axioms Shade.Merge.partial_lower
#print axioms Shade.Merge.partial_attained
#print axioms Shade.Merge.partial_iff
#print axioms Shade.Merge.no_separation
#print axioms Shade.Merge.merge_lower
#print axioms Shade.Merge.merge_attained
#print axioms Shade.Merge.merge_iff
#print axioms Shade.Merge.merge_zero_iff
#print axioms Shade.Merge.observed_lower
#print axioms Shade.Merge.leakage_lower
#print axioms Shade.Merge.frozen_excess
#print axioms Shade.Merge.frozen_optimal_iff
#print axioms Shade.Merge.price_iff
#print axioms Shade.Merge.equal_use
#print axioms Shade.Merge.frozen_second_excess
#print axioms Shade.Merge.signed_lower

-- Wait
#print axioms Shade.Wait.commit_cost
#print axioms Shade.Wait.lower_bound
#print axioms Shade.Wait.attained
#print axioms Shade.Wait.optimal
#print axioms Shade.Wait.valid_nonneg
#print axioms Shade.Wait.option_range
#print axioms Shade.Wait.option_leaf
#print axioms Shade.Wait.gain_nonneg
#print axioms Shade.Wait.gross_gain
#print axioms Shade.Wait.option_recursion
#print axioms Shade.Wait.wait_threshold
#print axioms Shade.Wait.wait_better_iff
#print axioms Shade.Wait.commit_optimal_iff
#print axioms Shade.Wait.delayed_valid
#print axioms Shade.Wait.delayed_example
#print axioms Shade.Wait.affine_cost
#print axioms Shade.Wait.break_even
#print axioms Shade.Wait.fixed_plan_threshold
#print axioms Shade.Wait.finite_price_threshold
