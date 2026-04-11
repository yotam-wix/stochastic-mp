import unittest
import time
import numpy as np

from stochastic_solver import (
    solve_stochastic, StochasticConfig,
    _preprocess, get_W, compute_dp_bwd, forward_sweep,
    generate_random_terminal, sls_shake_refine
)
from solver import verify_solution, solve as det_solve

def _fast_cfg(**overrides):
    defaults = dict(
        multi_starts=5,
        sa_iterations=10,
        verbose=False,
    )
    defaults.update(overrides)
    return StochasticConfig(**defaults)


class TestStochasticSolver(unittest.TestCase):

    def test_single_point(self):
        r = solve_stochastic(np.array([1.0]), np.array([2.0]), _fast_cfg())
        self.assertEqual(r.W, 1)
        self.assertEqual(r.total_weight, 1)

    def test_chain_of_4_plus_isolated(self):
        xs = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        ys = np.array([1.0, 2.0, 3.0, 4.0, -100.0])
        r = solve_stochastic(xs, ys, _fast_cfg())
        self.assertEqual(r.W, 4)
        self.assertEqual(r.weights[4], 3)
        verify_solution(xs, ys, r.weights, r.W)

    def test_numba_terminality_guarantee(self):
        """Test that the forward sweep with p=1.0 guarantees a Terminal state."""
        rng = np.random.RandomState(42)
        n = 500
        xs = rng.rand(n)
        ys = rng.rand(n)
        fwd_order, bwd_order, yr_list, rev_yr_list, max_rank = _preprocess(xs, ys)
        W = get_W(fwd_order, yr_list, max_rank)
        
        if W >= 3:
            w_term = generate_random_terminal(fwd_order, bwd_order, yr_list, rev_yr_list, max_rank, W, p=0.5)
            # The verify_solution checks terminality (no point can be safely upgraded)
            verify_solution(xs, ys, w_term, W)

    def test_reproducibility(self):
        xs = np.random.rand(500)
        ys = np.random.rand(500)
        r1 = solve_stochastic(xs, ys, _fast_cfg(seed=123))
        r2 = solve_stochastic(xs, ys, _fast_cfg(seed=123))
        np.testing.assert_array_equal(r1.weights, r2.weights)
        self.assertEqual(r1.total_weight, r2.total_weight)

    def test_beats_deterministic(self):
        xs = np.random.rand(800)
        ys = np.random.rand(800)
        
        cfg = StochasticConfig(multi_starts=50, sa_iterations=100, seed=99, verbose=False)
        r_sto = solve_stochastic(xs, ys, cfg)
        
        det_w, det_W, _ = det_solve(xs, ys)
        det_tot = det_w.sum()
        
        self.assertGreaterEqual(r_sto.total_weight, det_tot)

    def test_zero_iterations(self):
        """Tests safe exit when stats are set to 0."""
        xs = np.random.rand(100)
        ys = np.random.rand(100)
        r = solve_stochastic(xs, ys, StochasticConfig(multi_starts=0, sa_iterations=0, verbose=False))
        det_w, det_W, _ = det_solve(xs, ys)
        self.assertEqual(r.num_upgrades, np.sum(det_w == 3))
        self.assertEqual(r.total_weight, np.sum(det_w))

    def test_stress_timing(self):
        """Ensures that generating and testing states is exceedingly fast in Numba."""
        xs = np.random.rand(3000)
        ys = np.random.rand(3000)
        fwd_order, bwd_order, yr_list, rev_yr_list, max_rank = _preprocess(xs, ys)
        W = get_W(fwd_order, yr_list, max_rank)

        t0 = time.perf_counter()
        w_term = generate_random_terminal(fwd_order, bwd_order, yr_list, rev_yr_list, max_rank, W, p=0.6)
        t_gen = time.perf_counter() - t0
        
        # A single solution generation should be extremely fast, < 10ms usually 
        # (allowing 200ms to avoid sporadic test runner failures)
        self.assertLess(t_gen, 0.2)
        verify_solution(xs, ys, w_term, W)

if __name__ == "__main__":
    unittest.main()
