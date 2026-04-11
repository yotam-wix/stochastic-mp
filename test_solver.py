"""Tests for the chain game solver on small hand-crafted examples."""

import numpy as np
from solver import (
    FenwickTreeMax,
    compress_coords,
    compute_dp_forward,
    compute_dp_backward,
    solve,
    solve_multistart,
    solve_sa,
    verify_solution,
)


def _run(xs_list, ys_list):
    xs = np.array(xs_list, dtype=np.float64)
    ys = np.array(ys_list, dtype=np.float64)
    weights, W, stats = solve(xs, ys)
    max_chain = verify_solution(xs, ys, weights, W)
    return weights, W, stats, max_chain


def test_fenwick():
    bit = FenwickTreeMax(5)
    bit.update(2, 10)
    bit.update(4, 7)
    assert bit.query(1) == 0
    assert bit.query(2) == 10
    assert bit.query(3) == 10
    assert bit.query(4) == 10
    assert bit.query(5) == 10
    bit.update(3, 15)
    assert bit.query(3) == 15
    assert bit.query(4) == 15
    print("  fenwick: OK")


def test_compress():
    ranks, m = compress_coords([5.0, 1.0, 3.0, 1.0, 5.0])
    assert m == 3
    assert list(ranks) == [3, 1, 2, 1, 3]
    print("  compress_coords: OK")


def test_single_point():
    """A single point: W=1, no upgrade possible."""
    w, W, stats, _ = _run([1], [1])
    assert W == 1
    assert list(w) == [1]
    print("  single_point: OK")


def test_two_incomparable():
    """Two incomparable points: W=1, no upgrade possible (3 > 1)."""
    w, W, stats, _ = _run([1, 2], [2, 1])
    assert W == 1
    assert list(w) == [1, 1]
    print("  two_incomparable: OK")


def test_chain_of_3():
    """Chain a(1,1)->b(2,2)->c(3,3): W=3. No point can be upgraded
    (any single upgrade makes chain weight 5 > 3)."""
    w, W, stats, _ = _run([1, 2, 3], [1, 2, 3])
    assert W == 3
    assert list(w) == [1, 1, 1]
    print("  chain_of_3: OK")


def test_chain_of_4_with_isolated():
    """Chain a(1,1)->b(2,2)->c(3,3)->d(4,4) (W=4) plus isolated e(10,0).
    e has max_through=1, slack=3 >= 2 -> upgradeable."""
    w, W, stats, _ = _run([1, 2, 3, 4, 10], [1, 2, 3, 4, 0])
    assert W == 4
    assert w[4] == 3, "isolated point should be upgraded"
    assert all(w[i] == 1 for i in range(4)), "chain points stay at 1"
    print("  chain_of_4_with_isolated: OK")


def test_chain_of_4_with_short_chain():
    """Chain a->b->c->d (W=4) plus short chain e->f of length 2.
    e and f each have max_through=2, slack=2. But both can't be upgraded
    simultaneously (chain e->f would be 3+3=6 > 4). Only one can be."""
    w, W, stats, _ = _run(
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 0.1, 0.2],
    )
    assert W == 4
    assert w[4] + w[5] == 4, "exactly one of e,f should be upgraded (1+3=4)"
    print("  chain_of_4_with_short_chain: OK")


def test_large_slack():
    """Chain of length 6 (W=6) plus 3 isolated points.
    Each isolated point has slack=5 >= 2, all can be upgraded independently."""
    xs = [1, 2, 3, 4, 5, 6, 0.5, 10, 20]
    ys = [1, 2, 3, 4, 5, 6, 100, 0.1, 0.2]
    w, W, stats, _ = _run(xs, ys)
    assert W == 6
    for i in [6, 7, 8]:
        assert w[i] == 3, f"isolated point {i} should be upgraded"
    total = int(w.sum())
    assert total == 6 * 1 + 3 * 3
    print("  large_slack: OK")


def test_w_less_than_3():
    """W=2: chain a(1,1)->b(2,2). No upgrades possible."""
    w, W, stats, _ = _run([1, 2], [1, 2])
    assert W == 2
    assert list(w) == [1, 1]
    print("  w_less_than_3: OK")


def test_diamond_with_tail():
    """
    a(1,1) -> b(3,2), a -> c(2,3), b -> d(4,4), c -> d.  W=3.
    Plus isolated e(0,10). e has slack=2, can be upgraded.
    All of a,b,c,d are on chains of length 3.
    """
    w, W, stats, _ = _run([1, 3, 2, 4, 0], [1, 2, 3, 4, 10])
    assert W == 3
    assert w[4] == 3
    for i in range(4):
        assert w[i] == 1
    print("  diamond_with_tail: OK")


def test_random_medium():
    """Random test with 500 points — just check constraints hold."""
    rng = np.random.RandomState(42)
    n = 500
    xs = rng.uniform(0, 1000, n)
    ys = rng.uniform(0, 1000, n)
    w, W, stats, max_chain = _run(xs.tolist(), ys.tolist())
    assert max_chain <= W
    total = int(w.sum())
    print(f"  random_medium (n={n}): W={W}, upgrades={stats['upgrades']}, "
          f"total={total}, rounds={stats['rounds']}: OK")


def test_random_large():
    """Random test with 10000 points — performance and correctness."""
    import time
    rng = np.random.RandomState(123)
    n = 10000
    xs = rng.uniform(0, 10000, n)
    ys = rng.uniform(0, 10000, n)

    t0 = time.perf_counter()
    w, W, stats, max_chain = _run(xs.tolist(), ys.tolist())
    elapsed = time.perf_counter() - t0

    assert max_chain <= W
    total = int(w.sum())
    print(f"  random_large (n={n}): W={W}, upgrades={stats['upgrades']}, "
          f"total={total}, rounds={stats['rounds']}, time={elapsed:.2f}s: OK")


# ---------------------------------------------------------------------------
# Tests for refactored solve() parameters
# ---------------------------------------------------------------------------

def test_solve_with_initial_weights():
    """solve() respects a partial initial weight assignment."""
    xs = np.array([1, 2, 3, 4, 10], dtype=np.float64)
    ys = np.array([1, 2, 3, 4, 0], dtype=np.float64)
    # Point 4 (isolated) is already upgraded in the initial weights
    initial = [1, 1, 1, 1, 3]
    weights, W, stats = solve(xs, ys, initial_weights=initial)
    verify_solution(xs, ys, weights, W)
    assert W == 4
    assert weights[4] == 3, "pre-upgraded isolated point should stay at 3"
    print("  solve_with_initial_weights: OK")


def test_solve_random_ordering():
    """Random ordering still produces a valid terminal state."""
    rng_data = np.random.RandomState(42)
    n = 500
    xs = rng_data.uniform(0, 1000, n)
    ys = rng_data.uniform(0, 1000, n)
    rng = np.random.RandomState(99)
    weights, W, stats = solve(xs, ys, ordering="random", rng=rng)
    verify_solution(xs, ys, weights, W)
    total = int(weights.sum())
    print(f"  solve_random_ordering (n={n}): W={W}, total={total}: OK")


# ---------------------------------------------------------------------------
# Tests for multi-start and simulated annealing
# ---------------------------------------------------------------------------

def test_multistart_at_least_as_good():
    """Multi-start should be >= the deterministic baseline."""
    rng_data = np.random.RandomState(42)
    n = 500
    xs = rng_data.uniform(0, 1000, n)
    ys = rng_data.uniform(0, 1000, n)

    baseline_w, W_b, _ = solve(xs, ys, ordering="slack")
    verify_solution(xs, ys, baseline_w, W_b)
    baseline_total = int(baseline_w.sum())

    ms_w, W_ms, ms_stats = solve_multistart(xs, ys, n_starts=5, seed=42)
    verify_solution(xs, ys, ms_w, W_ms)
    ms_total = int(ms_w.sum())

    assert ms_total >= baseline_total, (
        f"multi-start {ms_total} < baseline {baseline_total}"
    )
    print(f"  multistart_at_least_as_good (n={n}): "
          f"baseline={baseline_total}, ms={ms_total}, "
          f"best_run={ms_stats['best_run']}: OK")


def test_sa_at_least_as_good():
    """SA should be >= multi-start result."""
    rng_data = np.random.RandomState(42)
    n = 500
    xs = rng_data.uniform(0, 1000, n)
    ys = rng_data.uniform(0, 1000, n)

    ms_w, W_ms, _ = solve_multistart(xs, ys, n_starts=5, seed=42)
    ms_total = int(ms_w.sum())

    sa_w, W_sa, sa_stats = solve_sa(xs, ys, n_starts=5, sa_iterations=30,
                                    seed=42)
    verify_solution(xs, ys, sa_w, W_sa)
    sa_total = int(sa_w.sum())

    assert sa_total >= ms_total, (
        f"SA {sa_total} < multi-start {ms_total}"
    )
    print(f"  sa_at_least_as_good (n={n}): "
          f"ms={ms_total}, sa={sa_total}, "
          f"sa_iters={sa_stats['sa_iterations_run']}, "
          f"improved={sa_stats['sa_improved']}: OK")


if __name__ == "__main__":
    print("Running tests...")
    test_fenwick()
    test_compress()
    test_single_point()
    test_two_incomparable()
    test_chain_of_3()
    test_chain_of_4_with_isolated()
    test_chain_of_4_with_short_chain()
    test_large_slack()
    test_w_less_than_3()
    test_diamond_with_tail()
    test_random_medium()
    test_random_large()
    print("\n--- Stochastic extension tests ---")
    test_solve_with_initial_weights()
    test_solve_random_ordering()
    test_multistart_at_least_as_good()
    test_sa_at_least_as_good()
    print("\nAll tests passed!")
