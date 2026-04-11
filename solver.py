"""
Maximum Weight Chain Game Solver

Given a set of 2D points with a dominance relation (strictly greater in both
coordinates), assigns weights in {1, 3} to maximize total weight while keeping
the maximum chain weight equal to the original longest chain length W.

Strategy: iterative rounds of batch upgrades, where each round uses binary
search to find the largest safe batch.  Stochastic extensions (multi-start
random restarts and simulated annealing) explore different candidate orderings
to find higher-quality terminal states.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Fenwick Tree (Binary Indexed Tree) for prefix-maximum queries
# ---------------------------------------------------------------------------

class FenwickTreeMax:
    """Fenwick tree supporting point update (max) and prefix-max query."""

    __slots__ = ("n", "tree")

    def __init__(self, n: int):
        self.n = n
        self.tree = [0] * (n + 1)

    def update(self, i: int, val: int) -> None:
        while i <= self.n:
            if val > self.tree[i]:
                self.tree[i] = val
            i += i & (-i)

    def query(self, i: int) -> int:
        result = 0
        while i > 0:
            if self.tree[i] > result:
                result = self.tree[i]
            i -= i & (-i)
        return result


# ---------------------------------------------------------------------------
# Coordinate compression
# ---------------------------------------------------------------------------

def compress_coords(values):
    """Map values to dense ranks 1..m. Returns (ranks_list, m)."""
    sorted_unique = sorted(set(values))
    rank_map = {v: i + 1 for i, v in enumerate(sorted_unique)}
    ranks = [rank_map[v] for v in values]
    return ranks, len(sorted_unique)


# ---------------------------------------------------------------------------
# Fast DP using pre-computed orders and plain-list internals
# ---------------------------------------------------------------------------

def _dp_fwd(fwd_order, yr_list, w_list, max_rank):
    """Forward DP with inlined Fenwick tree. Returns plain list."""
    n = len(fwd_order)
    dp = [0] * n
    tree = [0] * (max_rank + 1)

    for idx in fwd_order:
        yr = yr_list[idx]
        best = 0
        j = yr - 1
        while j > 0:
            v = tree[j]
            if v > best:
                best = v
            j -= j & (-j)

        val = w_list[idx] + best
        dp[idx] = val

        j = yr
        while j <= max_rank:
            if val > tree[j]:
                tree[j] = val
            j += j & (-j)

    return dp


def _dp_bwd(bwd_order, rev_yr_list, w_list, max_rank):
    """Backward DP with inlined Fenwick tree. Returns plain list."""
    n = len(bwd_order)
    dp = [0] * n
    tree = [0] * (max_rank + 1)

    for idx in bwd_order:
        ryr = rev_yr_list[idx]
        best = 0
        j = ryr - 1
        while j > 0:
            v = tree[j]
            if v > best:
                best = v
            j -= j & (-j)

        val = w_list[idx] + best
        dp[idx] = val

        j = ryr
        while j <= max_rank:
            if val > tree[j]:
                tree[j] = val
            j += j & (-j)

    return dp


def _max_dp_fwd(fwd_order, yr_list, w_list, max_rank):
    """Compute only the maximum dp_fwd value (avoids allocating result array)."""
    tree = [0] * (max_rank + 1)
    overall_max = 0

    for idx in fwd_order:
        yr = yr_list[idx]
        best = 0
        j = yr - 1
        while j > 0:
            v = tree[j]
            if v > best:
                best = v
            j -= j & (-j)

        val = w_list[idx] + best
        if val > overall_max:
            overall_max = val

        j = yr
        while j <= max_rank:
            if val > tree[j]:
                tree[j] = val
            j += j & (-j)

    return overall_max


# ---------------------------------------------------------------------------
# Public DP API (used by verify_solution, accepts numpy arrays)
# ---------------------------------------------------------------------------

def compute_dp_forward(xs, ys, weights, y_ranks, max_rank):
    n = len(xs)
    order = sorted(range(n), key=lambda i: (xs[i], -ys[i]))
    dp_fwd = np.zeros(n, dtype=np.int32)
    bit = FenwickTreeMax(max_rank)
    for i in order:
        yr = y_ranks[i]
        best = bit.query(yr - 1)
        dp_fwd[i] = weights[i] + best
        bit.update(yr, dp_fwd[i])
    return dp_fwd


def compute_dp_backward(xs, ys, weights, y_ranks, max_rank):
    n = len(xs)
    order = sorted(range(n), key=lambda i: (-xs[i], ys[i]))
    dp_bwd = np.zeros(n, dtype=np.int32)
    bit = FenwickTreeMax(max_rank)
    for i in order:
        rev_yr = max_rank - y_ranks[i] + 1
        best = bit.query(rev_yr - 1)
        dp_bwd[i] = weights[i] + best
        bit.update(rev_yr, dp_bwd[i])
    return dp_bwd


# ---------------------------------------------------------------------------
# Core solver
# ---------------------------------------------------------------------------

def solve(xs, ys, initial_weights=None, ordering="slack", rng=None):
    """
    Assign weights in {1, 3} to maximise total weight subject to
    max-chain-weight <= W (the unweighted longest chain length).

    Parameters
    ----------
    xs, ys : array-like
        Point coordinates.
    initial_weights : list[int] or None
        Starting weight assignment.  If None, starts from all-ones.
        W is always computed from the all-ones baseline regardless.
    ordering : "slack" | "random"
        How candidates are ordered each round before binary search.
        "slack"  -- sort by max_through ascending (most slack first).
        "random" -- shuffle candidates randomly using *rng*.
    rng : np.random.RandomState or None
        Random state used when ordering="random".

    Returns (weights_array, W, stats_dict).
    """
    n = len(xs)

    xs_list = xs.tolist() if hasattr(xs, 'tolist') else list(xs)
    ys_list = ys.tolist() if hasattr(ys, 'tolist') else list(ys)

    yr_list, max_rank = compress_coords(ys_list)
    rev_yr_list = [max_rank - yr + 1 for yr in yr_list]

    fwd_order = sorted(range(n), key=lambda i: (xs_list[i], -ys_list[i]))
    bwd_order = sorted(range(n), key=lambda i: (-xs_list[i], ys_list[i]))

    # W is always computed from all-ones (invariant).
    W = _max_dp_fwd(fwd_order, yr_list, [1] * n, max_rank)

    if initial_weights is not None:
        w_list = list(initial_weights)
    else:
        w_list = [1] * n

    if W < 3:
        return np.array(w_list, dtype=np.int32), W, {"rounds": 0, "upgrades": 0}

    total_rounds = 0

    while True:
        total_rounds += 1

        dp_f = _dp_fwd(fwd_order, yr_list, w_list, max_rank)
        dp_b = _dp_bwd(bwd_order, rev_yr_list, w_list, max_rank)

        cand_indices = []
        for i in range(n):
            if w_list[i] == 1:
                mt = dp_f[i] + dp_b[i] - 1
                if mt + 2 <= W:
                    cand_indices.append((mt, i))

        if not cand_indices:
            break

        if ordering == "random" and rng is not None:
            rng.shuffle(cand_indices)
        else:
            cand_indices.sort()

        cand_idx = [c[1] for c in cand_indices]
        num_cand = len(cand_idx)

        lo, hi = 1, num_cand
        best_k = 0

        while lo <= hi:
            mid = (lo + hi) // 2
            for j in range(mid):
                w_list[cand_idx[j]] = 3
            safe = _max_dp_fwd(fwd_order, yr_list, w_list, max_rank) <= W
            for j in range(mid):
                w_list[cand_idx[j]] = 1
            if safe:
                best_k = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best_k == 0:
            break

        for j in range(best_k):
            w_list[cand_idx[j]] = 3

    total_upgrades = sum(1 for w in w_list if w == 3)
    weights = np.array(w_list, dtype=np.int32)
    return weights, W, {"rounds": total_rounds, "upgrades": total_upgrades}


# ---------------------------------------------------------------------------
# Multi-start random restarts
# ---------------------------------------------------------------------------

def solve_multistart(xs, ys, n_starts=10, seed=42):
    """
    Run the greedy solver multiple times with different candidate orderings
    and return the best (highest total weight) terminal state.

    Run 0 uses the deterministic slack-sorted ordering as a baseline.
    Runs 1..n_starts-1 use random candidate shuffles.

    Returns (best_weights, W, stats_dict).
    """
    best_weights, W, best_stats = solve(xs, ys, ordering="slack")
    best_total = int(best_weights.sum())
    run_totals = [best_total]

    for i in range(1, n_starts):
        rng = np.random.RandomState(seed + i)
        weights, _, stats = solve(xs, ys, ordering="random", rng=rng)
        total = int(weights.sum())
        run_totals.append(total)
        if total > best_total:
            best_total = total
            best_weights = weights
            best_stats = stats

    best_stats = dict(best_stats)
    best_stats["n_starts"] = n_starts
    best_stats["run_totals"] = run_totals
    best_stats["best_run"] = int(np.argmax(run_totals))
    return best_weights, W, best_stats


# ---------------------------------------------------------------------------
# Simulated annealing
# ---------------------------------------------------------------------------

def solve_sa(xs, ys, n_starts=10, sa_iterations=100, seed=42,
             t_start=4.0, alpha=0.95, t_min=0.1, patience=20):
    """
    Stochastic optimisation combining multi-start restarts with simulated
    annealing.

    1. Run multi-start to get a strong initial solution.
    2. Repeatedly perturb (downgrade random weight-3 points) and re-optimise,
       accepting/rejecting via the Metropolis criterion.

    Returns (best_weights, W, stats_dict).
    """
    ms_weights, W, ms_stats = solve_multistart(xs, ys, n_starts=n_starts,
                                               seed=seed)
    if W < 3:
        ms_stats["sa_iterations_run"] = 0
        ms_stats["sa_improved"] = False
        return ms_weights, W, ms_stats

    current_weights = ms_weights.copy()
    current_total = int(current_weights.sum())
    best_weights = current_weights.copy()
    best_total = current_total

    rng = np.random.RandomState(seed)
    T = t_start
    no_improve = 0
    sa_iters_run = 0

    for it in range(sa_iterations):
        if T < t_min or no_improve >= patience:
            break
        sa_iters_run += 1

        # Adaptive perturbation: downgrade more points at high T, fewer at low T
        n_downgrade = max(1, int(3 * (T / t_start)))
        upgraded = np.where(current_weights == 3)[0]
        if len(upgraded) == 0:
            break

        n_downgrade = min(n_downgrade, len(upgraded))
        to_downgrade = rng.choice(upgraded, size=n_downgrade, replace=False)

        perturbed = current_weights.tolist()
        for idx in to_downgrade:
            perturbed[idx] = 1

        new_weights, _, _ = solve(xs, ys, initial_weights=perturbed,
                                  ordering="random", rng=rng)
        new_total = int(new_weights.sum())
        delta = current_total - new_total

        if delta <= 0:
            # Improvement (or equal) -- always accept
            current_weights = new_weights
            current_total = new_total
            if new_total > best_total:
                best_total = new_total
                best_weights = new_weights.copy()
                no_improve = 0
            else:
                no_improve += 1
        else:
            # Worsening -- accept with Boltzmann probability
            if rng.random() < math.exp(-delta / T):
                current_weights = new_weights
                current_total = new_total
                no_improve += 1
            else:
                no_improve += 1

        T *= alpha

    stats = dict(ms_stats)
    stats["sa_iterations_run"] = sa_iters_run
    stats["sa_improved"] = best_total > int(ms_weights.sum())
    stats["sa_best_total"] = best_total
    stats["ms_best_total"] = int(ms_weights.sum())
    return best_weights, W, stats


# ---------------------------------------------------------------------------
# Correctness verification
# ---------------------------------------------------------------------------

def verify_solution(xs, ys, weights, W):
    """Assert the solution satisfies all game constraints."""
    n = len(xs)
    y_ranks, max_rank = compress_coords(
        ys.tolist() if hasattr(ys, 'tolist') else list(ys)
    )

    assert np.all((weights == 1) | (weights == 3)), "Weights must be 1 or 3"

    dp_fwd = compute_dp_forward(xs, ys, weights, y_ranks, max_rank)
    max_chain = int(dp_fwd.max())
    assert max_chain <= W, f"Max chain weight {max_chain} exceeds W={W}"

    dp_bwd = compute_dp_backward(xs, ys, weights, y_ranks, max_rank)
    max_through = dp_fwd + dp_bwd - weights
    upgradeable = np.where((weights == 1) & (max_through + 2 <= W))[0]
    assert len(upgradeable) == 0, (
        f"{len(upgradeable)} points could still be upgraded"
    )

    return max_chain


# ---------------------------------------------------------------------------
# I/O and main
# ---------------------------------------------------------------------------

def process_file(input_path: Path, output_path: Path, n_starts=10,
                 sa_iterations=100, seed=42, mode="sa"):
    """Read an Excel input, solve, verify, and write the result."""
    print(f"\n{'='*60}")
    print(f"Processing: {input_path.name}")

    df = pd.read_excel(input_path, header=None)
    xs = df.iloc[:, 0].values.astype(np.float64)
    ys = df.iloc[:, 1].values.astype(np.float64)
    n = len(xs)

    print(f"  Points: {n}")
    print(f"  Mode: {mode}  n_starts={n_starts}  "
          f"sa_iterations={sa_iterations}  seed={seed}")

    t0 = time.perf_counter()
    if mode == "sa":
        weights, W, stats = solve_sa(xs, ys, n_starts=n_starts,
                                     sa_iterations=sa_iterations, seed=seed)
    elif mode == "multistart":
        weights, W, stats = solve_multistart(xs, ys, n_starts=n_starts,
                                             seed=seed)
    else:
        weights, W, stats = solve(xs, ys)
    t_solve = time.perf_counter() - t0

    print(f"  W (longest chain): {W}")
    print(f"  Upgrades: {stats['upgrades']}  Rounds: {stats['rounds']}")
    print(f"  Total weight: {int(weights.sum())}  (max possible: {3*n})")
    if "ms_best_total" in stats:
        print(f"  Multi-start best: {stats['ms_best_total']}  "
              f"(best run: {stats.get('best_run', '?')})")
    if "sa_best_total" in stats:
        print(f"  SA best: {stats['sa_best_total']}  "
              f"(iters: {stats['sa_iterations_run']}, "
              f"improved: {stats['sa_improved']})")
    print(f"  Solve time: {t_solve:.2f}s")

    t0 = time.perf_counter()
    max_chain = verify_solution(xs, ys, weights, W)
    t_verify = time.perf_counter() - t0
    print(f"  Verified OK (max chain = {max_chain})  Verify time: {t_verify:.2f}s")

    df_out = df.copy()
    df_out[2] = weights
    df_out.to_excel(output_path, index=False, header=False)
    print(f"  Output: {output_path.name}")


def main():
    parser = argparse.ArgumentParser(
        description="Maximum Weight Chain Game Solver")
    parser.add_argument("--mode", choices=["greedy", "multistart", "sa"],
                        default="sa",
                        help="Solver mode (default: sa)")
    parser.add_argument("--n-starts", type=int, default=10,
                        help="Number of multi-start runs (default: 10)")
    parser.add_argument("--sa-iterations", type=int, default=100,
                        help="Max SA iterations (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    input_dir = Path("inputs")
    output_dir = Path("outputs")

    if not input_dir.exists():
        print(f"Error: '{input_dir}' directory not found. "
              "Place input .xlsx files there.")
        sys.exit(1)

    output_dir.mkdir(exist_ok=True)

    files = sorted(input_dir.glob("*.xlsx"))
    if not files:
        print(f"No .xlsx files found in '{input_dir}/'")
        sys.exit(1)

    print(f"Found {len(files)} input file(s)")

    t_total = time.perf_counter()
    for f in files:
        out_path = output_dir / f.name
        process_file(f, out_path, n_starts=args.n_starts,
                     sa_iterations=args.sa_iterations, seed=args.seed,
                     mode=args.mode)

    t_total = time.perf_counter() - t_total
    print(f"\n{'='*60}")
    print(f"All done. Total time: {t_total:.2f}s")


if __name__ == "__main__":
    main()
