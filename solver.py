"""
Maximum Weight Chain Game Solver

Given a set of 2D points with a dominance relation (strictly greater in both
coordinates), assigns weights in {1, 3} to maximize total weight while keeping
the maximum chain weight equal to the original longest chain length W.

Strategy: iterative rounds of batch upgrades, where each round uses binary
search to find the largest safe batch (sorted by slack descending).
"""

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

def solve(xs, ys):
    """
    Assign weights in {1, 3} to maximise total weight subject to
    max-chain-weight <= W (the unweighted longest chain length).

    Returns (weights_array, W, stats_dict).
    """
    n = len(xs)

    xs_list = xs.tolist() if hasattr(xs, 'tolist') else list(xs)
    ys_list = ys.tolist() if hasattr(ys, 'tolist') else list(ys)

    yr_list, max_rank = compress_coords(ys_list)
    rev_yr_list = [max_rank - yr + 1 for yr in yr_list]

    fwd_order = sorted(range(n), key=lambda i: (xs_list[i], -ys_list[i]))
    bwd_order = sorted(range(n), key=lambda i: (-xs_list[i], ys_list[i]))

    # --- Compute W (all weights = 1) ---
    w_list = [1] * n
    W = _max_dp_fwd(fwd_order, yr_list, w_list, max_rank)

    if W < 3:
        return np.ones(n, dtype=np.int32), W, {"rounds": 0, "upgrades": 0}

    total_rounds = 0

    while True:
        total_rounds += 1

        dp_f = _dp_fwd(fwd_order, yr_list, w_list, max_rank)
        dp_b = _dp_bwd(bwd_order, rev_yr_list, w_list, max_rank)

        # Collect candidates sorted by max_through ascending (most slack first)
        cand_indices = []
        for i in range(n):
            if w_list[i] == 1:
                mt = dp_f[i] + dp_b[i] - 1
                if mt + 2 <= W:
                    cand_indices.append((mt, i))

        if not cand_indices:
            break

        cand_indices.sort()
        cand_idx = [c[1] for c in cand_indices]
        num_cand = len(cand_idx)

        # Binary search: find the largest k such that upgrading the
        # first k candidates (most-slack-first) keeps max chain weight <= W.
        # Monotonic: if k is safe then k-1 is safe (removing an upgrade
        # can only decrease chain weights).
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

def process_file(input_path: Path, output_path: Path):
    """Read an Excel input, solve, verify, and write the result."""
    print(f"\n{'='*60}")
    print(f"Processing: {input_path.name}")

    df = pd.read_excel(input_path, header=None)
    xs = df.iloc[:, 0].values.astype(np.float64)
    ys = df.iloc[:, 1].values.astype(np.float64)
    n = len(xs)

    print(f"  Points: {n}")

    t0 = time.perf_counter()
    weights, W, stats = solve(xs, ys)
    t_solve = time.perf_counter() - t0

    print(f"  W (longest chain): {W}")
    print(f"  Upgrades: {stats['upgrades']}  Rounds: {stats['rounds']}")
    print(f"  Total weight: {int(weights.sum())}  (max possible: {3*n})")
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
        process_file(f, out_path)

    t_total = time.perf_counter() - t_total
    print(f"\n{'='*60}")
    print(f"All done. Total time: {t_total:.2f}s")


if __name__ == "__main__":
    main()
