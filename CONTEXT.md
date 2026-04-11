# Context Handoff: Maximum Weight Chain Game Solver

> This document captures the full context needed to continue developing the solver.
> Paste it into a fresh LLM conversation to resume where we left off.

---

## 1. Problem Statement (verbatim from the course assignment)

**Course**: Stochastic Optimization

**Input**: ~10 sets of 10,000 points in the 2D plane, each provided as an Excel file (2 columns: X, Y).

**Definitions**:
- **Dominance**: Point A dominates point B if A is strictly greater in BOTH coordinates. E.g., (3,4) dominates (1,1).
- **Chain**: A sequence where each point dominates its predecessor.
- **Weight**: Each point has weight 1 or 3. Initially all are 1.
- **Chain weight**: Sum of weights of all points in the chain.
- **W**: The maximum chain weight when all weights are 1 (= length of the longest chain).

**Game rules**: A move upgrades one point from weight 1 to 3, subject to: the maximum chain weight across ALL chains must remain exactly W. The game ends when no upgrade is possible (terminal state).

**Objective**: Reach a terminal state with the maximum possible total sum of weights.

**Output**: Add a third column to each Excel file specifying the final weight (1 or 3) of each point.

**Deliverables**: The software, and a project report in English explaining strategy, results, and running times.

---

## 2. Mathematical Foundations

### 2.1 DAG Structure

The dominance relation forms a DAG. The longest chain = longest path = 2D Longest Increasing Subsequence (LIS). For n random uniform points, W ~ 2*sqrt(n) ~ 200 for n=10,000.

### 2.2 Key Per-Point Quantities

For each point p with weight w(p):
- **dp_fwd(p)** = max weighted chain ending at p (including p)
- **dp_bwd(p)** = max weighted chain starting from p (including p)
- **max_through(p) = dp_fwd(p) + dp_bwd(p) - w(p)** = heaviest chain passing through p
- **slack(p) = W - max_through(p)** = room before p's chains hit the budget

A weight-1 point can be upgraded to 3 **iff slack >= 2** (i.e., max_through + 2 <= W).

### 2.3 Efficient DP via Fenwick Tree -- O(n log n)

Building the explicit DAG is O(n^2) edges. Instead, the 2D dominance structure allows O(n log n) DP using a Fenwick tree (Binary Indexed Tree) for prefix-maximum queries:

- **Forward DP**: Sort points by x ascending (ties by y DESCENDING). For each point, query Fenwick prefix-max for y_rank < current y_rank, then update. The tie-breaking ensures strict inequality in x.
- **Backward DP**: Sort by x descending (ties by y ASCENDING). Use reversed y-ranks and query prefix-max to get suffix-max for y_rank > current y_rank.

Coordinate compression maps y-values to dense integer ranks 1..m for Fenwick indexing.

---

## 3. What Was Built (Current State)

### 3.1 Repository

- **GitHub**: https://github.com/yotam-wix/stochastic-mp
- **Branch**: main (1 commit: `82119ef`)
- **Language**: Python 3.10+
- **Dependencies**: numpy, openpyxl, pandas (see `requirements.txt`)

### 3.2 File Structure

```
stochastic-mp/
  solver.py          # Main solver (354 lines) -- ALL logic in one file
  test_solver.py     # Test suite (174 lines, 12 tests)
  report.md          # Project report
  requirements.txt   # numpy, openpyxl, pandas
  .gitignore
  inputs/            # User places .xlsx files here
  outputs/           # Solver writes results here
```

### 3.3 Architecture of solver.py

```
FenwickTreeMax           -- class, prefix-max Fenwick tree (used by verify_solution)
compress_coords()        -- coordinate compression to dense ranks

_dp_fwd()               -- forward DP, inlined Fenwick, plain Python lists, returns list
_dp_bwd()               -- backward DP, inlined Fenwick, returns list
_max_dp_fwd()           -- forward DP returning ONLY the global max (used in binary search)

compute_dp_forward()    -- public forward DP (numpy arrays, used by verify_solution)
compute_dp_backward()   -- public backward DP (numpy arrays, used by verify_solution)

solve(xs, ys)           -- CORE: returns (weights_array, W, stats_dict)
verify_solution()       -- post-solve assertions (constraint + terminality + validity)

process_file()          -- Excel I/O: read .xlsx, solve, verify, write result
main()                  -- scans inputs/ folder, processes each file
```

**Two DP implementations exist** because the hot-path solver uses plain Python lists (faster for sequential Fenwick loops), while the verification functions use numpy arrays (cleaner API). They compute the same thing.

### 3.4 The Solve Algorithm -- Binary Search on Safe Batch Size

```
solve(xs, ys):
    Precompute: coordinate compression, sort orders (both fixed for the input)
    Compute W with all weights = 1

    if W < 3: return all-ones (no upgrades possible)

    Repeat (outer rounds):
        Compute dp_fwd and dp_bwd for current weights
        Collect candidates: weight-1 points where max_through + 2 <= W
        Sort candidates by max_through ascending (most slack first)

        Binary search for largest k where upgrading first k candidates is safe:
            For each probe: tentatively set weights, run _max_dp_fwd, revert
            Monotonic predicate: if k is safe, k-1 is safe

        Commit the k upgrades

    Until no candidates remain
```

**Why binary search works**: Removing an upgrade from a set can only decrease chain weights, never increase them. So "is upgrading the top-k candidates safe?" is monotonically non-increasing in k. Binary search finds the exact boundary in O(log n) DP probes per round.

### 3.5 Verification (verify_solution)

Runs automatically after every solve. Checks three properties:
1. All weights are exactly 1 or 3
2. Max weighted chain <= W (independent dp_fwd from scratch)
3. No weight-1 point can be upgraded (independent dp_fwd + dp_bwd, check no slack >= 2)

### 3.6 Test Results

10 hand-crafted correctness tests + 2 random stress tests, all passing:

| Test | n | W | Upgrades | Total Weight | Time |
|------|---|---|----------|-------------|------|
| random medium | 500 | 42 | 165 | 830 | <1s |
| random large | 10,000 | 196 | 3,159 | 16,318 | ~6s |

---

## 4. Algorithm History -- What Failed and Why

### Attempt 1: Batch Upgrade + One-at-a-Time Downgrade
- Upgrade ALL candidates, then repeatedly: recompute DP, downgrade the single worst violating point, recompute again.
- **Failed because**: Each downgrade requires a full O(n log n) DP recomputation. With hundreds of violations per batch, the inner loop took minutes for n=10,000.

### Attempt 2: Batch Upgrade + Batch Downgrade All Violating
- Upgrade ALL candidates, then downgrade ALL upgraded points that appear on over-budget chains at once.
- **Failed because**: Infinite oscillation. Example: chain e->f, both have slack=2. Upgrade both -> chain=6 > W=4. Both flagged as violating, both downgraded. Next round, both become candidates again. Infinite loop.
- Root cause: batch-downgrading ALL violating points is too aggressive -- reverts individually-valid upgrades.

### Attempt 3 (current): Binary Search on Safe Batch Size
- Sort by slack descending, binary search for the largest safe prefix.
- **Works correctly**, no oscillation, no one-at-a-time bottleneck.
- ~6s per file for n=10,000.

---

## 5. The Gap: No Stochastic Component

The current solver is **purely deterministic**. It always sorts candidates by slack ascending and always produces the same output for the same input. For a Stochastic Optimization course, this is a problem.

**Why stochastic methods help here**: The candidate ordering determines the terminal state. Sorting by slack is one arbitrary heuristic -- different orderings lead to different (potentially better) terminal states. The search space of valid terminal states is large and the greedy is order-dependent, making this a natural fit for stochastic exploration.

---

## 6. Continuation Plan -- Implementing Stochastic Optimization

### Phase 1: Multi-Start Random Restarts (implement first)

The highest-impact, lowest-effort change. Refactor `solve()` to accept a candidate ordering strategy, then:

1. Run the greedy solver N times (e.g., N=10-20).
2. **Run 0**: use the original slack-sorted ordering as a deterministic baseline.
3. **Runs 1..N-1**: randomly shuffle the candidate list before binary search.
4. Each run produces a valid terminal state (verified by the same checks).
5. Keep the one with the highest total weight.

**Implementation notes**:
- The binary search works with ANY candidate ordering (the monotonicity property holds regardless -- removing a candidate from a set always reduces chain weights).
- Shuffling just changes WHICH candidates end up in the "first k" that get committed. Different shuffles explore different subsets of the solution space.
- Each run takes ~6s for n=10,000. With N=10: ~60s per file, ~10min for 10 files. Acceptable.
- Accept a `seed` parameter for reproducibility.

### Phase 2: Simulated Annealing (implement second)

Start from the best terminal state found in Phase 1, then improve it:

1. **Perturb**: Randomly downgrade 1-3 weight-3 points back to 1. This "frees up" chain capacity.
2. **Re-optimize**: Run the greedy upgrader from this perturbed state (the existing `solve` logic, but starting from the perturbed weights instead of all-ones). New upgrade opportunities may appear that were previously blocked.
3. **Accept/reject**: If total weight improved, always accept. If worse, accept with probability exp(-delta/T) using a cooling schedule (classic Boltzmann/Metropolis criterion).
4. Track the global best across all iterations.

**Implementation notes**:
- The `solve` function currently starts from all-ones. Refactor it to accept an initial weight list so SA can start from a perturbed state.
- The "re-optimize from perturbed state" step is just the existing outer loop (compute DP, find candidates, binary search, commit). It naturally handles partial weight assignments.
- Cooling schedule: start T high enough to accept moderate worsening (~2-4 weight units), cool geometrically (T *= 0.95 per iteration), stop when T < 0.1 or no improvement for K iterations.
- The perturbation size (how many points to downgrade) can also be adaptive: start large, shrink as temperature drops.

### Phase 3 (stretch, optional): Population-Based / Genetic

- Maintain a population of weight assignments.
- Crossover: for each point, take weight from the better-scoring parent.
- Mutation: random downgrade + re-optimize (same as SA perturbation).
- Selection: keep top-scoring individuals each generation.

### What to Update in the Report

After implementing phases 1-2, update `report.md` to describe:
- The stochastic optimization strategy (multi-start + SA)
- How different random orderings explore the solution space
- The SA cooling schedule and perturbation strategy
- Comparison: deterministic baseline vs. best-of-N vs. SA-improved
- Running times for each phase

---

## 7. Key Invariants to Preserve

When modifying the code, these must always hold:

1. `verify_solution` must pass for every output (constraint + terminality + validity).
2. `_max_dp_fwd` is the ground truth for feasibility: `max(dp_fwd) <= W` is the constraint.
3. The sort orders (`fwd_order`, `bwd_order`) and coordinate data (`yr_list`, `rev_yr_list`, `max_rank`) are immutable per input -- they depend only on point coordinates, not weights.
4. Binary search monotonicity: for ANY candidate ordering, if upgrading a set S is safe, upgrading any subset of S is also safe. This is because removing an upgrade can only decrease chain weights.
5. W is computed once from all-ones weights and never changes.

---

## 8. Concrete Next Steps

**Your task**: Implement stochastic optimization on top of the existing deterministic solver.

1. **Refactor `solve()`** to accept an optional `initial_weights` list and a candidate ordering strategy (sorted-by-slack vs random shuffle vs custom).
2. **Implement multi-start** (`solve_multistart`): run the greedy N times with different random candidate orderings, keep the best.
3. **Implement simulated annealing** (`solve_sa`): starting from the best multi-start result, repeatedly perturb (downgrade random weight-3 points) and re-optimize (run greedy from perturbed state), accepting/rejecting via Metropolis criterion.
4. **Update tests** to cover the new stochastic functions (verify that multi-start >= deterministic baseline, SA >= multi-start, all outputs pass `verify_solution`).
5. **Update `report.md`** with the stochastic strategy description, comparative results, and timing.
6. **Update `process_file`/`main`** to use the new stochastic solver as the default.
