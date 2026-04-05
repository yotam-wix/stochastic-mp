# Maximum Weight Chain Game -- Project Report

## 1. Problem Statement

Given a set of 10,000 points in the 2D plane, the **dominance** relation says point A dominates point B when A is strictly greater in both coordinates. A **chain** is a sequence where each point dominates its predecessor, and its **weight** is the sum of its members' weights.

Initially every point has weight 1, so the maximum chain weight **W** equals the length of the longest chain.  The game allows upgrading a point from weight 1 to weight 3, provided no chain's total weight exceeds W afterwards.  The game ends when no further upgrade is possible.  The goal is to **maximise the total sum of weights** at the terminal state.

---

## 2. Approach and Thinking Process

### 2.1 Initial Analysis -- Reformulating as a DAG Problem

The dominance relation on 2D points naturally forms a **Directed Acyclic Graph (DAG)**.  The longest chain is the longest path in this DAG -- equivalent to the 2D **Longest Increasing Subsequence (LIS)** problem.

For each point *p*, two key quantities determine its role in the game:

- **dp\_fwd(p)**: the maximum weighted chain ending at *p* (including *p*).
- **dp\_bwd(p)**: the maximum weighted chain starting from *p* (including *p*).
- **max\_through(p) = dp\_fwd(p) + dp\_bwd(p) - w(p)**: the heaviest chain passing through *p*.

A weight-1 point can be upgraded to 3 **if and only if** `max_through(p) + 2 <= W`, i.e., upgrading it doesn't push any chain through it above W.  The quantity `W - max_through(p)` is the point's **slack**.  A slack of at least 2 is required for any upgrade.

### 2.2 Computing the DP Efficiently -- Fenwick Trees

A naive DAG approach would require building the explicit edge set, which can be O(n^2) for 2D dominance.  Instead, the 2D structure allows an O(n log n) DP via **Fenwick trees** (Binary Indexed Trees for prefix-maximum queries):

- **Forward DP**: Sort points by x ascending (ties by y descending).  For each point in order, query the Fenwick tree for the maximum `dp_fwd` among all previously-processed points whose y-coordinate is strictly less.  The sort-order trick with ties ensures strict inequality in the x-coordinate as well.
- **Backward DP**: Sort by x descending (ties by y ascending), and use a reversed y-rank Fenwick tree to query suffix-maximums for strictly greater y.

This gives both `dp_fwd` and `dp_bwd` for all n points in O(n log n) time each.

### 2.3 First Attempt -- Optimistic Batch Upgrade with One-at-a-Time Downgrade

The first algorithm was:

1. Compute dp\_fwd and dp\_bwd.
2. Find all candidates (weight-1 points with slack >= 2).
3. Upgrade **all** candidates to weight 3 (optimistic batch).
4. Recompute dp.  If the max chain weight exceeds W, downgrade the **single** most-over-budget upgraded point and recompute.  Repeat until the constraint holds.
5. Return to step 1 for the next round.

**Problem**: The inner verification loop downgraded only **one** point per iteration, each requiring a full O(n log n) DP recomputation.  For n=10,000, with potentially hundreds of violations per batch, this became prohibitively slow (minutes per file).

### 2.4 Second Attempt -- Batch Downgrade All Violating Points

To speed up verification, the next idea was to downgrade **all** upgraded points that appeared on over-budget chains in a single step, then recompute.

**Problem**: This caused an **infinite oscillation**.  Consider a short chain `e -> f` where both have slack 2.  They are both valid candidates.  Upgrading both makes the chain weigh 6 > W.  Both are flagged as violating and downgraded.  Next round, both become candidates again.  The cycle repeats forever.

The fundamental issue: batch-downgrading all violating points is too aggressive -- it reverts upgrades that would be individually valid, only to re-discover them as candidates.

### 2.5 Final Algorithm -- Binary Search on Safe Batch Size

The key insight that resolved both problems:

> Sorting candidates by slack (descending), the predicate "upgrading the first k candidates is safe" is **monotonic**.  Removing a candidate from a set can only decrease chain weights, never increase them.  So if upgrading the top-k safest candidates is feasible, upgrading the top-(k-1) is also feasible.

This makes the feasibility predicate amenable to **binary search**.  The final algorithm:

1. Compute dp\_fwd and dp\_bwd for current weights.
2. Collect all candidates (weight-1, slack >= 2), sorted by max\_through ascending (most slack first).
3. **Binary search** for the largest *k* such that upgrading the first *k* candidates keeps `max(dp_fwd) <= W`.  Each probe tentatively sets weights, runs a single `_max_dp_fwd` computation, and reverts.
4. Commit the *k* upgrades.
5. Repeat from step 1 until no candidates remain.

This avoids both failure modes: no oscillation (we never over-commit) and no one-at-a-time bottleneck (each round commits a maximal safe batch in O(log n) DP evaluations).

---

## 3. Implementation Details

### 3.1 Project Structure

```
stochastic-mp/
    solver.py          Main solver (354 lines)
    test_solver.py     Test suite (174 lines, 12 tests)
    requirements.txt   Dependencies: numpy, openpyxl, pandas
    inputs/            Place input .xlsx files here
    outputs/           Solver writes results here
```

### 3.2 Key Components in `solver.py`

| Component | Purpose |
|-----------|---------|
| `FenwickTreeMax` | Fenwick tree for O(log n) prefix-maximum queries |
| `compress_coords` | Maps coordinate values to dense integer ranks for Fenwick indexing |
| `_dp_fwd` / `_dp_bwd` | Forward/backward DP with inlined Fenwick operations and pre-computed sort orders (plain Python lists for speed) |
| `_max_dp_fwd` | Optimised variant returning only the global maximum -- used inside the binary search to avoid allocating a full result array |
| `solve` | Core algorithm: iterative rounds of binary-search-based batch upgrades |
| `verify_solution` | Post-solve assertions: constraint check, terminality check, weight validity |
| `process_file` / `main` | Excel I/O pipeline |

### 3.3 Performance Optimisations

1. **Pre-computed sort orders**: The forward and backward sort orders depend only on coordinates (not weights) and are computed once before the main loop.
2. **Plain Python lists in hot paths**: The inner DP loops use plain lists rather than numpy arrays, avoiding numpy scalar-extraction overhead in tight loops.
3. **Inlined Fenwick operations**: The `_dp_fwd` / `_dp_bwd` functions inline the Fenwick tree query and update directly, eliminating method-call overhead.
4. **`_max_dp_fwd`**: During binary search, only the global maximum is needed.  This variant skips the result-array allocation.
5. **Binary search instead of iterative downgrade**: Reduces O(violations) DP recomputations to O(log candidates) per round.

### 3.4 Correctness Guarantees

The `verify_solution` function runs automatically after every solve and asserts three properties:

1. **Weight validity**: Every weight is exactly 1 or 3.
2. **Constraint check**: The maximum weighted chain does not exceed W (recomputed from scratch via an independent dp\_fwd).
3. **Terminality**: No weight-1 point can be upgraded without violating the constraint (checked via independent dp\_fwd and dp\_bwd recomputation).

---

## 4. Test Results

### 4.1 Correctness Tests (10 hand-crafted cases)

| Test | Points | W | Expected Behaviour | Result |
|------|--------|---|--------------------|--------|
| Single point | 1 | 1 | No upgrades (W < 3) | Pass |
| Two incomparable | 2 | 1 | No upgrades (W < 3) | Pass |
| Chain of 3 | 3 | 3 | No upgrades (all on longest chain) | Pass |
| Chain of 4 + isolated | 5 | 4 | Isolated point upgraded | Pass |
| Chain of 4 + short chain | 6 | 4 | Exactly one of two chain members upgraded | Pass |
| Chain of 6 + 3 isolated | 9 | 6 | All 3 isolated points upgraded | Pass |
| W = 2 (chain of 2) | 2 | 2 | No upgrades (W < 3) | Pass |
| Diamond + isolated | 5 | 3 | Isolated point upgraded, diamond untouched | Pass |

### 4.2 Random Stress Tests

| Test | n | W | Upgrades | Total Weight | Rounds | Time |
|------|---|---|----------|-------------|--------|------|
| Medium | 500 | 42 | 165 | 830 | 11 | < 1s |
| Large | 10,000 | 196 | 3,159 | 16,318 | 48 | ~6s |

### 4.3 End-to-End I/O Test

A 1,000-point Excel file was generated, processed through the full pipeline, and the output verified: 3 columns (X, Y, Weight), all weights in {1, 3}, solve time 0.10s, constraint and terminality checks passed.

---

## 5. Typical Running Times

For a random point set of 10,000 points:

| Phase | Time |
|-------|------|
| Preprocessing (sort, compress) | ~0.01s |
| Solve (48 rounds x ~13 binary search probes) | ~5.9s |
| Verification | ~0.02s |
| Excel I/O | ~0.1s |
| **Total per file** | **~6s** |
| **Estimated total for 10 files** | **~60s** |

The dominant cost is the ~624 Fenwick-tree DP evaluations inside the binary search across all rounds.  Each evaluation is O(n log n) = ~130,000 operations.

---

## 6. Discussion

### 6.1 Solution Quality

For the n=10,000 random test case (W=196):

- 3,159 of 10,000 points were upgraded (31.6%).
- Total weight: 16,318 (1.63x the all-ones baseline of 10,000).
- Points on or near the longest chains (those with slack < 2) cannot be upgraded.  For random data with W ~ 2*sqrt(n) ~ 200, a substantial fraction of points lie on long chains, limiting the achievable score.

### 6.2 Optimality Considerations

The problem of finding the globally optimal weight assignment is equivalent to maximising the number of weight-3 vertices in a DAG subject to a longest-weighted-path constraint.  This can be formulated as an Integer Linear Program, but with O(n^2) edge constraints for 2D dominance, direct LP solving is impractical for n=10,000.

The greedy-by-slack heuristic with binary search produces a **valid terminal state** (verified by the terminality check) but is not guaranteed to be globally optimal.  Different candidate orderings could yield different terminal states.  Potential improvements include:

- **Multi-start**: Run with several random candidate orderings and keep the best.
- **LP relaxation**: Solve the continuous relaxation and round.
- **Predecessor tracking**: Trace critical chains to make more targeted downgrade decisions.

These were considered during development but deferred as the current approach provides verified-correct results with good quality in acceptable time.

### 6.3 Algorithmic Evolution Summary

```
Attempt 1: Batch upgrade all → one-at-a-time downgrade
  Problem: O(violations * n log n) per round → too slow for n=10,000

Attempt 2: Batch upgrade all → batch downgrade all violating
  Problem: Infinite oscillation (upgrade pair → both violate → downgrade both → repeat)

Attempt 3 (final): Binary search on safe batch size
  Monotonic predicate → O(log n) probes per round → correct, fast, no oscillation
```

---

## 7. Usage

```bash
pip install -r requirements.txt
# Place .xlsx input files in inputs/
python solver.py
# Results appear in outputs/ with the weight column appended
```

To run tests:

```bash
python test_solver.py
```
