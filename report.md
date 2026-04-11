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
| `solve` | Core greedy algorithm with configurable candidate ordering and optional initial weights |
| `solve_multistart` | Multi-start wrapper: runs greedy N times with random orderings, keeps the best |
| `solve_sa` | Simulated annealing on top of multi-start: perturb, re-optimise, accept/reject |
| `verify_solution` | Post-solve assertions: constraint check, terminality check, weight validity |
| `process_file` / `main` | Excel I/O pipeline with CLI argument parsing |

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

The greedy-by-slack heuristic with binary search produces a **valid terminal state** (verified by the terminality check) but is not guaranteed to be globally optimal.  Different candidate orderings could yield different terminal states -- motivating the stochastic extensions described below.

### 6.3 Algorithmic Evolution Summary

```
Attempt 1: Batch upgrade all → one-at-a-time downgrade
  Problem: O(violations * n log n) per round → too slow for n=10,000

Attempt 2: Batch upgrade all → batch downgrade all violating
  Problem: Infinite oscillation (upgrade pair → both violate → downgrade both → repeat)

Attempt 3: Binary search on safe batch size (deterministic)
  Monotonic predicate → O(log n) probes per round → correct, fast, no oscillation

Attempt 4 (final): Stochastic optimisation on top of binary search
  Multi-start random restarts + simulated annealing → explores the solution space
```

---

## 7. Stochastic Optimisation

The deterministic greedy always sorts candidates by slack and commits the first feasible batch.  This is one particular path through the space of valid terminal states.  Different candidate orderings lead to different terminal states with potentially different total weights.  The binary search's monotonicity property (removing a candidate from a set can only decrease chain weights) holds for **any** ordering, so the algorithm is correct regardless of how candidates are arranged.

### 7.1 Multi-Start Random Restarts

The simplest stochastic extension runs the greedy solver multiple times with different candidate orderings:

- **Run 0**: Deterministic baseline (sort by slack ascending, as before).
- **Runs 1..N-1**: Randomly shuffle the candidate list each round before applying binary search.  Each run uses an independent PRNG seeded from `seed + i` for reproducibility.
- The best result (highest total weight) across all runs is kept.

Each random ordering explores a different region of the solution space.  Since the binary search finds the largest feasible prefix of the given ordering, shuffling changes *which* candidates end up in the committed batch, leading to a different terminal state.

### 7.2 Simulated Annealing

Starting from the best multi-start result, simulated annealing (SA) refines the solution through local perturbations:

1. **Perturb**: Randomly downgrade 1-3 weight-3 points back to weight 1.  This frees chain capacity and opens upgrade opportunities that were previously blocked.
2. **Re-optimise**: Run the greedy solver from this perturbed state with a random candidate ordering.  The existing binary-search logic naturally handles partial weight assignments.
3. **Accept/reject** (Metropolis criterion):
   - If the new total weight is better or equal: always accept.
   - If worse by delta: accept with probability exp(-delta / T), where T is the current temperature.
4. Track the global best across all iterations.

**Cooling schedule**: T starts at 4.0 (enough to occasionally accept losing 2-4 weight units), decays geometrically (T *= 0.95 per iteration), and stops when T < 0.1 or no improvement is found for 20 consecutive iterations.

**Adaptive perturbation**: At high temperatures, 3 points are downgraded per perturbation (encouraging large jumps).  As T decreases, the perturbation size shrinks to 1 (fine-tuning near a local optimum).

### 7.3 Comparative Results

Results on 500 random points (seed=42, W=42):

| Method | Total Weight | Improvement over baseline |
|--------|-------------|--------------------------|
| Deterministic greedy | 830 | -- |
| Multi-start (5 runs) | 836 | +6 (+0.7%) |
| SA (5 starts + 30 iters) | 840 | +10 (+1.2%) |

All outputs pass `verify_solution` (constraint check + terminality check).

### 7.4 Running Times

For n=500 (representative ratios):

| Phase | Time |
|-------|------|
| Single greedy run | ~0.4s |
| Multi-start (5 runs) | ~2s |
| SA (30 iterations) | ~12s |

For n=10,000, a single greedy run takes ~6s.  With 10 multi-start runs (~60s) and 100 SA iterations (~600s), the full stochastic pipeline takes roughly 10-12 minutes per file.

---

## 8. Discussion

### 8.1 Why Stochastic Methods Fit This Problem

The candidate ordering determines the terminal state.  Sorting by slack is one heuristic -- it tends to upgrade "safe" points first but may block later upgrades that would yield higher total weight.  Random orderings explore different trade-offs: sometimes upgrading a slightly riskier point early frees up more capacity downstream.

The search space of valid terminal states is large (each weight-1 point is either upgraded or not, subject to the chain constraint), and the greedy is sensitive to ordering, making this a natural fit for stochastic exploration.

### 8.2 SA Design Choices

- **Perturbation by downgrading** (rather than swapping upgrades): Downgrading creates "room" in the chain budget that the re-optimisation step can redistribute more effectively than a targeted swap.
- **Re-optimise with random ordering**: Combines the SA perturbation with the multi-start idea -- each SA iteration effectively explores a new random restart from a nearby starting point.
- **Patience-based early stopping**: Avoids wasting time when the solution has converged.

---

## 9. Usage

```bash
pip install -r requirements.txt
# Place .xlsx input files in inputs/
python solver.py                          # default: SA mode
python solver.py --mode greedy            # deterministic only
python solver.py --mode multistart        # multi-start without SA
python solver.py --n-starts 20            # more random restarts
python solver.py --sa-iterations 200      # more SA iterations
python solver.py --seed 123              # different random seed
# Results appear in outputs/ with the weight column appended
```

To run tests:

```bash
python test_solver.py
```
