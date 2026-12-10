# A4 — Deterministic Planner Contract

Status: **proposed** (role A4, owner AI-1). Code: `src/reconx/planner.py`.
Tests: `tests/test_planner.py`.

## 1. Purpose

Before A4, the decisions of a run (which counterexamples to disclose, when to
stop refining, when a budget ends the run) were inlined in `arms.run_arm`.
A4 extracts them into one pure, seeded, logged function so that a run's
*decision trace* can be replayed and audited.

**Scope of determinism.** The planner is deterministic. The model endpoint is
not (it is non-deterministic even at temperature 0). The claim is therefore
only about decisions:

> Same `PlannerState` (which includes the seed) => identical `Decision`.

Wall-clock and budget *observations* (`time_left`, `calls_left`, ...) are
**inputs**, recorded in the state; the planner never reads a clock itself.

## 2. Interface

```
plan(state: PlannerState) -> Decision          # pure, no I/O, no globals
PlannerLog.record(state) -> Decision           # plan() + hash-chained append
PlannerLog.verify() / replay_log(rows)         # recompute every decision
```

### 2.1 Checkpoints

| checkpoint          | asked when                               | possible actions                |
|---------------------|------------------------------------------|---------------------------------|
| `round_start`       | top of each refinement round             | `continue`, `stop`              |
| `after_diff`        | after the differential test of a round   | `disclose`, `repair`, `stop`    |
| `before_model_call` | before the refinement model call         | `continue`, `stop`              |

### 2.2 `PlannerState` (all fields hashed)

`arm`, `round`, `checkpoint`, `seed`, `policy`, `limit` (counterexamples per
round), `rounds_max`, `fresh` (ordered tuple of `CexView`: `cex_id`,
`input_hex`, `fields`, `recurring`), `disclosed` (sorted tuple of input hex),
`has_compile_error`, and the budget observations `time_left`, `calls_left`,
`cand_budget_left`.

### 2.3 `Decision`

`checkpoint`, `round`, `action`, `selected` (cex ids, in disclosure order),
`reason`, `policy`, `seed`, `state_hash`, `alternatives` (every fresh
counterexample with its rank and why it was or was not selected),
`prev_hash`, `decision_hash`.

`reason` is one of: `selected`, `compile_error_feedback`, `converged`,
`wall_clock_exhausted`, `candidate_budget_exhausted`,
`model_call_budget_exhausted`, `ok`.

## 3. Invariants

1. **Purity.** `plan` reads only its argument. No clock, no `os.environ`,
   no global RNG, no dict/set iteration order.
2. **Seeded randomness only.** Any randomness comes from
   `random.Random(f"{seed}:{round}:{checkpoint}")`, applied to a list that is
   first sorted by `cex_id`.
3. **Explicit tie-breaks.** Every ordering has a total order ending in
   `cex_id`.
4. **State identity.** `state_hash` = SHA-256 of canonical JSON (sorted keys,
   fixed separators) of the state.
5. **Disclosure cap.** `len(selected) <= limit`; no selected input is in
   `disclosed` (such inputs are reported as `already_disclosed`; the caller
   keeps flagging them `recurring` as `select_new` did).
6. **Baseline equivalence.** Policy `arrival` (default) selects exactly what
   `diff.select_new` selected before A4 (arrival order, first `limit` new
   inputs). Wiring A4 into `run_arm` must not change Arm A/B/C behaviour.
7. **Tamper-evident log.** `decision_hash` covers the decision and
   `prev_hash`; changing any logged row breaks verification.

## 4. Policies (the A3 hook)

| policy             | order                                            |
|--------------------|--------------------------------------------------|
| `arrival` (default)| order of appearance (= pre-A4 behaviour)         |
| `seeded_shuffle`   | seeded permutation of `cex_id`-sorted candidates |

A3 (`ranking.py`) plugs in with `register_policy(name, fn)`, where
`fn(fresh, seed, round) -> ordered list of CexView` must obey invariants 1-3.
The planner then applies the disclosure cap and the `disclosed` filter itself.

## 5. Acceptance criteria (from the roles table)

- Same seed + same state => identical decision log (`tests/test_planner.py`,
  including across processes with different `PYTHONHASHSEED`).
- Every run writes `planner_log.jsonl` next to `run_result.json`; two runs
  with the same seed and the same model replies produce identical logs.
- Existing suite unchanged and passing.

## 6. Non-goals (for now)

No RE-tool actions (Ghidra/Frida/angr/AFL++ are not in the repo). New tools
will be added later as new `action` values without changing this contract's
invariants. No claim about model determinism. Results are "supported", never
"proved".
