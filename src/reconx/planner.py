"""A4 deterministic planner (see docs/PLANNER_CONTRACT.md).

Pure, seeded decision logic extracted from ``arms.run_arm``.  ``plan`` reads
only its ``PlannerState`` argument: no clock, no environment, no global RNG,
no dict/set iteration order.  Wall-clock and budget observations are *inputs*
that are recorded in the state, so "same state => same decision" is exact
even though the model endpoint itself is not deterministic.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

CHECKPOINTS = ("round_start", "after_diff", "before_model_call")

# ---- reasons ---------------------------------------------------------------
R_OK = "ok"
R_SELECTED = "selected"
R_COMPILE = "compile_error_feedback"
R_CONVERGED = "converged"
R_WALL = "wall_clock_exhausted"
R_CAND = "candidate_budget_exhausted"
R_CALLS = "model_call_budget_exhausted"

GENESIS = "0" * 64


@dataclass(frozen=True)
class CexView:
    """Minimal, hashable view of a counterexample (no raw bytes)."""
    cex_id: str
    input_hex: str
    fields: tuple[str, ...] = ()
    recurring: bool = False

    @staticmethod
    def of(cx) -> "CexView":
        return CexView(cx.cex_id, cx.input.hex(), tuple(cx.fields),
                       bool(cx.recurring))


@dataclass(frozen=True)
class PlannerState:
    arm: str
    round: int
    checkpoint: str
    seed: int
    limit: int
    rounds_max: int = 0
    policy: str = "arrival"
    fresh: tuple[CexView, ...] = ()
    disclosed: tuple[str, ...] = ()          # input hex, sorted
    has_compile_error: bool = False
    time_left: bool = True
    calls_left: bool = True
    cand_budget_left: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fresh"] = [asdict(c) for c in self.fresh]
        return d


@dataclass(frozen=True)
class Decision:
    checkpoint: str
    round: int
    action: str                  # continue | disclose | repair | stop
    reason: str
    selected: tuple[str, ...]
    policy: str
    seed: int
    state_hash: str
    alternatives: tuple[dict, ...] = ()
    prev_hash: str = GENESIS
    decision_hash: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["selected"] = list(self.selected)
        d["alternatives"] = list(self.alternatives)
        return d


# ---- hashing ---------------------------------------------------------------
def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def state_hash(state: PlannerState) -> str:
    return hashlib.sha256(_canon(state.to_dict())).hexdigest()


def _decision_hash(d: dict) -> str:
    body = {k: v for k, v in d.items() if k != "decision_hash"}
    return hashlib.sha256(_canon(body)).hexdigest()


# ---- ordering policies (the A3 hook) --------------------------------------
Policy = Callable[[Sequence[CexView], int, int], list]


def _arrival(fresh, seed, rnd):
    return list(fresh)


def _seeded_shuffle(fresh, seed, rnd):
    items = sorted(fresh, key=lambda c: c.cex_id)
    random.Random(f"{seed}:{rnd}:after_diff").shuffle(items)
    return items


POLICIES: dict[str, Policy] = {"arrival": _arrival,
                               "seeded_shuffle": _seeded_shuffle}


def register_policy(name: str, fn: Policy) -> None:
    """Plug in an ordering (A3 ranking).  ``fn`` must be pure and seeded."""
    if not name or name in POLICIES:
        raise ValueError(f"invalid or duplicate policy name {name!r}")
    POLICIES[name] = fn


# ---- the planner -----------------------------------------------------------
def plan(state: PlannerState) -> Decision:
    if state.checkpoint not in CHECKPOINTS:
        raise ValueError(f"unknown checkpoint {state.checkpoint!r}")
    sh = state_hash(state)

    def done(action, reason, selected=(), alts=()):
        return Decision(state.checkpoint, state.round, action, reason,
                        tuple(selected), state.policy, state.seed, sh,
                        tuple(alts))

    if state.checkpoint == "round_start":
        if not state.time_left:
            return done("stop", R_WALL)
        if not state.cand_budget_left:
            return done("stop", R_CAND)
        return done("continue", R_OK)

    if state.checkpoint == "before_model_call":
        if not state.calls_left or not state.time_left:
            return done("stop", R_CALLS)
        return done("continue", R_OK)

    # ---- after_diff: choose what to disclose ----
    if state.policy not in POLICIES:
        raise ValueError(f"unknown policy {state.policy!r}")
    seen = set(state.disclosed)
    ordered = POLICIES[state.policy](state.fresh, state.seed, state.round)
    selected: list[str] = []
    alts: list[dict] = []
    for rank, cx in enumerate(ordered):
        if cx.input_hex in seen:         # exactly diff.select_new's rule
            why = "already_disclosed"
        elif len(selected) >= state.limit:
            why = "over_limit"
        else:
            why = "selected"
            selected.append(cx.cex_id)
        alts.append({"cex_id": cx.cex_id, "rank": rank, "why": why})
    if selected:
        return done("disclose", R_SELECTED, selected, alts)
    if state.has_compile_error:
        return done("repair", R_COMPILE, (), alts)
    return done("stop", R_CONVERGED, (), alts)


# ---- append-only, hash-chained log ----------------------------------------
@dataclass
class PlannerLog:
    rows: list = field(default_factory=list)   # [{"state":..., "decision":...}]

    def record(self, state: PlannerState) -> Decision:
        prev = self.rows[-1]["decision"]["decision_hash"] if self.rows else GENESIS
        d = plan(state).to_dict()
        d["prev_hash"] = prev
        d["decision_hash"] = _decision_hash(d)
        self.rows.append({"state": state.to_dict(), "decision": d})
        return _decision_from_dict(d)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for r in self.rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")

    @staticmethod
    def read(path: Path) -> list:
        return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l]


def _decision_from_dict(d: dict) -> Decision:
    return Decision(d["checkpoint"], d["round"], d["action"], d["reason"],
                    tuple(d["selected"]), d["policy"], d["seed"],
                    d["state_hash"], tuple(d["alternatives"]),
                    d["prev_hash"], d["decision_hash"])


def state_from_dict(d: dict) -> PlannerState:
    d = dict(d)
    d["fresh"] = tuple(CexView(c["cex_id"], c["input_hex"],
                               tuple(c["fields"]), c["recurring"])
                       for c in d["fresh"])
    d["disclosed"] = tuple(d["disclosed"])
    return PlannerState(**d)


def verify_rows(rows: Iterable[dict]) -> list[str]:
    """Recompute every decision from its logged state; return problems.

    Checks: state hash, the decision itself (replay), the hash chain."""
    problems: list[str] = []
    prev = GENESIS
    for i, row in enumerate(rows):
        st = state_from_dict(row["state"])
        d = row["decision"]
        fresh = plan(st).to_dict()
        for k in ("action", "reason", "selected", "alternatives", "state_hash"):
            if fresh[k] != d[k]:
                problems.append(f"row {i}: {k} does not replay")
        if d["prev_hash"] != prev:
            problems.append(f"row {i}: broken chain")
        if _decision_hash(d) != d["decision_hash"]:
            problems.append(f"row {i}: decision_hash mismatch")
        prev = d["decision_hash"]
    return problems
