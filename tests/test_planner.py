"""A4 deterministic planner: purity, replay, baseline equivalence, log integrity."""

from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from reconx.config import ExperimentConfig
from reconx.diff import Counterexample, select_new
from reconx.planner import (CexView, PlannerLog, PlannerState, plan,
                            register_policy, state_from_dict, state_hash,
                            verify_rows)
from reconx.runner import generate_splits, run_experiment
from reconx.backend import MockBackend

REPO = Path(__file__).resolve().parents[1]


def _views(n, dup_every=0):
    out = []
    for i in range(n):
        j = i - 1 if dup_every and i and i % dup_every == 0 else i
        out.append(CexView(f"cex-{i:03d}", f"{j:04x}", ("stdout",), False))
    return tuple(out)


def _state(**kw):
    base = dict(arm="B", round=1, checkpoint="after_diff", seed=777, limit=3,
                rounds_max=3, fresh=_views(8))
    base.update(kw)
    return PlannerState(**base)


# ---- determinism ----------------------------------------------------------
def test_same_state_same_decision():
    s = _state(policy="seeded_shuffle")
    first = plan(s)
    assert all(plan(copy.deepcopy(s)) == first for _ in range(50))


def test_seed_changes_seeded_policy_but_not_arrival():
    a = plan(_state(policy="seeded_shuffle", seed=1)).selected
    b = plan(_state(policy="seeded_shuffle", seed=2)).selected
    assert a != b
    assert plan(_state(seed=1)).selected == plan(_state(seed=2)).selected


def test_deterministic_across_processes_and_hashseeds():
    code = (
        "import sys; sys.path.insert(0, 'src')\n"
        "from reconx.planner import *\n"
        "fr = tuple(CexView(f'c{i:02d}', f'{i:04x}', ('stdout',), False) for i in range(9))\n"
        "d = plan(PlannerState('B', 2, 'after_diff', 5, 3, 3, 'seeded_shuffle', fr))\n"
        "print(d.selected, d.state_hash)\n")
    outs = set()
    for hs in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        outs.add(subprocess.run([sys.executable, "-I", "-c", code], cwd=REPO,
                                env=env, capture_output=True, text=True,
                                check=True).stdout)
    assert len(outs) == 1


def test_state_hash_is_sensitive():
    s = _state()
    assert state_hash(s) == state_hash(copy.deepcopy(s))
    assert state_hash(s) != state_hash(_state(seed=778))
    assert state_hash(s) != state_hash(_state(limit=4))
    assert state_hash(s) != state_hash(_state(time_left=False))
    assert state_hash(s) != state_hash(_state(fresh=_views(7)))


# ---- baseline equivalence with diff.select_new ----------------------------
def _cx(v):
    return Counterexample(v.cex_id, bytes.fromhex(v.input_hex), b"", b"", 0,
                          b"", b"", 0, v.fields, 0)


@pytest.mark.parametrize("trial", range(40))
def test_arrival_policy_equals_select_new(trial):
    rng = random.Random(trial)
    views = _views(rng.randint(0, 12), dup_every=rng.choice([0, 3, 5]))
    disclosed = {bytes.fromhex(v.input_hex) for v in views if rng.random() < .3}
    limit = rng.randint(1, 4)
    expected = [c.cex_id for c in
                select_new([_cx(v) for v in views], set(disclosed), limit)]
    got = plan(_state(fresh=views, limit=limit,
                      disclosed=tuple(sorted(d.hex() for d in disclosed)))).selected
    assert list(got) == expected


# ---- decisions ------------------------------------------------------------
def test_selection_cap_and_dedup():
    d = plan(_state(limit=2, disclosed=(_views(8)[0].input_hex,)))
    assert d.action == "disclose" and len(d.selected) == 2
    assert "cex-000" not in d.selected
    whys = {a["cex_id"]: a["why"] for a in d.alternatives}
    assert whys["cex-000"] == "already_disclosed"
    assert whys["cex-007"] == "over_limit"


def test_converged_repair_and_stops():
    assert plan(_state(fresh=())).reason == "converged"
    assert plan(_state(fresh=(), has_compile_error=True)).action == "repair"
    assert plan(_state(checkpoint="round_start", time_left=False)).reason == "wall_clock_exhausted"
    assert plan(_state(checkpoint="round_start", cand_budget_left=False)).reason == "candidate_budget_exhausted"
    assert plan(_state(checkpoint="before_model_call", calls_left=False)).reason == "model_call_budget_exhausted"
    assert plan(_state(checkpoint="before_model_call")).action == "continue"


def test_unknown_inputs_rejected():
    with pytest.raises(ValueError):
        plan(_state(checkpoint="nope"))
    with pytest.raises(ValueError):
        plan(_state(policy="nope"))


def test_register_policy_plugs_in_and_is_applied():
    register_policy("reverse_test", lambda fr, seed, rnd: list(reversed(fr)))
    d = plan(_state(policy="reverse_test", limit=2))
    assert d.selected == ("cex-007", "cex-006")
    with pytest.raises(ValueError):
        register_policy("reverse_test", lambda fr, s, r: list(fr))


# ---- log: chain, replay, tamper detection ---------------------------------
def _log():
    log = PlannerLog()
    log.record(_state(checkpoint="round_start", round=1))
    log.record(_state(round=1, policy="seeded_shuffle"))
    log.record(_state(checkpoint="before_model_call", round=1))
    return log


def test_log_replays_clean_and_survives_roundtrip(tmp_path):
    log = _log()
    assert verify_rows(log.rows) == []
    log.write(tmp_path / "p.jsonl")
    assert verify_rows(PlannerLog.read(tmp_path / "p.jsonl")) == []
    assert state_from_dict(log.rows[1]["state"]) == _state(round=1, policy="seeded_shuffle")


def test_log_tampering_is_detected():
    rows = copy.deepcopy(_log().rows)
    rows[1]["decision"]["selected"] = ["cex-007"]
    assert verify_rows(rows)
    rows = copy.deepcopy(_log().rows)
    del rows[0]
    assert any("chain" in p for p in verify_rows(rows))
    rows = copy.deepcopy(_log().rows)
    rows[2]["state"]["calls_left"] = False
    assert verify_rows(rows)


def test_identical_logs_for_identical_runs():
    assert _log().rows == _log().rows


# ---- end to end: a real run writes a verifiable, repeatable log ----------
def _run(tmp_path, tag):
    cfg = ExperimentConfig()
    cfg.experiment_id = f"planner-{tag}"
    cfg.targets = ["pktdec"]
    cfg.arms = ["B"]
    cfg.repetitions = 1
    cfg.n_initial, cfg.n_refinement, cfg.n_heldout = 4, 12, 5
    cfg.backend.kind = "mock"
    root = tmp_path / tag
    generate_splits(cfg, root / cfg.experiment_id / "splits")
    run_experiment(cfg, root, backend=MockBackend(), ensure_built=False,
                   progress=False)
    return root / cfg.experiment_id / "pktdec" / "armB_rep0" / "planner_log.jsonl"


def test_real_run_log_is_verifiable_and_repeatable(tmp_path):
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    ra, rb = PlannerLog.read(a), PlannerLog.read(b)
    assert ra and verify_rows(ra) == []
    strip = lambda rows: [r["decision"]["decision_hash"] for r in rows]
    # state includes only seed-derived and budget-boolean inputs here, so two
    # runs of the same seed/replies give the same decision trace
    assert [r["decision"]["action"] for r in ra] == [r["decision"]["action"] for r in rb]
    assert [r["decision"]["selected"] for r in ra] == [r["decision"]["selected"] for r in rb]
