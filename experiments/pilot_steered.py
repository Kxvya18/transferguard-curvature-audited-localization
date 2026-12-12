"""Route A pilot: steered vs current particle filter (rule: docs/ieee_trans_review.md section 17).

  python -m experiments.pilot_steered tiny [instances] [seed]   U: unbiasedness on tiny graphs, exact enumeration
  SHARD=k/K python -m experiments.pilot_steered real <network>  S: variance and time per cell on real networks
  python -m experiments.pilot_steered summary                   apply the rule
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT
from localization import estimators as est
from localization import exact_is, steered_is
from localization.spread import Outbreak

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
OUT = PROJECT_ROOT / "outputs" / "pilot_steered"
NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu", "CollegeMsg")
RUNS, N_CURRENT, N_STEERED = 10, 1000, 50


def z_test(values, exact):
    se = values.std(ddof=1) / np.sqrt(len(values))
    gap = values.mean() - exact
    return float(gap / se) if se > 0 else (0.0 if abs(gap) < 1e-12 else float("inf"))


def run_tiny(instances=300, seed=17):
    from experiments.verify_mf_bound import enumerate_times, random_graph

    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "tiny.jsonl").open("w") as h:
        for k in range(instances):
            graph = random_graph(rng, tree=k % 3 == 0)
            n, T = graph.n_nodes, graph.n_windows
            p = float(rng.choice([0.2, 0.5, 0.8]))
            source = int(rng.choice(np.unique(graph.windows[0].ravel())))
            times, prob = enumerate_times(graph, source, p)
            obs = np.sort(rng.choice(n, size=int(rng.integers(2, min(n, 4) + 1)), replace=False))
            seen = np.minimum(times[:, obs], T)
            reports = seen[rng.choice(len(prob), p=prob / prob.sum())]
            exact = float(prob[np.all(seen == reports, axis=1)].sum())
            ob = Outbreak(source, 0, T, obs, reports.astype(float))
            counts = exact_is.contact_counts(graph, 0, T)
            tables = steered_is.reach_tables(graph, ob, 0, p, counts)
            runs = {
                "steered, 1 particle": lambda: steered_is.log_likelihood(graph, ob, source, 0, p, 1, rng, counts, tables)[0],
                "steered, 5 particles": lambda: steered_is.log_likelihood(graph, ob, source, 0, p, 5, rng, counts, tables)[0],
                "current, 1 particle": lambda: exact_is.log_likelihood(graph, ob, source, 0, p, 1, rng, counts)[0]}
            row = {"instance": k, "exact": exact, "p": p, "nodes": n, "windows": T}
            for label, run in runs.items():
                values = np.exp([run() for _ in range(4000 if "1 particle" in label else 2000)])
                row[label] = {"mean": float(values.mean()), "z": z_test(values, exact)}
            h.write(json.dumps(row) + "\n")
            h.flush()


def run_real(name, count=20):
    from experiments.pilot_residual import pilot_outbreaks
    from localization.mean_field import _start_times, mean_field_loglik

    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = OUT / "real"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name.replace(' ', '_')}_{shard}of{shards}.jsonl").open("w") as h:
        for i, ob in pilot_outbreaks(graph, name, count):
            if i % shards != shard:
                continue
            ctx = est.build_context(graph, ob, lookback)
            table = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=8)
            starts = [int(s) for s in _start_times(ctx, 8)]
            score = logsumexp(table, axis=0)
            feasible = np.flatnonzero(np.isfinite(score))
            others = [int(s) for s in feasible[np.argsort(-score[feasible])] if s != ob.source][:4]
            grid = [(tau, q) for tau in starts for q in PROBS]
            near = min(grid, key=lambda g: (abs(g[0] - ob.t_start), abs(g[1] - p)))
            rest = [g for g in grid if g != near]
            pick = np.random.default_rng([31, i]).choice(len(rest), size=min(2, len(rest)), replace=False)
            cells = [near] + [rest[j] for j in pick]
            t_begin = min(starts)
            counts = exact_is.contact_counts(graph, t_begin, ob.t_observe)
            tables = {}
            for _, q in cells:
                if q not in tables:
                    start = time.time()
                    tables[q] = (steered_is.reach_tables(graph, ob, t_begin, q, counts), time.time() - start)
            share = len(feasible) * len(starts)  # cells that share one backward pass per rate
            for s in [int(ob.source)] + others:
                for tau, q in cells:
                    rng = np.random.default_rng([41, i, s, tau, int(round(q * 10))])
                    row = {"network": name, "outbreak": i, "candidate": s, "is source": s == ob.source,
                           "start": tau, "rate": q, "near truth": (tau, q) == near,
                           "table seconds per cell": tables[q][1] / share}
                    for label, run in (("current", lambda: exact_is.log_likelihood(graph, ob, s, tau, q, N_CURRENT, rng, counts)[0]),
                                       ("steered", lambda: steered_is.log_likelihood(graph, ob, s, tau, q, N_STEERED, rng, counts, tables[q][0])[0])):
                        values, seconds = [], []
                        for _ in range(RUNS):
                            start = time.time()
                            values.append(float(run()))
                            seconds.append(time.time() - start)
                        row[label] = {"loglik": values, "seconds": float(np.mean(seconds))}
                    h.write(json.dumps(row) + "\n")
                    h.flush()
                    print(name, i, s, tau, q, {k: (np.round(np.var(row[k]["loglik"]), 4), round(row[k]["seconds"], 3)) for k in ("current", "steered")}, flush=True)


def efficiency(values, seconds):
    v = np.asarray(values, dtype=float)
    if np.all(np.isneginf(v)):
        return None  # likelihood 0 by this method in every run
    if np.any(np.isneginf(v)):
        return 0.0  # mixed: infinite variance
    return 1.0 / (max(np.var(v, ddof=1), 1e-12) * seconds)


def summary():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    tiny = [json.loads(l) for l in open(OUT / "tiny.jsonl")] if (OUT / "tiny.jsonl").exists() else []
    labels = ("steered, 1 particle", "steered, 5 particles", "current, 1 particle")
    result["U"] = {lab: {"instances": len(tiny), "worst |z|": max((abs(r[lab]["z"]) for r in tiny), default=None),
                         "failures |z| > 3.9": sum(abs(r[lab]["z"]) > 3.9 for r in tiny)} for lab in labels}
    result["U pass"] = bool(tiny) and all(result["U"][lab]["failures |z| > 3.9"] == 0 for lab in labels)
    nets = {}
    for name in NETWORKS:
        rows = [json.loads(l) for f in glob.glob(str(OUT / "**" / f"{name.replace(' ', '_')}_*of*.jsonl"), recursive=True) for l in open(f)]
        ups, fails = [], {"current": 0, "steered": 0}
        for r in rows:
            cur = efficiency(r["current"]["loglik"], r["current"]["seconds"])
            st = efficiency(r["steered"]["loglik"], r["steered"]["seconds"] + r["table seconds per cell"])
            for lab, e in (("current", cur), ("steered", st)):
                fails[lab] += e == 0.0
            if cur is None and st is None:
                continue  # likelihood 0
            if cur is None or st is None:
                ups.append(np.inf if cur is None else 0.0)  # one method sees mass, the other never: count it against the blind one
                continue
            ups.append(np.inf if cur == 0 and st > 0 else (0.0 if st == 0 else st / cur))
        nets[name] = {"cells": len(ups), "median speed-up": float(np.median(ups)) if ups else None,
                      "quartiles": [float(np.percentile(ups, 25)), float(np.percentile(ups, 75))] if ups else None,
                      "cells with mixed -inf runs": fails,
                      "median seconds per run": {k: float(np.median([r[k]["seconds"] for r in rows])) if rows else None for k in ("current", "steered")}}
    result["S"] = nets
    passed = [n for n, v in nets.items() if v["median speed-up"] is not None and v["median speed-up"] >= 50]
    result["S pass"] = len(passed) >= 5
    result["pass"] = bool(result["U pass"] and result["S pass"])
    (OUT / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tiny":
        run_tiny(*(int(a) for a in sys.argv[2:4]))
    elif mode == "real":
        run_real(sys.argv[2])
    else:
        summary()
