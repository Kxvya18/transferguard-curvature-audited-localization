"""Sequential localization with a stopping rule (rule: docs/ieee_trans_review.md section 18).

Reports arrive over time. At checks every STEP windows the posterior over people is computed from
the reports known so far (exact particle filter and mean field, start and rate summed over the grid).
A rule stops the first time its top K people hold at least 1 - ALPHA of the posterior.

  SHARD=k/K python -m experiments.pilot_sequential run <network> <count>
  python -m experiments.pilot_sequential summary
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_is
from localization.spread import Outbreak, simulate_outbreak

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
K, ALPHA, STEP, PARTICLES = 5, 0.1, 2, 300
NETWORKS = ("Hospital", "Primary school", "Office", "High school", "Email-Eu")
OUT = PROJECT_ROOT / "outputs" / "pilot_sequential"


def draw(graph, name, i):
    """Outbreak i: source anyone present at the start, rate uniform on the grid (no prior to exploit)."""
    _, _, horizon, _ = DATASETS[name]
    for attempt in range(100):
        rng = np.random.default_rng([601, i, attempt])
        rate = float(rng.choice(PROBS))
        ob = simulate_outbreak(graph, rng, rate, horizon, 0.1, any_start=True)
        if ob is not None:
            return ob, rate
    raise RuntimeError(f"no outbreak: {name} {i}")


def known_by(ob, t):
    """The reports known at the end of window t - 1: later infections look healthy."""
    return Outbreak(ob.source, ob.t_start, t, ob.observers, np.minimum(ob.observed_times, t))


def top(post):
    """Posterior mass of the top K people and whether a given person is among them."""
    order = np.argsort(-post)[:K]
    return order, float(post[order].sum())


def run(name, count):
    from localization.mean_field import _start_times, mean_field_loglik

    loader, _, horizon, lookback = DATASETS[name]
    graph = loader(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = OUT / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{name.replace(' ', '_')}_{shard}of{shards}.jsonl").open("w") as h:
        for i in range(shard, count, shards):
            ob, rate = draw(graph, name, i)
            sim = np.random.default_rng([602, i])
            first = int(ob.observed_times[ob.observed_times < ob.t_observe].min())
            checks = list(range(first + 1, ob.t_observe + 1, STEP))
            if checks[-1] != ob.t_observe:
                checks.append(ob.t_observe)
            row = {"network": name, "outbreak": i, "rate": rate, "source": int(ob.source), "first report": first, "checks": []}
            for t in checks:
                cut = known_by(ob, t)
                ctx = est.build_context(graph, cut, lookback)
                start = time.time()
                mf = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=8)
                t_mf = time.time() - start
                starts = _start_times(ctx, 8)
                cands = np.flatnonzero(np.isfinite(mf).any(axis=0))
                counts = exact_is.contact_counts(graph, int(starts.min()), t)
                ex = np.full_like(mf, -np.inf)
                start = time.time()
                g = 0
                for tau in starts:
                    for q in PROBS:
                        for s in cands:
                            ex[g, s] = exact_is.log_likelihood(graph, cut, int(s), int(tau), q, PARTICLES, sim, counts)[0]
                        g += 1
                t_ex = time.time() - start
                check = {"t": t, "offset": t - first - 1, "candidates": int(len(cands)), "seconds MF": t_mf, "seconds exact": t_ex}
                for label, table in (("exact", ex), ("MF", mf)):
                    total = logsumexp(table, axis=0)
                    post = np.zeros(graph.n_nodes)
                    ok = np.isfinite(total)
                    if ok.any():
                        post[ok] = np.exp(total[ok] - logsumexp(total[ok]))
                    order, mass = top(post)
                    check[label] = {"top mass": mass, "source in top": bool(ob.source in order.tolist()),
                                    "rank": rank_of_source(np.where(ok, total, est.INFEASIBLE), ob.source)}
                row["checks"].append(check)
                print(name, i, t, {k: (round(check[k]["top mass"], 3), check[k]["source in top"]) for k in ("exact", "MF")}, round(t_ex, 1), flush=True)
            h.write(json.dumps(row) + "\n")
            h.flush()


def stop(row, label):
    """First check where the top-K mass reaches 1 - ALPHA; the last check if never. Returns (offset, error, forced)."""
    for c in row["checks"]:
        if c[label]["top mass"] >= 1 - ALPHA:
            return c["offset"], not c[label]["source in top"], False
    c = row["checks"][-1]
    return c["offset"], not c[label]["source in top"], True


def at_offset(row, offset):
    """The exact posterior's top-K error when acting at a fixed offset (last check if the outbreak has fewer)."""
    for c in row["checks"]:
        if c["offset"] >= offset:
            return not c["exact"]["source in top"]
    return not row["checks"][-1]["exact"]["source in top"]


def interval(errors):
    n, k = len(errors), int(sum(errors))
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"n": n, "error": k / n if n else None, "95% low": float(lo), "95% high": float(hi)}


def summary():
    result = {}
    for name in NETWORKS:
        rows = [json.loads(l) for f in glob.glob(str(OUT / "**" / f"{name.replace(' ', '_')}_*of*.jsonl"), recursive=True) for l in open(f)]
        rows = list({r["outbreak"]: r for r in rows}.values())
        if not rows:
            continue
        net = {"outbreaks": len(rows)}
        for label in ("exact", "MF"):
            got = [stop(r, label) for r in rows]
            net[label] = {**interval([e for _, e, _ in got]), "mean stopping offset": float(np.mean([o for o, _, _ in got])),
                          "share forced to act at the last check": float(np.mean([f for _, _, f in got]))}
        offsets = sorted({c["offset"] for r in rows for c in r["checks"]})
        fixed = next((o for o in offsets if np.mean([at_offset(r, o) for r in rows]) <= ALPHA), offsets[-1])
        exact_offsets = np.array([stop(r, "exact")[0] for r in rows], dtype=float)
        test = stats.ttest_1samp(exact_offsets, fixed, alternative="less") if len(rows) > 1 else None
        net["fixed-time baseline"] = {"offset": fixed, "error": float(np.mean([at_offset(r, fixed) for r in rows]))}
        net["exact earlier than fixed"] = {"mean difference": float(exact_offsets.mean() - fixed),
                                            "p (one-sided)": float(test.pvalue) if test is not None else None}
        net["C"] = net["exact"]["95% low"] <= ALPHA
        net["E"] = bool(test is not None and test.pvalue < 0.05)
        net["MF overconfident"] = net["MF"]["95% low"] > ALPHA
        net["median seconds per check"] = {k: float(np.median([c[f"seconds {k}"] for r in rows for c in r["checks"]])) for k in ("MF", "exact")}
        result[name] = net
    done = [n for n in NETWORKS if n in result]
    rule = {"networks": done, "C": len(done) == 5 and all(result[n]["C"] for n in done),
            "E networks": sum(result[n]["E"] for n in done)}
    rule["pass"] = bool(rule["C"] and rule["E networks"] >= 4)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"rule": rule, "networks": result}, indent=1))
    print(json.dumps({"rule": rule, "networks": result}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        summary()
