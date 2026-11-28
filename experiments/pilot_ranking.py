"""Ranking-theorem pilot (rule: docs/ieee_trans_review.md section 12.1).

  python -m experiments.pilot_ranking tiny <instances> <seed>
      tiny temporal graphs, every coin outcome enumerated: exact likelihood of the reports for every
      candidate source (uniform over people with a contact at tau = 0) vs the mean-field likelihood
      (no floor, true rate). Checks that the trimmed bound >= true TV exactly, and records
      Delta and max|eps| (how much of mean field's likelihood error is common to all candidates).
  python -m experiments.pilot_ranking real
      the same quantities from the per-candidate log-likelihoods saved by experiments.pilot_mf_bound
      (exact = particle filter run 1; its noise from run 2).
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict

import numpy as np

from experiments.benchmark_localization import PROJECT_ROOT
from experiments.verify_mf_bound import enumerate_times, random_graph
from localization.mf_bound import mf_marginals_from, mf_observation_logprob
from localization.ranking_bound import trimmed_bound

OUT = PROJECT_ROOT / "outputs" / "pilot_ranking"


def tiny(instances, seed):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fails = 0
    with (OUT / f"tiny_seed{seed}.jsonl").open("w") as h:
        for k in range(instances):
            graph = random_graph(rng, tree=k % 3 == 0)
            n, t_obs = graph.n_nodes, graph.n_windows
            p = float(rng.choice([0.2, 0.5, 0.8]))
            observers = np.sort(rng.choice(n, size=int(rng.integers(2, n + 1)), replace=False))
            sources = np.unique(graph.windows[0].ravel()).astype(int)
            runs = {}
            for s in sources:
                times, prob = enumerate_times(graph, int(s), p)
                runs[int(s)] = (np.minimum(times[:, observers], t_obs).astype(int), prob)
            # draw the reports from the exact model (uniform source), as an outbreak would
            s0 = int(rng.choice(sources))
            reports_all, prob = runs[s0]
            reports = reports_all[rng.choice(len(prob), p=prob / prob.sum())]
            exact, mf = [], []
            for s in sources:
                rep, pr = runs[int(s)]
                L = pr[np.all(rep == reports, axis=1)].sum()
                exact.append(np.log(L) if L > 0 else -np.inf)
                start = np.zeros((1, n))
                start[0, s] = 1.0
                q = mf_marginals_from(graph, start, 0, t_obs - 1, p)[:, 0, :]
                mf.append(mf_observation_logprob(q, 0, t_obs, observers, reports))
            r = trimmed_bound(exact, mf)
            if r["bound"] < r["TV"] - 1e-9:
                fails += 1
                print("bound fail", k, r, flush=True)
            h.write(json.dumps({"instance": k, "n": n, "p": p, "candidates": len(sources), **r}) + "\n")
    print(f"tiny: {instances} instances, trimmed-bound failures {fails}")
    sys.exit(1 if fails else 0)


def real():
    rows = [json.loads(l) for f in glob.glob(str(PROJECT_ROOT / "outputs" / "pilot_mf_bound" / "*.jsonl")) for l in open(f)]
    rows = [r for r in rows if "loglik MF" in r]
    by = defaultdict(list)
    for r in rows:
        ex = np.array(r["loglik exact 1"], float)
        res = trimmed_bound(ex, np.array(r["loglik MF"], float))
        noise = trimmed_bound(ex, np.array(r["loglik exact 2"], float))
        by[r["network"]].append((res, noise))
    for net, items in by.items():
        b = np.array([x["bound"] for x, _ in items])
        tv = np.array([x["TV"] for x, _ in items])
        share = np.array([x["Delta_S"] / x["max|eps|_S"] for x, _ in items if x["k"] > 1 and x["max|eps|_S"] > 0])
        nb = np.array([y["bound"] for _, y in items])
        print(f"{net}: n={len(items)} median trimmed bound {np.median(b):.3f} (TV {np.median(tv):.3f}; "
              f"exact-vs-rerun bound {np.median(nb):.3f}); median Delta_S/max|eps|_S {np.median(share) if len(share) else float('nan'):.3f}; "
              f"violations {int(np.sum(b < tv - 1e-9))}")


if __name__ == "__main__":
    if sys.argv[1] == "tiny":
        tiny(int(sys.argv[2]), int(sys.argv[3]))
    else:
        real()
