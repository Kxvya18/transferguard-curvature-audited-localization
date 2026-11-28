"""Are the 'Lemma 1 violations' of experiments.pilot_mf_bound real, or Monte Carlo noise?

pilot_mf_bound counted a cell (node, time) as a violation when q < P_hat - 4 se with se from P_hat,
which is 0 when P_hat is 0 or 1, so any cell whose 20,000 runs were all infected (or none) while q is
slightly below 1 counts. Here, for the same outbreaks (seed 101, true source, start and rate), each
cell is tested exactly: under Lemma 1 the true P <= q, so the count of infected runs is at most
Binomial(R, q) in distribution; the p-value is P(Bin(R, q) >= k). A real violation needs a p-value
below 0.01 / (number of cells tested) (Bonferroni over all cells of the network). Cells are retested
with fresh runs (R2 = 200,000) when their first p-value is below 1e-3.

Run:  python -m experiments.check_lemma1_mc <network> <count>
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.stats import binom

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT
from localization.mf_bound import mf_marginals_from
from localization.spread import simulate_outbreak, spread

R, R2 = 20_000, 200_000


def main(name, count):
    loader, p, horizon, _ = DATASETS[name]
    graph = loader(101)
    rng = np.random.default_rng(101)
    sim = np.random.default_rng(4401)
    out = PROJECT_ROOT / "outputs" / "theory_checks"
    out.mkdir(parents=True, exist_ok=True)
    n, rows, cells = graph.n_nodes, [], 0
    done = 0
    while done < count:
        ob = simulate_outbreak(graph, rng, p, horizon, 0.1)
        if ob is None:
            continue
        tau, t_obs = ob.t_start, ob.t_observe
        start = np.zeros((1, n))
        start[0, ob.source] = 1.0
        q = mf_marginals_from(graph, start, tau, t_obs - 1, p)[:, 0, :]
        first = np.full((R, n), np.inf)
        first[:, ob.source] = tau
        T = spread(graph, first, tau, t_obs, p, sim)
        k = np.array([(T <= t).sum(axis=0) for t in range(tau, t_obs)])
        pval = binom.sf(k - 1, R, np.clip(q, 0, 1))
        cells += k.size
        for ti, x in zip(*np.nonzero(pval < 1e-3)):
            first2 = np.full((R2 // 10, n), np.inf)
            first2[:, ob.source] = tau
            k2 = sum(int((spread(graph, first2, tau, tau + ti + 1, p, sim)[:, x] <= tau + ti).sum()) for _ in range(10))
            rows.append({"outbreak": done, "time": int(tau + ti), "node": int(x), "q": float(q[ti, x]),
                         "P_hat": float(k[ti, x] / R), "p-value": float(pval[ti, x]),
                         "P_hat retest": k2 / R2, "p-value retest": float(binom.sf(k2 - 1, R2, min(1.0, q[ti, x])))})
        done += 1
    threshold = 0.01 / cells
    real = [r for r in rows if r["p-value retest"] < threshold]
    summary = {"network": name, "outbreaks": count, "cells": cells, "flagged (p < 1e-3)": len(rows),
               "real violations (retest p < 0.01/cells)": len(real), "min retest p": min((r["p-value retest"] for r in rows), default=None),
               "flagged": rows[:50]}
    with (out / f"lemma1_mc_{name.replace(' ', '_')}.json").open("w") as h:
        json.dump(summary, h, indent=1)
    print({k: v for k, v in summary.items() if k != "flagged"}, flush=True)
    sys.exit(1 if real else 0)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
