"""Information-limit pilot (rule: docs/ieee_trans_review.md section 14).

Per outbreak (first <count> of the BP comparison, seed 101, true rate, 10% observers):
  - exact posterior, start and rate unknown: particle-filter likelihood (2 independent halves of
    500 particles; their average is an unbiased 1000-particle estimate) for every feasible candidate
    at every point of mean field's grid (8 start times x 5 rates), summed with the same uniform prior;
  - exact posterior, told the true start and rate (same particle filter, 1000 particles);
  - mean field, start and rate unknown (the method) and told.
Feasible candidates: those mean field does not rule out (they could reach every infected observer in
time); the exact likelihood of any other candidate is 0, so nothing is lost.

Run:  SHARD=i/n python -m experiments.pilot_bayes_limit <network> <count>
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from experiments.benchmark_localization import DATASETS, PROJECT_ROOT, rank_of_source
from localization import estimators as est
from localization import exact_is
from localization.mean_field import _start_times, mean_field_loglik
from localization.spread import simulate_outbreak

PROBS = (0.1, 0.3, 0.5, 0.7, 0.9)
HALF = 500


def score(loglik_rows):
    s = logsumexp(loglik_rows, axis=0)
    return np.where(np.isfinite(s), s, est.INFEASIBLE)


def main(name, count):
    loader, p, horizon, lookback = DATASETS[name]
    graph = loader(101)
    rng = np.random.default_rng(101)
    shard, shards = map(int, os.environ.get("SHARD", "0/1").split("/"))
    folder = PROJECT_ROOT / "outputs" / "pilot_bayes_limit"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name.replace(' ', '_')}_shard{shard}of{shards}.jsonl"
    done = 0
    while done < count:
        ob = simulate_outbreak(graph, rng, p, horizon, 0.1)
        if ob is None:
            continue
        if done % shards != shard:
            done += 1
            continue
        sim = np.random.default_rng(9000 + done)
        ctx = est.build_context(graph, ob, lookback)
        n = graph.n_nodes
        start = time.time()
        mf_ll = mean_field_loglik(ctx, prob_grid=PROBS, n_start_times=8)
        mf = score(mf_ll)
        t_mf = time.time() - start
        told_ll = mean_field_loglik(replace(ctx, t_lo=ob.t_start), prob_grid=(p,), n_start_times=1)
        mf_told = score(told_ll)
        cands = np.flatnonzero(mf > est.INFEASIBLE)
        starts = _start_times(ctx, 8)
        counts = exact_is.contact_counts(graph, int(min(starts.min(), ob.t_start)), ob.t_observe)
        start = time.time()
        half1 = np.full((len(starts) * len(PROBS), n), -np.inf)
        half2 = np.full_like(half1, -np.inf)
        g = 0
        for tau in starts:
            for q in PROBS:
                for s in cands:
                    half1[g, s] = exact_is.log_likelihood(graph, ob, int(s), int(tau), q, HALF, sim, counts)[0]
                    half2[g, s] = exact_is.log_likelihood(graph, ob, int(s), int(tau), q, HALF, sim, counts)[0]
                g += 1
        both = np.logaddexp(half1, half2) - np.log(2.0)
        t_exact = time.time() - start
        told = np.full(n, -np.inf)
        for s in cands:
            told[s] = exact_is.log_likelihood(graph, ob, int(s), ob.t_start, p, 2 * HALF, sim, counts)[0]
        # candidates ruled out under the true start (cannot reach in time) stay -inf in `told`
        told = np.where(np.isfinite(told), told, est.INFEASIBLE)
        row = {"network": name, "outbreak": done, "candidates": int(len(cands)), "source feasible": bool(ob.source in cands),
               "MF": rank_of_source(mf, ob.source), "MF told": rank_of_source(mf_told, ob.source),
               "Exact": rank_of_source(score(both), ob.source), "Exact half 1": rank_of_source(score(half1), ob.source),
               "Exact half 2": rank_of_source(score(half2), ob.source), "Exact told": rank_of_source(told, ob.source),
               "true start on grid": bool(ob.t_start in set(starts.tolist())),
               "seconds MF": t_mf, "seconds exact": t_exact}
        with path.open("a") as h:
            h.write(json.dumps(row) + "\n")
        print(done, row, flush=True)
        done += 1


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
